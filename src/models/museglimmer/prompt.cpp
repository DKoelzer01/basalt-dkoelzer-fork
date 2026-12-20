// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    qg_ = c.take<float>(C * (2 * qd + 2 * kd)), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd))), a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
    gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    wb_ = c.take<uint16_t>(g.draft.layers > 0 ? E * E : 0);   // the drafter's matrices (its fc blocks [E][E] the largest)
    blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
    zero_ = c.take<float>(1);
    if (g.draft.layers > 0) dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    dacc_a_ = dacc_;
    if (g.draft.layers > 0 && !older_ && pipe_wanted()) {   // (fork) pipelined chunks' tap sum and staged tap rows
        dacc2_ = c.take<float>(C * E);
        for (uint16_t*& t : ltap_) t = c.take<uint16_t>(C * E);
    }
    if (older_) {
        a16_ = c.take<uint16_t>(C * std::max(E, qd)), a16h_ = c.take<uint16_t>(C * F);
        wblk_ = c.take<uint16_t>((size_t) kA16Bytes / 2);
        gblk_ = c.take<float>(C * (size_t) kA16Rows), ublk_ = c.take<float>(C * (size_t) kA16Rows);
        if (a8_wanted()) {   // (fork) A8
            q8_ = c.take<uint8_t>(basalt::prefill::mmq::q8_bytes((int64_t) C, (int64_t) std::max({E, qd, F})));
            ids_ = c.take<int32_t>(C), bounds_ = c.take<int32_t>(2);
        }
    }
}

bool PromptPath::pipe_wanted() {
    const char* e = std::getenv("BASALT_GLIMMER_SPLIT_PIPE");
    return e && e[0] == '1';
}

bool PromptPath::a8_wanted() {
    const char* e = std::getenv("BASALT_GLIMMER_OLDER_A8");
    return e && e[0] == '1' && basalt::prefill::mmq::built();
}

uint64_t PromptPath::bytes(const Geometry& g, bool older) {
    PromptPath p;
    p.older_ = older;
    Carve c;
    p.layout(c, g);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_, ltap_free_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (m.geo().draft.layers > 0 && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    int dev = 0;
    cudaGetDevice(&dev);
    older_ = m.cut().split() && m.cut().older_device(dev);
    if (older_) {   // (fork) a Turing card: cuBLAS runs bf16 on its CUDA cores (about 6x slower than its f16 tensor cores)
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        f16_ = major * 10 + minor < 80;
        a8_ = a8_wanted();
        if (a8_) mmq_ = std::make_unique<basalt::prefill::mmq::Context>();
    }
    if (m.cut().split() && dev == m.device() && m.has_drafter() && pipe_wanted() &&
        cudaEventCreateWithFlags(&ltap_free_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's tap event";
        return false;
    }
    if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
        main_bits_ = std::make_unique<MainCardBlas>();
        if (!main_bits_->init(m.device(), err)) return false;
        if (m.has_drafter()) {
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
    }
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    Carve c;
    layout(c, m_->geo());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo());
    cudaMemset(zero_, 0, sizeof(float));
    return true;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced, bool own_input) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    // (a layer's attn_norm is on the card before it, whose last layer makes the next card's input; a card that makes its
    // first layer's input itself reads the copy on its own card)
    const auto attn_input = [&](const float* w) { fp4d::rms_norm_quantize(x_, w, g.rms_eps, rows, E, a4_, gs_, nullptr, st); };
    if (l0 == 0 || own_input) attn_input(m.layer(l0).attn_norm_here);
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // the attention's products W4A4: their inputs (the normed residual, from the layer before; the gated attention)
        // rounded to NVFP4 with per-token scales
        fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
        fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP W4A4 as the release's recipe runs it: its input and the SwiGLU rounded to NVFP4 with the release's
        // static activation scales, gate and up in one product, their SwiGLU in fp32 rounded once
        fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
        fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers) attn_input(m.layer(l + 1).attn_norm);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

// ---- [split] an older card's layers (forward_a16)

void PromptPath::product_a16(const Mat& w, int64_t r0, int64_t n, float* y, int64_t ld, const uint16_t* act, int rows, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    // a block of whole 128-row tiles of the matrix that fits wblk_
    const int64_t blk = std::max<int64_t>(128, kA16Bytes / (w.K * 2) / 128 * 128);
    for (int64_t b = r0; b < r0 + n; b += blk) {
        const int64_t nb = std::min(blk, r0 + n - b);
        // (fork) a Turing card: the rows and (bf16_to_f16, forward_a16) the input as f16, exact in f16's range
        if (f16_) planes_f16_rows(w.w, w.rows, w.K, b, nb, wblk_, st);
        else planes_bf16_rows(w.w, w.rows, w.K, b, nb, wblk_, st);
        const cudaDataType_t t16 = f16_ ? CUDA_R_16F : CUDA_R_16BF;
        const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) nb, rows, (int) w.K, w.scale, wblk_, t16, (int) w.K,
                                              act, t16, (int) w.K, zero_, y + (b - r0), CUDA_R_32F, (int) ld, CUBLAS_COMPUTE_32F,
                                              CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt (older card): cuBLAS status " + std::to_string((int) e));
    }
}

// (fork) A8 on an older card: q8_1 rows; a buffer of R rows holds block k (128 values) of row r at block k R + r, so the
// column slices of a bf16 input quantize one at a time into their own blocks (slices of whole 512-value groups)
void PromptPath::quantize_a8(const uint16_t* act, int64_t lda, int64_t K, int rows, cudaStream_t st) {
    namespace mq = basalt::prefill::mmq;
    const size_t bs = (mq::q8_bytes(1, 512) - mq::q8_bytes(1, 0)) / 4;   // a block's bytes
    iota_rows(ids_, bounds_, rows, st);
    for (int64_t c0 = 0; c0 < K; c0 += kA16Rows) {
        const int64_t cs = std::min<int64_t>(kA16Rows, K - c0);
        bf16_cols_f32(act, lda, rows, c0, cs, gblk_, st);
        mq::quantize(gblk_, nullptr, static_cast<uint8_t*>(q8_) + (size_t) (c0 / 128) * (size_t) rows * bs, 40, cs, cs, rows, st);
    }
}

void PromptPath::quantize_a8(const float* x, int64_t ld, int64_t K, int rows, cudaStream_t st) {
    iota_rows(ids_, bounds_, rows, st);
    basalt::prefill::mmq::quantize(x, nullptr, q8_, 40, K, ld, rows, st);
}

void PromptPath::product_a8(const Mat& w, int64_t r0, int64_t n, float* y, int64_t ld, int rows, cudaStream_t st) {
    namespace mq = basalt::prefill::mmq;
    constexpr int kNvfp4 = 40;   // GGML_TYPE_NVFP4
    const int64_t row_bytes = w.K / 64 * 36;
    const int64_t past = (int64_t) mq::read_past_bytes(kNvfp4, w.K);
    const int64_t blk = std::max<int64_t>(128, (kA16Bytes - past - 256) / row_bytes / 128 * 128);
    for (int64_t b = r0; b < r0 + n; b += blk) {
        const int64_t nb = std::min(blk, r0 + n - b);
        planes_nvfp4_rows(w.w, w.rows, w.K, b, nb, wblk_, st);
        if (past > 0) cudaMemsetAsync(reinterpret_cast<uint8_t*>(wblk_) + nb * row_bytes, 0, (size_t) past, st);
        if (mmq_loaded_.insert(nb).second) mq::load(kNvfp4, nb);
        mq::Product p;
        p.w = wblk_, p.type = kNvfp4, p.w_rows = nb, p.w_cols = w.K, p.expert_bytes = (size_t) (nb * row_bytes), p.n = 1;
        p.xq = q8_, p.bounds = bounds_, p.ids = ids_, p.total_rows = rows, p.max_rows = rows;
        p.dst = y + (b - r0), p.ld_dst = ld;
        mmq_->run(p, st);
    }
    scale_cols(y, ld, rows, n, w.scale, st);
}

void PromptPath::forward_a16(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                             cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    if (!older_ || l0 <= 0) throw std::logic_error("museglimmer prompt: forward_a16 runs an older card's layers of a split");
    // the first layer's attention input as a decode window's (the weightless-offset norm of the residual, bf16 rows)
    wg::norm_pack(x_, m.layer(l0).attn_norm_here, g.rms_eps, E, rows, a16_, nullptr, st);   // (attn_norm is on the card before)
    for (int l = l0; l < l1; ++l) {
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (a8_) {   // (fork) A8
            quantize_a8(a16_, E, E, rows, st);
            product_a8(w.qgkv, 0, QG, qg_, QG, rows, st);
        } else {
            if (f16_) bf16_to_f16(a16_, (int64_t) rows * E, st);   // (fork) a Turing card's products take f16 rows
            product_a16(w.qgkv, 0, QG, qg_, QG, a16_, rows, st);
        }
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        if (a8_) {
            quantize_a8(att_, qd, qd, rows, st);
            product_a8(w.o, 0, E, tmp_, E, rows, st);
        } else {
            wg::pack(att_, qd, qd, rows, a16_, st);
            if (f16_) bf16_to_f16(a16_, (int64_t) rows * qd, st);
            product_a16(w.o, 0, E, tmp_, E, a16_, rows, st);
        }
        // the post-attention norm and residual, then the MLP's input (decode's kernel)
        add_norm_pack(x_, tmp_, w.post_attn, g.post_eps, w.ffn_norm, g.rms_eps, a16_, rows, E, st);
        if (a8_) quantize_a8(a16_, E, E, rows, st);
        else if (f16_) bf16_to_f16(a16_, (int64_t) rows * E, st);
        // gate and up a block of rows at a time, their SwiGLU as the down product's bf16 rows
        for (int64_t r0 = 0; r0 < F; r0 += kA16Rows) {
            const int64_t nb = std::min<int64_t>(kA16Rows, F - r0);
            if (a8_) {
                product_a8(w.gate, r0, nb, gblk_, nb, rows, st);
                product_a8(w.up, r0, nb, ublk_, nb, rows, st);
            } else {
                product_a16(w.gate, r0, nb, gblk_, nb, a16_, rows, st);
                product_a16(w.up, r0, nb, ublk_, nb, a16_, rows, st);
            }
            swiglu_pack(gblk_, ublk_, rows, nb, a16h_ + r0, F, st);
        }
        if (a8_) {
            quantize_a8(a16h_, F, F, rows, st);
            product_a8(w.down, 0, E, mlp_, E, rows, st);
        } else {
            if (f16_) bf16_to_f16(a16h_, (int64_t) rows * F, st);
            product_a16(w.down, 0, E, mlp_, E, a16h_, rows, st);
        }
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        if (l + 1 < l1) fe.next_w = m.layer(l + 1).attn_norm, fe.act = a16_;   // the next layer's input on this card
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
    }
}

}  // namespace basalt::models::museglimmer
