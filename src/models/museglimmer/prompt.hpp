// src/models/museglimmer/prompt.hpp - the prompt path of Muse Glimmer: a read of more rows than a decode window runs in
// chunks of up to kChunk rows, each one forward over chunk-wide row buffers. Every product is W4A4 on the FP4 block-scaled
// tensor cores (prefill/fp4_dense.hpp) against the release's NVFP4 weights: the attention's activations rounded to NVFP4
// with per-token scales, the MLP's with the release's static input scales as the release's recipe runs it (decode stays
// A16); the attention runs flash style over the caches (attn_prompt); the rest are the decode forward's kernels over all
// the rows. A chunk leaves the caches as decode windows of the same tokens would: a window layer's ring holds the
// window and a chunk, so the chunk's keys go straight to their cells.
#pragma once

#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <set>
#include <vector>

namespace basalt::models::museglimmer {

class MuseGlimmerModel;
struct Geometry;
struct DraftState;
struct Mat;

/// The prompt path's buffers, shared by the model's sessions (one read at a time), and its chunk forward.
class PromptPath {
public:
    ~PromptPath();
    bool init(const MuseGlimmerModel& m, std::string& err);
    /// The device bytes init takes for a model of geometry `g` (`older`: on an older card of a split, its A16 buffers too).
    static uint64_t bytes(const Geometry& g, bool older = false);
    /// One chunk: `rows` (at most kChunk) tokens at positions pos0.. through every layer, their keys and values written to
    /// `caches` ([layer]); no head. Queued on `st`; `tokens` are host memory, staged before the call returns. `paced`: decode
    /// windows run beside it (PrefillRequest::beside): its layers go out a slice at a time against the step budget
    /// (model/beside.hpp), at most two slices in flight. `l1` (>= 0): only layers 0 .. l1 - 1 (a split's main card).
    void chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced = false,
               int l1 = -1);
    /// [vision] A picture's rows in place of embedded tokens: `rows` fp32 [n][n_embd] (host memory, staged before the call
    /// returns; the projector's rows enter the residual stream as they are) at positions pos0.., at most kChunk and not past
    /// the next multiple of kChunk, through every layer as chunk() runs them (`l1` >= 0: layers 0 .. l1 - 1).
    void picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1 = -1);
    /// The positions pos0 .. pos0 + rows - 1 on the card for forward() (staged before the call returns), queued on `st`.
    const int32_t* positions(int rows, int64_t pos0, cudaStream_t st);
    /// [vision] The buffers go back to the driver while a request's pictures are encoded (park) and come back after
    /// (unpark: false when the card no longer has their room). Nothing may run a chunk between the two.
    void park();
    bool unpark(std::string& err);
    /// The stream a chunk read beside decode windows runs on (the greatest priority: the windows take what it leaves).
    cudaStream_t beside_stream() const { return beside_; }
    /// The drafter's view of a chunk: tap j is the residual after layer kTapLayers[j] (Session::drafter_tap), through its
    /// block of fc into the chunk's tap sum (drafter.cpp). A no-op without a drafter.
    /// On a split's later card the tap's rows go to the main card's path (taps_to) and its block runs there, in j order.
    void drafter_tap(int j, const float* x, int rows, cudaStream_t st);
    /// [split] A later card's taps: into the main card's path `main` (its x_rows() as their staging) on `main_st`.
    void taps_to(PromptPath* main, cudaStream_t main_st, bool pipe = false) { main_ = main, main_st_ = main_st, pipe_taps_ = pipe; }
    // (fork) pipelined chunks (BASALT_GLIMMER_SPLIT_PIPE=1, Session::split_prompt_pipe): on the main card, two tap sums (a
    // chunk's, and the one before's until its later taps are in) and the later cards' tap rows as bf16 (kLaterTaps of them);
    // a later card stages its taps there (pipe_taps_) once the main card has used the chunk before's (ltap_free_)
    static bool pipe_wanted();
    static constexpr int kLaterTaps = 2;
    bool pipe_ready() const { return dacc2_ != nullptr && ltap_free_ != nullptr; }
    void use_dacc(int i) { if (dacc2_) dacc_ = i ? dacc2_ : dacc_a_; }
    /// the later cards' taps of the chunk before (staged as bf16 rows) into the tap sum, in j order
    void later_taps(int rows, cudaStream_t st);
    /// The last chunk's rows (its tap sum) into a session's drafter rings at pos0 .. (drafter.cpp).
    void draft_commit(DraftState& ds, int rows, int64_t pos0, cudaStream_t st);
    /// Layers l0 .. l1 - 1 of a chunk of `rows` rows at positions `pos` (device, pos0..). l0 == 0: from the embedded rows
    /// in x_rows(); l0 > 0: the caller has written x_rows() (the residual) and a4_rows(), gs_rows() (layer l0's attention
    /// input). After it, x_rows() holds the residual and, l1 < n_layers, a4_rows(), gs_rows() layer l1's attention input.
    /// `own_input` (l0 > 0): layer l0's attention input from x_rows() here (the card before is an older one, whose chunk
    /// leaves only the residual).
    void forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                 bool paced, bool own_input = false);
    /// [split] On an older card (a peer architecture: no FP4 tensor cores), layers l0 .. l1 - 1 (l0 > 0) from the residual in
    /// x_rows() alone: every product A16 as a decode window computes it (the release's NVFP4 values in bf16 against bf16 rows,
    /// FP32 sums) on the card's BF16 tensor cores (cuBLAS, the weights written out a block of rows at a time), the
    /// attention and the glue the same kernels. Leaves x_rows() the residual (a4_rows() is not written).
    void forward_a16(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st);
    bool older() const { return older_; }
    float* x_rows() const { return x_; }       ///< the residual rows [kChunk][E] (fp32)
    void* a4_rows() const { return a4_; }      ///< a product's input rows as NVFP4 (fp4_dense::act_bytes(rows, cols))
    float* gs_rows() const { return gs_; }     ///< and their token scales [kChunk]

private:
    struct Carve;
    void layout(Carve& c, const Geometry& g);
    /// [drafter] y [rows][ld] = act (bf16 [rows][w.K]) times w (NVFP4, its values written out as bf16), on the BF16 tensor
    /// cores.
    void product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st);

    const MuseGlimmerModel* m_ = nullptr;
    void* base_ = nullptr;
    int32_t* io_h_ = nullptr;          // pinned: tokens [kChunk], positions [kChunk]
    cudaEvent_t staged_ = nullptr;     // the last chunk's staging read
    int32_t* io_ = nullptr;            // device: the same
    float *x_ = nullptr, *tmp_ = nullptr, *mlp_ = nullptr;     // [C][E]
    float *qg_ = nullptr, *qp_ = nullptr, *att_ = nullptr;      // [C][qgkv rows], [C][n_head hd] x 2
    void* a4_ = nullptr;                                        // a product's FP4 input [C][max(n_embd, qd)]
    float* gs_ = nullptr;                                       // and its token scales [C]
    void* a4d_ = nullptr;                                       // the SwiGLU as the down product's FP4 input [C][n_ff]
    float* gsd_ = nullptr;                                      // and its token scales [C]
    uint16_t* wb_ = nullptr;                                    // product's (the drafter's matrices)
    // [older card] forward_a16's buffers: the products' bf16 inputs [C][max(E, qd)], the SwiGLU's [C][F], a block of a
    // matrix's rows as bf16, the gate's and up's sums of a block [C][kA16Rows]
    bool older_ = false;
    bool f16_ = false;   // (fork) a Turing older card: its A16 products in f16 (planes_f16_rows, bf16_to_f16)
    uint16_t *a16_ = nullptr, *a16h_ = nullptr, *wblk_ = nullptr;
    float *gblk_ = nullptr, *ublk_ = nullptr;
    static constexpr int64_t kA16Bytes = 32ll << 20;            // a block of a matrix's rows as bf16, at most
    static constexpr int64_t kA16Rows = 2048;                   // the SwiGLU's rows a block
    /// y[t * ld + r] = scale * (w's rows as bf16) . act[t] for t < rows (act [rows][w.K] bf16), the matrix a block of rows
    /// at a time through wblk_ on cuBLAS (FP32 sums)
    void product_a16(const Mat& w, int64_t r0, int64_t n, float* y, int64_t ld, const uint16_t* act, int rows, cudaStream_t st);
    // (fork) [older card] A8: the products on the int8 tensor cores (llama.cpp's MMQ, prefill/moe_mmq.hpp): the input rows
    // rounded to q8_1 (an fp32 scale a 32 values), the weights' planes a block of rows at a time as ggml NVFP4 blocks
    // through wblk_ (the same codes and scales). BASALT_GLIMMER_OLDER_A8=1 (KLD-gated; default A16).
    static bool a8_wanted();
    bool a8_ = false;
    void* q8_ = nullptr;                                        // the quantized input [C][max(E, qd, F)]
    int32_t *ids_ = nullptr, *bounds_ = nullptr;                // identity rows [C], {0, rows}
    std::unique_ptr<basalt::prefill::mmq::Context> mmq_;
    std::set<int64_t> mmq_loaded_;                              // the weight-row counts whose tiles are readied
    /// the q8_1 input of `rows` bf16 rows of K values (lda apart), through gblk_ in column slices
    void quantize_a8(const uint16_t* act, int64_t lda, int64_t K, int rows, cudaStream_t st);
    /// the same of fp32 rows (ld apart), direct
    void quantize_a8(const float* x, int64_t ld, int64_t K, int rows, cudaStream_t st);
    /// product_a16 on the q8_1 input of the last quantize_a8 (the matrix's tensor scale applied to its columns)
    void product_a8(const Mat& w, int64_t r0, int64_t n, float* y, int64_t ld, int rows, cudaStream_t st);
    static constexpr size_t kBlasWorkspace = 32u << 20;
    void* blas_ = nullptr;                                      // cublasHandle_t
    std::unique_ptr<MainCardBlas> main_bits_;                   // [split] on a later card: the main card's algorithms
    PromptPath* main_ = nullptr;                                // [split] on a later card: the main card's path, its taps' home
    cudaStream_t main_st_ = nullptr;
    cudaEvent_t tap_sent_ = nullptr, tap_used_ = nullptr;       // a tap's rows on the main card, and taken there
    void* blas_ws_ = nullptr;
    float* zero_ = nullptr;                                     // the products' beta
    float* dacc_ = nullptr;                                     // with a drafter: the chunk's tap sum [C][E]
    float *dacc_a_ = nullptr, *dacc2_ = nullptr;                // (fork, pipelined) the two tap sums
    uint16_t* ltap_[kLaterTaps] = {};                           // (fork, pipelined) the later cards' tap rows [C][E] bf16
    cudaEvent_t ltap_free_ = nullptr;                           // (fork, pipelined) the staged tap rows used
    bool pipe_taps_ = false;                                    // (fork, pipelined) on a later card: stage the taps
    void* dact_ = nullptr;                                      // and its bf16 rows [C][E] (a tap's, then the context's)
    int32_t* cpos_ = nullptr;                                   // and the rows' positions [C][3]
    int32_t* cpos_h_ = nullptr;                                 // (pinned staging)
    cudaEvent_t pace_[2] = {};         // a paced chunk's last two slices
    cudaStream_t beside_ = nullptr;
};

}  // namespace basalt::models::museglimmer
