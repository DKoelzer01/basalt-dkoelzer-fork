#include "common.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/core/older_main.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

bool hc8_table_has(const std::string& name, int rows, int cols) { return basalt::core::hc8_find(name, rows, cols) != nullptr; }

const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads) {
    const Hc8Copy* c = hc8_find(name, rows, cols);
    if (c == nullptr) return nullptr;
    int8_t* q = nullptr;
    uint16_t* s = nullptr;
    const void* key = basalt::kernels::hc8_register(w, rows, cols, &q, &s);
    if (key == nullptr || q == nullptr) return key;
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t nq = (uint64_t) rows * cols, ns = (uint64_t) rows * c->srow * 2;
    for (const auto& [from, to, n] : {std::make_tuple((const uint8_t*) c->q(), (void*) q, nq),
                                      std::make_tuple((const uint8_t*) c->s(), (void*) s, ns)}) {
        LoadItem it;   // from the table in RAM, in the start's pass
        it.from = from;
        it.bytes = n;
        it.dev = to;
        it.device = dev;
        reads.add(it);
    }
    return key;
}

namespace {
// a copy's bytes on a device: the codes, padded to 256 bytes, then the BF16 row scales
uint64_t fp8_codes_room(const HcFp8Copy& c) { return ((uint64_t) c.rows * c.cols + 255) & ~255ull; }
uint64_t fp8_room(const HcFp8Copy& c) { return fp8_codes_room(c) + (((uint64_t) c.rows * 2 + 255) & ~255ull); }
// the copies a card's table holds: the layers [lb, le) and every matrix outside the layers but the draft layer's
bool fp8_held(const std::string& name, int64_t lb, int64_t le) {
    if (name.rfind("mtp.", 0) == 0) return false;
    if (name.rfind("blk.", 0) != 0) return true;
    const int64_t l = std::atoll(name.c_str() + 4);
    return l >= lb && l < le;
}
// queue the copy's reads into `at` and register it with hc_fp8 (keyed by its codes)
void fp8_read_into(const HcFp8Copy& c, uint8_t* at, LoadPlan& reads) {
    int dev = 0;
    cudaGetDevice(&dev);
    LoadItem it;
    it.file = reads.file(c.path);
    it.off = c.codes;
    it.bytes = (uint64_t) c.rows * c.cols;
    it.dev = at;
    it.device = dev;
    reads.add(it);
    it.off = c.scales;
    it.bytes = (uint64_t) c.rows * 2;
    it.dev = at + fp8_codes_room(c);
    reads.add(it);
    basalt::kernels::hc_fp8_mix_register(at, at, (const uint16_t*) (at + fp8_codes_room(c)));
}

// An older main card (older_main.hpp) has no FP8 tensor cores below 8.9 and no code for the sm_120a FP8 mix chain:
// it holds each E4M3 row as a BF16 matrix (code x row scale, rounded once to BF16), never registered with hc_fp8_mix,
// so the readers take their BF16 route (q4_a3b::fused_gr_read_multi, gr_read's MMVF). Twice the VRAM of the codes.
bool hc_bf16_copies() { return older_paths(); }
uint64_t bf16_room(const HcFp8Copy& c) { return ((uint64_t) c.rows * c.cols * 2 + 255) & ~255ull; }
uint64_t hc_room(const HcFp8Copy& c) { return hc_bf16_copies() ? bf16_room(c) : fp8_room(c); }
// an E4M3 (fn) code as a float: exact (bias 7, no infinities, S.1111.111 is NaN)
float e4m3_value(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    float v;
    if (e == 15 && m == 7) v = std::nanf("");
    else if (e == 0) v = std::ldexp((float) m, -9);
    else v = std::ldexp((float) (8 + m), e - 10);
    return (b & 0x80) ? -v : v;
}
float bf16_value(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_round(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if (std::isnan(f)) return 0x7FC0;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// read the copy's codes and scales from the pack now and write its BF16 matrix to `at` on the current device
bool bf16_read_into(const HcFp8Copy& c, uint8_t* at, std::string& err) {
    const uint64_t n = (uint64_t) c.rows * c.cols;
    std::vector<uint8_t> codes(n);
    std::vector<uint16_t> scales(c.rows);
    std::ifstream f(c.path, std::ios::binary);
    const bool read = f && f.seekg((std::streamoff) c.codes) && f.read((char*) codes.data(), (std::streamsize) n) &&
                      f.seekg((std::streamoff) c.scales) && f.read((char*) scales.data(), (std::streamsize) c.rows * 2);
    if (!read) {
        err = "hc_fp8: cannot read the FP8 rows from " + c.path;
        return false;
    }
    std::vector<uint16_t> out(n);
    for (uint32_t r = 0; r < c.rows; ++r) {
        const float s = bf16_value(scales[r]);
        for (uint32_t k = 0; k < c.cols; ++k) {
            const uint64_t i = (uint64_t) r * c.cols + k;
            out[i] = bf16_round(e4m3_value(codes[i]) * s);
        }
    }
    if (cudaMemcpy(at, out.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        err = "hc_fp8: the BF16 copy's upload failed";
        return false;
    }
    return true;
}
}  // namespace

uint64_t hc_fp8_bytes(int64_t lb, int64_t le) {
    uint64_t total = 0;
    for (const auto& [name, c] : hc_fp8_all())
        if (fp8_held(name, lb, le)) total += hc_room(c);
    return total;
}

bool hc_fp8_place(WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err) {
    const uint64_t bytes = hc_fp8_bytes(lb, le);
    if (at == nullptr && bytes > 0 && cudaMalloc((void**) &at, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "hc_fp8: no room for " + std::to_string(bytes >> 20) + " MiB of FP8 hyper-connection matrices";
        return false;
    }
    if (hc_bf16_copies()) {   // an older main card: BF16 matrices, written now
        for (const auto& [name, c] : hc_fp8_all()) {
            if (name.rfind("mtp.", 0) == 0) continue;
            if (!fp8_held(name, lb, le)) {
                if (!wt.add_fp8(name, c.cols, c.rows, nullptr, nullptr)) {
                    err = "hc_fp8: " + name + " is in the dense pool too";
                    return false;
                }
                continue;
            }
            if (!bf16_read_into(c, at, err)) return false;
            if (!wt.add_bf16(name, c.cols, c.rows, at)) {
                err = "hc_fp8: " + name + " is in the dense pool too";
                return false;
            }
            at += bf16_room(c);
        }
        basalt::log::info("basalt hc8", "older main card: the FP8 hyper-connection rows as BF16 matrices, %.0f MiB of VRAM",
                          (double) bytes / 1048576.0);
        return true;
    }
    for (const auto& [name, c] : hc_fp8_all()) {
        if (name.rfind("mtp.", 0) == 0) continue;
        uint8_t* codes = nullptr;
        if (fp8_held(name, lb, le)) {
            codes = at;
            fp8_read_into(c, codes, reads);
            at += fp8_room(c);
        }
        if (!wt.add_fp8(name, c.cols, c.rows, codes, codes ? codes + fp8_codes_room(c) : nullptr)) {
            err = "hc_fp8: " + name + " is in the dense pool too";
            return false;
        }
    }
    return true;
}

const uint8_t* hc_fp8_draft(const std::string& name, int rows, int cols, LoadPlan& reads) {
    const HcFp8Copy* c = hc_fp8_find(name, rows, cols);
    uint8_t* at = nullptr;
    if (hc_bf16_copies()) {   // an older main card: the draft layer's rows as BF16 matrices too, written now
        std::string err;
        if (c == nullptr || cudaMalloc((void**) &at, bf16_room(*c)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        if (!bf16_read_into(*c, at, err)) {
            basalt::log::error("basalt hc8", "%s", err.c_str());
            cudaFree(at);
            return nullptr;
        }
        return at;
    }
    if (c == nullptr || cudaMalloc((void**) &at, fp8_room(*c)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    fp8_read_into(*c, at, reads);
    return at;
}

namespace {
/// The hyper-connection matrices, by name: (name, rows, cols).
struct Hc8Tensor { std::string name; int rows, cols; };
std::vector<Hc8Tensor> hc8_tensors(const ModelGeometry& g) {
    const int LR = (int) g.hc_lr, D = (int) (g.hc * g.n_embd), HCn = (int) g.hc;
    std::vector<Hc8Tensor> v;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        for (const char* p : {"hc_attn_", "hc_ffn_"}) {
            const std::string s(p);
            v.push_back({blk + s + "down.weight", LR, D});
            v.push_back({blk + s + "up.weight", D, LR});
            v.push_back({blk + s + "inject.weight", HCn, D});
        }
    }
    v.push_back({"output_hc_down.weight", LR, D});
    v.push_back({"output_hc_up.weight", D, LR});
    return v;
}
// the copies' size: the int8 codes and one fp16 scale per 32 values
uint64_t hc8_copy_bytes(const Hc8Tensor& t) { return (uint64_t) t.rows * (uint64_t) t.cols * 9 / 8; }
}  // namespace

uint64_t Verifier::hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g) {
    uint64_t total = 0;
    if (hc_fp8_loaded()) {   // the 2048-wide shape: the FP8 copies are the matrices' only form
        for (const auto& [name, c] : hc_fp8_all())
            if (name.rfind("mtp.", 0) != 0 && has(name)) total += hc_room(c);
        return total;
    }
    if (!basalt::kernels::hc8_enabled()) return 0;
    for (const Hc8Tensor& t : hc8_tensors(g))
        if (has(t.name)) total += hc8_copy_bytes(t);
    return total;
}

bool Verifier::prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err) {
    if (hc_fp8_loaded() || !basalt::kernels::hc8_enabled()) return true;   // (hc_fp8_place placed the FP8 rows)
    const std::vector<Hc8Tensor> tensors = hc8_tensors(g);
    for (const Hc8Tensor& t : tensors) {
        const WeightRef* r = wt.find(t.name);
        if (r == nullptr || r->data == nullptr) continue;   // not held on this device
        if (hc8_table_adopt(t.name, (const uint16_t*) r->data, t.rows, t.cols, reads) == nullptr) {
            err = "hc8: no 8-bit copy of " + t.name;
            return false;
        }
    }
    basalt::log::info("basalt hc8", "8-bit hyper-connection copies, %.0f MiB of VRAM",
                 (double) basalt::kernels::hc8_bytes() / 1048576.0);
    return true;
}

}  // namespace basalt::core
