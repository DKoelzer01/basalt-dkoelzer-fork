// tests/kernels/window_gemm_cross_card.cu - where an older card's window rows part from the main card's (two GPUs).
//
// window_gemm_two_gpu says whether a second card planned as the main card gives the main card's bits; this says why not:
//   1. the bf16 tensor-core product itself (mma.sync m16n8k16, fp32 accumulate, the instruction both cards' window kernels
//      issue) on the same operands on each card: random operands, and operands whose 16 products span many binades, where
//      the accumulator's alignment and rounding show;
//   2. a window's activations (wg::pack) byte for byte, then its outputs value by value: how many differ, by how many fp32
//      ulps, and each card's error against a double reference over the same bf16 operands.
// Prints the counts and exits 0 (a diagnostic: window_gemm_two_gpu is the pass/fail check). 77 without two GPUs.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

namespace {

// D[16][8] = A[16][16] . B[16][8] (+ C = 0): one warp, the m16n8k16 fragment layout (PTX ISA, mma.m16n8k16 .bf16)
__global__ void mma_probe(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, float* __restrict__ D, int n) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    for (int p = blockIdx.x; p < n; p += gridDim.x) {
        const uint16_t* a = A + (size_t) p * 256;
        const uint16_t* b = B + (size_t) p * 128;
        auto pa = [&](int r, int c) { return (unsigned) a[r * 16 + c] | ((unsigned) a[r * 16 + c + 1] << 16); };
        auto pb = [&](int k, int c) { return (unsigned) b[k * 8 + c] | ((unsigned) b[(k + 1) * 8 + c] << 16); };
        const unsigned a0 = pa(g, 2 * t), a1 = pa(g + 8, 2 * t), a2 = pa(g, 2 * t + 8), a3 = pa(g + 8, 2 * t + 8);
        const unsigned b0 = pb(2 * t, g), b1 = pb(2 * t + 8, g);
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        float* d = D + (size_t) p * 128;
        d[g * 8 + 2 * t] = d0, d[g * 8 + 2 * t + 1] = d1, d[(g + 8) * 8 + 2 * t] = d2, d[(g + 8) * 8 + 2 * t + 1] = d3;
    }
#endif
}

uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
float f_of_bf16(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
int64_t ulps(float a, float b) {
    int32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    if (x < 0) x = INT32_MIN - x;
    if (y < 0) y = INT32_MIN - y;
    return std::llabs((int64_t) x - y);
}

std::vector<float> probe_on(int dev, const std::vector<uint16_t>& A, const std::vector<uint16_t>& B, int n) {
    cudaSetDevice(dev);
    uint16_t *dA, *dB;
    float* dD;
    cudaMalloc(&dA, A.size() * 2);
    cudaMalloc(&dB, B.size() * 2);
    cudaMalloc(&dD, (size_t) n * 128 * 4);
    cudaMemcpy(dA, A.data(), A.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B.data(), B.size() * 2, cudaMemcpyHostToDevice);
    mma_probe<<<256, 32>>>(dA, dB, dD, n);
    std::vector<float> D((size_t) n * 128);
    if (cudaDeviceSynchronize() != cudaSuccess) std::printf("  CUDA%d: %s\n", dev, cudaGetErrorString(cudaGetLastError()));
    cudaMemcpy(D.data(), dD, D.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dA), cudaFree(dB), cudaFree(dD);
    return D;
}

void probe(const char* name, const std::vector<uint16_t>& A, const std::vector<uint16_t>& B, int n) {
    const std::vector<float> d0 = probe_on(0, A, B, n), d1 = probe_on(1, A, B, n);
    // a double reference of each output
    size_t diff = 0;
    int64_t worst = 0;
    double e0 = 0, e1 = 0;   // the larger error to the exact sum, in units of the exact sum's fp32 ulp
    int shown = 0;
    for (int p = 0; p < n; ++p)
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 8; ++c) {
                double ex = 0;
                for (int k = 0; k < 16; ++k) ex += (double) f_of_bf16(A[(size_t) p * 256 + r * 16 + k]) * f_of_bf16(B[(size_t) p * 128 + k * 8 + c]);
                const size_t i = (size_t) p * 128 + r * 8 + c;
                const float x = d0[i], y = d1[i];
                const double u = std::max(std::ldexp(1.0, std::ilogb(std::max(std::fabs(ex), 1e-30)) - 23), 1e-38);
                e0 = std::max(e0, std::fabs(x - ex) / u), e1 = std::max(e1, std::fabs(y - ex) / u);
                if (std::memcmp(&x, &y, 4) != 0) {
                    ++diff;
                    worst = std::max(worst, ulps(x, y));
                    if (shown < 3) {
                        std::printf("    e.g. product %d [%d][%d]: CUDA0 %.9g, CUDA1 %.9g, exact %.12g\n", p, r, c, x, y, ex);
                        ++shown;
                    }
                }
            }
    std::printf("  mma %-28s %zu of %d outputs differ (worst %lld ulps); worst error to the exact sum: CUDA0 %.2f, CUDA1 %.2f ulps\n",
                name, diff, n * 128, (long long) worst, e0, e1);
}

struct Card {
    void *w = nullptr, *act = nullptr, *partial = nullptr, *tickets = nullptr;
    float *y = nullptr, *x = nullptr, *scale = nullptr;
};

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) {
        std::printf("two GPUs needed; skipped\n");
        return 77;
    }
    cudaDeviceProp pr[2];
    for (int d = 0; d < 2; ++d) cudaGetDeviceProperties(&pr[d], d);
    std::printf("CUDA0 %s sm_%d%d, CUDA1 %s sm_%d%d\n", pr[0].name, pr[0].major, pr[0].minor, pr[1].name, pr[1].major, pr[1].minor);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd;

    std::printf("1. the bf16 tensor-core product on each card\n");
    {
        const int P = 4096;
        std::vector<uint16_t> A((size_t) P * 256), B((size_t) P * 128);
        for (auto& v : A) v = bf16_of(nd(rng));
        for (auto& v : B) v = bf16_of(nd(rng));
        probe("normal operands", A, B, P);
        // products over ~24 binades with cancellation: the accumulator's alignment shows
        std::uniform_int_distribution<int> ex(-12, 12);
        for (auto& v : A) v = bf16_of(std::ldexp(nd(rng), ex(rng)));
        probe("wide operands", A, B, P);
        // window-like: NVFP4 weight values (code x UE4M3 scale) times normal activations
        static const float e2m1[8] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
        std::uniform_int_distribution<int> sc(-6, 2);
        for (auto& v : A) v = bf16_of((rng() & 1 ? -1.f : 1.f) * e2m1[rng() & 7] * std::ldexp(1.0f + (rng() & 7) / 8.0f, sc(rng)));
        for (auto& v : B) v = bf16_of(nd(rng));
        probe("NVFP4 x bf16 operands", A, B, P);
    }

    std::printf("2. a window gemm (NVFP4, glimmer o 6656 x 4096 and down 6656 x 19968), CUDA1 planned as CUDA0\n");
    for (int64_t K : {4096ll, 19968ll}) {
        const int64_t rows = 6656;
        std::vector<uint8_t> m(np::bytes(rows, K));
        const size_t so = np::scale_offset(rows, K);
        for (size_t j = 0; j < so; ++j) m[j] = (uint8_t) rng();
        for (size_t j = so; j < m.size(); ++j) m[j] = (uint8_t) (0x20 + rng() % 0x30);   // UE4M3 scales 2^-5 .. 2^1
        const int R = wg::kRows;
        std::vector<float> x((size_t) R * K);
        for (float& v : x) v = nd(rng);
        const float tscale = 0.03f;
        for (int T : {1, 16}) {
            Card c[2];
            std::vector<uint16_t> acts[2];
            std::vector<float> ys[2];
            for (int d = 0; d < 2; ++d) {
                wg::plan_device(d == 0 ? -1 : 0);
                cudaSetDevice(d);
                Card& k = c[d];
                cudaMalloc(&k.w, m.size());
                cudaMemcpy(k.w, m.data(), m.size(), cudaMemcpyHostToDevice);
                cudaMalloc((void**) &k.x, x.size() * 4);
                cudaMemcpy(k.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
                cudaMalloc((void**) &k.scale, 4);
                cudaMemcpy(k.scale, &tscale, 4, cudaMemcpyHostToDevice);
                cudaMalloc((void**) &k.y, (size_t) R * rows * 4);
                cudaMemset(k.y, 0, (size_t) R * rows * 4);
                cudaMalloc(&k.act, wg::act_bytes(K));
                cudaMemset(k.act, 0, wg::act_bytes(K));
                wg::Call call;
                call.fmt = wg::Format::Nvfp4, call.K = K, call.n = 1, call.epi = wg::Epilogue::Store;
                call.m[0] = {(const uint8_t*) k.w, rows, k.scale, k.y, rows};
                size_t p, t;
                wg::workspace_need(call, p, t);
                cudaMalloc(&k.partial, std::max<size_t>(p, 1) * 4);
                cudaMalloc(&k.tickets, std::max<size_t>(t, 1) * 4);
                cudaMemset(k.tickets, 0, std::max<size_t>(t, 1) * 4);
                wg::Workspace ws;
                ws.partial = (float*) k.partial, ws.partial_floats = p, ws.tickets = (int32_t*) k.tickets, ws.tickets_n = t;
                wg::pack(k.x, K, K, T, k.act, nullptr);
                wg::gemm(call, k.act, T, ws, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) std::printf("  CUDA%d: %s\n", d, cudaGetErrorString(cudaGetLastError()));
                acts[d].resize((size_t) T * K);
                cudaMemcpy(acts[d].data(), k.act, acts[d].size() * 2, cudaMemcpyDeviceToHost);
                ys[d].resize((size_t) T * rows);
                cudaMemcpy(ys[d].data(), k.y, ys[d].size() * 4, cudaMemcpyDeviceToHost);
                cudaFree(k.w), cudaFree(k.x), cudaFree(k.scale), cudaFree(k.y), cudaFree(k.act), cudaFree(k.partial), cudaFree(k.tickets);
            }
            wg::plan_device(-1);
            const bool act_same = acts[0] == acts[1];
            // a double reference over the bf16 activations and the exact weight values
            size_t diff = 0;
            int64_t worst = 0;
            std::vector<int64_t> hist(6, 0);   // ulps 1, 2-3, 4-15, 16-255, 256+
            double rel0 = 0, rel1 = 0, ref2 = 0, dy2 = 0;
            for (int t = 0; t < T; ++t)
                for (int64_t r = 0; r < rows; ++r) {
                    const size_t i = (size_t) t * rows + r;
                    const float a = ys[0][i], b = ys[1][i];
                    if (std::memcmp(&a, &b, 4) != 0) {
                        ++diff;
                        const int64_t u = ulps(a, b);
                        worst = std::max(worst, u);
                        hist[u <= 1 ? 0 : u <= 3 ? 1 : u <= 15 ? 2 : u <= 255 ? 3 : 4]++;
                    }
                    dy2 += ((double) a - b) * ((double) a - b);
                    if (r % 97 != 0) continue;   // the reference on a sample of rows
                    double ex = 0;
                    for (int64_t k = 0; k < K; k += 2) {
                        const uint8_t code = m[(size_t) r * (K / 2) + k / 2];
                        const uint8_t sb = m[so + (size_t) np::scale_index(r, k / 16, K)];
                        const int e = (sb >> 3) & 15, mm = sb & 7;
                        const double s = e ? std::ldexp(1.0 + mm / 8.0, e - 7) : std::ldexp(mm / 8.0, -6);
                        static const double v[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
                        const double w0 = ((code & 8) ? -1 : 1) * v[code & 7] * s, w1 = ((code & 128) ? -1 : 1) * v[(code >> 4) & 7] * s;
                        ex += w0 * f_of_bf16(acts[0][(size_t) t * K + k]) + w1 * f_of_bf16(acts[0][(size_t) t * K + k + 1]);
                    }
                    ex *= tscale;
                    rel0 += (a - ex) * (a - ex), rel1 += (b - ex) * (b - ex), ref2 += ex * ex;
                }
            double y2 = 0;
            for (float v : ys[0]) y2 += (double) v * v;
            std::printf("  K=%lld T=%2d: activations %s; %zu of %lld outputs differ (1 ulp %lld, 2-3 %lld, 4-15 %lld, 16-255 %lld, more %lld; worst %lld);"
                        " rms(CUDA1-CUDA0)/rms(y) %.2e; rms error to the double reference: CUDA0 %.2e, CUDA1 %.2e\n",
                        (long long) K, T, act_same ? "the same bytes" : "DIFFER", diff, (long long) T * rows, (long long) hist[0], (long long) hist[1],
                        (long long) hist[2], (long long) hist[3], (long long) hist[4], (long long) worst, std::sqrt(dy2 / std::max(y2, 1e-30)),
                        std::sqrt(rel0 / std::max(ref2, 1e-30)), std::sqrt(rel1 / std::max(ref2, 1e-30)));
        }
    }
    return 0;
}
