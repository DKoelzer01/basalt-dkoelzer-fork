// tests/kernels/narrow_bf16_sw_parity.cu - the software route of the E4M3 and E2M1 conversions to bf16x2
// (basalt/kernels/narrow_bf16.cuh: e4m3x2_bf16x2_sw, e2m1x8_bf16x2_scaled_sw), the one an older card's code takes (a peer
// architecture of a -DPEER_AMPERE / -DPEER_ADA build, where the window products of a layer split run): every pair of
// E4M3 bytes, and every E2M1 byte at every UE4M3 scale byte in each byte of the word, against the host's values, and the
// dispatching functions (the instructions on the main card, the software route on an older one) bit for bit, NaNs
// included. Built for the main card and the peer architectures: run it on each. Exit 77 without a GPU.
#include "basalt/kernels/narrow_bf16.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace bk = basalt::kernels;

namespace {

constexpr int kN = 1 << 16;

__global__ void e4m3(unsigned* got, unsigned* sw) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    got[i] = bk::e4m3x2_bf16x2(i);
    sw[i] = bk::e4m3x2_bf16x2_sw(i);
}

// the word for i: byte k is the low byte of i plus 37 k, so every byte position sees all 256 values; the high byte of i
// is the UE4M3 scale
__host__ __device__ unsigned e2m1_word(unsigned i) {
    unsigned w = 0;
    for (int k = 0; k < 4; ++k) w |= ((i + 37u * k) & 0xffu) << (8 * k);
    return w;
}

__global__ void e2m1(unsigned* got, unsigned* sw) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned s = i >> 8;
    unsigned h[4], t[4];
    bk::e2m1x8_bf16x2_scaled(e2m1_word(i), bk::e4m3x2_bf16x2(s | (s << 8)), h);
    bk::e2m1x8_bf16x2_scaled_sw(e2m1_word(i), bk::e4m3x2_bf16x2_sw(s | (s << 8)), t);
    for (int k = 0; k < 4; ++k) {
        got[4 * i + k] = h[k];
        sw[4 * i + k] = t[k];
    }
}

float e4m3f(unsigned b) {
    __nv_fp8_e4m3 v;
    const uint8_t u = (uint8_t) b;
    std::memcpy(&v, &u, 1);
    return (float) v;
}
float e2m1f(unsigned n) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
bool bf16_nan(unsigned h) { return (h & 0x7f80u) == 0x7f80u && (h & 0x7fu); }
unsigned bf16_of(float v) {   // bits of a value bf16 holds exactly
    unsigned u;
    std::memcpy(&u, &v, 4);
    return u >> 16;
}

int fails = 0;
// one half: the dispatching route and the software route equal, and the host's value (a NaN only as a NaN)
void check(const char* what, unsigned in, int half, unsigned got, unsigned sw, float want) {
    const unsigned g = (got >> (16 * half)) & 0xffffu, s = (sw >> (16 * half)) & 0xffffu;
    const bool ok = g == s && (want != want ? bf16_nan(s) : s == bf16_of(want));
    if (!ok && fails++ < 8)
        std::printf("FAIL %s input 0x%x half %d: dispatched 0x%04x, software 0x%04x, host 0x%04x\n", what, in, half, g, s, bf16_of(want));
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) {
        std::printf("no GPU; skipped\n");
        return 77;
    }
    cudaDeviceProp pr;
    cudaGetDeviceProperties(&pr, 0);
    std::printf("%s sm_%d%d\n", pr.name, pr.major, pr.minor);
    unsigned *got = nullptr, *sw = nullptr;
    cudaMalloc(&got, (size_t) kN * 4 * 4);
    cudaMalloc(&sw, (size_t) kN * 4 * 4);
    std::vector<unsigned> g((size_t) kN * 4), s((size_t) kN * 4);

    e4m3<<<kN / 256, 256>>>(got, sw);
    cudaMemcpy(g.data(), got, (size_t) kN * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s.data(), sw, (size_t) kN * 4, cudaMemcpyDeviceToHost);
    for (unsigned i = 0; i < (unsigned) kN; ++i) {
        check("e4m3", i, 0, g[i], s[i], e4m3f(i & 0xffu));
        check("e4m3", i, 1, g[i], s[i], e4m3f(i >> 8));
    }
    e2m1<<<kN / 256, 256>>>(got, sw);
    cudaMemcpy(g.data(), got, (size_t) kN * 16, cudaMemcpyDeviceToHost);
    cudaMemcpy(s.data(), sw, (size_t) kN * 16, cudaMemcpyDeviceToHost);
    for (unsigned i = 0; i < (unsigned) kN; ++i) {
        const unsigned w = e2m1_word(i), sc = i >> 8;
        for (int k = 0; k < 4; ++k) {
            const unsigned b = (w >> (8 * k)) & 0xffu;
            check("e2m1", i, 0, g[4 * i + k], s[4 * i + k], e2m1f(b & 15u) * e4m3f(sc));
            check("e2m1", i, 1, g[4 * i + k], s[4 * i + k], e2m1f(b >> 4) * e4m3f(sc));
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::printf("CUDA: %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf("%s (%d failures)\n", fails ? "FAILED" : "all passed", fails);
    return fails ? 1 : 0;
}
