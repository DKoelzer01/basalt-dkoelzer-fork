// include/basalt/kernels/sm75_compat.cuh - what a Turing card (sm_75, an older card of a layer split: RTX 20) lacks of the
// sm_80 instructions the split's kernels use, built from what it has.  Device code only (no kernel): include from a .cu.
//
// - mma.sync m16n8k16 (f16 and bf16 operands, fp32 sums): two m16n8k8 f16 steps over the same fragments (an m16n8k16
//   fragment's registers 0/1 and 2/3 are the two k8 halves; the sums' layout is the same).  bf16 operands go to f16 first:
//   exact for every value f16 holds (|x| in [2^-14, 65504] at bf16's 8 significant bits, and the codes of an NVFP4 weight
//   times its UE4M3 scale); a value past 65504 saturates, one below 2^-14 keeps f16's subnormal steps.  The sums are the
//   older card's own (a card's mma rounding is its own: docs/models/museglimmer.md, which bits match).
// - cp.async (any size, zero fill): a plain copy at issue; commit and wait are empty.  A kernel's ring of stages already
//   frees a stage with a barrier before it is written again, so the copies land where and when the kernel expects.
// - mbarrier (init, arrive, test_wait.parity) and cp.async.mbarrier.arrive: a software barrier in the same 8 bytes of shared
//   memory (bit 63 the phase, bits 32..62 the arrivals a phase takes, bits 0..31 the arrivals still due).
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define BASALT_SM75 1
#else
#define BASALT_SM75 0
#endif

namespace basalt::kernels::sm75 {

/// bf16x2 as f16x2 (each half through f32, saturating at +-65504; exact in f16's range)
__device__ __forceinline__ unsigned bf16x2_f16x2(unsigned x) {
    const float lo = fminf(fmaxf(__uint_as_float(x << 16), -65504.0f), 65504.0f);
    const float hi = fminf(fmaxf(__uint_as_float(x & 0xffff0000u), -65504.0f), 65504.0f);
    unsigned short l, h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(l) : "f"(lo));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(hi));
    return (unsigned) l | ((unsigned) h << 16);
}

/// d += A (16 x 8, f16) B (8 x 8, f16): mma.sync m16n8k8 (sm_75)
__device__ __forceinline__ void mma_k8_f16(float (&d)[4], unsigned a0, unsigned a1, unsigned b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
/// m16n8k16 f16 as two k8 steps (k 0..7: a0, a1, b0; k 8..15: a2, a3, b1)
__device__ __forceinline__ void mma_k16_f16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    mma_k8_f16(d, a0, a1, b0);
    mma_k8_f16(d, a2, a3, b1);
}
/// m16n8k16 bf16: the operands to f16, then two k8 steps
__device__ __forceinline__ void mma_k16_bf16(float (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                             unsigned b1) {
    mma_k16_f16(d, bf16x2_f16x2(a0), bf16x2_f16x2(a1), bf16x2_f16x2(a2), bf16x2_f16x2(a3), bf16x2_f16x2(b0), bf16x2_f16x2(b1));
}

/// cp.async's work done at once: n of N bytes from src, the rest zeros (n = N: a plain copy)
template <int N> __device__ __forceinline__ void copy_now(void* dst, const void* src, unsigned n = N) {
    static_assert(N == 4 || N == 8 || N == 16, "a cp.async size");
    if (n == (unsigned) N) {
        if constexpr (N == 16) *static_cast<uint4*>(dst) = *static_cast<const uint4*>(src);
        else if constexpr (N == 8) *static_cast<uint2*>(dst) = *static_cast<const uint2*>(src);
        else *static_cast<unsigned*>(dst) = *static_cast<const unsigned*>(src);
    } else if (n == 0) {
        if constexpr (N == 16) *static_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        else if constexpr (N == 8) *static_cast<uint2*>(dst) = make_uint2(0, 0);
        else *static_cast<unsigned*>(dst) = 0u;
    } else {
        for (unsigned i = 0; i < (unsigned) N; ++i)
            static_cast<uint8_t*>(dst)[i] = i < n ? static_cast<const uint8_t*>(src)[i] : (uint8_t) 0;
    }
}

/// the software barrier: n arrivals a phase
__device__ __forceinline__ void sbar_init(uint64_t* b, unsigned n) {
    *reinterpret_cast<volatile unsigned long long*>(b) = ((unsigned long long) n << 32) | n;
}
__device__ __forceinline__ void sbar_arrive(uint64_t* b) {
    __threadfence_block();   // this thread's earlier writes before the arrival
    unsigned long long* p = reinterpret_cast<unsigned long long*>(b);
    unsigned long long old = *reinterpret_cast<volatile unsigned long long*>(p), seen;
    do {
        seen = old;
        const unsigned rem = (unsigned) (seen & 0xffffffffull);
        const unsigned long long n = (seen >> 32) & 0x7fffffffull;
        const unsigned long long nxt = rem > 1 ? seen - 1 : ((seen ^ (1ull << 63)) & ~0xffffffffull) | n;
        old = atomicCAS(p, seen, nxt);
    } while (old != seen);
}
/// wait until the phase of this parity has completed (test_wait.parity's loop)
__device__ __forceinline__ void sbar_wait(uint64_t* b, unsigned parity) {
    const volatile unsigned long long* p = reinterpret_cast<const volatile unsigned long long*>(b);
    while ((unsigned) (*p >> 63) == (parity & 1u)) {
    }
    __threadfence_block();
}

}  // namespace basalt::kernels::sm75
