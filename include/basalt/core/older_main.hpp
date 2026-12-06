// include/basalt/core/older_main.hpp - whether the current card takes the older main-card routes.
//
// A build with -DMAIN_OLDER=86;89;75 runs the main card's work on an RTX 20/30/40 card too (phase 1: decode windows
// only, no drafter). Such a card has no TMA, no thread-block clusters below 9.0, no FP4 tensor cores and (below 8.9) no
// FP8 ones, and the sm_120a libraries carry no code for it: every host predicate that would pick a Blackwell-only
// kernel asks older_paths() first and takes the fallback the engine already has (native_mmvq for the int8 dense rows,
// the dp4a grouped experts, the BF16 hyper-connection read, ...).
//
// On a Blackwell card older_paths() is false and nothing changes, unless --exp older_paths=1 forces the older routes
// there too: the numeric A/B of the fallback set against the fast one on the same card.
#pragma once

#include <atomic>

#include <cuda_runtime_api.h>

#include "basalt/core/diag.hpp"

namespace basalt::core {

/// The compute capability major below which a card is "older" (no TMA / FP4 / block-scaled MMA): Blackwell is 10+.
inline constexpr int kOlderMainBelowMajor = 10;

/// Whether device `dev` takes the older routes. Cached per device; the --exp gate is read once (it is set before
/// any work starts).
inline bool older_paths_dev(int dev) {
    static std::atomic<int> state[64];   // 0 unknown, 1 older routes, 2 the fast routes
    if (dev < 0 || dev >= 64) return false;
    int s = state[dev].load(std::memory_order_acquire);
    if (s == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        s = (major < kOlderMainBelowMajor || exp_flag("older_paths") != 0.0) ? 1 : 2;
        state[dev].store(s, std::memory_order_release);
    }
    return s == 1;
}

/// Whether the current device takes the older routes.
inline bool older_paths() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return older_paths_dev(dev);
}

/// Whether the current device can run TF32/FP16/BF16/int8 mma.sync (sm_80+): false on a 7.5 card, whose fallbacks
/// must avoid those too.
inline bool device_has_sm80() {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return major >= 8;
}

}  // namespace basalt::core
