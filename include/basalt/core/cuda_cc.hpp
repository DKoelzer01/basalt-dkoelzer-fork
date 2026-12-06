// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// 12.0 is a discrete Blackwell card; 12.1 is the integrated Blackwell GPU of a system-on-chip. The
// build sets BASALT_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check
// reads these names, so no file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 120
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 120 or 121
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) { return major == kCudaCCMajor && minor == kCudaCCMinor; }

/// Whether a card of compute capability major.minor is an older main card this build carries main-kernel code for
/// (cmake -DMAIN_OLDER=86;89;75). A cubin runs on its own major at an equal or higher minor, so sm_86 code also
/// serves an 8.9 card. Such a card takes the older routes (core/older_main.hpp), never the sm_120a libraries.
inline constexpr bool cuda_cc_is_older_main(int major, int minor) {
    (void) major;
    (void) minor;
    return false
#if defined(BASALT_MAIN_OLDER_75)
           || (major == 7 && minor >= 5)
#endif
#if defined(BASALT_MAIN_OLDER_86)
           || (major == 8 && minor >= 6)
#endif
#if defined(BASALT_MAIN_OLDER_89)
           || (major == 8 && minor >= 9)
#endif
        ;
}

/// Whether a card can be the main card of this build: this build's own capability or a MAIN_OLDER one.
inline constexpr bool cuda_cc_main_ok(int major, int minor) {
    return cuda_cc_is_ours(major, minor) || cuda_cc_is_older_main(major, minor);
}

/// The capabilities a main card may have, for messages: "12.0" or "12.0, 8.6+, 7.5+".
inline std::string cuda_cc_main_list() {
    std::string s = std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor);
#if defined(BASALT_MAIN_OLDER_86)
    s += ", 8.6/8.9";
#elif defined(BASALT_MAIN_OLDER_89)
    s += ", 8.9";
#endif
#if defined(BASALT_MAIN_OLDER_75)
    s += ", 7.5";
#endif
    return s;
}

/// "sm_120" / "sm_121", for messages.
inline std::string cuda_cc_name() { return "sm_" + std::to_string(kCudaCC); }
/// "12.0" / "12.1", for messages.
inline std::string cuda_cc_dotted() { return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor); }

}  // namespace basalt::core
