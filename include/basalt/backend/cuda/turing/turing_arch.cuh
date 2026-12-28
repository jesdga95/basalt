// include/basalt/backend/cuda/turing/turing_arch.cuh
// Hardware capability constants and guards for NVIDIA Turing (Tesla T4, sm_75).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::backend::cuda::turing {

inline constexpr int kTuringCC = 75;
inline constexpr int kTuringCCMajor = 7;
inline constexpr int kTuringCCMinor = 5;
inline constexpr int kWarpSize = 32;

/// Tesla T4 (TU104) hardware limits.
inline constexpr size_t kT4VramBytes = 16ull * 1024ull * 1024ull * 1024ull;  // 16 GiB GDDR6
inline constexpr int kT4SmCount = 40;
inline constexpr size_t kDefaultStaticSmemBytes = 48u * 1024u;
inline constexpr size_t kMaxOptInSmemBytes = 64u * 1024u;  // Turing max dynamic smem per SM (64 KiB)

/// Feature availability flags for sm_75 (compile-time truth table).
inline constexpr bool kHasLdMatrix = true;       // ldmatrix.sync.aligned.m8n8.* (sm_75+)
inline constexpr bool kHasFp16Mma1688 = true;    // mma.sync.aligned.m16n8k8.f32.f16.f16.f32 (sm_75)
inline constexpr bool kHasInt8Mma8816 = true;    // mma.sync.aligned.m8n8k16.s32.s8.s8.s32 (sm_75)
inline constexpr bool kHasDp4a = true;           // __dp4a INT8 dot product (sm_61+)
inline constexpr bool kHasCudaGraphs = true;     // CUDA Graphs supported on sm_75

inline constexpr bool kHasCpAsync = false;       // sm_80+ only
inline constexpr bool kHasFp16Mma16816 = false;  // sm_80+ only
inline constexpr bool kHasInt8Mma16832 = false;  // sm_80+ only
inline constexpr bool kHasNativeBf16 = false;    // sm_80+ only
inline constexpr bool kHasNativeFp8 = false;     // sm_89+ only
inline constexpr bool kHasTma = false;           // sm_90+ only
inline constexpr bool kHasMbarrier = false;      // sm_90+ only
inline constexpr bool kHasClusters = false;      // sm_90+ only
inline constexpr bool kHasPdl = false;           // sm_90+ only
inline constexpr bool kHasNativeFp4 = false;     // sm_100a / sm_120a only

/// Returns true if a shared-memory allocation fits within Turing's 64 KiB opt-in limit.
constexpr bool smem_fits_turing(size_t bytes) { return bytes <= kMaxOptInSmemBytes; }

/// Returns true when compiling device code specifically for Turing (sm_75).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
#define BASALT_DEVICE_TURING 1
#else
#define BASALT_DEVICE_TURING 0
#endif

/// Returns true when compiling device code below Ampere (e.g. sm_75).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
#define BASALT_DEVICE_PRE_AMPERE 1
#else
#define BASALT_DEVICE_PRE_AMPERE 0
#endif

}  // namespace basalt::backend::cuda::turing
