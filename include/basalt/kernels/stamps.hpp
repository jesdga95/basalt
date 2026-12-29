// include/basalt/kernels/stamps.hpp - the phase-time instances of the persistent decode kernels (mid_chain, hc_fused).
// Only their benches launch them, so a build has them with -DBASALT_BUILD_BENCH=ON alone.
#pragma once

namespace basalt::kernels {
#ifdef BASALT_KERNEL_STAMPS
inline constexpr bool kKernelStamps = true;
#else
inline constexpr bool kKernelStamps = false;
#endif
}  // namespace basalt::kernels
