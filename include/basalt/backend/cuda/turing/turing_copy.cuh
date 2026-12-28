// include/basalt/backend/cuda/turing/turing_copy.cuh
// Safe synchronous global-to-shared memory copy fallbacks for Turing (sm_75).
// cp.async is sm_80+; silently turning it into a no-op on sm_75 would corrupt shared memory.
#pragma once

#include <cstdint>

namespace basalt::backend::cuda::turing {

#if defined(__CUDA_ARCH__)

__device__ __forceinline__ void sync_copy_4(void* dst, const void* src) {
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
}

__device__ __forceinline__ void sync_copy_8(void* dst, const void* src) {
    *reinterpret_cast<uint64_t*>(dst) = *reinterpret_cast<const uint64_t*>(src);
}

__device__ __forceinline__ void sync_copy_16(void* dst, const void* src) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}

#endif  // defined(__CUDA_ARCH__)

}  // namespace basalt::backend::cuda::turing
