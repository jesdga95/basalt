// src/core/card_link_probe.cu - tiny UVA peer read/write integrity probe kernel for src/core/card_link.cpp.
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::core::detail {
namespace {

constexpr int kProbeThreads = 256;

__device__ inline void peer_uva_copy_xor_stage(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src,
                                               size_t n_words, uint32_t mask, unsigned int bx) {
    const size_t i = (size_t) bx * kProbeThreads + threadIdx.x;
    if (i < n_words) dst[i] = src[i] ^ mask;
}

__global__ void __launch_bounds__(kProbeThreads)
peer_uva_copy_xor_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, size_t n_words, uint32_t mask) {
    peer_uva_copy_xor_stage(dst, src, n_words, mask, blockIdx.x);
    __threadfence_system();
}

}  // namespace

cudaError_t launch_peer_uva_copy_xor(uint32_t* dst, const uint32_t* src, size_t n_words, uint32_t mask,
                                     cudaStream_t stream) {
    if (n_words == 0) return cudaSuccess;
    const unsigned int blocks = (unsigned int) ((n_words + kProbeThreads - 1) / kProbeThreads);
    peer_uva_copy_xor_kernel<<<blocks, kProbeThreads, 0, stream>>>(dst, src, n_words, mask);
    return cudaGetLastError();
}

}  // namespace basalt::core::detail
