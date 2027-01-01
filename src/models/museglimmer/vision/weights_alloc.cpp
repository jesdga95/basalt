// src/models/museglimmer/vision/weights_alloc.cpp - staged host weight allocations with pageable fallback.
#include "models/museglimmer/vision/encoder.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

namespace basalt::models::museglimmer::vision {

namespace {
bool is_pin_refusal(cudaError_t status) {
    return status == cudaErrorMemoryAllocation || status == cudaErrorOperatingSystem ||
           status == cudaErrorNotSupported;
}
}  // namespace

bool alloc_staged_weights(uint8_t*& ptr, bool& pinned, uint64_t bytes, std::string& err, int simulated_pin_error) {
    ptr = nullptr;
    pinned = false;
    if (bytes == 0) {
        err = "staging the encoder's weights: empty allocation";
        return false;
    }
    void* raw = nullptr;
    const cudaError_t status = simulated_pin_error != 0
                                   ? static_cast<cudaError_t>(simulated_pin_error)
                                   : cudaHostAlloc(&raw, (size_t) bytes, cudaHostAllocPortable);
    if (status == cudaSuccess) {
        ptr = static_cast<uint8_t*>(raw);
        pinned = true;
        return true;
    }
    if (!is_pin_refusal(status)) {
        err = "pinning the encoder's weights: " + core::cuda_error_text(status);
        return false;
    }
    if (simulated_pin_error == 0) (void) cudaGetLastError();
    ptr = static_cast<uint8_t*>(platform::alloc_aligned((size_t) bytes, 4096));
    if (ptr == nullptr) {
        err = "staging the encoder's weights: " + core::cuda_error_text(status) +
              " (pageable fallback failed)" + platform::commit_headroom_note();
        return false;
    }
    basalt::log::warn("basalt museglimmer",
                      "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                      (double) bytes / 1048576.0, core::cuda_error_text(status).c_str());
    return true;
}

int free_staged_weights(uint8_t*& ptr, bool& pinned) {
    if (ptr == nullptr) {
        pinned = false;
        return (int) cudaSuccess;
    }
    const cudaError_t status = pinned ? cudaFreeHost(ptr) : (platform::free_aligned(ptr), cudaSuccess);
    ptr = nullptr;
    pinned = false;
    return (int) status;
}

}  // namespace basalt::models::museglimmer::vision
