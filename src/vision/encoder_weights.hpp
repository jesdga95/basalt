#pragma once
// Both vision encoders read one immutable host image. The last owner releases it, which can happen on either device.
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <string>

namespace basalt::vision {

struct FreeEncoderWeights {
    int device;
    void operator()(uint8_t* p) const noexcept {
        const basalt::core::OnDevice on(device);
        if (!on.ok()) {
            (void) cudaGetLastError();
            basalt::log::error("basalt vision", "cannot select CUDA%d to release shared pinned encoder weights", device);
            return;
        }
        (void) cudaFreeHost(p);
    }
};

/// Pin weights when requested and possible, otherwise stage in pageable memory. The shared_ptr constructor
/// runs its deleter on allocation failure too. Publish the pinned bit only once the owner exists.
inline std::shared_ptr<uint8_t> allocate_encoder_weights(size_t bytes, bool pin, bool fail_pin,
                                                          bool& pinned, std::string& err) {
    pinned = false;
    try {
        if (pin) {
            int device = -1;
            if (cudaGetDevice(&device) != cudaSuccess) {
                (void) cudaGetLastError();
                device = -1;
            }
            void* data = nullptr;
            const cudaError_t ce = fail_pin ? cudaErrorMemoryAllocation : cudaHostAlloc(&data, bytes, cudaHostAllocDefault);
            if (ce == cudaSuccess) {
                std::shared_ptr<uint8_t> owner(static_cast<uint8_t*>(data), FreeEncoderWeights{device});
                pinned = true;
                return owner;
            }
            (void) cudaGetLastError();
            basalt::log::warn("basalt vision",
                              "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                              (double) bytes / 1048576.0, cudaGetErrorString(ce));
        }
        auto* data = static_cast<uint8_t*>(std::malloc(bytes));
        if (data) return std::shared_ptr<uint8_t>(data, std::free);
    } catch (const std::bad_alloc&) {
        // A shared owner needs a control block even when the bytes fit.
    }
    err = "out of memory";
    return {};
}

}  // namespace basalt::vision
