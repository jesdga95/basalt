// include/basalt/core/device_copy.hpp - a synchronous copy to the device that has landed when it returns.
//
// Header-only, so the vision libraries and the test programs that do not link `core` use it too.
#pragma once

#include <cuda_runtime_api.h>

#include "basalt/log.hpp"

#include <cstddef>

namespace basalt::core {

/// Whether any CUDA device of this process is an integrated GPU (cudaDevAttrIntegrated), asked once.
inline bool any_integrated_device() {
    static const bool any = [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        for (int d = 0; d < n; ++d) {
            int integrated = 0;
            if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) == cudaSuccess && integrated != 0) return true;
            (void) cudaGetLastError();
        }
        return false;
    }();
    return any;
}

/// cudaMemcpy, whose host-to-device copy has landed when this returns.
///
/// cudaMemcpy from pageable host memory may return once the bytes are staged, before they reach the device (the runtime's
/// documentation says so), and a kernel on a non-blocking stream does not wait for them: it can read the old bytes, on a
/// discrete card as on an integrated GPU (tests/core/device_copy_test.cpp).  Every copy that may go towards a device
/// (cudaMemcpyDefault in any direction) is therefore followed by a synchronize of the default stream, which waits for the
/// default and the blocking streams, never for a non-blocking one.
inline cudaError_t device_copy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    const cudaError_t e = cudaMemcpy(dst, src, count, kind);
    if (e != cudaSuccess || kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice)
        return e;
    return cudaStreamSynchronize(nullptr);   // the default stream: the staged bytes have reached the device
}
/// cudaMemcpy2D whose host-to-device copy has landed when this returns (the same landing contract as `device_copy`:
/// a staged 2-D copy of strided pages can lag its return exactly like a staged 1-D copy, on a discrete card as on
/// an integrated GPU). Callers name the direction: only a host-to-device copy takes the synchronize.
inline cudaError_t device_copy_2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                  cudaMemcpyKind kind) {
    const cudaError_t e = cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
    if (e != cudaSuccess || kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice)
        return e;
    return cudaStreamSynchronize(nullptr);
}

/// Drains the latched CUDA error and reports it under `what`: true when the latch was empty.  The latch holds
/// the first error since the last drain, so the checkpoints bound the interval an error belongs to.
inline bool cuda_drain_error(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
    return false;
}

/// A checkpoint: the whole device (or only `stream`, when given) synchronized, then the latch drained.  An error that
/// surfaced since the last checkpoint is reported under `what` instead of at the next sync point.
inline bool cuda_checkpoint(const char* what, cudaStream_t stream = nullptr) {
    const cudaError_t s = stream != nullptr ? cudaStreamSynchronize(stream) : cudaDeviceSynchronize();
    const cudaError_t l = cudaGetLastError();
    if (s == cudaSuccess && l == cudaSuccess) return true;
    basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(s != cudaSuccess ? s : l));
    return false;
}

}  // namespace basalt::core
