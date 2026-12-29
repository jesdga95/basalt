// include/basalt/kernels/cuda_launch.hpp - shared CUDA device attribute, dynamic shared-memory opt-in, and persistent
// occupancy caches for kernel launchers.
//
// Kept in include/basalt/kernels/ (depending only on <cuda_runtime.h>) rather than basalt::core::current_device_integrated()
// so standalone kernel libraries (kernels, kernels_tile, window_gemm) do not pull core/platform headers into CUDA TUs.
// Hot paths use lock-free acquire loads keyed by device ordinal (0..63), keep stream device queries safe during CUDA
// graph capture, clear sticky CUDA errors from failed probes, and never cache failed queries.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace basalt::kernels::cuda_launch {

inline constexpr int kMaxDevices = 64;
inline constexpr size_t kDynamicSmemOptInThreshold = 44 * 1024;

/// Current CUDA device ordinal in [0, kMaxDevices), or -1 on error (clearing sticky error).
inline int current_device() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return (dev >= 0 && dev < kMaxDevices) ? dev : -1;
}

/// Capture-safe device ordinal for `stream`. Falls back to current_device() on default/legacy/per-thread streams and
/// whenever `stream` is capturing (cudaStreamGetDevice invalidates an active graph capture even in Relaxed mode).
inline int stream_device(cudaStream_t stream) noexcept {
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0) dev = current_device();
    return (dev >= 0 && dev < kMaxDevices) ? dev : -1;
}

struct DeviceAttrs {
    int sms = 0;
    bool integrated = false;
};

namespace detail {

inline std::atomic<int>* sms_cache() noexcept {
    static std::atomic<int> cache[kMaxDevices];
    return cache;
}

inline std::atomic<int>* integrated_cache() noexcept {
    static std::atomic<int> cache[kMaxDevices];
    return cache;
}

inline std::atomic<int>* optin_smem_cache() noexcept {
    static std::atomic<int> cache[kMaxDevices];
    return cache;
}

}  // namespace detail

/// Cached SM count and integrated flag for device ordinal `dev` (or current_device() when dev < 0).
/// Failed queries clear the sticky CUDA error and are not cached so transient failures retry on the next call.
inline DeviceAttrs device_attrs(int dev) noexcept {
    if (dev < 0) dev = current_device();
    if (dev < 0 || dev >= kMaxDevices) return {};
    std::atomic<int>* sms_arr = detail::sms_cache();
    std::atomic<int>* integ_arr = detail::integrated_cache();

    int sv = sms_arr[dev].load(std::memory_order_acquire);
    if (sv == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            sv = sms;
            sms_arr[dev].store(sv, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }

    int iv = integ_arr[dev].load(std::memory_order_acquire);
    if (iv == 0) {
        int integ = 0;
        if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess) {
            iv = integ != 0 ? 1 : -1;
            integ_arr[dev].store(iv, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }
    return {sv > 0 ? sv : 0, iv > 0};
}

inline DeviceAttrs device_attrs(cudaStream_t stream) noexcept { return device_attrs(stream_device(stream)); }

inline int device_sms(int dev = -1) noexcept { return device_attrs(dev).sms; }

inline int device_sms(cudaStream_t stream) noexcept { return device_attrs(stream).sms; }

inline bool is_compact_integrated(int dev = -1, int max_sms = 64) noexcept {
    const DeviceAttrs a = device_attrs(dev);
    return a.integrated && a.sms > 0 && a.sms <= max_sms;
}

inline bool is_compact_integrated(cudaStream_t stream, int max_sms = 64) noexcept {
    return is_compact_integrated(stream_device(stream), max_sms);
}

/// Cached max opt-in dynamic shared memory bytes per block on device `dev` (or current_device() when dev < 0).
/// Returns 0 if the attribute query fails (clearing the sticky error without caching the failure).
inline int max_optin_smem(int dev = -1) noexcept {
    if (dev < 0) dev = current_device();
    if (dev < 0 || dev >= kMaxDevices) return 0;
    std::atomic<int>* arr = detail::optin_smem_cache();
    int v = arr[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int bytes = 0;
        if (cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && bytes > 0) {
            v = bytes;
            arr[dev].store(v, std::memory_order_release);
        } else {
            (void) cudaGetLastError();
        }
    }
    return v > 0 ? v : 0;
}

/// Ensures `Kernel` has dynamic shared memory opted in to at least `smem_bytes` on device `dev` (or current device).
/// Lock-free on steady state; skips the CUDA call when `smem_bytes <= kDynamicSmemOptInThreshold` and returns
/// `cudaErrorInvalidValue` when `smem_bytes` exceeds the device's `cudaDevAttrMaxSharedMemoryPerBlockOptin` cap
/// (e.g. 64 KiB on Turing / sm_75).
template <auto Kernel>
inline cudaError_t ensure_dynamic_smem(size_t smem_bytes, int dev = -1) noexcept {
    if (smem_bytes <= kDynamicSmemOptInThreshold) return cudaSuccess;
    if (dev < 0) dev = current_device();
    const int optin = max_optin_smem(dev);
    if (optin > 0 && smem_bytes > static_cast<size_t>(optin)) return cudaErrorInvalidValue;
    static std::atomic<size_t> configured[kMaxDevices];
    if (dev >= 0 && dev < kMaxDevices && configured[dev].load(std::memory_order_acquire) >= smem_bytes) {
        return cudaSuccess;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (dev >= 0 && dev < kMaxDevices && configured[dev].load(std::memory_order_relaxed) >= smem_bytes) {
        return cudaSuccess;
    }
    const cudaError_t e =
        cudaFuncSetAttribute(reinterpret_cast<const void*>(Kernel), cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(smem_bytes));
    if (e == cudaSuccess && dev >= 0 && dev < kMaxDevices) {
        configured[dev].store(smem_bytes, std::memory_order_release);
    }
    return e;
}

/// Cached resident block count (`sms * max(1, active_blocks_per_sm)`) for a persistent `Kernel` launched with
/// `Threads` threads and `SmemBytes` dynamic shared memory on device `dev` (or current device), performing dynamic
/// shared-memory opt-in before querying occupancy. Threads and SmemBytes are template parameters so the per-device
/// cache can never return an occupancy computed for a different launch shape.
template <auto Kernel, int Threads, size_t SmemBytes>
inline int persistent_blocks(int dev = -1, cudaError_t* err_out = nullptr) noexcept {
    if (err_out) *err_out = cudaSuccess;
    if (dev < 0) dev = current_device();
    static std::atomic<int> cached[kMaxDevices];
    if (dev >= 0 && dev < kMaxDevices) {
        const int v = cached[dev].load(std::memory_order_acquire);
        if (v > 0) return v;
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (dev >= 0 && dev < kMaxDevices) {
        const int v = cached[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
    }
    cudaError_t e = ensure_dynamic_smem<Kernel>(SmemBytes, dev);
    if (e != cudaSuccess) {
        if (err_out) *err_out = e;
        return 0;
    }
    int sms = device_sms(dev);
    if (sms <= 0) {
        if (err_out) *err_out = cudaErrorInvalidDevice;
        return 0;
    }
    int per_sm = 0;
    e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, reinterpret_cast<const void*>(Kernel), Threads,
                                                      SmemBytes);
    if (e != cudaSuccess) {
        if (err_out) *err_out = e;
        return 0;
    }
    const int resident = sms * (per_sm > 0 ? per_sm : 1);
    if (dev >= 0 && dev < kMaxDevices) cached[dev].store(resident, std::memory_order_release);
    return resident;
}

/// Loads the module that holds `Kernel` on the current device.
template <auto Kernel>
inline void load_module() noexcept {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, reinterpret_cast<const void*>(Kernel)) != cudaSuccess) (void) cudaGetLastError();
}

/// Kernels of one job that are built as several files are several modules. A module loads at the first use of any of its
/// kernels, and that waits for the device: a launch that loads one while a kernel waits for the host never returns.
/// Called at the entry of every function that launches one of them, this loads them all at the first call on a device, as
/// one file's module would.
template <void (*... Load)()>
inline void load_together() noexcept {
    static std::atomic<uint64_t> loaded{0};
    const int dev = current_device();
    if (dev < 0 || (loaded.load(std::memory_order_acquire) >> dev & 1) != 0) return;
    (Load(), ...);
    loaded.fetch_or(uint64_t(1) << dev, std::memory_order_release);
}

}  // namespace basalt::kernels::cuda_launch
