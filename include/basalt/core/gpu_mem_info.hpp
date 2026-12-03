// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/memory.hpp"
#ifdef _WIN32
#include "basalt/platform/system.hpp"
#endif

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>

namespace basalt::core {

/// Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.
inline bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

/// The current device's memory as NVML reports it; false where NVML gives it no size.
inline bool nvml_device_memory(size_t& free_bytes, size_t& total_bytes) {
    static const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    static const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    static const bool ready = init != nullptr && init() == 0;
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto mem = lib.sym<int (*)(void*, unsigned long long*)>("nvmlDeviceGetMemoryInfo");
    int d = 0;
    char bus[32] = {};
    void* h = nullptr;
    unsigned long long m[3] = {};   // nvmlMemory_t: total, free, used
    if (!ready || !by_bus || !mem || cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetPCIBusId(bus, (int) sizeof bus, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (by_bus(bus, &h) != 0 || mem(h, m) != 0 || m[0] == 0) return false;
    total_bytes = (size_t) m[0];
    free_bytes = (size_t) m[1];
    return true;
}

/// cudaMemGetInfo, with an integrated GPU's free memory as the host's MemAvailable (at most the total).
///
/// An integrated GPU's memory is the machine's. Its driver reports MemFree as free, so the page cache counts as
/// used: right after a large download or file read it reports little free while most of the memory is available, and
/// every plan refuses. Its allocations take page cache back on demand, so MemAvailable is what a plan can spend.
///
/// A discrete card under the Windows WDDM driver model reports its free memory shrunk by the shared-memory
/// fallback the driver reserves, well under what the card can hold, and plans sized against it leave a large part
/// of the card unused. NVML reports the card's own memory, so the larger of the two readings, at most the total,
/// is what a plan can spend. Everywhere else the card is reported as the runtime reports it.
///
/// An integrated GPU with a carve-out of its own, which the OS does not see, has its size in NVML: cudaMemGetInfo adds
/// a shared segment of the OS's RAM to it and leaves out what the virtual memory API maps, so each figure is at most NVML's.
inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess) return e;
    if (!current_device_integrated()) {
#ifdef _WIN32
        if (basalt::platform::gpu_memory_pages()) {
            size_t nvml_free = 0, nvml_total = 0;
            if (nvml_device_memory(nvml_free, nvml_total) && nvml_free > *free_bytes) {
                *free_bytes = std::min(nvml_free, *total_bytes);
            }
        }
#endif
        return e;
    }
    size_t own_free = 0, own_total = 0;
    if (nvml_device_memory(own_free, own_total)) {
        *total_bytes = std::min(*total_bytes, own_total);
        *free_bytes = std::min({*free_bytes, own_free, *total_bytes});
        return e;
    }
    *free_bytes = std::min(*total_bytes, std::max<size_t>(*free_bytes, (size_t) basalt::platform::available_memory()));
    return e;
}

}  // namespace basalt::core
