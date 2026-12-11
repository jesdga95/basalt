// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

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

/// An integrated GPU's free memory: the RAM this process can get (`host_available`, platform::available_memory), at
/// most the total; the runtime's own reading where the host gives none (0).
///
/// The runtime reports the host's MemFree, so the page cache counts as used: right after a large download or file read
/// it reports little free while most of the memory is available. Allocations take page cache back on demand, so the
/// host's available memory is what a plan can spend. That figure is also lowered to the room under the process's
/// cgroup memory limit, which the runtime's reading knows nothing of: a plan sized past it is killed or evicts the
/// page cache the engine reads its files through, so it is the bound even where it is below MemFree.
inline size_t integrated_free_bytes(size_t runtime_free, size_t total, uint64_t host_available) {
    if (host_available == 0) return std::min(runtime_free, total);
    return (size_t) std::min<uint64_t>(total, host_available);
}

/// Whether an integrated GPU with an NVML-reported carve-out spans a larger shared runtime pool with usable host
/// memory readings.
inline bool has_shared_carveout_pool(size_t runtime_total, size_t own_total, uint64_t host_available,
                                     uint64_t host_total) {
    return runtime_total > own_total && (host_available > 0 || host_total > 0);
}

/// Combined free pool shared by GPU allocations and host RAM on a unified-memory device whose dedicated carve-out
/// (`own_free`) sits outside the OS-reported `host_available`.
inline uint64_t unified_pool_available(uint64_t host_available, uint64_t own_free,
                                       std::optional<uint64_t> commit_available) {
    const uint64_t phys = host_available <= UINT64_MAX - own_free ? host_available + own_free : UINT64_MAX;
    if (!commit_available.has_value()) return phys;
    return std::min(phys, std::max(own_free, *commit_available));
}

/// Spendable free and total memory on an integrated GPU that exposes a dedicated carve-out (`own_free`, `own_total`)
/// through NVML alongside the runtime's pool (`runtime_free`, `runtime_total`).
///
/// When the runtime exposes a shared segment beyond the carve-out and host memory readings are present, capacity spans
/// that shared pool without oversubscribing physical memory (`own_free + min(host_available, runtime_total - own_total)`).
/// When the OS accounts allocations against a commit limit (`commit_available`), the bound is lowered to it (floored at
/// `own_free` so an unexpanded page file never shrinks the carve-out itself), catching virtual-memory handles whose
/// backing has not been faulted in yet. Without a larger runtime segment or without host readings, both figures stay
/// within the carve-out.
inline void carveout_integrated_memory(size_t runtime_free, size_t runtime_total, size_t own_free, size_t own_total,
                                       uint64_t host_available, uint64_t host_total,
                                       std::optional<uint64_t> commit_available, size_t& out_free, size_t& out_total) {
    const size_t carve_free = std::min(own_free, own_total);
    if (!has_shared_carveout_pool(runtime_total, own_total, host_available, host_total)) {
        out_total = std::min(runtime_total, own_total);
        out_free = std::min({runtime_free, carve_free, out_total});
        return;
    }
    const uint64_t shared_cap = (uint64_t) runtime_total - (uint64_t) own_total;
    const uint64_t shared_host_avail = std::min<uint64_t>(host_available, shared_cap);
    const uint64_t phys_total =
        host_total <= UINT64_MAX - (uint64_t) own_total ? (uint64_t) own_total + host_total : UINT64_MAX;
    const uint64_t capped_total = host_total > 0 ? std::min<uint64_t>(runtime_total, phys_total) : runtime_total;
    const uint64_t bound =
        std::min({(uint64_t) runtime_free, capped_total,
                  unified_pool_available(shared_host_avail, carve_free, commit_available)});
    out_total = (size_t) capped_total;
    out_free = (size_t) bound;
}

/// cudaMemGetInfo, with an integrated GPU's free memory bounded against host availability.
///
/// A discrete card whose driver pages device memory out to system memory reports a per-process runtime budget rather
/// than the card's own free memory: it can underreport an idle card by the fallback reserve and overreport when other
/// processes already hold VRAM. NVML reports the card's own free memory, so that reading, at most the total, is what a
/// plan can spend; without NVML, and everywhere else, the card is reported as the runtime reports it.
///
/// An integrated GPU with a carve-out in NVML uses `carveout_integrated_memory` so shared unified memory beyond the
/// carve-out remains usable without exceeding physical RAM or commit headroom.
inline cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess) return e;
    if (!current_device_integrated()) {
        if (basalt::platform::gpu_memory_pages()) {
            size_t nvml_free = 0, nvml_total = 0;
            if (nvml_device_memory(nvml_free, nvml_total)) {
                *free_bytes = std::min(nvml_free, *total_bytes);
            }
        }
        return e;
    }
    size_t own_free = 0, own_total = 0;
    if (nvml_device_memory(own_free, own_total)) {
        carveout_integrated_memory(*free_bytes, *total_bytes, own_free, own_total, basalt::platform::available_memory(),
                                   basalt::platform::total_physical_memory(), basalt::platform::available_commit(),
                                   *free_bytes, *total_bytes);
        return e;
    }
    *free_bytes = integrated_free_bytes(*free_bytes, *total_bytes, basalt::platform::available_memory());
    return e;
}

/// Whether the current device shares the host's physical RAM pool (an integrated GPU without a carve-out in NVML, or
/// one whose runtime pool extends beyond that carve-out with usable host memory readings).
inline bool current_device_unified_memory() {
    if (!current_device_integrated()) return false;
    size_t own_free = 0, own_total = 0;
    if (!nvml_device_memory(own_free, own_total)) return true;
    size_t rt_free = 0, rt_total = 0;
    if (cudaMemGetInfo(&rt_free, &rt_total) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return has_shared_carveout_pool(rt_total, own_total, basalt::platform::available_memory(),
                                    basalt::platform::total_physical_memory());
}

}  // namespace basalt::core
