// src/core/gpu_mem_info.cpp - a card's free and total memory (gpu_mem_info.hpp).
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/memory.hpp"

namespace basalt::core {

bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, d) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return integrated != 0;
}

bool nvml_device_memory(size_t& free_bytes, size_t& total_bytes) {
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

size_t integrated_free_bytes(size_t runtime_free, size_t total, uint64_t host_available) {
    if (host_available == 0) return std::min(runtime_free, total);
    return (size_t) std::min<uint64_t>(total, host_available);
}

bool has_shared_carveout_pool(size_t runtime_total, size_t own_total, uint64_t host_available,
                              uint64_t host_total) {
    return runtime_total > own_total && (host_available > 0 || host_total > 0);
}

uint64_t unified_pool_available(uint64_t host_available, uint64_t own_free,
                                std::optional<uint64_t> commit_available) {
    const uint64_t phys = host_available <= UINT64_MAX - own_free ? host_available + own_free : UINT64_MAX;
    if (!commit_available.has_value()) return phys;
    return std::min(phys, std::max(own_free, *commit_available));
}

void carveout_integrated_memory(size_t runtime_free, size_t runtime_total, size_t own_free, size_t own_total,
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

cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess) return e;
    if (!current_device_integrated()) {
        if (basalt::platform::gpu_memory_pages()) {
            size_t nvml_free = 0, nvml_total = 0;
            if (nvml_device_memory(nvml_free, nvml_total)) {
                // WDDM's per-process budget is the runtime reading; NVML reports the card's free memory and can be
                // larger than what this process may still allocate.  Never plan above either figure.
                *free_bytes = std::min({*free_bytes, nvml_free, *total_bytes});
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

size_t paged_free_after_reserve(size_t runtime_free, size_t nvml_free, size_t total, size_t reserve,
                                size_t runtime_floor) {
    const size_t card_free = std::min(nvml_free, total);
    const size_t after_reserve = card_free > reserve ? card_free - reserve : 0;
    const size_t rt_reserve = std::min(reserve, runtime_floor);
    const size_t after_rt = runtime_free > rt_reserve ? runtime_free - rt_reserve : 0;
    return std::min({after_rt, after_reserve, total});
}

cudaError_t gpu_mem_info_after_reserve(size_t reserve, size_t* avail_bytes, size_t* total_bytes) {
    size_t rt_free = 0, total = 0;
    if (basalt::platform::gpu_memory_pages() && !current_device_integrated()) {
        size_t nvml_free = 0, nvml_total = 0;
        if (nvml_device_memory(nvml_free, nvml_total)) {
            const cudaError_t e = cudaMemGetInfo(&rt_free, &total);
            if (e != cudaSuccess) return e;
            *avail_bytes = paged_free_after_reserve(rt_free, nvml_free, total, reserve);
            if (total_bytes) *total_bytes = total;
            return e;
        }
    }
    size_t free_b = 0;
    const cudaError_t ge = gpu_mem_info(&free_b, &total);
    if (ge != cudaSuccess) return ge;
    *avail_bytes = free_b > reserve ? free_b - reserve : 0;
    if (total_bytes) *total_bytes = total;
    return ge;
}

bool current_device_unified_memory() {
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
