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

size_t effective_free_for_reserve(size_t runtime_free, size_t total, std::optional<size_t> paged_free,
                                  size_t base_reserve, size_t runtime_floor) {
    if (!paged_free) return runtime_free;
    const size_t card = std::min(*paged_free, total);
    if (runtime_free >= card) return card;
    const size_t overlap = base_reserve - std::min(base_reserve, runtime_floor);
    return runtime_free + std::min(overlap, card - runtime_free);
}

cudaError_t gpu_mem_info_for_reserve(size_t base_reserve, size_t* free_bytes, size_t* total_bytes) {
    const cudaError_t e = cudaMemGetInfo(free_bytes, total_bytes);
    if (e != cudaSuccess) return e;
    size_t own_free = 0, own_total = 0;
    if (!current_device_integrated()) {
        std::optional<size_t> paged_free;
        if (basalt::platform::gpu_memory_pages() && nvml_device_memory(own_free, own_total)) paged_free = own_free;
        *free_bytes = effective_free_for_reserve(*free_bytes, *total_bytes, paged_free, base_reserve);
        return e;
    }
    if (nvml_device_memory(own_free, own_total)) {
        carveout_integrated_memory(*free_bytes, *total_bytes, own_free, own_total, basalt::platform::available_memory(),
                                   basalt::platform::total_physical_memory(), basalt::platform::available_commit(),
                                   *free_bytes, *total_bytes);
        return e;
    }
    *free_bytes = integrated_free_bytes(*free_bytes, *total_bytes, basalt::platform::available_memory());
    return e;
}

cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return gpu_mem_info_for_reserve(0, free_bytes, total_bytes);
}

static size_t after_reserve(size_t free_bytes, size_t reserve) {
    return free_bytes > reserve ? free_bytes - reserve : 0;
}

size_t paged_free_after_reserve(size_t runtime_free, size_t nvml_free, size_t total, size_t reserve,
                                size_t runtime_floor) {
    return after_reserve(effective_free_for_reserve(runtime_free, total, nvml_free, reserve, runtime_floor), reserve);
}

cudaError_t gpu_mem_info_after_reserve(size_t reserve, size_t* avail_bytes, size_t* total_bytes) {
    size_t free_b = 0, total = 0;
    const cudaError_t ge = gpu_mem_info_for_reserve(reserve, &free_b, &total);
    if (ge != cudaSuccess) return ge;
    *avail_bytes = after_reserve(free_b, reserve);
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
