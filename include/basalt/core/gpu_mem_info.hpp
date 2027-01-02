// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace basalt::core {

/// Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.
bool current_device_integrated();

/// The current device's memory as NVML reports it; false where NVML gives it no size.
bool nvml_device_memory(size_t& free_bytes, size_t& total_bytes);

/// An integrated GPU's free memory: the RAM this process can get (`host_available`, platform::available_memory), at
/// most the total; the runtime's own reading where the host gives none (0).
///
/// The runtime reports the host's MemFree, so the page cache counts as used: right after a large download or file read
/// it reports little free while most of the memory is available. Allocations take page cache back on demand, so the
/// host's available memory is what a plan can spend. That figure is also lowered to the room under the process's
/// cgroup memory limit, which the runtime's reading knows nothing of: a plan sized past it is killed or evicts the
/// page cache the engine reads its files through, so it is the bound even where it is below MemFree.
size_t integrated_free_bytes(size_t runtime_free, size_t total, uint64_t host_available);

/// Whether an integrated GPU with an NVML-reported carve-out spans a larger shared runtime pool with usable host
/// memory readings.
bool has_shared_carveout_pool(size_t runtime_total, size_t own_total, uint64_t host_available,
                              uint64_t host_total);

/// Combined free pool shared by GPU allocations and host RAM on a unified-memory device whose dedicated carve-out
/// (`own_free`) sits outside the OS-reported `host_available`.
uint64_t unified_pool_available(uint64_t host_available, uint64_t own_free,
                                std::optional<uint64_t> commit_available);

/// Spendable free and total memory on an integrated GPU that exposes a dedicated carve-out (`own_free`, `own_total`)
/// through NVML alongside the runtime's pool (`runtime_free`, `runtime_total`).
///
/// When the runtime exposes a shared segment beyond the carve-out and host memory readings are present, capacity spans
/// that shared pool without oversubscribing physical memory (`own_free + min(host_available, runtime_total - own_total)`).
/// When the OS accounts allocations against a commit limit (`commit_available`), the bound is lowered to it (floored at
/// `own_free` so an unexpanded page file never shrinks the carve-out itself), catching virtual-memory handles whose
/// backing has not been faulted in yet. Without a larger runtime segment or without host readings, both figures stay
/// within the carve-out.
void carveout_integrated_memory(size_t runtime_free, size_t runtime_total, size_t own_free, size_t own_total,
                                uint64_t host_available, uint64_t host_total,
                                std::optional<uint64_t> commit_available, size_t& out_free, size_t& out_total);

/// cudaMemGetInfo, with an integrated GPU's free memory bounded against host availability.
///
/// A discrete card whose driver pages device memory out to system memory reports a per-process runtime budget rather
/// than the card's own free memory: it can underreport an idle card by the fallback reserve and overreport when other
/// processes already hold VRAM. Cap the plan at both the runtime budget and NVML's card-wide free memory, never above
/// total. This can leave space unused on an idle card, but planning above either limit can make the load fail.
/// Without NVML or paging, keep the runtime reading.
///
/// An integrated GPU with a carve-out in NVML uses `carveout_integrated_memory` so shared unified memory beyond the
/// carve-out remains usable without exceeding physical RAM or commit headroom.
cudaError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes);

/// Minimum WDDM per-process runtime headroom kept free when subtracting a caller's reserve from NVML's physical free
/// memory (matches the paged-driver stall floor in serve/state.hpp).
inline constexpr size_t kPagedRuntimeFloor = size_t(256) << 20;

/// Effective free bytes before subtraction. Only a paged discrete GPU with a physical reading can count
/// the part of the base reserve above the runtime floor against memory the driver already withholds.
size_t effective_free_for_reserve(size_t runtime_free, size_t total, std::optional<size_t> paged_free,
                                  size_t base_reserve, size_t runtime_floor = kPagedRuntimeFloor);

/// Like gpu_mem_info, but returns effective free bytes BEFORE subtracting `base_reserve`. To retain a
/// deficit, subtract the base reserve and any additional headroom in signed arithmetic.
cudaError_t gpu_mem_info_for_reserve(size_t base_reserve, size_t* free_bytes, size_t* total_bytes);

/// Free memory on a discrete GPU with driver paging (WDDM) available for allocations, given `reserve` bytes of
/// unallocated headroom the caller keeps free on the card.
///
/// WDDM's `runtime_free` is a per-process budget that already withholds the driver's fallback reserve, while
/// `nvml_free` is the card's physical free memory. Subtracting `reserve` from `nvml_free` and capping at
/// `runtime_free - min(reserve, runtime_floor)` avoids subtracting both full reserves while keeping WDDM's
/// per-process budget above the stall floor.
size_t paged_free_after_reserve(size_t runtime_free, size_t nvml_free, size_t total, size_t reserve,
                                size_t runtime_floor = kPagedRuntimeFloor);

/// Device memory available for allocations after setting aside `reserve` bytes of unallocated headroom.
/// On non-paging platforms, integrated GPUs, or without NVML this is `gpu_mem_info()` minus `reserve`.
cudaError_t gpu_mem_info_after_reserve(size_t reserve, size_t* avail_bytes, size_t* total_bytes);

/// Whether the current device shares the host's physical RAM pool (an integrated GPU without a carve-out in NVML, or
/// one whose runtime pool extends beyond that carve-out with usable host memory readings).
bool current_device_unified_memory();

}  // namespace basalt::core
