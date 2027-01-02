// include/basalt/core/vmm.hpp - the driver's virtual memory management, looked up through the runtime.
//
// One reserved address range, backed piece by piece by physical allocations that can be unmapped and mapped again
// while every address in the range stays the same.  The expert cache's segments and the elastic KV pools both use
// it: captured graphs and kernel arguments hold addresses into these ranges, so only the backing moves.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::core::vmm {

/// The driver function `name` through the runtime's entry-point query (no link against the driver library), stored in
/// `f`; false when the driver does not offer it.
template <class F> bool driver_entry(const char* name, F& f) {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || p == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    f = reinterpret_cast<F>(p);
    return true;
}

/// Whether the current device supports virtual memory management (and the driver entry points were found).
bool supported();
/// The allocation granularity of the current device (every size and offset below is a multiple of it); 0 on failure.
uint64_t granularity();
/// The minimum host allocation granularity on the current device, or 0 without host VMM.
uint64_t host_granularity();
/// Whether GPU `dev` can be given access to host VMM memory.
bool host_mappable(int dev);
/// CUDA-pinned system memory accessible to the CPU, the current GPU, and (when `all_devices` is true) the other GPUs
/// that may read it: the `devices` given (the model's cards), or every host_mappable GPU when `devices` is null.  Cards
/// the process sees only for an offloaded encoder/drafter are not mapping consumers: a layer split's later stages read
/// the RAM copy's device aliases on their own cards, and a host VMM range mapped into an extra card pressures that
/// card's residency for no reader (ram_load.cpp, min_mapped_vram).
/// Returns the padded mapping size for free_host; no portable registration is involved.  `at`: maps it there, in a range
/// that reserve() returned and that stays the caller's, instead of in one of its own; free_host then gets `own_range` false.
uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped, bool all_devices = true, const std::vector<int>* devices = nullptr,
                    uint8_t* at = nullptr);
void free_host(uint8_t* ptr, uint64_t mapped, bool own_range = true);
/// Reserves `bytes` of address space (a multiple of the granularity), starting on a multiple of `align` (0: the driver's
/// default); null on failure.
uint8_t* reserve(uint64_t bytes, uint64_t align = 0);
bool release_range(uint8_t* va, uint64_t bytes);
/// Backs `[va, va + bytes)` with a new physical allocation on the current device, readable and writable by it.
/// Returns the handle (0 on failure). `out_of_memory`, when given, is set when the failure was the device lacking the
/// memory and nothing was allocated or mapped; any other failure may leave the range in an unknown state.
unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory = nullptr);
/// Backs `[va, va + bytes)` with a new physical host NUMA allocation readable and writable by CPU, the current GPU, and
/// (when `all_devices` is true) the other GPUs that may read it: the `devices` given, or every host_mappable GPU when
/// `devices` is null (same access rules as `alloc_host`). Returns the handle (0 on failure).
unsigned long long map_host(uint8_t* va, uint64_t bytes, bool* out_of_memory = nullptr);
unsigned long long map_host(uint8_t* va, uint64_t bytes, bool* out_of_memory, bool all_devices,
                            const std::vector<int>* devices = nullptr);
/// Unmaps what `map` or `map_host` mapped there and frees its physical memory.  The caller has made sure no work reads it.
bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle);
/// A physical allocation of `bytes` on the current device, mapped nowhere yet (0 on failure): one backing that
/// `map_handle` can put under several ranges at once, so they share its bytes.  `release` drops the caller's reference;
/// the memory is freed once every mapping of it is gone too.
unsigned long long create(uint64_t bytes, bool* out_of_memory = nullptr);
/// Maps the first `bytes` of `handle` at `va` without setting device access; caller must follow with `set_access`.
bool map_only(uint8_t* va, uint64_t bytes, unsigned long long handle);
/// Maps the first `bytes` of `handle` at `va`, readable and writable (or read-only when `read_only` is true) by the current device.
bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle, bool read_only = false);
/// Changes the current device's access on the already-mapped range `[va, va + bytes)` between read-only and read-write.
/// `out_of_memory`, when given, is set when the device lacks the memory: a driver may give a new allocation its memory
/// only here, not in `create`. The range is still mapped then, and the caller unmaps it.
bool set_access(uint8_t* va, uint64_t bytes, bool read_only, bool* out_of_memory = nullptr);
/// Unmaps `[va, va + bytes)` without releasing any handle (the mapping's reference goes with it).
bool unmap_only(uint8_t* va, uint64_t bytes);
bool release(unsigned long long handle);

}  // namespace basalt::core::vmm
