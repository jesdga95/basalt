// include/basalt/core/mapped_table.hpp - allocate a device-readable table in mapped page-locked host memory,
// falling back to VRAM on the current device when host pinning fails (e.g. under WSL2's ~1 GiB pinned budget).
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {

struct MappedTable {
    void* host = nullptr;   ///< non-null when backed by cudaHostAlloc (release with cudaFreeHost)
    void* dev = nullptr;    ///< device-readable pointer (mapped host alias, or VRAM fallback)
    int device = 0;         ///< CUDA device holding `dev` when backed by VRAM (`host == nullptr`)

    bool in_vram() const { return host == nullptr && dev != nullptr; }
};

/// Maps a pinned table on the current device. The caller keeps ownership of `host`.
inline bool map_table_alias(void* host, void*& dev, const char* what, std::string& err) {
    if (cudaHostGetDevicePointer(&dev, host, 0) == cudaSuccess) return true;
    (void) cudaGetLastError();
    err = std::string("cannot map ") + what;
    return false;
}

/// Tries the host allocation before device placement. Success with an empty `out` calls for a VRAM fallback.
/// `try_pin` allows tests to inject a pinned-allocation failure.
template <class TryPin>
inline bool pin_mapped_table(uint64_t bytes, const char* what, MappedTable& out, std::string& err, TryPin&& try_pin) {
    out = {};
    void* host = nullptr;
    if (try_pin(&host, (size_t) bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    if (!map_table_alias(host, out.dev, what, err)) {
        (void) cudaFreeHost(host);
        return false;
    }
    out.host = host;
    return true;
}

inline constexpr auto pin_table_host = [](void** p, size_t n, unsigned int flags) { return cudaHostAlloc(p, n, flags); };

inline bool pin_mapped_table(uint64_t bytes, const char* what, MappedTable& out, std::string& err) {
    return pin_mapped_table(bytes, what, out, err, pin_table_host);
}

/// Fills the destination of `it` after pin_mapped_table. An empty table falls back to VRAM on the current device.
template <class AllocVram>
inline bool place_mapped_table(uint64_t bytes, LoadItem& it, const char* log_tag, const char* what,
                               AllocVram&& alloc_vram, MappedTable& out, std::string& err) {
    it.host = static_cast<uint8_t*>(out.host);
    it.dev = nullptr;
    if (out.host) return true;
    out.dev = alloc_vram(bytes);
    if (!out.dev) {
        (void) cudaGetLastError();
        err = std::string("cannot pin ") + what + ", nor place it in VRAM";
        return false;
    }
    (void) cudaGetDevice(&out.device);
    it.dev = out.dev;
    it.device = out.device;
    basalt::log::warn(log_tag, "cannot pin %llu MiB for %s, kept in VRAM instead", (unsigned long long) (bytes >> 20), what);
    return true;
}

/// Pins and places a table when no memory planning needs to run between those steps.
template <class AllocVram, class TryPin = decltype(pin_table_host)&>
inline bool alloc_mapped_or_vram(uint64_t bytes, LoadItem& it, const char* log_tag, const char* what,
                                 AllocVram&& alloc_vram, MappedTable& out, std::string& err, TryPin&& try_pin = pin_table_host) {
    it.host = nullptr;
    it.dev = nullptr;
    return pin_mapped_table(bytes, what, out, err, static_cast<TryPin&&>(try_pin)) &&
           place_mapped_table(bytes, it, log_tag, what, static_cast<AllocVram&&>(alloc_vram), out, err);
}

}  // namespace basalt::core
