// src/platform/direct_file_internal.hpp - shared helpers for DirectFile's Windows and POSIX backends.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <atomic>
#include <cstdint>
#include <string>

namespace basalt::platform::direct_file_detail {

/// A queued read: `submit` only queues it; the pool's threads issue it.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
};

inline bool valid_workers(int workers, std::string& err) {
    if (workers >= 0 && workers <= 256) return true;
    err = "DirectFile: workers must be 0 (default) or 1..256";
    return false;
}

inline bool valid_aligned_io(uint64_t offset, const void* buffer, uint64_t length) {
    const uint32_t a = DirectFile::alignment();
    return length != 0 && (offset % a) == 0 && (length % a) == 0 && (((uintptr_t) buffer) % a) == 0;
}

inline bool valid_request(const ReadRequest& r) {
    return valid_aligned_io(r.offset, r.buffer, r.length);
}

inline void update_size(std::atomic<uint64_t>& sz, uint64_t end_off) {
    uint64_t cur = sz.load(std::memory_order_acquire);
    while (cur < end_off && !sz.compare_exchange_weak(cur, end_off, std::memory_order_acq_rel)) {
    }
}

}  // namespace basalt::platform::direct_file_detail
