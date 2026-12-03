// src/core/host_range_lock.cpp - the OS page lock as a HostRangeLock, for host bytes a parked conversation owns.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/platform/memory.hpp"

namespace basalt::core {
namespace {

size_t lock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return 0;
    const basalt::platform::LockResult r = basalt::platform::lock_resident(const_cast<void*>(p), bytes);
    return r.locked_bytes;   // a refused range locks nothing and is ordinary memory; a partial one locks its prefix
}

void unlock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    basalt::platform::unlock_resident(const_cast<void*>(p), bytes);
}

}  // namespace

const HostRangeLock kMlockRange = {lock_range, unlock_range};

}  // namespace basalt::core
