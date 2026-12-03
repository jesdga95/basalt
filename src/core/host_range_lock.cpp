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

void ConversationCache::enable_default_lock() {
    if (!enabled()) return;   // no tier, nothing to hold
    bool known = false;
    const uint64_t spare = basalt::platform::ram_budget(&known);
    // The tier's own size is the promise; what the machine has to spare can only lower it. An unknown reading asks
    // for the tier in full and lets the OS refuse what it cannot give.
    set_lock(&kMlockRange, known && spare < budget_ ? (size_t) spare : budget_);
}

}  // namespace basalt::core
