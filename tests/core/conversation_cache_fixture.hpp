// tests/core/conversation_cache_fixture.hpp - what the split conversation_cache_test translation units share.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_prefault.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <atomic>

namespace conversation_cache_test {
using namespace basalt::core;

inline int checks = 0;
inline void check(bool value, const char* description) {
    ++checks;
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", description); std::exit(1); }
}
inline SavedConversation image(std::initializer_list<int32_t> ids, uint64_t adapter = 0) {
    SavedConversation s;
    s.live.ids = ids;
    s.live.state_a.resize(64, 7);
    s.adapter = adapter;
    return s;
}
inline size_t g_locked = 0, g_unlocked = 0;
inline size_t fake_lock(const void*, size_t bytes) { g_locked += bytes; return bytes; }
inline void fake_unlock(const void*, size_t bytes) { g_unlocked += bytes; g_locked -= std::min(g_locked, bytes); }
inline size_t half_lock(const void*, size_t bytes) { const size_t got = bytes / 2; g_locked += got; return got; }
inline const HostRangeLock kFakeLock = {fake_lock, fake_unlock};
inline const HostRangeLock kHalfLock = {half_lock, fake_unlock};
/// An image whose K/V is `kv_bytes` per buffer, in two buffers: the bytes a restore copies back.
inline SavedConversation kv_image(std::initializer_list<int32_t> ids, size_t kv_bytes) {
    SavedConversation s = image(ids);
    ConversationKv layer;
    layer.k.resize(kv_bytes, 3);
    layer.v.resize(kv_bytes, 5);
    s.kv.push_back(std::move(layer));
    return s;
}

/// A time later than every park so far, also on a coarse clock.
inline uint64_t after_the_parks() {
    const uint64_t t = conversation_monotonic_ns();
    uint64_t now = t;
    while (now == t) now = conversation_monotonic_ns();
    return now;
}

void conversation_cache_slot_cases(const std::vector<int64_t>& a, const std::vector<int64_t>& b);
}  // namespace conversation_cache_test
