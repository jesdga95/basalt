#pragma once

#include "basalt/core/conversation_buffer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <cstring>
#include <new>
#include <utility>
#include <memory>
#include <mutex>
#include <vector>

namespace basalt::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
};

/// Monotonic nanoseconds for the value policy's idle-time weight (SavedConversation's parked_at / last_hit).
inline uint64_t conversation_monotonic_ns() {
    return (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
}

/// Locks a range of host memory against the OS paging it out, and releases it.  `lock` answers with the bytes it
/// really locked - fewer than asked when the OS refused part of the range, whose rest then stays ordinary memory -
/// and `unlock` gives back what `lock` was handed for the same range.  Supplied by the code that owns the OS call,
/// as `HostPin` is of the GPU runtime's.
struct HostRangeLock {
    size_t (*lock)(const void* p, size_t bytes);
    void (*unlock)(const void* p, size_t bytes);
};

/// The `HostRangeLock` of the OS page lock (`mlock` on Linux, the working-set minimum plus `VirtualLock` on
/// Windows), through the platform helper: a range the OS refuses is ordinary memory, not an error.
extern const HostRangeLock kMlockRange;

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.  A smaller buffer (a short conversation's state) takes the
/// front of the smallest reserved piece that holds it, the rest staying in the pool, and gives it back to be joined
/// with its free neighbours of the same block.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t at = p.blocks.size();   // a locked block of this size first, else any
            for (size_t i = 0; i < p.blocks.size(); ++i) {
                if (p.blocks[i].bytes != bytes) continue;
                if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
                if (at == p.blocks.size()) at = i;
            }
            if (at == p.blocks.size()) {   // else the smallest reserved piece that holds it, a locked one first
                for (size_t i = 0; i < p.blocks.size(); ++i) {
                    const Block& c = p.blocks[i];
                    if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
                    if (at == p.blocks.size()) { at = i; continue; }
                    const Block& o = p.blocks[at];
                    const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
                    if (cl != ol ? cl : c.bytes < o.bytes) at = i;
                }
                if (at < p.blocks.size()) {
                    Block& c = p.blocks[at];
                    T* r = static_cast<T*>(c.ptr);
                    const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
                    if (c.bytes >= take && c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
                        c.ptr = static_cast<uint8_t*>(c.ptr) + take;
                        c.bytes -= take;
                        p.out[r] = take;
                    } else {
                        if (c.bytes != bytes) p.out[r] = c.bytes;
                        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                    }
                    return r;
                }
            }
            if (at < p.blocks.size()) {
                T* r = static_cast<T*>(p.blocks[at].ptr);
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                return r;
            }
            return static_cast<T*>(::operator new(bytes, std::align_val_t(kAlign)));
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
            bytes = it->second;
            p.out.erase(it);
        }
        if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
            uint8_t* lo = static_cast<uint8_t*>((void*) ptr);
            uint8_t* hi = lo + bytes;
            for (size_t i = p.blocks.size(); i-- > 0;) {
                uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
                if (in(p.reserved, b) != r) continue;
                if (b + p.blocks[i].bytes == lo) lo = b;
                else if (b == hi) hi = b + p.blocks[i].bytes;
                else continue;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            }
            p.blocks.push_back({lo, (size_t) (hi - lo)});
            return;
        }
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
        if (kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    // No construct(p, args...): with one, the standard library copies a vector of these element by element (a 112 MiB
    // checkpoint in ~31 ms on the N1X) instead of as one memmove (~4.4 ms); without, allocator_traits constructs from
    // arguments by placement new itself.
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.emplace(x.first, bytes);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (in(p.reserved, p.blocks[i].ptr)) continue;
            n += p.blocks[i].bytes;
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.
    static size_t reserved_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (const auto& r : p.reserved) n += r.second;
        return n;
    }
    /// Temporarily borrow one free pinned reservation of this exact size.
    /// Never allocate or split. The caller must return it with deallocate.
    static T* try_locked_block(size_t n) {
        if (n > SIZE_MAX / sizeof(T) || n * sizeof(T) < kMinBytes) return nullptr;
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (size_t i = 0; i < p.blocks.size(); ++i) {
            const Block b = p.blocks[i];
            if (b.bytes != n * sizeof(T)) continue;
            const auto it = p.locked.find(b.ptr);
            if (it == p.locked.end() || it->second.second != b.bytes) continue;
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            return static_cast<T*>(b.ptr);
        }
        return nullptr;
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Pool {
        std::mutex mu;
        std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: always kept, never freed
        std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
    };
    /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
    template <class V>
    static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
        auto it = m.upper_bound(const_cast<void*>(ptr));
        if (it == m.begin()) return nullptr;
        --it;
        const size_t bytes = bytes_of(it->second);
        return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
    }
    static size_t bytes_of(size_t b) { return b; }
    static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
    static bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

}  // namespace basalt::core
