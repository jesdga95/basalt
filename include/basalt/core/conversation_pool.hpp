// the memory a parked conversation's checkpoints lie in.
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <new>
#include <utility>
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
/// The pool of those blocks: one for the process (conversation_pool.cpp).
struct CheckpointPool {
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    /// `bytes` >= kMinBytes: a pooled block, a piece of a reserved one, or fresh memory.
    static void* take(size_t bytes);
    /// Borrow an entire free pinned reservation of exactly this size without allocating or splitting.
    static void* try_take_locked(size_t bytes);
    static void give(void* ptr, size_t bytes) noexcept;
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr);
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled();
    /// How many simultaneous allocations of `bytes` fit in one free reserved piece of `piece_bytes`, matching
    /// `take`'s kAlign rounding and kMinBytes split-tail rules.
    static constexpr size_t states_in_piece(size_t piece_bytes, size_t bytes) noexcept {
        if (bytes == 0 || piece_bytes < bytes) return 0;
        const size_t tail = bytes > kMinBytes ? bytes : kMinBytes;
        if (piece_bytes < tail) return 1;
        if (bytes > ~size_t(0) - (kAlign - 1)) return 1;
        const size_t step = (bytes + kAlign - 1) / kAlign * kAlign;
        return 1 + (piece_bytes - tail) / step;
    }
    /// The bytes of the blocks reserved for checkpoints, in the pool or held by checkpoints.
    static size_t reserved_bytes();
    /// How many simultaneous allocations of `bytes` fit in the pool's free reserved pieces (matching `take`).
    static size_t reserved_states(size_t bytes);
    /// Whether `ptr` lies in a reserved block: its bytes stay with the pool when their holder is gone.
    static bool is_reserved(const void* ptr);
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes();
};

template <class T>
struct PooledAlloc : CheckpointPool {
    using value_type = T;
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    static T* try_locked_block(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) return nullptr;
        return static_cast<T*>(try_take_locked(n * sizeof(T)));
    }
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        return static_cast<T*>(bytes >= kMinBytes ? take(bytes) : ::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) give(ptr, bytes);
        else ::operator delete(ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    // No construct(p, args...): with one, the standard library copies a vector of these element by element (a 112 MiB
    // checkpoint in ~31 ms on the N1X) instead of as one memmove (~4.4 ms); without, allocator_traits constructs from
    // arguments by placement new itself.
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }
};

/// A checkpoint's running-state bytes.  A copy holds the same block, so a park and a restore copy no checkpoint
/// state.  `data()` is the address every holder has; `edit()`, `resize` and `assign` first give a holder that shares
/// its block one of its own.
class CheckpointBytes {
public:
    using allocator_type = PooledAlloc<uint8_t>;
    using value_type = uint8_t;

    CheckpointBytes() = default;
    explicit CheckpointBytes(size_t n, uint8_t value = 0) { assign(n, value); }

    size_t size() const noexcept { return block_ ? block_->size() : 0; }
    size_t capacity() const noexcept { return block_ ? block_->capacity() : 0; }
    bool empty() const noexcept { return size() == 0; }
    const uint8_t* data() const noexcept { return block_ ? block_->data() : nullptr; }
    const uint8_t* begin() const noexcept { return data(); }
    const uint8_t* end() const noexcept { return data() + size(); }
    const uint8_t& operator[](size_t i) const { return (*block_)[i]; }
    /// The bytes to write.
    uint8_t* edit() { return block_ ? own(size()).data() : nullptr; }

    /// New bytes are left as they are.
    void resize(size_t n) { if (n != size()) own(n).resize(n); }
    void resize(size_t n, uint8_t value) { if (n != size()) own(n).resize(n, value); }
    void assign(size_t n, uint8_t value) { fresh().assign(n, value); }
    template <class It, class = typename std::iterator_traits<It>::iterator_category>
    void assign(It first, It last) { Block b(first, last); fresh().swap(b); }

    /// How many hold this block, and which block it is (null: no bytes).
    long holders() const noexcept { return block_.use_count(); }
    const void* block() const noexcept { return block_.get(); }

    friend bool operator==(const CheckpointBytes& a, const CheckpointBytes& b) {
        return a.block_ == b.block_ || (a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin()));
    }

private:
    using Block = std::vector<uint8_t, allocator_type>;
    bool sole() const noexcept {
        if (!block_ || block_.use_count() != 1) return false;
        std::atomic_thread_fence(std::memory_order_acquire);   // another thread may have just let go
        return true;
    }
    Block& fresh() {
        if (!sole()) block_ = std::make_shared<Block>();
        return *block_;
    }
    /// This holder's own block, with the first `n` bytes of a shared one.
    Block& own(size_t n) {
        if (sole()) return *block_;
        auto b = std::make_shared<Block>();
        if (block_) {
            b->reserve(n);
            b->assign(block_->begin(), block_->begin() + (std::ptrdiff_t) std::min(n, block_->size()));
        }
        block_ = std::move(b);
        return *block_;
    }
    std::shared_ptr<Block> block_;
};

}  // namespace basalt::core
