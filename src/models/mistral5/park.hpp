// A parked branch still owns every byte. Reuse spare checkpoint memory
// during the copy, then return it before admitting any new checkpoints.
#pragma once
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>

namespace basalt::models::mistral5::park {

// Only full, already funded segments are lent. The next MTP key
// depends on the next token, so the final matching row stays private.
inline size_t lendable(int64_t positions, int64_t kept, int64_t stride, size_t warm) {
    if (stride <= 0 || positions < kept || kept < 4096 || uint64_t(kept - 1) > SIZE_MAX / size_t(stride)) return 0;
    constexpr size_t page = core::ConversationBuffer::segment_bytes;
    return std::min(warm / page, size_t(kept - 1) * size_t(stride) / page) * page;
}

// Materialize only the portion a write or unmap could destroy. The
// unmaterialized interval [0, shared) always shrinks. On a failed
// transfer even previously written bytes cease to be a valid image.
template<class Read>
bool preserve(core::ConversationPrefix& p, size_t at, Read read) {
    if (!p.valid) return false;
    if (at >= p.shared) return true;
    if (!p.storage.visit(at, p.shared - at, read)) {
        p.valid = false;
        return false;
    }
    p.shared = at;
    return true;
}

inline size_t extent(const core::ConversationKv& k) {
    return k.prefix_limit ? k.prefix_limit : k.prefix->storage.size();
}

inline bool usable(const core::ConversationKv& k, size_t bytes, size_t resident,
                   const std::weak_ptr<core::ConversationPrefix>& owner) {
    if (!k.prefix || !k.prefix->valid) return false;
    const size_t capacity = k.prefix->storage.size(), n = extent(k), same = k.prefix->shared;
    // A short view must stop exactly between rows. No part of it is lent.
    if (k.prefix_limit && (!k.prefix->host_copy || same || n >= capacity ||
                           k.head_dim <= 0 || n % size_t(k.head_dim))) return false;
    return n && capacity % core::ConversationBuffer::segment_bytes == 0 && capacity < bytes &&
           k.k.size() == bytes - n && same <= n && same <= resident &&
           (!same || owner.lock() == k.prefix);
}

// The caller has proved ownership and synchronized the writing stream.
template<class Write>
bool restore(const core::ConversationKv& k, Write write, size_t unchanged = 0) {
    const size_t start = std::max(k.prefix->shared, unchanged), base = extent(k);
    if (start > base) return false;
    return k.prefix->storage.visit(start, base - start, write) &&
           k.k.visit(0, k.k.size(), [&](const uint8_t* p, size_t bytes, size_t at) {
               return write(p, bytes, base + at);
           });
}

// On integrated GPUs, mapping fresh RAM writes into the destination.
// Limit it to the slice this copy will replace, even for a shared prefix.
inline bool download(uint8_t* dst, const uint8_t* src, size_t bytes) {
    core::map_copy_target(dst, bytes);
    return core::device_copy(dst, src, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

// A pageable upload may return before its last bytes land. Drain the
// session stream before releasing the image, even on a partial error.
inline bool upload(const core::ConversationKv& k, uint8_t* cells, size_t bytes, cudaStream_t stream, size_t unchanged) {
    const auto copy = [&](const uint8_t* p, size_t n, size_t at) {
        return cudaMemcpyAsync(cells + at, p, n, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    };
    const bool copied = k.prefix ? restore(k, copy, unchanged) : k.k.visit(0, bytes, copy);
    return cudaStreamSynchronize(stream) == cudaSuccess && copied;
}

using Alloc = core::CheckpointBytes::allocator_type;
using Workers = kernels::cpu::ExpertPool;
constexpr size_t kHalf = 8 * 1024 * 1024;
constexpr size_t kSlice = 256 * 1024;

struct GiveBack {
    size_t size;
    void operator()(uint8_t* p) const { Alloc().deallocate(p, size); }
};
using Scratch = std::unique_ptr<uint8_t, GiveBack>;

struct Part {
    uint8_t* dst;
    const uint8_t* src;
    size_t bytes;
    static void copy(void* arg, int i, int, const std::atomic<bool>&) {
        const auto& x = *static_cast<const Part*>(arg);
        const size_t off = size_t(i) * kSlice;
        std::memcpy(x.dst + off, x.src + off, std::min(kSlice, x.bytes - off));
    }
    void start(Workers& workers) {
        workers.idle_start(copy, this, int((bytes + kSlice - 1) / kSlice));
    }
    void finish(Workers& workers) {
        // A preempted batch is drained. Repeat the entire bounded piece.
        if (!workers.idle_finish(this)) std::memcpy(dst, src, bytes);
    }
};

// The destination belongs solely to this capture. First-touch one segment
// ahead in the idle pool while the host downloads the preceding segment.
// Every byte still comes from the device, even after a preempted batch.
struct FirstTouch {
    static constexpr size_t stripe = 2 * 1024 * 1024;
    uint8_t* p;
    size_t n;
    static void run(void* ptr, int job, int, const std::atomic<bool>& stop) {
        const auto& span = *static_cast<const FirstTouch*>(ptr);
        const size_t lo = size_t(job) * stripe, end = std::min(lo + stripe, span.n);
        for (size_t j = lo; j < end; j += 4096) {
            if (stop.load(std::memory_order_relaxed)) return;
            span.p[j] = 0;
        }
    }
};

inline bool direct_ahead(core::ConversationBuffer& to, const uint8_t* cells, Workers& workers) {
    uint8_t* prev = nullptr;
    size_t count = 0, offset = 0;
    auto copy = [&] {
        return !count || download(prev, cells + offset, count);
    };
    const bool ok = to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
        FirstTouch span{p, n};
        const bool start = n >= FirstTouch::stripe;
        if (start)
            workers.idle_start(FirstTouch::run, &span, int((n + FirstTouch::stripe - 1) / FirstTouch::stripe));
        const bool copied = copy();
        if (start) (void) workers.idle_finish(&span);  // drain on both success and failure
        prev = p;
        count = n;
        offset = at;
        return copied;
    });
    return ok && copy();
}

inline bool read(core::ConversationBuffer& to, const uint8_t* cells, cudaStream_t stream,
                 Workers* workers, size_t reservation, size_t warm = 0) {
    const size_t bytes = to.size();
    // The pool supplies whole ready segments first. They can use a
    // direct read. Warmth only selects a copy path, never any saved data.
    constexpr size_t segment = core::ConversationBuffer::segment_bytes;
    warm = std::min(warm, bytes) / segment * segment;
    const bool eligible = workers && workers->active_workers() > 1 &&
                          bytes - warm >= 2 * kHalf && reservation >= 2 * kHalf;
    Scratch scratch(eligible ? Alloc::try_locked_block(reservation) : nullptr, GiveBack{reservation});
    if (eligible && !scratch && !warm) return direct_ahead(to, cells, *workers);
    const size_t direct = scratch ? warm : bytes;
    if (direct && !to.visit(0, direct, [&](uint8_t* p, size_t n, size_t at) {
            return download(p, cells + at, n);
        })) return false;
    if (!scratch) return true;
    // After a stream sync, the CPU can consume the previous half while
    // the next transfer fills the other. No references outlive this call.
    Part pending{};
    int slot = 0;
    bool ok = to.visit(direct, bytes - direct, [&](uint8_t* p, size_t n, size_t at) {
        for (size_t j = 0; j < n; j += kHalf) {
            const size_t count = std::min(kHalf, n - j);
            uint8_t* head = scratch.get() + slot * kHalf;
            const auto sent = cudaMemcpyAsync(head, cells + at + j, count, cudaMemcpyDeviceToHost, stream);
            if (pending.bytes) pending.start(*workers);
            const auto done = cudaStreamSynchronize(stream);
            if (pending.bytes) pending.finish(*workers);
            if (sent != cudaSuccess || done != cudaSuccess) return false;
            pending = {p + j, head, count};
            slot ^= 1;
        }
        return true;
    });
    if (ok && pending.bytes) {
        pending.start(*workers);
        pending.finish(*workers);
    }
    return ok;
}
} // namespace basalt::models::mistral5::park
