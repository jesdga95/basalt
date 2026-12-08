// include/basalt/core/transfer_window.hpp - a fixed pool of host slots a conversation moves through between the GPU
// and the disk tier.
//
// Streaming a parked conversation moves it in block-file sized pieces rather than materialising the whole image in
// host RAM: each piece occupies one slot for the length of its transfer. The slots are allocated and page-locked once
// at startup (the recipe the checkpoint pool uses), so a transfer never competes for reclaimable RAM and admission is
// a semaphore over a fixed pool instead of a measurement of free RAM at the instant of need. A slot the driver refuses
// to lock stays ordinary memory: the pool is fixed either way, so admission is deterministic, and the copy runs at
// link speed only where the lock took.
//
// The pool never grows. A caller that must not stall checks `try_acquire`; the streaming restore's block loop calls
// `acquire`, which is the backpressure that keeps the piece already copied on its way: a block waits for a slot rather
// than the transfer needing one slot per block. (A streamed park carries its own one-slot buffer in the store's writer
// job, sized the same way, so it needs no slot from this pool.)
#pragma once

#include "basalt/core/conversation_cache.hpp"   // HostPin

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace basalt::core {

class TransferWindowPool {
public:
    /// One slot: its bytes and which slot it is, for logging and for the writer to name what it is writing.
    struct Slot {
        uint8_t* data = nullptr;
        size_t index = 0;
    };

    /// `count` slots of `slot_bytes` each, every slot's address a multiple of 4096 (the unbuffered-read contract).
    /// With `pin`, each slot is page-locked before its pages are written; one the driver refuses stays ordinary
    /// memory. `count == 0` or `slot_bytes == 0` gives a disabled pool that hands out nothing.
    TransferWindowPool(size_t slot_bytes, size_t count, const HostPin* pin);
    ~TransferWindowPool();
    TransferWindowPool(const TransferWindowPool&) = delete;
    TransferWindowPool& operator=(const TransferWindowPool&) = delete;

    bool enabled() const { return slot_bytes_ != 0 && !slots_.empty(); }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t count() const { return slots_.size(); }
    /// The bytes actually page-locked now (zero when no pin took); what the startup line reports.
    size_t locked_bytes() const;

    /// Takes a free slot now: false when the pool is disabled or every slot is out with a transfer.
    bool try_acquire(Slot& out);
    /// Blocks until a slot is free; false only when the pool is disabled. The streaming park calls this, so the GPU
    /// waits for the disk rather than copying a piece nobody can write yet.
    bool acquire(Slot& out);
    /// Returns a slot. Called by whoever holds it once its transfer is done (the writer, after the file lands).
    void release(Slot slot);

    /// What the pool has carried: slots handed out, acquisitions that found every slot out and had to wait (the
    /// backpressure the design counts on), and slots out with a transfer right now.
    struct Stats {
        size_t acquires = 0;
        size_t waits = 0;
        size_t in_use = 0;
    };
    Stats stats() const;

private:
    /// Takes a free slot with `mu_` held; false only when none is free. `try_acquire` and `acquire` both call it.
    bool take(Slot& out);

    size_t slot_bytes_ = 0;
    std::vector<uint8_t*> slots_;
    std::vector<char> free_;          // one flag per slot: 1 = free
    std::vector<char> pinned_;        // one flag per slot: 1 = page-locked, to unpin on destruction
    size_t free_count_ = 0;
    size_t locked_total_ = 0;
    size_t acquires_ = 0, waits_ = 0;   // transfers carried, and acquisitions that had to wait for a slot
    const HostPin* pin_ = nullptr;
    mutable std::mutex mu_;
    std::condition_variable cv_;      // signaled on release; `acquire` waits on it
};

}  // namespace basalt::core
