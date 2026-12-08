// src/core/transfer_window.cpp - see include/basalt/core/transfer_window.hpp.
#include "basalt/core/transfer_window.hpp"

#include "basalt/platform/memory.hpp"

#include <cstring>

namespace basalt::core {

TransferWindowPool::TransferWindowPool(size_t slot_bytes, size_t count, const HostPin* pin)
    : slot_bytes_(slot_bytes), pin_(pin) {
    if (slot_bytes == 0 || count == 0) return;
    slots_.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        uint8_t* p = static_cast<uint8_t*>(basalt::platform::alloc_aligned(slot_bytes, 4096));
        if (p == nullptr) {   // all or nothing: a pool that cannot hold every slot is disabled, and frees what it got
            for (uint8_t* q : slots_) basalt::platform::free_aligned(q);
            slots_.clear();
            return;
        }
        slots_.push_back(p);
    }
    free_.assign(count, 1);
    pinned_.assign(count, 0);
    free_count_ = count;
    for (size_t i = 0; i < count; ++i) {
        uint8_t* p = slots_[i];
        if (pin_ != nullptr && pin_->pin(p, slot_bytes)) {
            pinned_[i] = 1;
            locked_total_ += slot_bytes;
        }
        std::memset(p, 0, slot_bytes);   // the pages are touched now, not mid-transfer
    }
}

TransferWindowPool::~TransferWindowPool() {
    for (size_t i = 0; i < slots_.size(); ++i) {
        if (pinned_[i] && pin_ != nullptr) pin_->unpin(slots_[i]);
        basalt::platform::free_aligned(slots_[i]);
    }
}

size_t TransferWindowPool::locked_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return locked_total_;
}

bool TransferWindowPool::take(Slot& out) {
    if (free_count_ == 0) return false;
    for (size_t i = 0; i < free_.size(); ++i) {
        if (!free_[i]) continue;
        free_[i] = 0;
        --free_count_;
        out.data = slots_[i];
        out.index = i;
        return true;
    }
    return false;   // free_count_ said one was free; it was not, so none is
}

bool TransferWindowPool::try_acquire(Slot& out) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slots_.empty()) return false;
    if (!take(out)) return false;
    ++acquires_;
    return true;
}

bool TransferWindowPool::acquire(Slot& out) {
    std::unique_lock<std::mutex> lk(mu_);
    if (slots_.empty()) return false;
    if (free_count_ == 0) ++waits_;   // every slot is out with a transfer: this one waits for the disk or the GPU
    cv_.wait(lk, [&] { return free_count_ != 0; });
    ++acquires_;
    return take(out);
}

TransferWindowPool::Stats TransferWindowPool::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    return Stats{acquires_, waits_, slots_.size() - free_count_};
}

void TransferWindowPool::release(Slot slot) {
    std::lock_guard<std::mutex> lk(mu_);
    if (slot.index >= free_.size() || free_[slot.index]) return;   // out of range or already free: ignored
    free_[slot.index] = 1;
    ++free_count_;
    cv_.notify_one();
}

}  // namespace basalt::core
