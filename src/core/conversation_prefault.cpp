// src/core/conversation_prefault.cpp - the thread that faults a parked conversation's memory in ahead of need (conversation_prefault.hpp).
#include "basalt/core/conversation_prefault.hpp"

namespace basalt::core {

ConversationPrefault::ConversationPrefault(size_t base) : base_(base), target_(base) {}

ConversationPrefault::ConversationPrefault(std::vector<size_t> sizes,
                                          std::shared_ptr<std::atomic<size_t>> reservation) : base_(0), target_(sizes.size()), sizes_(std::move(sizes)), reservation_(std::move(reservation)) {
    for (size_t n : sizes_) limit_bytes_ += n;
    reserved_ = limit_bytes_;
    if (reservation_) reservation_->fetch_add(reserved_);
}

ConversationPrefault::~ConversationPrefault() {
    close();
    if (reservation_) reservation_->fetch_sub(reserved_);
}

void ConversationPrefault::grow_to(size_t target) {
    if (target > target_.load()) target_.store(target);
}

size_t ConversationPrefault::close(ConversationSegmentPool* destination) {
    Ready* head = ready_.exchange(&closed_);
    // This job may supplement a compatible reserve retained from an older plan.
    const size_t destination_limit = destination && !sizes_.empty()
        ? destination->bytes() + limit_bytes_ : limit_bytes_;
    size_t released = 0;
    while (head && head != &closed_) {
        std::unique_ptr<Ready> entry(head);
        head = entry->next;
        released += entry->buffer.size();
        if (destination) destination->recycle(entry->buffer, sizes_.empty()
            ? target() * ConversationBuffer::segment_bytes : destination_limit, !sizes_.empty());
    }
    if (reservation_) {
        reserved_ -= released;
        reservation_->fetch_sub(released);
    }
    return released;
}

bool ConversationPrefault::touch(uint8_t* p, size_t n) const {
    constexpr size_t page = 4096;
    volatile uint8_t* bytes = p;
    if (!open()) return false;
    bytes[0] = 0;
    // The heap need not align the segment: include the final page in that case.
    for (size_t at = page - reinterpret_cast<uintptr_t>(p) % page; at < n; at += page) {
        if (!open()) return false;
        bytes[at] = 0;
    }
    return true;
}

}  // namespace basalt::core
