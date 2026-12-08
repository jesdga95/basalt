#pragma once

#include "basalt/core/conversation_buffer.hpp"

#include <atomic>
#include <memory>

namespace basalt::core {

// One producer publishes completed segments. The engine closes the list and takes ownership without waiting.
class ConversationPrefault {
    struct Ready {
        ConversationBuffer buffer;
        Ready* next = nullptr;
    };

public:
    explicit ConversationPrefault(size_t base) : base_(base), target_(base) {}
    ~ConversationPrefault() { close(); }

    void grow_to(size_t target) {
        if (target > target_.load()) target_.store(target);
    }
    size_t target() const { return target_.load(); }
    size_t filled_bytes() const { return made_ * ConversationBuffer::segment_bytes; } // producer only

    // Called only by the worker. Admission includes this segment before any page is touched.
    template<class Admit>
    bool fill_one(Admit admit) {
        constexpr size_t segment = ConversationBuffer::segment_bytes;
        try {
            if (!open() || base_ + made_ >= target() || !admit(segment) || !open()) return false;
            auto entry = std::make_unique<Ready>();
            entry->buffer.resize_for_overwrite(segment);
            if (!entry->buffer.visit(0, segment, [&](uint8_t* p, size_t n, size_t) { return touch(p, n); }))
                return false;
            Ready* node = entry.release();
            Ready* head = ready_.load();
            do {
                if (head == &closed_) {
                    delete node;
                    return false;
                }
                node->next = head;
            } while (!ready_.compare_exchange_weak(head, node));
            ++made_;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    bool full() const { return base_ + made_ == target(); } // producer only

    // With no destination, pressure or reset discards everything already published.
    size_t close(ConversationSegmentPool* destination = nullptr) {
        Ready* head = ready_.exchange(&closed_);
        size_t released = 0;
        while (head && head != &closed_) {
            std::unique_ptr<Ready> entry(head);
            head = entry->next;
            released += ConversationBuffer::segment_bytes;
            if (destination) destination->recycle(entry->buffer, target() * ConversationBuffer::segment_bytes);
        }
        return released;
    }

private:
    bool open() const { return ready_.load() != &closed_; }
    bool touch(uint8_t* p, size_t n) const {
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

    const size_t base_;
    std::atomic<size_t> target_;
    size_t made_ = 0;
    Ready closed_;
    std::atomic<Ready*> ready_{nullptr};
};

} // namespace basalt::core
