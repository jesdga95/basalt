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
    explicit ConversationPrefault(size_t base);
    explicit ConversationPrefault(std::vector<size_t> sizes,
                                 std::shared_ptr<std::atomic<size_t>> reservation = {});
    ~ConversationPrefault();

    void grow_to(size_t target);
    size_t target() const { return target_.load(); }
    size_t filled_bytes() const { return made_bytes_; } // producer only

    // Called only by the worker. Admission includes this segment before any page is touched.
    template<class Admit>
    bool fill_one(Admit admit) {
        const size_t segment = sizes_.empty() || made_ >= sizes_.size()
            ? ConversationBuffer::segment_bytes : sizes_[made_];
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
            made_bytes_ += segment;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    bool full() const { return base_ + made_ == target(); } // producer only

    // With no destination, pressure or reset discards everything already published.
    size_t close(ConversationSegmentPool* destination = nullptr);

private:
    bool open() const { return ready_.load() != &closed_; }
    bool touch(uint8_t* p, size_t n) const;

    const size_t base_;
    std::atomic<size_t> target_;
    const std::vector<size_t> sizes_;
    const std::shared_ptr<std::atomic<size_t>> reservation_;
    size_t reserved_ = 0;
    size_t limit_bytes_ = 0;
    size_t made_ = 0, made_bytes_ = 0;
    Ready closed_;
    std::atomic<Ready*> ready_{nullptr};
};

} // namespace basalt::core
