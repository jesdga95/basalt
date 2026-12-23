#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>

namespace basalt::prefill::detail {

// A fully resident layer has nothing to copy ahead. Its speculative router and host readback can be skipped.
inline bool needs_route_guess(const int32_t* slots, int64_t layer, int64_t experts) {
    const auto* first = slots + layer * experts;
    return std::any_of(first, first + experts, [](int32_t slot) { return slot < 0; });
}

struct StreamEntry {
    int32_t l, e;
    const uint8_t* blob;
    int job;
    const uint8_t* pdev;
};

// The issuer publishes each entry after its final slot access, including skipped copies.
// A failed submission wakes consumers waiting for any later entry in the same group.
class CopyProgress {
public:
    void publish(size_t count) { issued_.store(count, std::memory_order_release); }
    void fail(const std::string& error) {
        error_ = error;
        publish(SIZE_MAX);
    }
    bool wait(size_t index, std::string& error) const {
        size_t n;
        while ((n = issued_.load(std::memory_order_acquire)) <= index) std::this_thread::yield();
        if (n != SIZE_MAX) return true;
        error = error_;
        return false;
    }

private:
    std::atomic<size_t> issued_{0};
    std::string error_;
};

class PinnedCopyDecision {
public:
    template<class WaitForSlot, class RecordedLayer, class ReadyCounts>
    bool skip(const StreamEntry& entry, bool has_snapshot, bool slot_live,
              WaitForSlot wait_for_slot, RecordedLayer recorded_layer, ReadyCounts ready_counts) {
        if (!has_snapshot || entry.job >= 0 || entry.pdev != nullptr) return false;
        if (layer_ != entry.l) {
            layer_ = entry.l;
            counts_ = nullptr;
        }
        // A reused slot already depends on its previous consumer. Probe its event without blocking the
        // issuer thread: a still-running consumer falls back to the copy path instead of stalling the host.
        if (!counts_ && slot_live && !wait_for_slot()) return false;
        if (!counts_ && layer_ <= recorded_layer()) counts_ = ready_counts(layer_);
        return counts_ && counts_[entry.e] == 0;
    }

private:
    int32_t layer_ = -1;
    const uint32_t* counts_ = nullptr;
};

}  // namespace basalt::prefill::detail
