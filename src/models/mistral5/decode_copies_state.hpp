// src/models/mistral5/decode_copies_state.hpp - pure eligibility, budget, lifecycle and reclaim state machine
// for temporary whole-layer decode copies (kept free of CUDA headers so CPU tests drive the exact state machine).
#pragma once

#include "models/mistral5/residency.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

constexpr uint64_t kDecodeCopiesGuard = 512ull << 20;   // graph capture and eager KV growth above the tier floor

struct DecodeCopiesConfig {
    bool automatic = false;
    int slots = 1;
    bool mtp = false;
    bool has_peer = false;
    bool has_file_spill = false;
    bool integrated = false;
    int n_layers = 0;
    int n_moe = 0;
    int n_expert = 0;
    uint64_t blob_bytes = 0;
    bool uniform_blobs = false;
};

/// Whether optional decode copies may borrow spare VRAM above the tier floor.
inline bool decode_copies_eligible(const DecodeCopiesConfig& c) {
    return c.automatic && c.slots >= 1 && c.mtp && !c.has_peer && !c.has_file_spill && !c.integrated &&
           c.n_layers == DecodePlan::kDraft + 1 && c.n_moe == DecodePlan::kDraft &&
           c.n_expert == DecodePlan::kExperts && c.blob_bytes > 0 && c.blob_bytes % 256 == 0 && c.uniform_blobs;
}

/// Borrowable VRAM above `free_floor + kDecodeCopiesGuard`; 0 when the tier failed or still has closed slots.
inline uint64_t decode_copies_room(uint64_t free_bytes, uint64_t free_floor, bool tier_failed,
                                   uint64_t closed_wanted) {
    if (tier_failed || closed_wanted > 0) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t keep = free_floor > kMax - kDecodeCopiesGuard ? kMax : free_floor + kDecodeCopiesGuard;
    return free_bytes > keep ? free_bytes - keep : 0;
}

/// Device bytes available once optional decode copies and empty idle-kept slot state are released.
inline uint64_t decode_copies_available_vram(uint64_t free_bytes, uint64_t copy_bytes, uint64_t idle_kept_bytes) {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t avail = free_bytes > kMax - copy_bytes ? kMax : free_bytes + copy_bytes;
    return avail > kMax - idle_kept_bytes ? kMax : avail + idle_kept_bytes;
}

enum class CopyQuery { Ready, Pending, Error };
enum class CopyAlloc { Ok, Oom, Error };

/// Lifecycle state machine for whole-layer decode copies.
/// `Ops` supplies device memory queries, async transfers, stream sync/free, and tier lookups.
class DecodeCopiesState {
    DecodePlan plan_;
    std::vector<const uint8_t*> table_;
    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
    uint64_t pad_ = 0;
    size_t sent_ = 0;
    bool pending_ = false;
    uint64_t epoch_ = 0;

    template <class Ops>
    bool start(Ops& ops, std::string& err) {
        ops.settle_tier();
        if (ops.tier_failed() || ops.closed_wanted() > 0) return true;
        uint64_t free = 0;
        if (!ops.query_free_vram(free)) {
            err = "cannot query memory for decode copies";
            return false;
        }
        const uint64_t room = decode_copies_room(free, ops.free_floor(), false, 0);
        if (!room) return true;
        DecodePlan next;
        next.build(bytes_, pad_, room, [&](int layer, int expert) { return ops.locate(layer, expert); });
        if (!next.size) return true;
        if (!ops.ensure_stream(err)) return false;
        const CopyAlloc rc = ops.alloc_buffer(next.size, data_);
        if (rc == CopyAlloc::Oom) {
            data_ = nullptr;
            return true;
        }
        if (rc != CopyAlloc::Ok) {
            data_ = nullptr;
            err = "cannot allocate decode copies";
            return false;
        }
        table_.assign(DecodePlan::kExperts * (DecodePlan::kDraft + 1), nullptr);
        plan_ = std::move(next);
        ops.log_started(plan_.copies.size(), plan_.size, plan_.reserved);
        return true;
    }

public:
    static constexpr int kBatch = 48;

    void enable(uint64_t bytes, uint64_t pad) {
        bytes_ = bytes;
        pad_ = pad;
    }
    bool enabled() const { return bytes_ != 0; }
    bool active() const { return data_ != nullptr; }
    uint8_t* data() const { return data_; }
    uint64_t size() const { return plan_.size; }
    uint64_t epoch() const { return epoch_; }
    int age() const { return plan_.age; }
    size_t sent() const { return sent_; }
    bool pending() const { return pending_; }

    /// Reset delay counter when a new solo request starts or all batch slots become idle.
    void new_request() {
        if (!active()) plan_.age = 0;
    }

    /// Re-arm once a prior start attempt was skipped under pressure, without resetting an active warmup count.
    void rearm() {
        if (!active() && plan_.age >= DecodePlan::kDelay) plan_.age = 0;
    }

    bool held(int l) const { return DecodePlan::has(plan_.reserved, l); }
    uint32_t reserved() const { return plan_.reserved; }
    uint32_t ready() const { return plan_.ready; }
    const uint8_t* get(int l, int e) const {
        return DecodePlan::has(ready(), l) ? table_[(size_t) l * DecodePlan::kExperts + e] : nullptr;
    }

    template <class Ops>
    bool advance(Ops& ops, std::string& err) {
        if (!bytes_ || pending_) return true;
        if (!active() && plan_.due() && !start(ops, err)) return false;
        if (plan_.reserved == plan_.ready) return true;
        if (sent_) {
            const CopyQuery rc = ops.query_copy_stream();
            if (rc == CopyQuery::Pending) return true;
            if (rc != CopyQuery::Ready) {
                err = "decode copy stream failed";
                return false;
            }
            const uint32_t before = plan_.ready;
            plan_.publish(sent_);
            if (plan_.ready != before) ++epoch_;
        }
        pending_ = sent_ < plan_.copies.size();
        return true;
    }

    // Submit behind the target launch. Stop at each layer so another draft can consume it.
    template <class Ops>
    bool submit(Ops& ops, std::string& err) {
        if (!pending_) return true;
        pending_ = false;
        for (int i = 0; i < kBatch; ++i) {
            const auto& c = plan_.copies[sent_++];
            uint8_t* dst = data_ + c.offset;
            if (!ops.copy_expert_async(dst, c.src, bytes_)) {
                err = "cannot stage a decode expert";
                return false;
            }
            table_[(size_t) c.layer * DecodePlan::kExperts + c.expert] = dst;
            if (plan_.end_layer(sent_)) {
                if (!ops.zero_pad_async(dst + bytes_, pad_)) {
                    err = "cannot pad decode copies";
                    return false;
                }
                break;
            }
        }
        return true;
    }

    template <class Ops>
    bool release(Ops& ops, std::string& err) {
        const bool had_data = data_ != nullptr;
        const bool had_ready = plan_.ready != 0;
        if (data_) {
            if (!ops.sync_and_free(data_)) {
                err = "cannot release decode copies";
                return false;
            }
            data_ = nullptr;
        }
        plan_ = {};
        sent_ = 0;
        pending_ = false;
        if (had_data || had_ready) ++epoch_;
        return true;
    }
};

}  // namespace basalt::models::mistral5
