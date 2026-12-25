// src/models/mistral5/split_graph.hpp - shared split transport declarations (must not include split_run.hpp or session_internal.hpp).
#pragma once

#include "models/mistral5/split_plan.hpp"
#include "basalt/core/graph.hpp"

#include <map>
#include <optional>
#include <set>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {

struct SplitHop {
    SplitHopTransport transport = SplitHopTransport::kLegacyMapped;
    float* src_dev[2] = {};
    float* dst_dev[2] = {};
    float* pinned[2] = {};
    cudaEvent_t ready[2] = {};
    cudaEvent_t consumed[2] = {};
    int slot = 0;
    uint64_t bytes = 0;
};

SplitHopTransport split_hop_transport(int src_dev, int dst_dev, bool same,
                                      bool src_peer, bool dst_peer);
uint64_t split_hop_bytes(int rows, int n_embd, SplitHopTransport transport);
uint64_t split_hop_bytes(int rows, int n_embd, SplitHopTransport transport);

/// A per-card graph key: every scalar the captured launches depend on, in `fields`, plus the
/// eviction bucket in `bucket` (decode: `{keys}`; batch: the ordered segment-key list).
/// Two keys compare equal only when every scalar and every bucket entry match.
struct SplitGraphKey {
    std::vector<uint64_t> fields;
    std::vector<int64_t> bucket;
    bool operator<(const SplitGraphKey& other) const {
        if (fields != other.fields) return fields < other.fields;
        return bucket < other.bucket;
    }
    bool operator==(const SplitGraphKey& other) const {
        return fields == other.fields && bucket == other.bucket;
    }
};

/// One card's graphs for one key: the block-range body, and (card 0 only) the finish-head
/// graph captured separately from the body. A nonzero card's `finish_head` stays empty.
struct SplitGraphSet {
    core::CapturedGraph body;
    std::optional<core::CapturedGraph> finish_head;
};

/// One graph cache per card, owned by whoever runs the windows (decode, serial batch, or a
/// stage context): caches are never shared between those owners. `direct` marks keys whose
/// first run went direct (the single-card policy); `nocapture` marks keys whose capture
/// found no device memory and therefore run direct forever.
class SplitGraphCache {
public:
    const SplitGraphSet* find(const SplitGraphKey& key) const {
        auto it = sets_.find(key);
        return it == sets_.end() ? nullptr : &it->second;
    }
    SplitGraphSet* find(const SplitGraphKey& key) {
        auto it = sets_.find(key);
        return it == sets_.end() ? nullptr : &it->second;
    }
    SplitGraphSet& insert(SplitGraphKey key, SplitGraphSet&& graphs) {
        auto [it, inserted] = sets_.emplace(std::move(key), std::move(graphs));
        (void) inserted;
        return it->second;
    }
    bool direct(const SplitGraphKey& key) const { return direct_.count(key) != 0; }
    bool nocapture(const SplitGraphKey& key) const { return nocapture_.count(key) != 0; }
    void mark_direct(const SplitGraphKey& key) { direct_.insert(key); }
    void mark_nocapture(const SplitGraphKey& key) { nocapture_.insert(key); }
    /// Drop every set whose bucket differs from `keep_bucket`; returns how many were dropped.
    size_t evict_bucket(const std::vector<int64_t>& keep_bucket) {
        size_t dropped = 0;
        for (auto it = sets_.begin(); it != sets_.end();) {
            if (it->first.bucket != keep_bucket) {
                it = sets_.erase(it);
                ++dropped;
            } else {
                ++it;
            }
        }
        return dropped;
    }
    void clear() {
        sets_.clear();
        direct_.clear();
        nocapture_.clear();
    }
    size_t size() const { return sets_.size(); }
    /// How many sets hold a valid body graph (test evidence: one per captured shape).
    size_t valid_bodies() const {
        size_t n = 0;
        for (const auto& [key, set] : sets_)
            if (set.body.valid()) ++n;
        return n;
    }
    /// Whether any set holds a valid finish-head graph (card 0 only, by construction).
    bool any_finish_head_valid() const {
        for (const auto& [key, set] : sets_)
            if (set.finish_head && set.finish_head->valid()) return true;
        return false;
    }
    bool any_finish_head() const {
        for (const auto& [key, set] : sets_)
            if (set.finish_head.has_value()) return true;
        return false;
    }

private:
    std::map<SplitGraphKey, SplitGraphSet> sets_;
    std::set<SplitGraphKey> direct_, nocapture_;
};

/// Decode key for `card` at `keys`: every scalar the per-card body and finish-head graphs
/// bake in (card, residency, head, rows, vhead, adapter, outgoing hop transport).
inline SplitGraphKey split_decode_graph_key(int card, int64_t keys, bool all_on_card, bool off_card,
                                           int head, int rows, int vhead, bool adapted,
                                           SplitHopTransport copy_out) {
    SplitGraphKey key;
    key.fields = {(uint64_t) (uint32_t) card, all_on_card ? 1u : 0u, off_card ? 1u : 0u,
                  (uint64_t) (uint32_t) head, (uint64_t) (uint32_t) rows, (uint64_t) (uint32_t) vhead,
                  adapted ? 1u : 0u, (uint64_t) (uint32_t) copy_out};
    key.bucket = {keys};
    return key;
}

/// A batch window's shape for one card's graph key.
struct SplitBatchGraphInput {
    int card = 0;
    std::vector<uint64_t> session_ids;
    std::vector<int> row0, rows, heads, adapters;
    std::vector<int64_t> positions, keys;
    bool all_on_card = false, off_card = false;
    int total_rows = 0;
    SplitHopTransport copy_out = SplitHopTransport::kLegacyMapped;
};

/// Batch key for one card: every scalar the per-card body and finish-head graphs bake in,
/// plus the ordered segment-key list as the bucket.
inline SplitGraphKey split_batch_graph_key(const SplitBatchGraphInput& input) {
    SplitGraphKey key;
    key.fields.push_back((uint64_t) (uint32_t) input.card);
    for (uint64_t id : input.session_ids) key.fields.push_back(id);
    for (int v : input.row0) key.fields.push_back((uint64_t) (uint32_t) v);
    for (int v : input.rows) key.fields.push_back((uint64_t) (uint32_t) v);
    for (int v : input.heads) key.fields.push_back((uint64_t) (uint32_t) v);
    for (int v : input.adapters) key.fields.push_back((uint64_t) (uint32_t) v);
    for (int64_t v : input.positions) key.fields.push_back((uint64_t) v);
    key.fields.push_back(input.all_on_card ? 1u : 0u);
    key.fields.push_back(input.off_card ? 1u : 0u);
    key.fields.push_back((uint64_t) (uint32_t) input.total_rows);
    key.fields.push_back((uint64_t) (uint32_t) input.copy_out);
    key.bucket = input.keys;
    return key;
}
}  // namespace basalt::models::mistral5
