// include/basalt/core/block_index.hpp - the RAM index behind --kv-block-index-mib: a conversation's token prefix to the
// running state held at an absolute stride checkpoint of it.
//
// WHY A STATE PER BOUNDARY, NOT ONE PER CONVERSATION.  A GDN running state is recurrent: the state at extent L is a
// function of the tokens [0, L) and cannot be rewound to a shorter extent, and restore_running_from size-checks it
// (session_pool.cpp).  A hit at a length where no state exists is therefore not mountable.  The serve layer's stride
// checkpoints (--prompt-cache-every, kStrides = 4 deepest multiples of the stride per long message part,
// prompt_parts.hpp: stride_stops) already make those multiples resumable - but only as one chain's checkpoints, which
// hold at most kStrides of them and are not shared between conversations.  This index keeps such a state under the
// token prefix it belongs to, in host RAM, so another conversation over the same prefix finds it whatever its own
// chain holds, and deduplicates by content: N conversations over the same shared prefix pay one capture, not N.
//
// WHAT IT HOLDS AND WHAT IT DOES NOT.  The index holds STATES, not cells.  A hit needs both, and the cells come only
// from a slot's copy path, so a hit is servable only while some slot holds those cells: a slot named by the record, or
// the proof a read in progress left (BSlot::cells_verified).  The index itself keeps only a slot hint (IndexBlock::slot)
// - the caller asks every slot - and a record whose conversation has parked is unservable until the conversation comes
// back into a slot.  Its state stays held until the byte budget evicts its record, the count cap or the age rule drops
// it, or Runtime::drop_slot drops the slot's record.  It adds no VRAM residency and cannot name the KV pool's warm
// pages, which are anonymous.
//
// WHY KEY EQUALITY IS ENOUGH.  The state at `at` is a pure function of ids[0..at), the pictures below `at` and the
// adapter the prompt was read under, which is exactly what key_of folds.  The session's layer carve is gated below the
// mount by restore_running_from's size compare, which scales every part by the DESTINATION session's carve, so nothing
// here checks it.
//
// Header-only, with no engine types.  It includes basalt/core/checkpoint_transfer.hpp for the checkpoint pin its state
// reservation asks for, so it builds where that header's CUDA headers do.
// UNSYNCHRONISED, and every accessor is on one thread: the mutators (put from block_checkpoint inside read_to) and
// the readers (best from Request::restore and SessionRequest::held_tokens) all run inside the request path, and
// expire_idle_conversations runs inside Runtime's serve loop.  A mutex is a later decision, taken knowingly.
#pragma once

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_hash.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace basalt::core {

/// The records the index keeps at most, whatever the byte budget allows.
constexpr size_t kIndexMaxRecords = 20;

/// One conversation's checkpoint: the key that names it, the extent it names, and the state held there.
struct IndexBlock {
    uint64_t key = 0;                            ///< key_of(ids[0..at), the pictures below at, adapter)
    int64_t at = 0;                              ///< the extent: a positive multiple of the stride
    int slot = -1;                               ///< the slot whose cells last registered this boundary; -1: none
    uint64_t adapter = 0;
    uint32_t owner = 0;                          ///< the record that registered it
    uint32_t refs = 0;                           ///< how many records registered this exact key
    uint64_t epoch = 0;                          ///< the index counter when this state was put here
    std::shared_ptr<const CheckpointBytes> state;
};

/// One record per (slot, adapter): every key the conversations read into that slot registered, in the order they
/// were added.  It lives until a trim, a drop, or the slot's own drop (Runtime::drop_slot).
struct IndexRecord {
    uint32_t id = 0;
    int slot = -1;
    uint64_t adapter = 0;
    uint64_t lru = 0;                            ///< monotonic, the same clock the checkpoint chains use
    std::chrono::steady_clock::time_point last_active{};
    std::vector<uint64_t> keys;                  ///< the keys this record registered, without duplicates
};

/// What a request gets. `key`/`epoch` are non-zero when it came from the index; the mount validates them.
struct BlockMatch {
    int slot = -1;
    int64_t tokens = 0;
    uint64_t key = 0;
    uint64_t epoch = 0;
    std::shared_ptr<const CheckpointBytes> state;
};

struct IndexStats {
    size_t records = 0, entries = 0;
    uint64_t bytes = 0, budget = 0;
    uint64_t hits = 0, refused = 0, dropped = 0;
    /// How many boundaries were stored, and how many joined a state another conversation already held. `refused` is
    /// `put()`'s own count: a state the byte budget could not make room for even after evicting every other record
    /// (a state larger than the whole budget). `stored` and `joined` count the writes `put()` and the join branch of
    /// the capture path made. They are separate because a run that stores nothing and a run whose states are all
    /// shared look alike in `hits` alone.
    uint64_t stored = 0, joined = 0;
};

/// A content-addressed map from a conversation's token prefix to the running state at each of its stride checkpoints.
///
/// An entry is born with the state that names it and dies with it: it leaves when the last record that registered it
/// gives it back (drop, drop_slot), when the byte budget evicts the least recently used record to make room for a new
/// state, or when a trim drops a record (the count cap, the age rule). Two conversations over the same prefix share
/// one entry and one state, counted by refs.
class BlockIndex {
public:
    BlockIndex() = default;

    /// Configures the index. `budget_mib` 0, `prompt_cache` 0 or a stride of 0 leaves it closed, which is the off path.
    /// Any positive stride is accepted: the states mount and copy at arbitrary positions, so the stride only has to be
    /// the spacing of the read plan's stride checkpoints (prompt_parts.hpp, stride_stops).
    bool open(int64_t budget_mib, int64_t stride, int prompt_cache, std::string& err) {
        (void) err;
        if (budget_mib <= 0 || prompt_cache <= 0 || stride <= 0) return false;
        budget_ = (uint64_t) budget_mib << 20;
        stride_ = stride;
        return true;
    }
    bool enabled() const { return budget_ != 0 && stride_ > 0; }
    int64_t stride() const { return stride_; }
    uint64_t budget() const { return budget_; }
    /// The bytes of the states held now. Never above budget().
    uint64_t bytes() const { return bytes_; }
    size_t records() const { return records_.size(); }
    size_t entries() const { return by_key_.size(); }

    /// Counted by the capture path, so a run can be told apart from one that stored nothing. See IndexStats.
    uint64_t stored() const { return stored_; }
    uint64_t joined() const { return joined_; }
    void note_stored() { ++stored_; }
    void note_joined() { ++joined_; }

    /// Reserves `want` blocks of `per_state` bytes for the states, page-locked through the checkpoint pin. False when
    /// the blocks cannot be allocated at all (PooledAlloc::reserve, include/basalt/core/conversation_cache.hpp). A
    /// block the driver refuses to lock (or no pin at all) stays reserved, unlocked and ordinary memory, and a mount
    /// from it copies through a staging buffer instead of directly - slower, not wrong.
    bool reserve_states(size_t per_state, size_t want) {
        return per_state > 0 && want > 0 &&
               CheckpointBytes::allocator_type::reserve(per_state, want, &kCheckpointPin);
    }

    /// The longest boundary of `prompt` the index holds a state for: the largest `at`, a multiple of the stride below
    /// the last prompt token, whose key is present and whose entry still has a state. The match touches the record that
    /// holds it: a hit is a use, and the budget evicts by recency. Which slot serves the cells is the caller's question
    /// (the entry's slot is only the last one that registered the boundary); slot_copy_possible is a Runtime virtual.
    ///
    /// Costs O(n / stride) stream updates, key computations and map probes: the keys are position-independent prefix
    /// hashes, so the longest match needs every boundary probed, not one lookup. Independent of records().
    BlockMatch best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& imgs, uint64_t adapter) {
        BlockMatch out;
        if (!enabled() || n < 2) return out;
        conversation_store_format::Xxh64Stream s(conversation_store_format::adapter_seed(adapter));
        size_t fed = 0;
        for (int64_t at = stride_; at <= (int64_t) n - 1; at += stride_) {
            s.update(prompt + fed, (size_t) (at - fed) * sizeof(int32_t));
            fed = (size_t) at;
            const uint64_t k = conversation_store_format::key_from_ids_hash(s.digest(), (size_t) at, imgs);
            const auto it = by_key_.find(k);
            if (it == by_key_.end() || it->second.at != at || it->second.adapter != adapter || !it->second.state) continue;
            out = BlockMatch{it->second.slot, at, k, it->second.epoch, it->second.state};
            ++hits_;
        }
        if (out.key != 0)
            for (IndexRecord& r : records_)
                if (holds_record(r, out.key)) { touch_rec(r); break; }
        return out;
    }

    /// The slot's record, created when it has none. 0 when the index is closed.
    uint32_t record_for(int slot, uint64_t adapter) {
        if (!enabled()) return 0;
        for (size_t i = 0; i < records_.size(); ++i)
            if (records_[i].slot == slot && records_[i].adapter == adapter) return records_[i].id;
        IndexRecord r;
        r.id = ++next_id_;
        r.slot = slot;
        r.adapter = adapter;
        r.lru = ++clock_;
        r.last_active = std::chrono::steady_clock::now();
        records_.push_back(r);
        return r.id;
    }

    /// Registers one boundary under `record`. Returns the record, or 0 when the index is closed, the record is
    /// unknown, the state is empty, or the budget could not take it. Adding a new key needs `state` and evicts the
    /// least recently used records (never `record`'s own keys but its oldest last) until it fits. A key another record
    /// holds - or the record itself holds again - adds this record to its refs once and takes the slot that holds the
    /// cells now; `state` may be null there (a join by a second conversation that made no capture), and the state the
    /// entry already holds is kept.
    uint32_t put(uint32_t record, uint64_t key, int64_t at, int slot, uint64_t adapter,
                 std::shared_ptr<const CheckpointBytes> state) {
        // By id, not by position: ids run from 1 and a drop erases an element, so a position is neither.
        if (!enabled() || record == 0) return 0;
        IndexRecord* r = find(record);
        if (r == nullptr) return 0;
        if (state && state->empty()) return 0;
        const auto it = by_key_.find(key);
        if (it != by_key_.end()) {
            IndexBlock& e = it->second;
            // The same key naming another extent, or under another adapter, is not this entry: refused.
            if (e.at != at || e.adapter != adapter) return 0;
            if (!holds_record(*r, key)) {
                ++e.refs;
                // Recorded once: drop() and release_key() give back only the keys this record lists, so a key it
                // joined without listing would outlive it and stay charged to the budget for ever.
                r->keys.push_back(key);
            }
            e.slot = slot;
            touch_rec(*r);
            return record;
        }
        if (!state) return 0;   // a join of a key no record holds: nothing to join
        if (state->size() > budget_) { ++refused_; return 0; }
        while (bytes_ + state->size() > budget_ && evict_for(record)) {}
        if (bytes_ + state->size() > budget_) { ++refused_; return 0; }
        IndexBlock e;
        e.key = key;
        e.at = at;
        e.slot = slot;
        e.adapter = adapter;
        e.owner = record;
        e.refs = 1;
        e.epoch = ++epoch_;
        e.state = std::move(state);
        bytes_ += e.state->size();
        by_key_.emplace(key, std::move(e));
        r = find(record);
        r->keys.push_back(key);
        touch_rec(*r);
        return record;
    }

    /// Gives back every key `record` registered, erasing an entry when its last owner leaves. A shared entry the
    /// record named as its slot is re-seated on another record that still holds it.
    void drop(uint32_t record) {
        const ptrdiff_t pos = find_pos(record);
        if (pos < 0) return;
        const int slot = records_[(size_t) pos].slot;
        const std::vector<uint64_t> keys = records_[(size_t) pos].keys;
        records_.erase(records_.begin() + pos);
        for (const uint64_t k : keys) {
            const auto it = by_key_.find(k);
            if (it == by_key_.end()) continue;
            if (it->second.refs > 1) {
                --it->second.refs;
                if (it->second.slot == slot) reseat(it->second, k);
                continue;
            }
            erase_entry(k);
        }
    }
    /// Every record of a slot: its conversation left VRAM, so no slot's record names it any more. True when any
    /// record went.
    bool drop_slot(int slot) {
        bool any = false;
        for (;;) {
            uint32_t id = 0;
            for (const IndexRecord& r : records_)
                if (r.slot == slot) { id = r.id; break; }
            if (id == 0) break;
            drop(id);
            any = true;
        }
        return any;
    }
    void touch(uint32_t record) {
        if (IndexRecord* r = find(record)) touch_rec(*r);
    }

    /// Whether any entry names `key`, whatever its epoch. The capture deduplicates by content with it: a second
    /// conversation over the same prefix finds the state already there and only joins its refs.
    bool holds_key(uint64_t key) const { return by_key_.find(key) != by_key_.end(); }
    /// Whether the entry `key` names is still the one `epoch` named. False once it is gone, and false once it was
    /// dropped and re-created - which is the case a raw pointer could not see. The bytes themselves stay alive across
    /// a drop through BlockMatch's shared_ptr, so this decides policy and never guards a dangling pointer.
    bool holds(uint64_t key, uint64_t epoch) const {
        const auto it = by_key_.find(key);
        return it != by_key_.end() && it->second.epoch == epoch;
    }

    /// The count cap (and, defensively, the byte budget: put() keeps bytes_ within it). The victim is the record with
    /// the lowest lru, ties to the earlier one: the same ordering the checkpoint chains use with their root pin lifted
    /// (include/basalt/program/conv_cache.hpp:38) - an index record has no root worth protecting. Returns how many
    /// records went.
    size_t trim(size_t most) {
        size_t gone = 0;
        while (bytes_ > budget_) {
            const ptrdiff_t v = victim();
            if (v < 0) break;
            drop(records_[(size_t) v].id);
            ++gone;
        }
        while (records_.size() > most) {
            const ptrdiff_t v = victim();
            if (v < 0) break;
            drop(records_[(size_t) v].id);
            ++gone;
        }
        return gone;
    }
    /// Every record idle for `idle_s` or longer. `idle_s` 0 never drops, which is the box's
    /// --conversation-idle-seconds default. Returns whether any went.
    bool trim_idle(std::chrono::steady_clock::time_point now, int idle_s) {
        if (!enabled() || idle_s <= 0) return false;
        bool any = false;
        for (size_t i = 0; i < records_.size();) {
            if (std::chrono::duration<double>(now - records_[i].last_active).count() >= (double) idle_s) {
                const uint32_t id = records_[i].id;
                drop(id);
                any = true;
            } else {
                ++i;
            }
        }
        return any;
    }

    IndexStats stats() const {
        IndexStats s;
        s.records = records_.size();
        s.entries = by_key_.size();
        s.bytes = bytes_;
        s.budget = budget_;
        s.hits = hits_;
        s.refused = refused_;
        s.dropped = dropped_;
        s.stored = stored_;
        s.joined = joined_;
        return s;
    }

private:
    /// A record by id. Ids are not positions: they run from 1 and drop() erases an element out of the middle.
    IndexRecord* find(uint32_t id) {
        const ptrdiff_t p = find_pos(id);
        return p < 0 ? nullptr : &records_[(size_t) p];
    }
    ptrdiff_t find_pos(uint32_t id) const {
        for (size_t i = 0; i < records_.size(); ++i)
            if (records_[i].id == id) return (ptrdiff_t) i;
        return -1;
    }
    static bool holds_record(const IndexRecord& r, uint64_t key) {
        return std::find(r.keys.begin(), r.keys.end(), key) != r.keys.end();
    }
    void touch_rec(IndexRecord& r) {
        r.lru = ++clock_;
        r.last_active = std::chrono::steady_clock::now();
    }
    ptrdiff_t victim() const {
        ptrdiff_t v = -1;
        for (size_t i = 0; i < records_.size(); ++i)
            if (v < 0 || records_[i].lru < records_[(size_t) v].lru) v = (ptrdiff_t) i;
        return v;
    }
    void erase_entry(uint64_t key) {
        const auto it = by_key_.find(key);
        if (it == by_key_.end()) return;
        bytes_ -= it->second.state ? it->second.state->size() : 0;
        by_key_.erase(it);
        ++dropped_;
    }
    /// Points a shared entry whose slot is leaving at a record that still holds it: the most recently used one.
    void reseat(IndexBlock& e, uint64_t key) {
        int slot = -1;
        uint64_t lru = 0;
        for (IndexRecord& r : records_)
            if (holds_record(r, key) && (slot < 0 || r.lru > lru)) { slot = r.slot; lru = r.lru; }
        if (slot >= 0) e.slot = slot;
    }
    /// Gives one key of one record back: its ref, or the entry when it was the last. The record stays.
    void release_key(IndexRecord& r, uint64_t key) {
        const auto k = std::find(r.keys.begin(), r.keys.end(), key);
        if (k == r.keys.end()) return;
        r.keys.erase(k);
        const auto it = by_key_.find(key);
        if (it == by_key_.end()) return;
        if (it->second.refs > 1) {
            --it->second.refs;
            if (it->second.slot == r.slot) reseat(it->second, key);
            return;
        }
        erase_entry(key);
    }
    /// Frees room for a new state: drops the least recently used record other than `keep`, and when only `keep` is
    /// left gives back its oldest key. False when there is nothing left to give.
    bool evict_for(uint32_t keep) {
        ptrdiff_t v = -1;
        for (size_t i = 0; i < records_.size(); ++i) {
            if (records_[i].id == keep) continue;
            if (v < 0 || records_[i].lru < records_[(size_t) v].lru) v = (ptrdiff_t) i;
        }
        if (v >= 0) {
            drop(records_[(size_t) v].id);
            return true;
        }
        IndexRecord* r = find(keep);
        if (r == nullptr || r->keys.empty()) return false;
        const uint64_t oldest = r->keys.front();
        release_key(*r, oldest);
        return true;
    }

    uint64_t budget_ = 0;
    int64_t stride_ = 0;
    uint64_t bytes_ = 0;
    uint64_t epoch_ = 0;
    uint64_t clock_ = 0;
    uint32_t next_id_ = 0;
    // statistics: hits_ counts what best() matched, which stats() reports
    uint64_t hits_ = 0, refused_ = 0, dropped_ = 0;
    // Counted by the capture path (SessionRuntime::block_checkpoint) through note_stored()/note_joined().
    uint64_t stored_ = 0, joined_ = 0;
    std::vector<IndexRecord> records_;
    std::unordered_map<uint64_t, IndexBlock> by_key_;
};

}  // namespace basalt::core
