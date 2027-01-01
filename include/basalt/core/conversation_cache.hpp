// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/conversation_budget.hpp"
#include "basalt/core/conversation_drop.hpp"
#include "basalt/core/conversation_ids.hpp"
#include "basalt/core/conversation_pool.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <set>
#include <mutex>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::core {

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    /// Document snapshots use the ordinary cache budget. Fixed strides are evicted first.
    enum Source : uint8_t { kTurnEnd = 0, kPeriodic = 1, kRoot = 2, kDocument = 3 };
    Source source = kTurnEnd;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// The model's running state, its parts as the model names them.
    CheckpointBytes state_a, state_b, state_c, state_d, state_e;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    /// The turn end where the chain's latest run of exact continuations began (a request that resumed from a
    /// checkpoint, or read from the start): a template that keeps a turn's reasoning while tool calls go on and drops
    /// it once the next user message comes renders that next turn's history the same only up to here.  A slot keeps it
    /// beside its root and latest turn ends.  Not stored by the disk tier.
    bool anchor = false;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const;
    /// Its running state's bytes alone, every card's part: what a copy of the checkpoint shares.
    size_t state_bytes() const;
};

// A shared root alone is not a continuation of the outgoing turn.
bool conversation_keeps_latest_turn(const std::vector<ConversationCheckpoint>& checkpoints, int64_t kept);

// The first `kept` tokens of a prompt, which the chain's conversation holds, reach the chain's anchor
// (ConversationCheckpoint::anchor): the next user turn after a run of tool calls whose reasoning the template has since
// dropped.  It continues that conversation from the anchor, though turn ends past it (the tool calls' own) are not on
// its path.
inline bool conversation_keeps_anchor(const std::vector<ConversationCheckpoint>& checkpoints, int64_t kept) {
    for (const auto& c : checkpoints)
        if (c.anchor && c.source == ConversationCheckpoint::kTurnEnd && (int64_t) c.ids.size() <= kept) return true;
    return false;
}

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
// A sole resident session can lend the beginning of a parked branch.
// Storage is an admitted, reusable host reservation. Bytes at and after
// shared are materialized. A borrower must preserve bytes before writing.
// Such an image uses a distinct model format and never goes to disk.
struct ConversationPrefix {
    ConversationBuffer storage;
    size_t shared = 0;
    bool valid = true;
    bool host_copy = false;   // immutable full host segments, never lent to a device
};

struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    /// A draft layer whose pages may hold another sequence's cells below some cell: the first cell they hold as
    /// written (-1: not known; such an image proves no draft window)
    int64_t held_from = -1;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    std::shared_ptr<ConversationPrefix> prefix;
    // An immutable RAM image may use only the beginning of its owner.
    // Zero uses the whole prefix. Charge the entire backing in either case.
    size_t prefix_limit = 0;
    size_t bytes() const;
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    size_t bytes() const;
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                           size_t stages);

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out);

// Non-owning for the duration of a park. The caller keeps any named prefix alive.
// Charge all per-image overhead, even when the same payload is already resident.
struct ConversationCharge {
    size_t bytes;
    const ConversationPrefix* prefix;
    ConversationCharge(size_t n = 0, const ConversationPrefix* p = nullptr)
        : bytes(n), prefix(p && p->host_copy && p->storage.size() <= n ? p : nullptr) {}
    size_t beside(const ConversationPrefix* other) const {
        return prefix && prefix == other ? bytes - prefix->storage.size() : bytes;
    }
};

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    uint64_t adapter = 0;   ///< what the state was read with (basalt::adapter::Adapter::id)
    /// an idle batch slot's conversation moved out of VRAM (ConversationCache::put_slot): counted against the global
    /// budget like every other park, but kept past the budgeted-park count limit while the budget has room
    bool from_slot = false;
    bool recycle_segments = false; // an untiered park with an interchangeable fresh-capture layout
    uint8_t park_deferrals = 0; // replacements skipped for this untiered image
    // Value-eviction bookkeeping (the RAM tier only): how many requests took it since it first parked, and the
    // monotonic nanoseconds it parked and was last taken (0: never stamped)
    uint64_t hits = 0, parked_at = 0, last_hit = 0;
    uint64_t loan = 0;   ///< names the image to the sessions restored from it while it stays parked (0: never lent)
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;

    const ConversationPrefix* host_prefix() const {
        return stage_images.empty() && kv.size() == 1 && kv[0].prefix && kv[0].prefix->host_copy
            ? kv[0].prefix.get() : nullptr;
    }
    ConversationCharge charge() const { return {bytes(), from_slot ? nullptr : host_prefix()}; }

    size_t bytes() const;
};

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !conversation_ids_equal(c.ids.data(), n, prompt.data())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
}

// The returning request must still follow the shared turn, not just the shared system prompt.
bool untiered_shares_turn(const std::vector<ConversationCheckpoint>& outgoing,
                          const std::vector<ConversationCheckpoint>& incoming,
                          const std::vector<int32_t>& prompt, const std::vector<ConversationImageKey>& images,
                          int64_t restored);

/// Value-eviction score shared by the RAM and disk tiers: expected prefill tokens saved per MiB kept, damped by idle
/// time in hours.
inline double conversation_eviction_score(size_t tokens, uint64_t bytes, uint64_t hits, double idle_hours) {
    const double h = idle_hours > 0.0 ? idle_hours : 0.0;
    const double weight = (1.0 + static_cast<double>(hits)) / (1.0 + h);
    const double mib = (double) bytes / (1024.0 * 1024.0);
    return mib > 0.0 ? weight * (double) tokens / mib : 0.0;
}

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
    };

    ConversationCache(size_t budget, size_t slots, bool value_eviction = false)
        : budget_(budget), slots_(slots), value_eviction_(value_eviction) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    std::shared_ptr<std::atomic<size_t>> prefault_counter();
    size_t prefault_bytes() const;
    size_t prefault_room() const;
    size_t size() const { return entries_.size(); }
    /// the idle slots' conversations among them (put_slot) and their bytes
    size_t slot_size() const { return slot_count_; }
    size_t slot_bytes() const { return slot_bytes_; }
    /// What dropping every parked conversation, idle slots' included, takes off the budget.  Retained K/V is excluded,
    /// and so is what reserve_return keeps.
    size_t evictable_bytes() const { return bytes_ - kept_bytes(); }
    /// The RAM it gives back: a running state counts once, and not at all while something else holds it too (a park
    /// that reserve_return keeps, for one) or its block is one the checkpoint pool keeps.
    size_t reclaimable_bytes() const;
    size_t evictions() const { return evictions_; }
    /// Called with each park destroyed for room, before its memory goes; one handed to the disk tier is not dropped.
    void on_drop(std::function<void(const SavedConversation&, ConversationDrop)> note) { drop_note_ = std::move(note); }
    size_t dropped() const { return dropped_; }   // of the evictions: those destroyed on the spot, not handed down
    /// Accounted bytes of destroyed parks and retained buffers since the last call, excluding recycled segments
    /// and images moved to the disk tier. A nonzero figure tells the serve path to release its free heap.
    size_t take_freed() { const size_t f = freed_; freed_ = 0; return f; }
    ConversationSegmentPool& segment_pool() { return segment_pool_; }
    const ConversationSegmentPool& segment_pool() const { return segment_pool_; }
    bool has_recyclable_slot() const;
    // Full 16 MiB segments drop_untiered_park() will recycle from the sole parked untiered image.
    size_t recyclable_slot_segments() const;
    // Segments the untiered prefault pool still needs beyond the recyclable segments already held by the parked slot.
    size_t untiered_prefault_target(size_t full_segments) const;
    // A replacement capture can supplement its prefaulted pool up to the same limit.
    void recycle_slot(SavedConversation&& image, size_t limit, bool replace_pool = true);
    /// Record reuse for the value policy. Out-of-range indices are ignored.
    void note_hit(size_t index);

    /// A parked conversation is the engine's one large host region that nothing else pins: the expert arena and the
    /// checkpoint pool are page-locked, the parked K/V is not, so the OS writes it to swap and a restore pays for
    /// that back in major faults - a GiB a second of them on a box with a full RAM tier.  `rl` locks a parked
    /// image's K/V pages for as long as the image stays parked, and `cap` (or `cap_of`, read again for every park)
    /// is the most bytes held locked at once: the tier's own size is the ceiling, since `budget_` already promises
    /// no more can be parked, and what the machine has to spare can only lower it.  Without a hook nothing is
    /// locked, and a range the OS refuses stays ordinary memory, so a box that cannot afford the lock behaves as it
    /// did.  A ceiling fixed at construction is fixed at the machine's most crowded instant - an engine starting
    /// beside the one it replaces - so a served cache wants `cap_of`, not a number.
    void set_lock(const HostRangeLock* rl, size_t cap) { cap_of_ = [cap] { return cap; }; range_lock_ = rl; }
    /// The same with a callable ceiling, so a numeric `cap` and a lambda pick the right one without a cast.
    template <class CapOf, class = std::enable_if_t<std::is_invocable_r_v<size_t, CapOf>>>
    void set_lock(const HostRangeLock* rl, CapOf&& cap_of) { cap_of_ = std::forward<CapOf>(cap_of); range_lock_ = rl; }
    /// `set_lock` with the OS page lock and the ceiling every serving cache wants, read at each park: the tier's own
    /// size, less whatever `platform::ram_budget()` will not spare right now.  Both places that build a cache for a
    /// served model call this, so the policy is in one spot.  Nothing happens unless the cache is enabled.
    void enable_default_lock();
    /// The bytes of parked K/V page-locked now.
    size_t locked_bytes() const { return locked_; }
    /// Bytes parks have asked to page-lock and not got since startup: the lock cap's leftover or the OS's refusal.
    /// The image parks either way, only slower to bring back; without this count the difference is invisible.
    size_t lock_skipped_bytes() const { return skipped_; }

    // Retain restored K/V (including later split stages) for this session without evicting parked conversations.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, const void* owner = nullptr);
    // Also limits what `owner` still shares with the parked image it was restored from (lend).
    void limit_reuse(int64_t first_dirty, const void* owner = nullptr);
    /// `owner` was restored from `image`, which goes back to the cache for other requests: until limit_reuse says
    /// otherwise, the session's cells and the image's K/V are the same bytes.
    void lend(SavedConversation& image, const void* owner);
    /// The outgoing conversation of `owner` replaces the image it was restored from: retain that image's K/V for the
    /// capture instead of dropping it, so only the new cells are copied. False: nothing lent to `owner` is parked, or the
    /// image may still serve another conversation.
    bool reclaim_loan(const void* owner, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                      const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter);
    // Buffers retained for another session are dropped, never passed to this session's capture.
    void drop_reuse_unless(const void* owner);
    ConversationKvReuse take_reuse(const void* owner = nullptr);
    const ConversationKvReuse* peek_reuse(const void* owner) const;
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const;

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, uint64_t adapter) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.adapter != adapter) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    /// Index of a budgeted park that can restore the outgoing conversation and its checkpoints.
    /// A longer image needs a checkpoint at the exact live boundary; matching a slice of its tokens is not enough.
    std::optional<size_t> covers_park(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                     const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter) const;

    /// Re-park the image found by covers_park without copying its payload or losing its hits.
    size_t refresh_park(size_t index, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                        const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter);

    /// Each parked conversation read with `adapter`: its live tokens, the model's own pieces, and its pictures.
    /// A prompt that spells a reply in other pieces is respelled against these before `best` matches it by
    /// ids (Request::respell_prompt); the references hold until the cache next changes.
    template <class F>
    void each_live(uint64_t adapter, F&& f) const {
        for (const auto& e : entries_)
            if (e.adapter == adapter && !e.live.ids.empty()) f(e.live.ids, e.live.imgs);
    }

    /// Each checkpoint of the conversations each_live gives, for a prompt that leaves one before its live end; the
    /// references hold as long.  A merged chain is not ordered by depth, so all of them are given.
    template <class F>
    void each_checkpoint(uint64_t adapter, F&& f) const {
        for (const auto& e : entries_)
            if (e.adapter == adapter)
                for (auto c = e.checkpoints.rbegin(); c != e.checkpoints.rend(); ++c)
                    if (!c->ids.empty()) f(c->ids, c->imgs);
    }

    /// True when `m` matches a shallower checkpoint than the entry's deepest (shared start, another conversation).
    bool shares_start_only(const Match& m) const;

    bool keep_after_restore(const Match& m, size_t receivers) const;
    SavedConversation take(size_t index);
    // Returning a loan does not resurrect a superseded turn or evict a displaced branch sharing a shallow root.
    bool put_back(SavedConversation&& image, size_t keep, size_t recycle_limit = 0);

    // Charge a skipped replacement to this image only. Eviction for memory pressure is unconditional.
    template <class Keep>
    bool defer_untiered_park(uint8_t limit, Keep keep) {
        if (enabled() || spill_ || entries_.size() != 1 || slot_count_ != 1) return false;
        auto& image = entries_.front();
        if (!image.from_slot || image.park_deferrals >= limit || !keep(std::as_const(image))) return false;
        ++image.park_deferrals;
        return true;
    }

    // Release the old one-slot park before allocating its replacement.
    bool drop_untiered_park(size_t recycle_limit = 0);

    /// The longest parked conversation `leaves` accepts, out of the cache (an idle slot's or a budgeted one alike);
    /// none when it accepts no entry.
    template<class Fn> std::optional<SavedConversation> take_oldest(Fn leaves) {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (leaves(std::as_const(entries_[i]))) return take(i);
        return std::nullopt;
    }

    /// Whether the budgeted tier could take an image of `incoming` bytes beside `held` at all,
    /// eviction aside.
    bool holds(size_t incoming, size_t held = 0, size_t warm_credit = 0) const;

    /// Whether make_room(incoming, held, warm_credit) can keep optional retained buffers without dropping them.
    bool keeps_reuse(size_t incoming, size_t held = 0, size_t warm_credit = 0) const;

    // Reserve before allocating a snapshot. held (an image still alive after take()) counts against RAM too.
    // Every parked conversation counts toward the budget, idle slots' included: over it, the oldest leaves
    // first across both kinds (the budgeted ones before the slots'), to the tier below when spilling.
    bool make_room(ConversationCharge incoming, ConversationCharge held = {}, size_t warm_credit = 0);

    /// One park's lock figures, independent of locked pages evicted from other images.
    struct LockFigures {
        size_t locked = 0, skipped = 0;
    };

    /// Whether the RAM tier could hold this slot image after evicting other parks. Warm bytes used by the capture
    /// are already counted as part of the image.
    bool can_fit_slot(size_t incoming, size_t warm_credit = 0) const;

    /// Room for an image that was taken at `since` (conversation_monotonic_ns) and may come back. Until end_return(),
    /// put_slot counts its `bytes` and, with `place`, a slot place as held, and nothing parked since then is evicted. A
    /// budgeted put() does not count the reservation: it can take the held room, and one that finds no other room ends
    /// the protection. Without such a put(), the return evicts none of it either, as long as the count limit leaves the
    /// image its place.
    void reserve_return(uint64_t since, size_t bytes, bool place);
    void end_return() { returning_since_ = returning_ = returning_place_ = 0; }

    /// Park an idle slot conversation: up to `keep` slots when disabled, or `max(keep, slots_)` within global `budget_`
    /// when enabled (oldest leaves first, budgeted before slots, to disk when spilling). Returns this park's LockFigures.
    LockFigures put_slot(SavedConversation&& image, size_t keep, size_t recycle_limit = 0);
private:
    LockFigures insert_slot(SavedConversation&& image, size_t keep, size_t recycle_limit);
public:
    /// Shed oldest parked conversations (budgeted before idle slots) until `fits()` holds for physical RAM.
    template <class Fits>
    size_t evict_until_fits(Fits fits) { return evict_until_fits(fits, [] {}); }

    /// Like evict_until_fits(fits), calling drain() after each spill so physical RAM is actually freed.
    template <class Fits, class Drain>
    size_t evict_until_fits(Fits fits, Drain drain) {
        size_t n = 0;
        while (!fits()) {
            if (!evict_oldest(false, ConversationDrop::HostRam) && !evict_oldest(true, ConversationDrop::HostRam)) break;
            ++n;
            if (spill_) drain();
        }
        return n;
    }

    /// With spilling on, what make_room evicts waits in take_spilled() for the tier below (the disk) instead of going.
    void set_spill(bool on) { spill_ = on; }
    std::vector<SavedConversation> take_spilled() { return std::exchange(spilled_, {}); }

    // Drop parked entries whose deepest checkpoint this outgoing conversation holds (earlier turns of the same chat);
    // entries without checkpoints or sharing only a shallower root are kept. keep_newest preserves the re-parked entry.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                           size_t recycle_limit = 0, bool keep_newest = false);
    size_t superseded() const { return superseded_; }

    // Drop every parked conversation and the retained K/V buffers, to give their RAM back; returns their bytes.  With
    // spilling on, the conversations wait in take_spilled() for the tier below, as make_room's evictions do.
    size_t clear();

    bool put(SavedConversation&& image, ConversationCharge held = {});

private:
    bool insert_budgeted(SavedConversation&& image, ConversationCharge held);
    size_t resident(const ConversationPrefix* p) const;
    size_t departing(const SavedConversation& e) const;
    static bool covers(const SavedConversation& image, const std::vector<int32_t>& ids,
                       const std::vector<ConversationImageKey>& images,
                       const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter);
    static bool supersedes(const SavedConversation& older, const std::vector<int32_t>& ids,
                           const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter);
    /// All budgeted and idle-slot parks, plus retained K/V admitted into the remaining space.
    size_t accounted_bytes() const { return bytes_ + reuse_.bytes(); }
    std::shared_ptr<std::atomic<size_t>> prefault_reserved_;
    /// Every K/V range of an image, segment by segment: the buffers a restore copies back into the device.
    template <class Fn>
    void each_kv_range(const SavedConversation& e, bool on, Fn fn) {
        auto layers = [&](const std::vector<ConversationKv>& kv) {
            auto one = [&fn](const ConversationBuffer& b) {
                if (b.empty()) return;
                b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) { fn(p, n); return true; });
            };
            for (const auto& l : kv) {
                // Lock shared storage once, including partial and refused locks.
                if (l.prefix) {
                    const auto* p = l.prefix.get();
                    if (on) {
                        if (++prefix_users_[p] == 1) one(p->storage);
                    } else {
                        auto it = prefix_users_.find(p);
                        if (it != prefix_users_.end() && --it->second == 0) {
                            one(p->storage);
                            prefix_users_.erase(it);
                        }
                    }
                }
                one(l.k); one(l.v); one(l.k_scale); one(l.v_scale); one(l.pooled);
            }
        };
        layers(e.kv);
        for (const auto& stage : e.stage_images) layers(stage.kv);
    }
    /// Page-lock an image's K/V up to `cap_of_()`, or unlock its previously locked ranges. Returns this park's LockFigures.
    LockFigures lock_image(const SavedConversation& e, bool on);
    // A retained set destroyed instead of handed back to a session.
    void drop_reuse() { freed_ += reuse_.bytes(); reuse_ = {}; }
    void drop_image(SavedConversation& gone, size_t recycle_limit, bool replace_pool = true);
    // Remove an entry's accounting and unlock its ranges on any kind of departure.
    void forget(const SavedConversation& e);
    // Evict the oldest (LRU) or lowest-value entry of the requested kind; false if none exists.
    bool evict_oldest(bool from_slot, ConversationDrop cause, size_t recycle_limit = 0);
    /// the value policy's eviction score: expected prefill tokens saved per MiB of RAM kept, damped by idle time
    static double eviction_score(const SavedConversation& e);
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, dropped_ = 0, superseded_ = 0, freed_ = 0;
    size_t slot_bytes_ = 0, slot_count_ = 0;
    uint64_t returning_since_ = 0;                 // reserve_return: what was parked since then stays; 0: nothing is protected
    size_t returning_ = 0, returning_place_ = 0;   // its bytes and its slot place
    bool parked_since(const SavedConversation& e) const { return returning_since_ && e.parked_at >= returning_since_; }
    size_t kept_bytes() const;                     // of the parks that stay until end_return
    const HostRangeLock* range_lock_ = nullptr;   // parks K/V out of the OS's reach while it stays parked
    std::function<size_t()> cap_of_;              // the most bytes held locked at once, read at each park
    size_t locked_ = 0;
    size_t skipped_ = 0;
    std::map<const void*, size_t> locked_ranges_;   // what is locked now, by range start: what to hand back
    std::map<const ConversationPrefix*, size_t> prefix_users_;
    bool value_eviction_ = false;
    std::function<void(const SavedConversation&, ConversationDrop)> drop_note_ = [](const auto&, auto) {};
    std::deque<SavedConversation> entries_; // oldest first; the value policy removes budgeted entries by score
    bool spill_ = false;
    std::vector<SavedConversation> spilled_;
    ConversationSegmentPool segment_pool_;
    ConversationKvReuse reuse_;
    const void* reuse_owner_ = nullptr;
    struct Loan {
        uint64_t image = 0;            // SavedConversation::loan
        int64_t unchanged_tokens = 0;  // the session has rewritten its cells from here on
    };
    std::map<const void*, Loan> loans_;   // by session
    uint64_t last_loan_ = 0;
};

} // namespace basalt::core
