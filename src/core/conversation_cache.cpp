// src/core/conversation_cache.cpp - the conversation cache's bookkeeping (conversation_cache.hpp).
#include "basalt/core/conversation_cache.hpp"

#include <unordered_map>

namespace basalt::core {

size_t ConversationCheckpoint::bytes() const {
    size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
           state_a.capacity() + state_b.capacity() + state_c.capacity() + state_d.capacity() + state_e.capacity() +
           stage_parts.capacity() * sizeof(ConversationCheckpoint);
    for (const auto& part : stage_parts) n += part.bytes();
    return n;
}

size_t ConversationCheckpoint::state_bytes() const {
    size_t n = state_a.size() + state_b.size() + state_c.size() + state_d.size() + state_e.size();
    for (const auto& part : stage_parts) n += part.state_bytes();
    return n;
}

bool conversation_keeps_latest_turn(const std::vector<ConversationCheckpoint>& checkpoints, int64_t kept) {
    int64_t root = 0, turn = 0;
    for (const auto& c : checkpoints) {
        const int64_t pos = (int64_t) c.ids.size();
        if (pos > kept) return false;
        if (c.source == ConversationCheckpoint::kRoot) root = std::max(root, pos);
        if (c.source == ConversationCheckpoint::kTurnEnd) turn = std::max(turn, pos);
    }
    return turn > root;
}

size_t ConversationKv::bytes() const {
    return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
}

size_t ConversationKvReuse::bytes() const {
    size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse);
    for (const auto& layer : kv) n += layer.bytes();
    for (const auto& s : stages) n += s.bytes();
    return n;
}

ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                           size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    for (auto& c : checks) {
        const bool whole = c.stage_parts.size() == stages;
        out.complete.push_back(whole);
        if (!whole) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part = std::move(c.stage_parts[k]);
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.stage_parts.clear();
            out.parts[k].push_back(std::move(part));
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
    }
    checks.clear();
    return out;
}

bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids) return false;
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

size_t SavedConversation::bytes() const {
    size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
               kv.capacity() * sizeof(ConversationKv);
    for (const auto& s : stage_images) n += s.bytes();
    for (const auto& c : checkpoints) n += c.bytes();
    for (const auto& k : kv) n += k.bytes();
    return n;
}

bool untiered_shares_turn(const std::vector<ConversationCheckpoint>& outgoing,
                          const std::vector<ConversationCheckpoint>& incoming,
                          const std::vector<int32_t>& prompt, const std::vector<ConversationImageKey>& images,
                          int64_t restored) {
    int64_t root = 0;
    for (const auto* chain : {&outgoing, &incoming})
        for (const auto& c : *chain)
            if (c.source == ConversationCheckpoint::kRoot) root = std::max(root, (int64_t) c.ids.size());
    for (const auto& c : incoming) {
        const int64_t pos = (int64_t) c.ids.size();
        if (c.source != ConversationCheckpoint::kTurnEnd || pos <= root || pos > restored ||
            !conversation_prefix(c, prompt, images)) continue;
        for (const auto& old : outgoing)
            if (old.source == ConversationCheckpoint::kTurnEnd && old.ids == c.ids && old.imgs == c.imgs) return true;
    }
    return false;
}

std::shared_ptr<std::atomic<size_t>> ConversationCache::prefault_counter() {
    if (!prefault_reserved_) prefault_reserved_ = std::make_shared<std::atomic<size_t>>(0);
    return prefault_reserved_;
}

namespace {
template <class F>
void each_state(const ConversationCheckpoint& c, F&& visit) {
    for (const CheckpointBytes* s : {&c.state_a, &c.state_b, &c.state_c, &c.state_d, &c.state_e})
        if (s->block() != nullptr) visit(*s);
    for (const auto& part : c.stage_parts) each_state(part, visit);
}
template <class F>
void each_state(const SavedConversation& e, F&& visit) {
    each_state(e.live, visit);
    for (const auto& c : e.checkpoints) each_state(c, visit);
    for (const auto& s : e.stage_images) each_state(s, visit);
}
}  // namespace

size_t ConversationCache::reclaimable_bytes() const {
    std::unordered_map<const void*, long> parked;   // a state's block -> its holders among the parks
    size_t n = evictable_bytes();
    for (const auto& e : entries_) {
        if (parked_since(e)) continue;
        each_state(e, [&](const CheckpointBytes& s) {
            const long here = ++parked[s.block()];
            if (here > 1) n -= s.capacity();
        });
    }
    for (const auto& e : entries_) {
        if (parked_since(e)) continue;
        each_state(e, [&](const CheckpointBytes& s) {
            const auto it = parked.find(s.block());
            if (it == parked.end()) return;
            if (s.holders() > it->second || CheckpointPool::is_reserved(s.data())) n -= s.capacity();
            parked.erase(it);
        });
    }
    return n;
}

size_t ConversationCache::prefault_bytes() const {
    return prefault_reserved_ ? prefault_reserved_->load() + segment_pool_.bytes() : 0;
}

size_t ConversationCache::prefault_room() const {
    const size_t held = bytes() + prefault_bytes() + returning_;
    return held < budget_ ? budget_ - held : 0;
}

bool ConversationCache::has_recyclable_slot() const {
    return std::any_of(entries_.begin(), entries_.end(), [](const auto& image) { return image.recycle_segments; });
}

size_t ConversationCache::recyclable_slot_segments() const {
    if (enabled() || spill_ || entries_.size() != 1 || slot_count_ != 1) return 0;
    const auto& image = entries_.front();
    if (!image.from_slot || !image.recycle_segments) return 0;
    size_t n = 0;
    for (const auto& layer : image.kv)
        n += layer.k.full_segments() + layer.v.full_segments() + layer.k_scale.full_segments() +
             layer.v_scale.full_segments() + layer.pooled.full_segments();
    return n;
}

size_t ConversationCache::untiered_prefault_target(size_t full_segments) const {
    const size_t reuse = recyclable_slot_segments();
    return full_segments > reuse ? full_segments - reuse : 0;
}

void ConversationCache::recycle_slot(SavedConversation&& image, size_t limit, bool replace_pool) {
    if (!image.from_slot || !image.recycle_segments || enabled() || spill_) return;
    image.recycle_segments = false;
    if (replace_pool) { freed_ += segment_pool_.bytes(); segment_pool_.clear(false); }
    const size_t before = segment_pool_.bytes();
    if (limit < ConversationBuffer::segment_bytes || before >= limit) return;
    const size_t image_before = image.bytes();
    for (auto& layer : image.kv) {
        segment_pool_.recycle(layer.k, limit);
        segment_pool_.recycle(layer.v, limit);
        segment_pool_.recycle(layer.k_scale, limit);
        segment_pool_.recycle(layer.v_scale, limit);
        segment_pool_.recycle(layer.pooled, limit);
    }
    const size_t removed = image_before - image.bytes();
    freed_ += removed - std::min(removed, segment_pool_.bytes() - before);
}

void ConversationCache::note_hit(size_t index) {
    if (index >= entries_.size()) return;
    entries_[index].hits += 1;
    entries_[index].last_hit = conversation_monotonic_ns();
}

void ConversationCache::drop_oldest_retained() {
    if (retained_.empty()) return;
    const size_t n = retained_.front().bytes;
    retained_bytes_ -= n;
    freed_ += n;
    retained_.pop_front();
}

void ConversationCache::drop_retained_owner(const void* owner) {
    for (auto it = retained_.begin(); it != retained_.end(); ++it) {
        if (it->owner != owner) continue;
        retained_bytes_ -= it->bytes;
        freed_ += it->bytes;
        retained_.erase(it);
        return;
    }
}

void ConversationCache::drop_retained() {
    freed_ += retained_bytes_;
    retained_.clear();
    retained_bytes_ = 0;
}

void ConversationCache::retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                               std::vector<std::vector<ConversationKv>>&& stage_kv, const void* owner) {
    drop_retained_owner(owner);
    ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}};
    for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}});
    const size_t n = candidate.bytes();
    // Retained buffers are admitted into what remains after every park, including idle slots.
    // An oversized candidate fails closed without discarding other sessions' retained buffers.
    const size_t pf = prefault_bytes();
    if (!enabled() || tokens <= 0 || candidate.kv.empty() || bytes_ > budget_ || pf > budget_ - bytes_ ||
        n > budget_ - bytes_ - pf) {
        freed_ += n;
        return;
    }
    const size_t room = budget_ - bytes_ - pf - n;
    while (!retained_.empty() && retained_bytes_ > room) drop_oldest_retained();
    retained_.push_back({owner, std::move(candidate), n});
    retained_bytes_ += n;
}

void ConversationCache::limit_reuse(int64_t first_dirty, const void* owner) {
    if (const auto loan = loans_.find(owner); loan != loans_.end()) {
        loan->second.unchanged_tokens = std::min(loan->second.unchanged_tokens, first_dirty);
        if (loan->second.unchanged_tokens <= 0) loans_.erase(loan);
    }
    for (auto it = retained_.begin(); it != retained_.end(); ++it) {
        if (it->owner != owner) continue;
        it->reuse.unchanged_tokens = std::min(it->reuse.unchanged_tokens, first_dirty);
        for (auto& s : it->reuse.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (it->reuse.unchanged_tokens <= 0) {
            retained_bytes_ -= it->bytes;
            freed_ += it->bytes;
            retained_.erase(it);
        }
        return;
    }
}

void ConversationCache::lend(SavedConversation& image, const void* owner) {
    if (image.kv.empty() || !image.stage_images.empty() || image.swa_sparse) return;
    if (image.loan == 0) image.loan = ++last_loan_;
    loans_[owner] = {image.loan, (int64_t) image.live.ids.size()};
}

bool ConversationCache::reclaim_loan(const void* owner, const std::vector<int32_t>& ids,
                                     const std::vector<ConversationImageKey>& images,
                                     const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                                     const std::string& cache_salt) {
    const auto found = loans_.find(owner);
    if (found == loans_.end()) return false;
    const Loan loan = found->second;
    loans_.erase(found);
    const auto at = std::find_if(entries_.begin(), entries_.end(), [&](const auto& e) { return e.loan == loan.image; });
    // Admission can still refuse the outgoing park. Take only an image drop_superseded would discard anyway.
    if (at == entries_.end() || !supersedes(*at, ids, images, checkpoints, adapter, cache_salt)) return false;
    SavedConversation image = take((size_t) (at - entries_.begin()));
    auto kv = std::move(image.kv);
    image.kv.clear();
    freed_ += image.bytes();   // all but the K/V, which retain() keeps or counts
    retain(std::move(kv), (int64_t) image.live.ids.size(), {}, owner);
    limit_reuse(loan.unchanged_tokens, owner);
    ++superseded_;
    return true;
}

ConversationKvReuse ConversationCache::take_reuse(const void* owner) {
    for (auto it = retained_.begin(); it != retained_.end(); ++it) {
        if (it->owner != owner) continue;
        retained_bytes_ -= it->bytes;
        ConversationKvReuse out = std::move(it->reuse);
        retained_.erase(it);
        return out;
    }
    return {};
}

const ConversationKvReuse* ConversationCache::peek_reuse(const void* owner) const {
    for (const auto& entry : retained_)
        if (entry.owner == owner && !entry.reuse.kv.empty()) return &entry.reuse;
    return nullptr;
}

size_t ConversationCache::retained_dropped_for(size_t incoming, size_t held) const {
    if (!enabled() || held > budget_ || incoming > budget_ - held) return SIZE_MAX;
    const size_t pf = prefault_bytes();
    if (pf > budget_ - held - incoming) return SIZE_MAX;
    const size_t cap = budget_ - held - incoming - pf;
    if (bytes_ > cap) return SIZE_MAX;
    size_t acc = accounted_bytes(), dropped = 0;
    for (const auto& entry : retained_) {
        if (acc <= cap) break;
        acc -= entry.bytes;
        dropped += entry.bytes;
    }
    return dropped;
}

bool ConversationCache::can_fit(size_t incoming, size_t held) const {
    return enabled() && held <= budget_ && incoming <= budget_ - held &&
           entries_.size() - slot_count_ < slots_ && prefault_bytes() <= budget_ - held - incoming &&
           accounted_bytes() <= budget_ - held - incoming - prefault_bytes();
}

std::optional<size_t> ConversationCache::covers_park(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                                    const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                                                    const std::string& cache_salt) const {
    if (ids.empty()) return std::nullopt;
    for (size_t i = entries_.size(); i-- > 0;) {
        const auto& e = entries_[i];
        if (!e.from_slot && covers(e, ids, images, checkpoints, adapter, cache_salt)) return i;
    }
    return std::nullopt;
}

size_t ConversationCache::refresh_park(size_t index, const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                       const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                                       const std::string& cache_salt) {
    const auto at = entries_.begin() + (std::ptrdiff_t) index;
    std::rotate(at, at + 1, entries_.end());
    auto& newest = entries_.back();
    newest.parked_at = newest.last_hit = conversation_monotonic_ns();
    return drop_superseded(ids, images, checkpoints, adapter, /*recycle_limit=*/0, /*keep_newest=*/true, cache_salt);
}

bool ConversationCache::shares_start_only(const Match& m) const {
    if (m.tokens <= 0 || m.live || m.index >= entries_.size()) return false;
    for (const auto& c : entries_[m.index].checkpoints)
        if ((int64_t) c.ids.size() > m.tokens) return true;
    return false;
}

bool ConversationCache::keep_after_restore(const Match& m, size_t receivers) const {
    return m.tokens > 0 && m.index < entries_.size() && (receivers > 1 || shares_start_only(m));
}

SavedConversation ConversationCache::take(size_t index) {
    SavedConversation out = std::move(entries_.at(index));
    entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
    forget(out);
    return out;
}

bool ConversationCache::put_back(SavedConversation&& image, size_t keep, size_t recycle_limit) {
    if (image.swa_sparse) return false;
    for (const auto& newer : entries_)
        if (covers(newer, image.live.ids, image.live.imgs, image.checkpoints, image.adapter, image.cache_salt)) { ++superseded_; return true; }
    if (!image.from_slot) return insert_budgeted(std::move(image), 0);
    const size_t n = image.bytes();
    const bool ok = keep != 0 && can_fit_slot(n);
    (void) insert_slot(std::move(image), keep, recycle_limit);
    return ok;
}

bool ConversationCache::drop_untiered_park(size_t recycle_limit) {
    if (enabled() || spill_ || entries_.size() != 1 || slot_count_ != 1) return false;
    SavedConversation gone = take(0);
    drop_note_(gone, ConversationDrop::Replaced);
    drop_image(gone, recycle_limit, /*replace_pool=*/false);   // its replacement takes the room: the park is gone
    ++evictions_; ++dropped_;
    return true;
}

bool ConversationCache::holds(size_t incoming, size_t held, size_t warm_credit) const {
    return budget_holds(enabled(), budget_, prefault_bytes(), incoming, held, warm_credit);
}

bool ConversationCache::keeps_reuse(size_t incoming, size_t held, size_t warm_credit) const {
    held = budget_room_held(held, warm_credit, prefault_bytes());
    return enabled() && held <= budget_ && incoming <= budget_ - held &&
           accounted_bytes() <= budget_ - held - incoming;
}

bool ConversationCache::make_room(size_t incoming, size_t held, size_t warm_credit) {
    held = budget_room_held(held, warm_credit, prefault_bytes());   // saturates; the budget test below refuses the overflow
    if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
    // Drop oldest optional retained K/V first before evicting parked conversations (same accounted_bytes() currency).
    while (!retained_.empty() && accounted_bytes() > budget_ - held - incoming) drop_oldest_retained();
    while (entries_.size() - slot_count_ >= slots_ || accounted_bytes() > budget_ - held - incoming) {
        const auto cause = accounted_bytes() > budget_ - held - incoming ? ConversationDrop::Budget : ConversationDrop::Count;
        if (evict_oldest(false, cause)) continue;
        if (cause == ConversationDrop::Budget && evict_oldest(true, cause)) continue;
        if (!returning_since_) break;
        returning_since_ = 0;   // only what reserve_return keeps is left: the budget comes first
    }
    return true;
}

bool ConversationCache::can_fit_slot(size_t incoming, size_t warm_credit) const {
    return !enabled() || holds(incoming, returning_ + kept_bytes(), warm_credit);
}

void ConversationCache::reserve_return(uint64_t since, size_t bytes, bool place) {
    returning_since_ = since;
    returning_ = bytes;
    returning_place_ = place;
}

size_t ConversationCache::kept_bytes() const {
    size_t n = 0;
    if (returning_since_)
        for (const auto& e : entries_) n += parked_since(e) ? e.bytes() : 0;
    return n;
}

ConversationCache::LockFigures ConversationCache::put_slot(SavedConversation&& image, size_t keep, size_t recycle_limit) {
    if (image.swa_sparse) return {};
    const size_t limit = keep == 0 ? 0 : (enabled() ? std::max(keep, slots_) : keep);
    if (limit != 0 && !can_fit_slot(image.bytes())) {
        image.from_slot = true;
        if (spill_ && image.cache_salt.empty()) spilled_.push_back(std::move(image));
        return {};
    }
    drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.adapter, recycle_limit, false, image.cache_salt);
    return insert_slot(std::move(image), keep, recycle_limit);
}

ConversationCache::LockFigures ConversationCache::insert_slot(SavedConversation&& image, size_t keep, size_t recycle_limit) {
    if (image.swa_sparse) return {};
    const size_t limit = keep == 0 ? 0 : (enabled() ? std::max(keep, slots_) : keep);
    const size_t n = image.bytes();
    image.from_slot = true;
    if (limit != 0 && !can_fit_slot(n)) {
        if (spill_ && image.cache_salt.empty()) spilled_.push_back(std::move(image));
        return {};
    }
    if (limit == 0) {   // the slot tier is not kept: the idle slots' own conversations leave, the incoming one with them
        while (slot_count_ > 0 && evict_oldest(true, ConversationDrop::Count, recycle_limit)) {}
        if (spill_ && image.cache_salt.empty()) spilled_.push_back(std::move(image));
        return {};
    }
    // Count limit evicts idle slots; global budget drops retained K/V first, then budgeted before slots.
    while (slot_count_ + returning_place_ >= limit && evict_oldest(true, ConversationDrop::Count, recycle_limit)) {}
    const size_t room = enabled() ? budget_ - n - prefault_bytes() - returning_ : 0;
    while (enabled() && !retained_.empty() && accounted_bytes() > room) drop_oldest_retained();
    while (enabled() && accounted_bytes() > room) {
        if (evict_oldest(false, ConversationDrop::Budget, recycle_limit)) continue;
        if (evict_oldest(true, ConversationDrop::Budget, recycle_limit)) continue;
        break;
    }
    image.parked_at = image.last_hit = conversation_monotonic_ns();
    entries_.push_back(std::move(image));
    bytes_ += n;
    slot_bytes_ += n;
    ++slot_count_;
    return lock_image(entries_.back(), true);
}

size_t ConversationCache::drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                          const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                                          size_t recycle_limit, bool keep_newest, const std::string& cache_salt) {
    size_t dropped = 0;
    for (size_t i = 0; i + size_t(keep_newest) < entries_.size();) {
        if (supersedes(entries_[i], ids, images, checkpoints, adapter, cache_salt)) {
            SavedConversation gone = std::move(entries_[i]);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            forget(gone);
            drop_image(gone, recycle_limit);
            ++dropped;
            continue;
        }
        ++i;
    }
    superseded_ += dropped;
    return dropped;
}

size_t ConversationCache::clear() {
    const size_t freed = bytes();
    for (const auto& e : entries_) lock_image(e, false);   // a spilled one lives on in spilled_, unlocked
    if (spill_) {
        for (auto& e : entries_) {
            if (e.cache_salt.empty() && !e.swa_sparse) spilled_.push_back(std::move(e));
            else freed_ += e.bytes();
        }
    } else {
        freed_ += bytes_;
    }
    entries_.clear();
    freed_ += segment_pool_.bytes();
    segment_pool_.clear(false);
    bytes_ = 0;
    slot_bytes_ = 0;
    slot_count_ = 0;
    drop_retained();
    loans_.clear();
    return freed;
}

bool ConversationCache::put(SavedConversation&& image, size_t held) {
    if (image.swa_sparse) return false;
    const size_t n = image.bytes();
    if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
    drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.adapter, 0, false, image.cache_salt);
    return insert_budgeted(std::move(image), held);
}

bool ConversationCache::insert_budgeted(SavedConversation&& image, size_t held) {
    if (image.swa_sparse) return false;
    const size_t n = image.bytes();
    if (!make_room(n, held)) return false;
    image.from_slot = false;
    image.parked_at = image.last_hit = conversation_monotonic_ns();   // a re-park after take() keeps `hits`
    entries_.push_back(std::move(image));
    bytes_ += n;
    lock_image(entries_.back(), true);
    return true;
}

bool ConversationCache::covers(const SavedConversation& image, const std::vector<int32_t>& ids,
                               const std::vector<ConversationImageKey>& images,
                               const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                               const std::string& cache_salt) {
    if (image.adapter != adapter || image.cache_salt != cache_salt || image.swa_sparse || image.live.ids.size() < ids.size()) return false;
    const auto live_key = [&](const ConversationCheckpoint& c) { return c.ids == ids && c.imgs == images; };
    if (!live_key(image.live) && !std::any_of(image.checkpoints.begin(), image.checkpoints.end(), live_key)) return false;
    return std::all_of(checkpoints.begin(), checkpoints.end(), [&](const ConversationCheckpoint& wanted) {
        return std::any_of(image.checkpoints.begin(), image.checkpoints.end(), [&](const ConversationCheckpoint& c) {
            return c.source == wanted.source && c.ids == wanted.ids && c.imgs == wanted.imgs;
        });
    });
}

bool ConversationCache::supersedes(const SavedConversation& older, const std::vector<int32_t>& ids,
                                   const std::vector<ConversationImageKey>& images,
                                   const std::vector<ConversationCheckpoint>& checkpoints, uint64_t adapter,
                                   const std::string& cache_salt) {
    if (older.adapter != adapter || older.cache_salt != cache_salt || older.swa_sparse) return false;
    const ConversationCheckpoint* deepest = nullptr;
    for (const auto& c : older.checkpoints)
        if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
    if (!deepest || deepest->ids.empty()) return false;
    if (deepest->ids == ids && deepest->imgs == images) return true;
    return std::any_of(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
        return c.ids == deepest->ids && c.imgs == deepest->imgs;
    });
}

ConversationCache::LockFigures ConversationCache::lock_image(const SavedConversation& e, bool on) {
    LockFigures img;
    if (range_lock_ == nullptr) return img;
    if (on) {
        const size_t cap = cap_of_ ? cap_of_() : 0;   // what the tier may hold locked, as the machine stands
        bool refused = false;
        each_kv_range(e, [&](const void* p, size_t n) {
            if (refused || locked_ >= cap) { skipped_ += n; img.skipped += n; return; }
            const size_t ask = std::min(n, cap - locked_);
            size_t bytes = range_lock_->lock(p, ask);
            if (bytes != 0) {
                try {
                    locked_ranges_[p] = bytes;
                } catch (const std::bad_alloc&) {
                    range_lock_->unlock(p, bytes);
                    bytes = 0;
                }
            }
            skipped_ += n - bytes;
            img.skipped += n - bytes;
            img.locked += bytes;
            locked_ += bytes;
            // A refusal leaves this range and the remaining ranges of this park pageable.
            refused = bytes == 0;
        });
        return img;
    }
    each_kv_range(e, [&](const void* p, size_t) {
        const auto it = locked_ranges_.find(p);
        if (it == locked_ranges_.end()) return;
        range_lock_->unlock(p, it->second);
        locked_ = locked_ > it->second ? locked_ - it->second : 0;
        locked_ranges_.erase(it);
    });
    return img;
}

void ConversationCache::drop_image(SavedConversation& gone, size_t recycle_limit, bool replace_pool) {
    recycle_slot(std::move(gone), recycle_limit, replace_pool);
    freed_ += gone.bytes();
}

void ConversationCache::forget(const SavedConversation& e) {
    lock_image(e, false);
    const size_t n = e.bytes();
    bytes_ -= n;
    if (e.from_slot) { slot_bytes_ -= n; --slot_count_; }
}

bool ConversationCache::evict_oldest(bool from_slot, ConversationDrop cause, size_t recycle_limit) {
    size_t pick = entries_.size();
    double best = 0;
    if (value_eviction_) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].from_slot != from_slot || parked_since(entries_[i])) continue;
            const double score = eviction_score(entries_[i]);
            if (pick == entries_.size() || score < best) { pick = i; best = score; }
        }
    } else {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].from_slot != from_slot || parked_since(entries_[i])) continue;
            pick = i;
            break;
        }
    }
    if (pick == entries_.size()) return false;
    SavedConversation gone = std::move(entries_[pick]);
    entries_.erase(entries_.begin() + (std::ptrdiff_t) pick);
    forget(gone);
    if (spill_ && gone.cache_salt.empty() && !gone.swa_sparse) spilled_.push_back(std::move(gone));
    else { drop_note_(gone, cause); drop_image(gone, recycle_limit); ++dropped_; }   // nowhere below: the park is lost, not moved
    ++evictions_;
    return true;
}

double ConversationCache::eviction_score(const SavedConversation& e) {
    const double hours = (double) (conversation_monotonic_ns() - e.last_hit) / 3600e9;
    return conversation_eviction_score(e.live.ids.size(), e.bytes(), e.hits, hours);
}

}  // namespace basalt::core
