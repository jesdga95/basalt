// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "basalt/core/conversation_buffer.hpp"

#include <algorithm>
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
#include <type_traits>
#include <utility>
#include <vector>

namespace basalt::core {

/// Page-locks a block of host memory (and releases it); supplied by the code that owns the GPU runtime, so this header
/// stays free of it.  `pin` returns false when the block cannot be locked: it is then used as ordinary memory.
struct HostPin {
    bool (*pin)(void* p, size_t bytes);
    void (*unpin)(void* p);
};

/// Locks a range of host memory against the OS paging it out, and releases it.  `lock` answers with the bytes it
/// really locked - fewer than asked when the OS refused part of the range, whose rest then stays ordinary memory -
/// and `unlock` gives back what `lock` was handed for the same range.  Supplied by the code that owns the OS call,
/// as `HostPin` is of the GPU runtime's.
struct HostRangeLock {
    size_t (*lock)(const void* p, size_t bytes);
    void (*unlock)(const void* p, size_t bytes);
};

/// The `HostRangeLock` of the OS page lock (`mlock` on Linux, the working-set minimum plus `VirtualLock` on
/// Windows), through the platform helper: a range the OS refuses is ordinary memory, not an error.
extern const HostRangeLock kMlockRange;

/// Byte storage for a checkpoint's running state.  Large blocks go back to a small shared pool instead of the OS and
/// are handed out again without being zeroed: a fresh block of this size costs more in page faults and zero-fill
/// than the device copy into it, and a checkpoint is saved on the request path.  A server reserves the blocks its
/// checkpoints take at their most before its RAM tier is sized, and the pool keeps that many through a RAM shed.
/// Reserved blocks are page-locked when a `HostPin` is given, so the copies between them and the device run at link
/// speed and can be asynchronous; they are handed out first.  A smaller buffer (a short conversation's state) takes the
/// front of the smallest reserved piece that holds it, the rest staying in the pool, and gives it back to be joined
/// with its free neighbours of the same block.
template <class T>
struct PooledAlloc {
    using value_type = T;
    static constexpr size_t kMinBytes = size_t(1) << 20;   // smaller blocks are not worth pooling
    static constexpr size_t kMaxBlocks = 4;                // blocks kept beyond the reserved ones; the rest are freed
    static constexpr size_t kAlign = 4096;                 // large blocks start on a page: a lock covers only them
    PooledAlloc() = default;
    template <class U>
    PooledAlloc(const PooledAlloc<U>&) noexcept {}
    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (bytes >= kMinBytes) {
            Pool& p = pool();
            std::lock_guard<std::mutex> lk(p.mu);
            size_t at = p.blocks.size();   // a locked block of this size first, else any
            for (size_t i = 0; i < p.blocks.size(); ++i) {
                if (p.blocks[i].bytes != bytes) continue;
                if (locked_at(p, p.blocks[i].ptr)) { at = i; break; }
                if (at == p.blocks.size()) at = i;
            }
            if (at == p.blocks.size()) {   // else the smallest reserved piece that holds it, a locked one first
                for (size_t i = 0; i < p.blocks.size(); ++i) {
                    const Block& c = p.blocks[i];
                    if (c.bytes < bytes || !in(p.reserved, c.ptr)) continue;
                    if (at == p.blocks.size()) { at = i; continue; }
                    const Block& o = p.blocks[at];
                    const bool cl = locked_at(p, c.ptr), ol = locked_at(p, o.ptr);
                    if (cl != ol ? cl : c.bytes < o.bytes) at = i;
                }
                if (at < p.blocks.size()) {
                    Block& c = p.blocks[at];
                    T* r = static_cast<T*>(c.ptr);
                    const size_t take = (bytes + kAlign - 1) / kAlign * kAlign;
                    if (c.bytes - take >= kMinBytes) {   // the rest stays a piece of the pool
                        c.ptr = static_cast<uint8_t*>(c.ptr) + take;
                        c.bytes -= take;
                        p.out[r] = take;
                    } else {
                        if (c.bytes != bytes) p.out[r] = c.bytes;
                        p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                    }
                    return r;
                }
            }
            if (at < p.blocks.size()) {
                T* r = static_cast<T*>(p.blocks[at].ptr);
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) at);
                return r;
            }
            return static_cast<T*>(::operator new(bytes, std::align_val_t(kAlign)));
        }
        return static_cast<T*>(::operator new(bytes));
    }
    void deallocate(T* ptr, size_t n) noexcept {
        size_t bytes = n * sizeof(T);
        if (bytes < kMinBytes) {
            ::operator delete(ptr);
            return;
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (auto it = p.out.find(ptr); it != p.out.end()) {   // a piece: its own bytes
            bytes = it->second;
            p.out.erase(it);
        }
        if (const auto* r = in(p.reserved, ptr)) {   // joined with the free pieces beside it in its block
            uint8_t* lo = static_cast<uint8_t*>((void*) ptr);
            uint8_t* hi = lo + bytes;
            for (size_t i = p.blocks.size(); i-- > 0;) {
                uint8_t* b = static_cast<uint8_t*>(p.blocks[i].ptr);
                if (in(p.reserved, b) != r) continue;
                if (b + p.blocks[i].bytes == lo) lo = b;
                else if (b == hi) hi = b + p.blocks[i].bytes;
                else continue;
                p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
            }
            p.blocks.push_back({lo, (size_t) (hi - lo)});
            return;
        }
        size_t kept = 0;   // the blocks kept beyond the reserved ones
        for (const Block& b : p.blocks) kept += in(p.reserved, b.ptr) == nullptr;
        if (kept < kMaxBlocks) {
            p.blocks.push_back({ptr, bytes});
            return;
        }
        drop(p, ptr);
    }
    template <class U>
    void construct(U* p) noexcept { ::new (static_cast<void*>(p)) U; }   // resize leaves new bytes as they are
    template <class U, class... A>
    void construct(U* p, A&&... a) { ::new (static_cast<void*>(p)) U(std::forward<A>(a)...); }
    /// Allocates `count` blocks of `bytes` now, their pages written, for checkpoints to take.  False when they cannot
    /// be allocated (none is kept then).  With `pin`, each block is page-locked before its pages are written; one the
    /// driver refuses stays ordinary memory.
    static bool reserve(size_t bytes, size_t count, const HostPin* pin = nullptr) {
        if (bytes < kMinBytes || count == 0) return true;
        std::vector<std::pair<void*, bool>> got;
        for (size_t i = 0; i < count; ++i) {
            void* b = ::operator new(bytes, std::align_val_t(kAlign), std::nothrow);
            if (b == nullptr) {
                for (auto& x : got) {
                    if (x.second) pin->unpin(x.first);
                    ::operator delete(x.first, std::align_val_t(kAlign));
                }
                return false;
            }
            const bool locked = pin != nullptr && pin->pin(b, bytes);
            std::memset(b, 0, bytes);
            got.emplace_back(b, locked);
        }
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        for (auto& x : got) {
            p.blocks.push_back({x.first, bytes});
            p.reserved.emplace(x.first, bytes);
            if (x.second) {
                p.locked.emplace(x.first, std::make_pair(pin, bytes));
                p.locked_total += bytes;
            }
        }
        return true;
    }
    /// Frees the blocks the pool keeps beyond the reserved ones; returns their bytes.
    static size_t release_pooled() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        size_t n = 0;
        for (size_t i = p.blocks.size(); i-- > 0;) {
            if (in(p.reserved, p.blocks[i].ptr)) continue;
            n += p.blocks[i].bytes;
            drop(p, p.blocks[i].ptr);
            p.blocks.erase(p.blocks.begin() + (std::ptrdiff_t) i);
        }
        return n;
    }
    /// The bytes of the blocks page-locked now, in the pool or held by checkpoints.
    static size_t locked_bytes() {
        Pool& p = pool();
        std::lock_guard<std::mutex> lk(p.mu);
        return p.locked_total;
    }
    template <class U>
    bool operator==(const PooledAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PooledAlloc<U>&) const noexcept { return false; }

private:
    struct Block {
        void* ptr;
        size_t bytes;
    };
    struct Pool {
        std::mutex mu;
        std::vector<Block> blocks;   // the free ones (reserved blocks and their pieces among them)
        std::map<void*, std::pair<const HostPin*, size_t>> locked;   // every page-locked block, in the pool or out
        size_t locked_total = 0;
        std::map<void*, size_t> reserved;   // the blocks reserved for checkpoints: always kept, never freed
        std::map<void*, size_t> out;        // pieces handed out, by their bytes, where those differ from what was asked
    };
    /// The entry of `m` (a block start -> its bytes) whose block holds `ptr`, else null.
    template <class V>
    static const std::pair<void* const, V>* in(const std::map<void*, V>& m, const void* ptr) {
        auto it = m.upper_bound(const_cast<void*>(ptr));
        if (it == m.begin()) return nullptr;
        --it;
        const size_t bytes = bytes_of(it->second);
        return static_cast<const uint8_t*>(ptr) < static_cast<const uint8_t*>(it->first) + bytes ? &*it : nullptr;
    }
    static size_t bytes_of(size_t b) { return b; }
    static size_t bytes_of(const std::pair<const HostPin*, size_t>& v) { return v.second; }
    static bool locked_at(const Pool& p, const void* ptr) { return in(p.locked, ptr) != nullptr; }
    static void drop(Pool& p, void* ptr) {
        if (auto it = p.locked.find(ptr); it != p.locked.end()) {
            it->second.first->unpin(ptr);
            p.locked_total -= it->second.second;
            p.locked.erase(it);
        }
        ::operator delete(ptr, std::align_val_t(kAlign));
    }
    static Pool& pool() {
        static Pool* p = new Pool;   // never destroyed: checkpoints may outlive static destruction
        return *p;
    }
};
using CheckpointBytes = std::vector<uint8_t, PooledAlloc<uint8_t>>;

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

struct ConversationCheckpoint {
    /// What took the checkpoint: the end of a prompt, a fixed stride inside a long one, or the end of the system prompt.
    enum Source : uint8_t { kTurnEnd = 0, kPeriodic = 1, kRoot = 2 };
    Source source = kTurnEnd;
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    /// The model's running state, its parts as the model names them.
    CheckpointBytes state_a, state_b, state_c, state_d, state_e;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    size_t bytes() const {
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               state_a.capacity() + state_b.capacity() + state_c.capacity() + state_d.capacity() + state_e.capacity() +
               stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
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

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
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

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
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

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    /// an idle batch slot's conversation moved out of VRAM (ConversationCache::put_slot): outside the byte budget
    bool from_slot = false;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

/// Element-by-element token equality, any token width.  Every caller only asks "equal or not", so this is the shape
/// the bulk path below has to agree with.
template<class Token>
bool conversation_ids_equal_linear(const int32_t* ids, size_t n, const Token* prompt) {
    for (size_t i = 0; i < n; ++i)
        if (!(ids[i] == prompt[i])) return false;
    return true;
}

/// The same answer as `conversation_ids_equal_linear`.  A key is `int32`, and a prompt is `int32` in the serving path,
/// so that case compares in bulk (`memcmp` over the slice); any other token width falls back to the element-wise loop.
template<class Token>
bool conversation_ids_equal(const int32_t* ids, size_t n, const Token* prompt) {
    if constexpr (std::is_same_v<Token, int32_t>) return std::memcmp(ids, prompt, n * sizeof(int32_t)) == 0;
    else return conversation_ids_equal_linear(ids, n, prompt);
}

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

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
    };

    ConversationCache(size_t budget, size_t slots) : budget_(budget), slots_(slots) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    size_t size() const { return entries_.size(); }
    /// the idle slots' conversations among them (put_slot) and their bytes
    size_t slot_size() const { return slot_count_; }
    size_t slot_bytes() const { return slot_bytes_; }
    size_t evictions() const { return evictions_; }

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

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `owner`: the session the buffers were restored into; only that session's own state may be captured with them.
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, const void* owner = nullptr) {
        reuse_ = {};
        reuse_owner_ = owner;
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}});
        if (enabled() && candidate.bytes() <= budget_ - (bytes_ - slot_bytes_)) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    // Buffers retained for another session (a batch slot's, or the one a slot's copy has since overwritten) hold
    // another conversation's K/V: they are dropped, never handed to this session's capture.
    void drop_reuse_unless(const void* owner) {
        if (owner != reuse_owner_) reuse_ = {};
    }
    ConversationKvReuse take_reuse(const void* owner = nullptr) {
        drop_reuse_unless(owner);
        return std::exchange(reuse_, {});
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() - slot_count_ < slots_ && budgeted_bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec) continue;
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
        return best;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        forget(out);
        return out;
    }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    // The idle slots' conversations are outside the budget: they stay.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        if (budgeted_bytes() > budget_ - held - incoming) reuse_ = {};
        while (entries_.size() - slot_count_ >= slots_ || bytes_ - slot_bytes_ > budget_ - held - incoming)
            if (!evict_oldest(false)) break;
        return true;
    }

    /// An idle batch slot's conversation, out of VRAM: kept whatever the byte budget (the caller has admitted its
    /// RAM), at most `keep` of them; the longest parked leaves first (to the tier below when spilling).
    void put_slot(SavedConversation&& image, size_t keep) {
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        while (slot_count_ > 0 && slot_count_ >= keep && evict_oldest(true)) {}
        if (keep == 0) {
            if (spill_) spilled_.push_back(std::move(image));
            return;
        }
        image.from_slot = true;
        const size_t n = image.bytes();
        entries_.push_back(std::move(image));
        bytes_ += n;
        slot_bytes_ += n;
        ++slot_count_;
        lock_image(entries_.back(), true);
    }

    /// The caller's own PHYSICAL-RAM admission of a snapshot `need` it knows
    /// and the cache does not: shed the oldest parked conversations (never the
    /// idle slots' -- those answer to their own keep rule) until the caller's
    /// recheck passes or the park tier is gone; returns how many were shed.
    /// make_room evicts this way for the CONTAINER budget; without this loop
    /// the RAM gate refuses every new session while every old park stays.
    template <class Fits>
    size_t evict_until_fits(Fits fits) { return evict_until_fits(fits, [] {}); }

    /// With spilling on, evict_oldest only MOVES the park into spilled_ (which otherwise
    /// waits for the RAM guard to drain it), so the RAM this gate is short of comes back
    /// only once drain() hands those parks to the tier below; without that the loop can
    /// empty the park tier and free nothing.
    template <class Fits, class Drain>
    size_t evict_until_fits(Fits fits, Drain drain) {
        size_t n = 0;
        while (!fits()) {
            if (!evict_oldest(false)) break;
            ++n;
            if (spill_) drain();
        }
        return n;
    }

    /// With spilling on, what make_room evicts waits in take_spilled() for the tier below (the disk) instead of going.
    void set_spill(bool on) { spill_ = on; }
    std::vector<SavedConversation> take_spilled() { return std::exchange(spilled_, {}); }

    // Drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) {
        auto held = [&](const ConversationCheckpoint& c) {
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            if (e.cvec == cvec && deepest && !deepest->ids.empty() && held(*deepest)) {
                SavedConversation gone = std::move(entries_[i]);
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                forget(gone);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    size_t superseded() const { return superseded_; }

    // Drop every parked conversation and the retained K/V buffers, to give their RAM back; returns their bytes.  With
    // spilling on, the conversations wait in take_spilled() for the tier below, as make_room's evictions do.
    size_t clear() {
        const size_t freed = bytes();
        for (const auto& e : entries_) lock_image(e, false);   // a spilled one lives on in spilled_, unlocked
        if (spill_)
            for (auto& e : entries_) spilled_.push_back(std::move(e));
        entries_.clear();
        bytes_ = 0;
        slot_bytes_ = 0;
        slot_count_ = 0;
        reuse_ = {};
        reuse_owner_ = nullptr;
        return freed;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        if (!make_room(n, held)) return false;
        image.from_slot = false;
        entries_.push_back(std::move(image));
        bytes_ += n;
        lock_image(entries_.back(), true);
        return true;
    }

private:
    size_t budgeted_bytes() const { return bytes_ - slot_bytes_ + reuse_.bytes(); }
    /// Every K/V range of an image, segment by segment: the buffers a restore copies back into the device.
    template <class Fn>
    static void each_kv_range(const SavedConversation& e, Fn fn) {
        auto layers = [&fn](const std::vector<ConversationKv>& kv) {
            auto one = [&fn](const ConversationBuffer& b) {
                if (b.empty()) return;
                b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t) { fn(p, n); return true; });
            };
            for (const auto& l : kv) { one(l.k); one(l.v); one(l.k_scale); one(l.v_scale); one(l.pooled); }
        };
        layers(e.kv);
        for (const auto& stage : e.stage_images) layers(stage.kv);
    }
    /// Page-locks an image's K/V, up to `lock_cap_` in total across the parked set, or releases exactly the bytes
    /// that image had locked.  What the OS refuses, or what the cap leaves no room for, stays ordinary memory: the
    /// image is parked the same either way, only slower to bring back - and releasing it asks for no unlock at all.
    void lock_image(const SavedConversation& e, bool on) {
        if (range_lock_ == nullptr) return;
        if (on) {
            const size_t cap = cap_of_ ? cap_of_() : 0;   // what the tier may hold locked, as the machine stands
            each_kv_range(e, [&](const void* p, size_t n) {
                if (locked_ >= cap) return;
                const size_t ask = std::min(n, cap - locked_);
                const size_t got = range_lock_->lock(p, ask);
                if (got == 0) return;
                locked_ranges_[p] = got;
                locked_ += got;
            });
            return;
        }
        each_kv_range(e, [&](const void* p, size_t) {
            const auto it = locked_ranges_.find(p);
            if (it == locked_ranges_.end()) return;
            range_lock_->unlock(p, it->second);
            locked_ = locked_ > it->second ? locked_ - it->second : 0;
            locked_ranges_.erase(it);
        });
    }
    // the bookkeeping of an entry that has left `entries_`: its lock goes with it, whether the image goes back to a
    // session (take), to the tier below (a spill) or to the allocator (an eviction)
    void forget(const SavedConversation& e) {
        lock_image(e, false);
        const size_t n = e.bytes();
        bytes_ -= n;
        if (e.from_slot) { slot_bytes_ -= n; --slot_count_; }
    }
    // the oldest entry of one kind (an idle slot's or a budgeted one) leaves; false when there is none
    bool evict_oldest(bool from_slot) {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].from_slot != from_slot) continue;
            SavedConversation gone = std::move(entries_[i]);
            entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
            forget(gone);
            if (spill_) spilled_.push_back(std::move(gone));
            ++evictions_;
            return true;
        }
        return false;
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0;
    size_t slot_bytes_ = 0, slot_count_ = 0;
    const HostRangeLock* range_lock_ = nullptr;   // parks K/V out of the OS's reach while it stays parked
    std::function<size_t()> cap_of_;              // the most bytes held locked at once, read at each park
    size_t locked_ = 0;
    std::map<const void*, size_t> locked_ranges_;   // what is locked now, by range start: what to hand back
    std::deque<SavedConversation> entries_; // least recently active first
    bool spill_ = false;
    std::vector<SavedConversation> spilled_;
    ConversationKvReuse reuse_;
    const void* reuse_owner_ = nullptr;
};

} // namespace basalt::core
