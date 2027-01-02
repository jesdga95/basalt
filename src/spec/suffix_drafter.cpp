// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, int fill_cap)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)), fill_cap_(std::max(1, fill_cap)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    clear_history(0);
}

void SuffixDrafter::clear_history(size_t next_tokens) {
    // Release on reset or two short histories in a row. One short turn between long ones should not
    // force a full rehash on the next long prompt.
    const bool release = !next_tokens || (next_tokens <= kFirstCap && hist_.size() <= kFirstCap);
    hist_.clear();
    older_.clear();
    if (release && mask_ + 1 > 4 * kFirstCap) {
        std::vector<Slot>(kFirstCap).swap(table_);
        std::vector<Slot>(kFirstCap).swap(long_);
        std::vector<uint32_t>().swap(dirty_);
        std::vector<Older>().swap(older_);
        if (hist_.capacity() > (size_t) 1 << 20) std::vector<int32_t>().swap(hist_);
        mask_ = kFirstCap - 1;
    } else {
        for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
        dirty_.clear();
    }
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    cursor_ = {};
    renames_ = {};
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend) {
    if (!extend) clear_history(n);
    last_match_ = 0;
    // A synchronized history is a fresh index: the cursor names a position in the history it was found in.
    cursor_ = {};
    renames_ = {};
    renames_.prompt = n;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend = is_prefix_of(tokens, n);
    // Keep an ordinary extension cheap. Below capacity, equal histories retain the same positions regardless of table size.
    if ((!extend || hist_.empty()) && prepared != nullptr && n < max_cap_ / 2 &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && max_cap_ == prepared->max_cap_ &&
        fill_cap_ == prepared->fill_cap_ &&
        !prepared->hist_.empty() && prepared->hist_.size() - 1 == n && prepared->hist_.back() == pick &&
        (n == 0 || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        *this = *prepared;
        last_match_ = 0;
        // The copy brings prepared's cursor along, and this drafter's own names the history it is leaving: admission
        // hands out a fresh index with no cursor, and the caller's next propose() searches one out - an append only
        // advances a cursor a search established, it never establishes one.
        cursor_ = {};
        renames_ = {};
        renames_.prompt = n;
        return true;
    }
    sync_prefix(tokens, n, extend);
    append(pick);
    return false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

template <class At> int32_t SuffixDrafter::expect(Cursor& c, const Renames& r, const At& at, size_t end) {
    const size_t stop = std::min(end, r.prompt);   // an old name stands whole in the prompt
    const bool enter = c.rename < 0 && c.next < stop;
    for (int i = 0, longest = 0; enter && i < kRenames; ++i) {
        const Rename& x = r.kept[i];
        if (x.n_from <= longest) continue;   // of old names that start alike, the longest
        int k = 0;
        while (k < x.n_from && c.next + (size_t) k < stop && at(c.next + (size_t) k) == x.from[k]) ++k;
        if (k == x.n_from) {
            c.rename = i;
            longest = k;
        }
    }
    return c.rename < 0 ? at(c.next) : r.kept[c.rename].to[c.written];
}

template <class At> bool SuffixDrafter::follow(Cursor& c, const Renames& r, int32_t token, const At& at, size_t end) {
    if (c.next >= end || expect(c, r, at, end) != token) return false;
    ++c.match;
    if (c.rename < 0) {
        ++c.next;
    } else if (const Rename& x = r.kept[c.rename]; ++c.written == x.n_to) {
        c.next += (size_t) x.n_from;
        c.rename = -1;
        c.written = 0;
    }
    return true;
}

template <class At>
int SuffixDrafter::read(Cursor c, const Renames& r, const At& at, size_t end, int max_k, int32_t* out) {
    int k = 0;
    while (k < max_k && c.next < end) {
        out[k] = expect(c, r, at, end);
        follow(c, r, out[k++], at, end);
    }
    return k;
}

template <class At> void SuffixDrafter::learn_rename(Cursor& c, Renames& r, const At& at, size_t end) {
    // Three tokens of the source standing in the reply again end the break. What lies before them is the rename.
    constexpr int kResync = 3;
    const int n_to = (int) (end - r.reply) - kResync;
    if (n_to < 0) return;
    // The source is read no further than the prompt.
    const int max_from = (int) std::min<int64_t>(kRenameLen, (int64_t) (r.prompt - r.source) - kResync);
    const auto resyncs = [&](int n_from) {
        int k = 0;
        while (k < kResync && at(r.reply + (size_t) (n_to + k)) == at(r.source + (size_t) (n_from + k))) ++k;
        return k == kResync;
    };
    int n_from = 0;
    while (n_from <= max_from && !resyncs(n_from)) ++n_from;
    if (n_from > max_from && n_to < kRenameLen) return;   // not yet
    const size_t source = r.source;
    r.source = 0;
    if (n_from == 0 || n_from > max_from || n_to == 0) return;
    Rename found;
    for (; found.n_from < n_from; ++found.n_from) found.from[found.n_from] = at(source + (size_t) found.n_from);
    for (; found.n_to < n_to; ++found.n_to) found.to[found.n_to] = at(r.reply + (size_t) found.n_to);
    Rename* slot = std::find_if(r.kept, r.kept + kRenames, [&](const Rename& x) {
        return x.n_from == 0 || (x.n_from == n_from && std::equal(x.from, x.from + n_from, found.from));
    });
    if (slot == r.kept + kRenames) {
        slot = &r.kept[r.evict];
        r.evict = (r.evict + 1) % kRenames;
    }
    if (c.rename == (int) (slot - r.kept)) c = {};
    *slot = found;
}

template <class At> void SuffixDrafter::advance(Cursor& c, Renames& r, const At& at, size_t end) {
    // The token at `end` is the source's next token while the generation follows it; one token off and the cursor no
    // longer names a source, so it goes. `end` bounds the source: at a lag of one the cursor sits on the new token
    // itself, not on the source position it left.
    // A rename the reply does not follow is forgotten; where the reply keeps the old name, the copy goes on.
    while (c.next != 0 && !follow(c, r, at(end), at, end)) {
        if (c.rename >= 0) {
            r.kept[c.rename].n_from = 0;
            c.rename = -1;
            if (c.written == 0) continue;
        }
        r.source = c.next < r.prompt ? c.next : 0;
        r.reply = end - (size_t) c.written;
        c = {};
    }
    if (r.source != 0) learn_rename(c, r, at, end + 1);
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    const auto at = [this](size_t q) { return hist_[q]; };
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        advance(cursor_, renames_, at, end);
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        push(find_slot(table_, key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end), true), end);
    }
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    if (s->latest) {
        if (!s->older) {
            older_.emplace_back();
            s->older = (uint32_t) older_.size();
        }
        auto& prev = older_[s->older - 1].pos;
        for (int w = WAYS - 2; w > 0; --w) prev[w] = prev[w - 1];
        prev[0] = s->latest;
    }
    s->latest = (uint32_t) end;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    // Read on from the position the last proposal used while the history still reproduces it: no search, and no
    // chance of answering with another occurrence of the same suffix. propose() does not move the cursor here - serve
    // calls it twice in a round (a launch-skip check, then the draft itself) with no append() between, and a cursor
    // that moved would hand the second call a proposal shifted by the first one's length.
    const auto at = [this](size_t q) { return hist_[q]; };
    if (cursor_.next != 0 && cursor_.next <= cur) {
        last_match_ = std::min(cursor_.match, max_match_);
        return read(cursor_, renames_, at, n, max_k, out);
    }
    // The trigram slot holds only the newest repeats of a common trigram; the long slot keeps the repeats of the last
    // LONG_ORDER tokens, so an older source of a quoted stretch survives there. Longest match wins, the long slot's first.
    const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
                            find_slot(table_, key_at(cur), false)};
    size_t best_end = 0;
    int best_len = 0;
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
        for (int w = 0; w < (prev ? WAYS : 1); ++w) {
            const size_t p = w ? prev[w - 1] : s->latest;
            if (!p) break;
            if (p >= cur) continue;                         // the current suffix itself
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
        }
    }
    cursor_ = {};
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    // The next round reads on from where this proposal starts: append() hands back hist_[best_end + 1] first, so
    // the cursor advances one token per accepted one while the history reproduces the source.
    cursor_.next = best_end + 1;
    cursor_.match = best_len;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    return read(cursor_, renames_, at, n, max_k, out);
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    // A live cursor predicts the continuation of the source it locked onto. Run the same advance append() does -
    // the source may run on into the hypothetical tokens themselves, exactly as it may into the accepted ones -
    // and report the match the next propose() reports, so a launch-skip check and the draft it stands for cannot
    // report different matches. The renames advance with it: one may be forgotten or learned on the way. Once the
    // source breaks, the search decides.
    Cursor look = cursor_;
    Renames renames = renames_;
    for (size_t i = 0; i < extra_n; ++i) advance(look, renames, at, base_n + i);
    if (look.next != 0 && look.next <= cur) {
        if (match_out) *match_out = std::min(look.match, max_match_);
        return read(look, renames, at, tot, max_k, out);
    }
    const uint64_t tri_key = [&] {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }();
    uint64_t lkey = 0;
    if (tot >= (size_t) LONG_ORDER) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        lkey = h | 1ull;
    }
    const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(long_, lkey) : nullptr,
                            find_slot_ro(table_, tri_key)};
    size_t best_end = 0;
    int best_len = 0;
    for (size_t p = cur > 0 ? cur - 1 : 0; p >= base_n && p < cur; --p) {
        int len = 0;
        while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len > best_len) { best_len = len; best_end = p; }
        if (p == 0) break;
    }
    for (const Slot* s : slots) {
        if (s == nullptr) continue;
        const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
        for (int w = 0; w < (prev ? WAYS : 1); ++w) {
            const size_t p = w ? prev[w - 1] : s->latest;
            if (!p) break;
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
    }
    if (best_len < min_match_) return 0;
    if (match_out) *match_out = best_len;
    look = {};
    look.next = best_end + 1;
    return read(look, renames, at, tot, max_k, out);
}

// Look for a repeated layout in committed output. At least half the positions must be identical in
// three successive blocks. Others can repeat over a longer cycle, advance in equal
// steps or follow a list in the prompt. Stop at the first unknown piece.
int SuffixDrafter::propose_series(size_t generated, int cap, int32_t* out,
                                  const std::function<std::string_view(int32_t)>& bytes,
                                  const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers) const {
    constexpr int max_stride = 256;   // bound the search independently of context length
    constexpr int max_cycle = 4;
    const int n = (int) std::min({generated, hist_.size(), (size_t) max_stride * 2 * max_cycle});
    if (n < 3 * LONG_ORDER || cap < LONG_ORDER) return 0;
    const int32_t* end = hist_.data() + hist_.size();
    if (bytes(end[-1]).empty()) return 0;
    auto number = [](std::string_view s, uint32_t& value) {
        if (s.empty() || s.front() < '0' || s.front() > '9' || (s.size() > 1 && s.front() == '0')) return false;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    };
    // Scan the prompt tail at most once per window. Control tokens separate lists.
    auto following = [&](const int32_t* col, int stride) -> int32_t {
        const size_t stop = hist_.size() - generated;
        int32_t x = -1, y = -1, z = -1, next = -1;
        for (size_t i = stop - std::min<size_t>(stop, 2048); i < stop; ++i) {
            const int32_t id = hist_[i];
            const auto s = bytes(id);
            if (s.empty()) { x = y = z = -1; continue; }
            uint32_t value;
            if (!number(s, value)) continue;
            if (x == col[-2 * stride] && y == col[-stride] && z == col[0]) {
                if (next >= 0 && next != id) return -1;
                next = id;
            }
            x = y;
            y = z;
            z = id;
        }
        return next;
    };
    // Some tokenizers split every decimal digit. Advance a fixed-width counter
    // as one number so a carry can change a previously constant column.
    auto digit = [&](int32_t token) {
        const std::string_view s = bytes(token);
        return s.size() == 1 && s[0] >= '0' && s[0] <= '9' ? s[0] - '0' : -1;
    };
    auto digit_run = [&](const int32_t* col, int stride, int k) {
        if (digit(*col) < 0) return 0;
        const int32_t* first = col;
        const int32_t* last = col + 1;
        while (first - 2 * stride > end - n && digit(first[-1]) >= 0) --first;
        while (last < end && digit(*last) >= 0) ++last;
        const int width = (int) (last - first);
        if (width < 2 || width > 9 || last == end || first - 2 * stride == end - n) return 0;
        int value[3] = {};
        for (int row = 0; row < 3; ++row) {
            const int32_t* r = first - row * stride;
            if (digit(r[-1]) >= 0 || digit(r[width]) >= 0) return 0;
            for (int i = 0; i < width; ++i) {
                const int d = digit(r[i]);
                if (d < 0 || (i == 0 && d == 0)) return 0;
                value[row] = 10 * value[row] + d;
            }
        }
        const int64_t step = value[0] - value[1];
        if (step != value[1] - value[2]) return 0;
        const int64_t next = value[0] + step * (1 + k / stride);
        if (next < 0 || next > 999999999) return 0;
        char digits[9];
        const auto r = std::to_chars(digits, digits + sizeof digits, next);
        if (r.ptr - digits != width) return 0;
        const int count = std::min(cap - k, (int) (last - col));
        for (int i = 0; i < count; ++i) {
            const int32_t id = piece({digits + (col - first) + i, 1});
            if (id < 0) return 0;
            out[k + i] = id;
        }
        return count;
    };
    for (int stride = 2; stride <= std::min(n / 3, max_stride); ++stride) {
        int changes = 0;
        for (int i = 1; i <= stride; ++i) {
            if (end[-i] == end[-i - stride] && end[-i] == end[-i - 2 * stride]) continue;
            if (++changes > stride / 2) break;
        }
        if (changes > stride / 2) continue;
        // A new field can shift the entire layout by a token. A run of mismatches at
        // the tail invalidates that stride even while the older blocks still agree.
        if (end[-1] != end[-1 - stride] && end[-2] != end[-2 - stride]) continue;
        int k = 0;
        for (; k < cap; ++k) {
            const int32_t* col = end - stride + k % stride;
            int32_t id = -1;
            const int digits = digit_run(col, stride, k);
            if (digits > 0) {
                k += digits - 1;
                continue;
            }
            // Require two full repetitions of a cycle (three observations for a constant).
            for (int cycle = 1; cycle <= max_cycle; ++cycle) {
                const int count = std::max(3, 2 * cycle);
                if (count * stride > n) break;
                int j = cycle;
                while (j < count && col[-j * stride] == col[(cycle - j) * stride]) ++j;
                if (j == count) {
                    id = col[(k / stride % cycle + 1 - cycle) * stride];
                    break;
                }
            }
            if (id < 0) {
                uint32_t a, b, c;
                if (!number(bytes(col[0]), a) || !number(bytes(col[-stride]), b) || !number(bytes(col[-2 * stride]), c)) break;
                const int64_t step = (int64_t) a - b;
                if (step != (int64_t) b - c) {
                    if (!prompt_numbers || generated >= hist_.size() || k >= stride ||
                        stride < LONG_ORDER || stride - changes < 6) break;
                    prompt_numbers = false;
                    id = following(col, stride);
                } else {
                    const int64_t next = a + step * (1 + k / stride);
                    if (next < 0 || next > UINT32_MAX) break;
                    char digits[10];
                    const auto r = std::to_chars(digits, digits + sizeof digits, (uint32_t) next);
                    id = piece({digits, (size_t) (r.ptr - digits)});
                }
            }
            if (id < 0 || bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= LONG_ORDER) return k;
    }
    return 0;
}

}  // namespace basalt::spec
