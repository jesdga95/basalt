// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <utility>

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
    hist_.clear();
    older_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    cursor_next_ = 0;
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
    if (!extend) reset();
    last_match_ = 0;
    // A synchronized history is a fresh index: the cursor names a position in the history it was found in.
    cursor_next_ = 0;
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
        cursor_next_ = 0;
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

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // The appended token is the source's next token while the generation follows it; one token off and the
        // cursor no longer names a source, so it goes. Compared before push_back: at a lag of one the cursor sits
        // on the token just pushed, not on the source position it left.
        if (cursor_next_ != 0) {
            if (cursor_next_ < hist_.size() && hist_[cursor_next_] == tokens[i]) ++cursor_next_;
            else cursor_next_ = 0;
        }
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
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
    // chance of answering with another occurrence of the same suffix. The source has to still clear min_match_,
    // the same bar the search has: below it the cursor is dropped and the search below decides. propose() does not
    // move the cursor here - serve calls it twice in a round (a launch-skip check, then the draft itself) with no
    // append() between, and a cursor that moved would hand the second call a proposal shifted by the first one's length.
    if (cursor_next_ != 0 && cursor_next_ <= cur) {
        int len = 0;
        while (len < max_match_ && cursor_next_ > (size_t) len &&
               hist_[cursor_next_ - 1 - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) {
            last_match_ = len;
            int k = 0;
            for (size_t q = cursor_next_; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
            return k;
        }
        cursor_next_ = 0;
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
    if (best_len < min_match_) {
        cursor_next_ = 0;
        return 0;
    }
    last_match_ = best_len;
    // The next round reads on from where this proposal starts: append() hands back hist_[best_end + 1] first, so
    // the cursor advances one token per accepted one while the history reproduces the source.
    cursor_next_ = best_end + 1;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out,
                                 size_t* source_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    // A live cursor predicts the continuation of the source it locked onto. Run the same advance append() does -
    // the source may run on into the hypothetical tokens themselves, exactly as it may into the accepted ones -
    // and report the match the next propose() re-verifies backwards at its tail, so a launch-skip check and the
    // draft it stands for cannot report different matches. The bar is the search's own: below min_match_ the
    // cursor is dropped and the search decides, exactly as it does after a real append.
    if (cursor_next_ != 0) {
        size_t pos = cursor_next_;
        bool live = true;
        for (size_t i = 0; i < extra_n; ++i) {
            if (pos < base_n + i && at(pos) == extra[i]) ++pos;
            else { live = false; break; }
        }
        if (live && pos <= cur) {
            int len = 0;
            while (len < max_match_ && pos > (size_t) len &&
                   at(pos - 1 - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len >= min_match_) {
                if (match_out) *match_out = len;
                if (source_out) *source_out = pos;
                int k = 0;
                for (size_t q = pos; q <= cur && k < max_k; ++q) out[k++] = at(q);
                return k;
            }
        }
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
    if (source_out) *source_out = best_end + 1;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

// Look for a repeated layout in committed output. At least half the positions must be identical in
// three successive blocks. Others can repeat over a longer cycle, advance in equal
// steps or follow a list in the prompt. Stop at the first unknown piece.
int SuffixDrafter::propose_series(size_t generated, int cap, int32_t* out,
                                  const std::function<std::string_view(int32_t)>& bytes,
                                  const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers, int* two_out) const {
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
        if (k < LONG_ORDER) continue;
        if (two_out != nullptr) *two_out = 2 * stride;
        return k;
    }
    return 0;
}

int SuffixDrafter::propose_list(size_t generated, int cap, int32_t* out, const int32_t* drafts, int count, int window,
                                const std::function<std::string_view(int32_t)>& bytes,
                                const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers) const {
    if (cap < LONG_ORDER) return 0;
    // propose() knows better where the last two rows are copied from before the reply and went on differently there, or for
    // longer. One row proves no copy: a reply that leaves out or edits rows of its prompt matches one at a time. Nor does a
    // place the drafts contradict, nor one of several with these rows where another goes on as the proposal does.
    std::vector<int32_t> there((size_t) cap);
    size_t source = 0;
    const int known = propose_after(nullptr, 0, cap, there.data(), nullptr, &source);
    const size_t end = hist_.size(), begin = end - std::min(generated, end);
    const bool quotes = known > 0 && source < begin && (count <= 0 || there[0] == drafts[0]);
    const auto copies = [&](int k, std::ptrdiff_t two) {
        if (!quotes || (k >= known && std::equal(there.begin(), there.begin() + known, out))) return false;
        const std::ptrdiff_t back = (std::ptrdiff_t) source;
        constexpr std::ptrdiff_t reach = 4096;   // bound the search independently of context length: past it the lookup drafts
        if (back < two) return false;
        // read from the end: rows of one token repeated nearly match at every start
        const auto rows_end = [&](auto p) { return std::equal(hist_.rbegin(), hist_.rbegin() + two, std::make_reverse_iterator(p)); };
        const auto at = hist_.begin() + back;
        if (!rows_end(at)) return false;
        const int both = std::min(k, known), same = (int) (std::mismatch(out, out + both, there.begin()).first - out);
        if (same == both) return true;
        const auto to = at + std::min((std::ptrdiff_t) begin - back, reach);
        for (auto p = at - std::min(back, reach) + two; to - p > same; ++p)
            if (rows_end(p) && std::equal(out, out + same + 1, p)) return false;
        return true;
    };
    const auto stands = [&](int k, int two) {
        if (k <= 0 || (count > 0 && out[0] != drafts[0]) || (k < window && std::equal(out, out + k, drafts))) return false;
        return !copies(k, two);
    };
    int two = 0;
    int k = propose_rows(generated, cap, out, bytes, piece, &two);
    if (!stands(k, two)) k = 0;
    if (k == cap) return k;
    std::vector<int32_t> rows(out, out + k);
    const int m = propose_series(generated, cap, out, bytes, piece, prompt_numbers, &two);
    if (m > k && stands(m, two)) return m;
    std::copy(rows.begin(), rows.end(), out);
    return k;
}

int SuffixDrafter::propose_rows(size_t generated, int cap, int32_t* out,
                                const std::function<std::string_view(int32_t)>& bytes,
                                const std::function<int32_t(std::string_view)>& piece, int* two_out) const {
    constexpr size_t most_tokens = 4096;   // bound the search independently of context length
    constexpr int max_stride = 512, max_cycle = 8, max_run = 256;
    constexpr int most_digits = 18;   // a wider number is read past, never continued
    constexpr int64_t max_sum = 8'000'000'000'000'000'000;   // with a value of that many digits still an int64_t
    const size_t span = std::min({generated, hist_.size(), most_tokens});
    if (cap < LONG_ORDER || span < 3 * LONG_ORDER || piece("10") >= 0) return 0;
    int32_t digit_id[10];
    for (int d = 0; d < 10; ++d) {
        const char c = (char) ('0' + d);
        if ((digit_id[d] = piece({&c, 1})) < 0) return 0;
    }
    const auto [lo, hi] = std::minmax_element(digit_id, digit_id + 10);
    const int32_t first = *lo, last = *hi;
    auto digit = [&](int32_t id) {
        if (id < first || id > last) return -1;
        for (int d = 0; d < 10; ++d) if (digit_id[d] == id) return d;
        return -1;
    };
    // The reply as items: a token, or a whole number however many digits it has, so that a row keeps its length when a
    // counter gains one. Leading zeros count into the width a number is written with.
    struct Item { int32_t id; int32_t width; int64_t value; bool padded; };
    constexpr int32_t kNumber = -1;
    std::vector<Item> items;
    items.reserve(span);
    for (size_t i = hist_.size() - span; i < hist_.size();) {
        int d = digit(hist_[i]);
        if (hist_[i] < 0) return 0;
        if (d < 0) { items.push_back({hist_[i++], 0, 0, false}); continue; }
        Item number{kNumber, 0, 0, d == 0};
        for (; d >= 0; d = ++i < hist_.size() ? digit(hist_[i]) : -1) {
            if (++number.width <= most_digits) number.value = 10 * number.value + d;
        }
        number.padded &= number.width > 1;
        items.push_back(number);
    }
    // The search may have begun inside a number, and the tail may end inside one: that one is matched as a prefix.
    const Item tail = items.back();
    if (tail.id == kNumber) items.pop_back();
    const int n = (int) items.size();
    const Item* end = items.data() + n;
    auto alike = [](const Item& a, const Item& b) { return a.id == b.id; };
    auto same = [](const Item& a, const Item& b) {
        return a.id == b.id && a.value == b.value && a.width == b.width && a.width <= most_digits;
    };
    // The rows back to where a column last left its course, and to the time before; 0 for a time that is not found.
    auto turns = [&](const Item* col, int stride, int seen, auto&& stays) {
        int turn = 0, earlier = 0;
        for (int r = 1; r < std::min(seen, max_run) && earlier == 0; ++r)
            if (!stays(col[-(r - 1) * stride], col[-r * stride])) (turn == 0 ? turn : earlier) = r;
        return std::pair{turn, earlier};
    };
    const int32_t dot = piece("."), comma = piece(",");
    // 1,900 and 0.9 are two numbers here. What follows them when the second gains or loses a digit depends on what the
    // separator means, so a proposal ends there.
    auto fraction = [&](const Item* a) {
        return a - items.data() >= 2 && a[-2].id == kNumber && a[-1].id >= 0 && (a[-1].id == dot || a[-1].id == comma);
    };
    // The shortest row that says enough decides. Among all its multiples some would find three numbers in equal steps by
    // chance.
    for (int stride = 2; stride <= std::min(n / 2, max_stride); ++stride) {
        int odd = 0;
        for (int i = 1; i <= std::min(stride, 4); ++i) odd += !alike(end[-i], end[-i - stride]);
        if (odd > 1) continue;
        for (int i = 5; i <= stride && odd <= stride / 3; ++i) odd += !alike(end[-i], end[-i - stride]);
        if (odd > std::max(1, stride / 3)) continue;
        // Two rows are evidence for a cell that repeats only where all of a long one agrees. A counter always needs three.
        const bool twice = odd == 0 && stride >= 2 * LONG_ORDER;
        int k = 0;
        for (int j = 0; k < cap; ++j) {
            const Item* col = end - stride + j % stride;
            const int ahead = 1 + j / stride, seen = (int) (col - items.data()) / stride + 1;
            // How many rows back the column repeats itself. A cycle shows itself twice and in four rows at least: a column
            // of few values in no order looks like one sooner.
            int c = 0;
            for (int m = 1; m <= max_cycle && c == 0; ++m) {
                const int count = m > 1 ? m + std::max(m, 4) : twice ? std::min(3, seen) : 3;
                if (count > seen || count < 2) break;
                int i = m;
                while (i < count && same(col[-i * stride], col[(m - i) * stride])) ++i;
                if (i == count) c = m;
            }
            // The same three times in a row says little in a column that changed shortly before.
            for (int i = 3; c == 1 && i < std::min(seen, 9); ++i) if (!same(col[-i * stride], *col)) c = -1;
            if (c < 0) break;
            // A value that stood for a run of rows before this one ends where that run did.
            if (c == 1) {
                const auto [turn, earlier] = turns(col, stride, seen, same);
                if (earlier > 0 && turn <= earlier - turn && turn + ahead > earlier - turn) break;
            }
            int64_t value = -1;
            int width = 1;
            bool counted = false;
            if (c > 0) {
                const Item& from = col[((ahead - 1) % c + 1 - c) * stride];
                if (from.id != kNumber) {
                    if ((j == 0 && tail.id == kNumber) || bytes(from.id).empty()) break;
                    out[k++] = from.id;
                    continue;
                }
                value = from.value;
                width = from.width;
            } else {
                if (col->id != kNumber) break;
                // equal steps over the last three rows, and in at least half of the last eight: small numbers in no
                // order take three equal steps by chance
                int steps = 0, equal = 0;
                int64_t step = 0;
                for (const Item* a = col; steps < std::min(seen - 1, 8); a -= stride, ++steps) {
                    if (a->id != kNumber || a[-stride].id != kNumber || a->width > most_digits || a[-stride].width > most_digits) break;
                    const int64_t d = a->value - a[-stride].value;
                    if (steps == 0) step = d;
                    if (d == step) ++equal;
                    else if (steps < 2) break;
                }
                if (steps < 2 || 2 * equal < steps || std::abs(step) > max_sum / ahead) break;
                // Where the counter began again before, it will after the same number: one such place says that it ends
                // there, a second alike says where it goes on.
                const auto [turn, earlier] = turns(col, stride, seen, [&](const Item& to, const Item& from) {
                    return to.id == kNumber && from.id == kNumber && to.value - from.value == step;
                });
                const int64_t left = turn > 0 ? col[-turn * stride].value - col->value : 0;
                if (turn > 0 && step != 0 && left % step == 0 && left / step >= 0 && ahead > left / step) {
                    const int run = earlier - turn;
                    if (earlier == 0 || !same(col[-turn * stride], col[-earlier * stride]) ||
                        !same(col[(1 - turn) * stride], col[(1 - earlier) * stride])) break;
                    const Item& again = col[((ahead - 1) % run + 1 - run) * stride];
                    value = again.value;
                    width = again.width;
                } else {
                    value = col->value + step * ahead;
                    if (col->padded) width = col->width;
                    counted = true;
                }
            }
            if (value < 0 || width > most_digits) break;
            char digits[most_digits + 2];
            char* p = digits + sizeof digits;
            for (int i = 0; value > 0 || i < width; ++i, value /= 10) *--p = (char) ('0' + value % 10);
            int length = (int) (digits + sizeof digits - p);
            if (counted && length != col->width && fraction(col)) break;
            if (j == 0 && tail.id == kNumber) {   // the digits already written must begin the number
                int64_t begun = 0;
                if (tail.width > length) break;
                for (int i = 0; i < tail.width; ++i) begun = 10 * begun + (p[i] - '0');
                if (begun != tail.value) break;
                p += tail.width;
                length -= tail.width;
            }
            for (int i = 0; i < length && k < cap; ++i) out[k++] = digit_id[p[i] - '0'];
        }
        if (k < LONG_ORDER) continue;
        if (two_out != nullptr) {
            *two_out = 0;
            for (int i = 1; i <= 2 * stride; ++i) *two_out += std::max(end[-i].width, 1);
        }
        return k;
    }
    return 0;
}

}  // namespace basalt::spec
