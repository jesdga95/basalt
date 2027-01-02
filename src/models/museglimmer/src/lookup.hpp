#pragma once
// Context-lookup speculative drafting (NInfer's lookup_draft design): propose continuations from earlier
// occurrences of the trailing n-gram in the committed sequence. Zero GPU cost; verification still evaluates
// the exact target model so accepted prefixes and bonus tokens stay bit-identical to plain/DFlash2 decode.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace gl {

struct LookupCursor {
    size_t lag = 0;      // distance from seq.size() to the copy source's next token
    size_t matched = 0;  // seq.size() when the copy source last matched
};

constexpr uint32_t kLookupHotNgram = 4;
constexpr size_t kLookupHotWindow = 64;
constexpr size_t kLookupHotSpan = 64;

// Incremental hash index over committed n-grams for long contexts (>= 16k tokens), using 4-token stride
// for n >= 8 so memory and insertion cost stay small while finding the newest occurrence in O(1) average.
class LookupIndex {
public:
    void reset() noexcept {
        heads_.clear();
        previous_.clear();
        ngram_ = 0;
        indexed_ = 0;
        misses_ = 0;
    }

    template <class Matches>
    size_t latest(const std::vector<uint32_t>& seq, size_t n, Matches matches) {
        const size_t count = seq.size() - n;
        const size_t stride = n >= 8 ? 4 : 1;
        if (count < indexed_ || n != ngram_) {
            reset();
            ngram_ = n;
        }
        const size_t groups = (count + stride - 1) / stride;
        if (count >= kMinimum && count <= UINT32_MAX && misses_ == 2 && prepare(groups)) {
            auto bucket = [&](size_t i) -> size_t {
                const uint32_t key =
                    seq[i] * 0x9e3779b1u + seq[i + n - stride] * 0x85ebca77u;
                return (key ^ (key >> 16)) & (kBuckets - 1);
            };
            for (size_t i = previous_.size(); i < groups; ++i) {
                auto& head = heads_[bucket(stride * i + stride - 1)];
                previous_.push_back(head);
                head = (uint32_t) (i + 1);
            }
            indexed_ = count;
            size_t best = count;
            for (size_t d = 0; d < stride; ++d) {
                const uint32_t head = heads_[bucket(count + d)];
                for (uint32_t link = head; link; link = previous_[link - 1]) {
                    const size_t start = stride * (size_t) link - 1 - d;
                    if (start >= count) continue;
                    if (best != count && start <= best) break;
                    if (matches(start, n)) {
                        best = start;
                        break;
                    }
                }
            }
            return best;
        }
        // Reverse scan batched by 8 for short contexts or first two misses before building the index.
        size_t end = count;
        const uint32_t tail_last = seq.back();
        while (end >= 8) {
            unsigned mask = 0;
            for (unsigned j = 0; j < 8; ++j)
                mask |= unsigned(seq[end + n - 2 - j] == tail_last) << j;
            if (mask != 0) {
                for (unsigned j = 0; j < 8; ++j)
                    if ((mask & (1u << j)) && matches(end - 1 - j, n)) return end - 1 - j;
            }
            end -= 8;
        }
        while (end > 0) {
            --end;
            if (matches(end, n)) return end;
        }
        if (count >= kMinimum && misses_ < 2) ++misses_;
        return count;
    }

private:
    static constexpr size_t kMinimum = 16384;
    static constexpr size_t kBuckets = 16384;
    std::vector<uint32_t> heads_, previous_;
    size_t ngram_ = 0, indexed_ = 0;
    unsigned misses_ = 0;

    bool prepare(size_t count) {
        try {
            if (heads_.empty()) heads_.assign(kBuckets, 0);
            if (count > previous_.capacity())
                previous_.reserve(std::max(count + 1024, previous_.capacity() * 2));
            return true;
        } catch (...) {
            reset();
            return false;
        }
    }
};

inline int lookup_draft(const std::vector<uint32_t>& seq, int ngram, int max_drafts,
                        uint32_t* out, LookupCursor& cursor, LookupIndex* index) {
    if (ngram <= 0 || max_drafts <= 0 || !out) return 0;
    const size_t n = (size_t) ngram;
    const size_t size = seq.size();
    if (size <= n) return 0;

    auto matches = [&](size_t start, size_t len) -> bool {
        const uint32_t* tail = seq.data() + (size - len);
        for (size_t j = 0; j < len; ++j)
            if (seq[start + j] != tail[j]) return false;
        return true;
    };
    auto propose = [&](size_t follow) -> int {
        const size_t avail = size - follow;
        const int count = (int) std::min<size_t>(avail, (size_t) max_drafts);
        for (int j = 0; j < count; ++j) out[j] = seq[follow + (size_t) j];
        cursor.lag = size - follow;
        cursor.matched = size;
        return count;
    };

    if (cursor.lag > 0 && cursor.lag < size && cursor.matched <= size) {
        const size_t follow = size - cursor.lag;
        if (follow >= n && matches(follow - n, n)) return propose(follow);
        if (n > kLookupHotNgram && size - cursor.matched <= kLookupHotSpan) {
            const size_t hot = kLookupHotNgram;
            for (size_t d = 0; d <= kLookupHotWindow; ++d) {
                const size_t e_fwd = follow + d;
                if (e_fwd >= hot && e_fwd < size && matches(e_fwd - hot, hot)) return propose(e_fwd);
                if (d > 0 && d <= follow) {
                    const size_t e_bwd = follow - d;
                    if (e_bwd >= hot && matches(e_bwd - hot, hot)) return propose(e_bwd);
                }
            }
        }
    }

    if (index) {
        const size_t start = index->latest(seq, n, matches);
        if (start < size - n) return propose(start + n);
    } else {
        for (size_t start = size - n; start-- > 0;) {
            if (matches(start, n)) return propose(start + n);
        }
    }
    if (cursor.matched > size || size - cursor.matched > kLookupHotSpan) cursor = {};
    return 0;
}

// If a model draft already ended in a copy of committed context (12+ tokens), extend it up to `limit`.
inline int extend_copy(const std::vector<uint32_t>& seq, uint32_t* drafts, int nd, int ngram, int limit) {
    const size_t n = (size_t) std::max(12, ngram);
    if (nd <= 0 || nd >= limit || seq.size() <= n) return nd;
    const size_t model = (size_t) nd;
    const size_t prefix = n > model ? n - model : 0;
    const size_t suffix_len = std::min(n, model);
    for (size_t end = seq.size(); end-- > n;) {
        if (seq[end - 1] != drafts[nd - 1]) continue;
        bool ok = true;
        if (prefix > 0) {
            for (size_t j = 0; j < prefix; ++j)
                if (seq[end - n + j] != seq[seq.size() - prefix + j]) { ok = false; break; }
            if (!ok) continue;
        }
        for (size_t j = 0; j < suffix_len; ++j) {
            if (seq[end - suffix_len + j] != drafts[nd - (int) suffix_len + (int) j]) { ok = false; break; }
        }
        if (!ok) continue;
        const int add = (int) std::min(seq.size() - end, (size_t) (limit - nd));
        for (int j = 0; j < add; ++j) drafts[nd + j] = seq[end + (size_t) j];
        return nd + add;
    }
    return nd;
}

}  // namespace gl
