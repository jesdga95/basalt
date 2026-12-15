// include/basalt/spec/taiji_reject_ledger.hpp - Per-session online rejection ("pain") override ledger.
//
// Zero-VRAM, strictly per-request isolated open-addressing table that records verifier rejections:
//   (rolling 2-gram / 3-gram context tail, rejected draft token X) -> verifier's true token Y.
// When the same mistake recurs inside the same session (e.g. renaming an identifier across a file
// during refactoring, or a recurring Chinese/code habit mismatch between drafter and main brain),
// the ledger intercepts X before verification and substitutes Y (optionally extending via suffix),
// keeping verification 100% mathematically lossless.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace basalt::spec {

class TaijiRejectLedger {
public:
    static constexpr size_t kCap = 2048;   // power of two, ~48 KiB per session
    static constexpr size_t kMask = kCap - 1;

    struct Entry {
        uint64_t key = 0;        // 0 = empty
        int32_t truth = 0;
        uint16_t hits = 0;       // consecutive confirmations of this exact (ctx, wrong) -> truth
        uint8_t order = 0;       // 2 or 3
        uint8_t _pad = 0;
    };

    TaijiRejectLedger() : slots_(kCap) {}

    void reset() {
        for (uint32_t idx : dirty_) slots_[idx] = Entry{};
        dirty_.clear();
        rejects_seen_ = 0;
        intercepts_ = 0;
    }

    static uint64_t mix64(uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    static uint64_t key2(int32_t t2, int32_t t1, int32_t wrong) {
        uint64_t h = mix64((uint64_t) (uint32_t) t2 * 0x9E3779B97F4A7C15ull ^ (uint64_t) (uint32_t) t1);
        h = mix64(h ^ ((uint64_t) (uint32_t) wrong * 0xBF58476D1CE4E5B9ull) ^ 0x2222222222222222ull);
        return h | 1ull;
    }

    static uint64_t key3(int32_t t3, int32_t t2, int32_t t1, int32_t wrong) {
        uint64_t h = mix64((uint64_t) (uint32_t) t3 * 0x9E3779B97F4A7C15ull ^ (uint64_t) (uint32_t) t2);
        h = mix64(h ^ ((uint64_t) (uint32_t) t1 * 0x94D049BB133111EBull));
        h = mix64(h ^ ((uint64_t) (uint32_t) wrong * 0xBF58476D1CE4E5B9ull) ^ 0x3333333333333333ull);
        return h | 1ull;
    }

    void observe(int32_t t3, int32_t t2, int32_t t1, bool has3, bool has2, int32_t wrong, int32_t truth) {
        if (wrong == truth) return;
        ++rejects_seen_;
        if (has3) record(key3(t3, t2, t1, wrong), truth, 3);
        if (has2) record(key2(t2, t1, wrong), truth, 2);
    }

    bool lookup(int32_t t3, int32_t t2, int32_t t1, bool has3, bool has2, int32_t draft,
                int min_hits3, int min_hits2, int32_t& out_truth) const {
        if (has3) {
            if (const Entry* e = find_ro(key3(t3, t2, t1, draft)); e != nullptr && (int) e->hits >= min_hits3) {
                out_truth = e->truth;
                return true;
            }
        }
        if (has2) {
            if (const Entry* e = find_ro(key2(t2, t1, draft)); e != nullptr && (int) e->hits >= min_hits2) {
                out_truth = e->truth;
                return true;
            }
        }
        return false;
    }

    void note_intercept() { ++intercepts_; }
    int64_t rejects_seen() const { return rejects_seen_; }
    int64_t intercepts() const { return intercepts_; }

private:
    void record(uint64_t k, int32_t truth, uint8_t order) {
        for (size_t i = k & kMask, p = 0; p < 16; i = (i + 1) & kMask, ++p) {
            Entry& e = slots_[i];
            if (e.key == 0) {
                if (dirty_.size() >= kCap / 2) return;   // keep load <= 0.5
                e.key = k;
                e.truth = truth;
                e.hits = 1;
                e.order = order;
                dirty_.push_back((uint32_t) i);
                return;
            }
            if (e.key == k) {
                if (e.truth == truth) {
                    if (e.hits < 1000) ++e.hits;
                } else {
                    // Conflicting truth at the same tail: reset to the latest truth with count 1
                    e.truth = truth;
                    e.hits = 1;
                }
                return;
            }
        }
    }

    const Entry* find_ro(uint64_t k) const {
        for (size_t i = k & kMask, p = 0; p < 16; i = (i + 1) & kMask, ++p) {
            const Entry& e = slots_[i];
            if (e.key == 0) return nullptr;
            if (e.key == k) return &e;
        }
        return nullptr;
    }

    std::vector<Entry> slots_;
    std::vector<uint32_t> dirty_;
    int64_t rejects_seen_ = 0;
    int64_t intercepts_ = 0;
};

}  // namespace basalt::spec
