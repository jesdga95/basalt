// include/basalt/spec/block_draft.hpp - price an already drafted block and remember rejected proposals within one request.
#pragma once

#include "basalt/spec/draft_policy.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::spec {

class BlockDraft {
public:
    // Score both sources in the same units. A neural block is already paid for. A copied continuation after a skipped
    // launch only pays verification. Repeated misses discount the uncertain tail, leaving the first draft's chance alone.
    DraftPolicy::Pick pick(const DraftPolicy& policy, const float* chance, int n, int proposals = 0, int match = 0) const {
        constexpr double row = 0.098;
        constexpr double discount[] = {1.0, 1.0, 0.90, 0.81, 0.729};
        DraftPolicy::Pick best;
        double rate = 1.0;
        double expected = 1.0, joint = 1.0;
        for (int i = 0; i < n; ++i) {
            joint *= policy.chance_rate(chance[i]) * (i == 0 ? 1.0 : discount[misses_]);
            expected += joint;
            const double value = expected / (1.0 + row * (i + 1));
            if (value > rate) {
                best.t = i + 2;
                rate = value;
            }
        }
        if (proposals <= 0) return best;
        const double q = policy.lookup_rate(match);
        const double fixed = n == 0 ? 0.82 : 1.0;
        rate *= 1.03 / fixed;
        expected = joint = 1.0;
        for (int i = 0; i < proposals; ++i) {
            joint *= q;
            expected += joint;
            const double value = expected / (fixed + row * (i + 1));
            if (value > rate) {
                best = {true, i + 2};
                rate = value;
            }
        }
        return best;
    }

    static bool replaces_launch(int match, int proposals, int window, double trust) {
        return window > 1 && match >= 8 && proposals >= std::min(5, window - 1) && trust >= 0.85;
    }

    // 'past' ends before the anchor in win[0]. Only the target can accept a replacement. Drop everything conditioned
    // on the replaced token, and retire the entry on use so a stale correction cannot repeat indefinitely.
    bool rewrite(const std::vector<int32_t>& past, std::vector<int32_t>& win, int& rows, const float* chance) {
        if (!entries_) return false;
        for (int i = 1; i < rows; ++i) {
            // A short repeated prefix can precede several valid continuations. A confident draft keeps its tail.
            if (past.size() + i < 3 || chance[i - 1] >= 0.95f) continue;
            const Key key = key_at(past, win, i);
            Entry& entry = (*entries_)[index(key)];
            if (entry.next < 0 || entry.key != key) continue;
            win[(size_t) i] = entry.next;
            entry.next = -1;
            rows = i + 1;
            return true;
        }
        return false;
    }

    void observe(const std::vector<int32_t>& past, const std::vector<int32_t>& win, int rows, int accepted,
                 int32_t target, bool remember) {
        if (rows < 2) return;
        misses_ = accepted > 0 ? 0 : std::min(4, misses_ + 1);
        const int i = accepted + 1;
        if (!remember || i >= rows || past.size() + i < 3 || target < 0 || target == win[(size_t) i]) return;
        if (!entries_) entries_ = std::make_unique<Table>();
        const Key key = key_at(past, win, i);
        (*entries_)[index(key)] = {key, target};
    }

private:
    using Key = std::array<int32_t, 4>;   // three preceding tokens and the rejected proposal
    struct Entry {
        Key key{};
        int32_t next = -1;
    };
    using Table = std::array<Entry, 1024>;
    std::unique_ptr<Table> entries_;
    int misses_ = 0;

    static Key key_at(const std::vector<int32_t>& past, const std::vector<int32_t>& win, int i) {
        const auto token = [&](int j) { return j < 0 ? past[past.size() - static_cast<size_t>(-j)] : win[(size_t) j]; };
        return {token(i - 3), token(i - 2), token(i - 1), token(i)};
    }

    static size_t index(const Key& key) {
        uint32_t hash = 2166136261u;
        for (int32_t t : key) hash = (hash ^ (uint32_t) t) * 16777619u;
        return hash % std::tuple_size_v<Table>;
    }
};

}  // namespace basalt::spec
