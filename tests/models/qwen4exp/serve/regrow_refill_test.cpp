// tests/models/qwen4exp/serve/regrow_refill_test.cpp - the elastic-KV regrow's refill publishes only copies that landed
// (#2822): a failed queue or sync leaves the host table and the eviction list as they were, the slots stay owed at full
// size, and the retry refills them; a success writes the table and keeps only the entries left out.  Host only: the
// device calls are the fixture's.
#include "models/qwen4exp/serve/regrow_refill.hpp"
#include "models/qwen4exp/decode/verify/peer_coverage.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace basalt::models::qwen4exp::serve;
using Evicted = std::vector<std::pair<int32_t, int32_t>>;
constexpr int32_t kOut = -1;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// the fixture: each evicted slot takes its own expert when free, else the lowest free expert of its four-expert layer;
// slot 7 keeps its entry (a reserve slot), and the device calls fail where the test says
struct Device {
    int fail_queue_at = -1;   // the n-th queue call fails (0-based), -1: none
    bool fail_sync = false;
    int queued = 0;
    std::vector<std::pair<int64_t, int32_t>> copies;
};

bool run(Evicted& ev, std::vector<int32_t>& res, int64_t live, Device& d, RegrowFills& fills, std::string& e) {
    auto choose = [&](int32_t i, int32_t slot, const std::vector<char>& queued) -> int64_t {
        if (slot == 7) return kRefillKeep;
        if (res[(size_t) i] < 0 && !queued[(size_t) i]) return i;
        const int64_t layer = i / 4;
        for (int64_t j = layer * 4; j < layer * 4 + 4; ++j)
            if (res[(size_t) j] < 0 && !queued[(size_t) j]) return j;
        return kRefillDrop;
    };
    auto queue = [&](const RegrowFills& picks, std::string& err) {
        for (const auto& [pick, slot] : picks) {
            if (d.queued++ == d.fail_queue_at) { err = "queue refused"; return false; }
            d.copies.emplace_back(pick, slot);
        }
        return true;
    };
    auto sync = [&](std::string& err) {
        if (d.fail_sync) { err = "sync failed"; return false; }
        return true;
    };
    return regrow_refill(ev, res, live, choose, queue, sync, fills, e);
}

// A partial refill between two KV loans can change which experts are missing without restoring coverage.
void peer_tail_across_two_loans() {
    using basalt::core::verify_detail::refresh_peer_tail;
    std::vector<int32_t> res = {0, 1, 2, 3, 4, 5, kOut, kOut};
    const std::vector<int32_t> peer = {kOut, kOut, kOut, kOut, kOut, kOut, 0, 1};
    Evicted ev;
    bool off = false;
    std::vector<bool> settled;
    auto refresh = [&] {
        check(refresh_peer_tail(res.data(), peer, res.size(), off, [&] {
            settled.push_back(off);
            return true;
        }), "peer refresh succeeds");
    };
    auto lend = [&](int32_t live) {
        for (int32_t i = 0; i < (int32_t) res.size(); ++i) {
            if (res[i] < live) continue;
            ev.emplace_back(i, res[i]);
            res[i] = kOut;
        }
        refresh();
    };
    auto refill = [&](int32_t live, bool fail_sync) {
        Device d;
        d.fail_sync = fail_sync;
        RegrowFills fills;
        std::string err;
        check(run(ev, res, live, d, fills, err) == !fail_sync, "refill follows the copy fence");
        refresh();
    };

    refresh();
    check(!off && settled.empty(), "the peer completes the initial coverage");
    lend(4);
    check(off && res[4] == kOut && res[5] == kOut, "the first loan selects the host");
    refill(5, false);
    check(off && res[4] == 4 && res[5] == kOut, "a partial return stays on the host");
    lend(3);
    check(off && res[3] == kOut && res[4] == kOut, "the second loan takes the refilled slot too");
    refill(6, true);
    check(off && res[5] == kOut && ev.size() == 3, "mapped slots with failed copies do not restore coverage");
    refill(5, false);
    check(off && res[3] == 3 && res[4] == 4 && res[5] == kOut, "one absent expert keeps the host plan");
    refill(6, false);
    check(!off && res[5] == 5 && ev.empty(), "only the final copy restores the device plan");
    check(settled == std::vector<bool>({false, true}), "settle once in each direction under the old plan");
}
}  // namespace

int main() {
    peer_tail_across_two_loans();
    // eight experts in two layers; experts 1, 2 and 5 were evicted from slots 4..6 by a shrink to 4 live slots, and
    // expert 6 from reserve slot 7; slot 9 lies past the regrown cache
    const std::vector<int32_t> res0 = {0, kOut, kOut, 1, 2, kOut, kOut, 3};
    const Evicted ev0 = {{1, 4}, {2, 5}, {5, 6}, {6, 7}, {0, 9}};

    {   // the sync fails after a grow to full size: nothing is published, every entry stays, and the slots are owed
        std::vector<int32_t> res = res0;
        Evicted ev = ev0;
        Device d;
        d.fail_sync = true;
        RegrowFills fills;
        std::string e;
        check(!run(ev, res, 8, d, fills, e), "a failed sync fails the refill");
        check(e == "elastic KV: sync failed", "the sync's error is named");
        check(res == res0, "a failed sync leaves the host table");
        check(ev == ev0, "a failed sync keeps every eviction entry");
        check(fills.empty(), "a failed sync reports no refill");
        check(regrow_refill_due(ev, 8), "the slots stay owed at full size");

        // the retry with the cache at full size refills the same slots
        d.fail_sync = false;
        d.copies.clear();
        e.clear();
        check(run(ev, res, 8, d, fills, e) && e.empty(), "the retry refills");
        check(res[1] == 4 && res[2] == 5 && res[5] == 6 && res[6] == kOut, "the retry publishes the copies that landed");
        check(fills.size() == 3 && d.copies.size() == 3, "three refills, three copies");
        check(ev == Evicted({{6, 7}, {0, 9}}), "the kept entry and the one past the live count stay");
        check(regrow_refill_due(ev, 8) && !regrow_refill_due(ev, 7), "only the kept reserve entry stays below the live count");
    }
    {   // a queue that fails midway: the copies queued before it are not published either
        std::vector<int32_t> res = res0;
        Evicted ev = ev0;
        Device d;
        d.fail_queue_at = 1;
        RegrowFills fills;
        std::string e;
        check(!run(ev, res, 8, d, fills, e), "a failed queue fails the refill");
        check(e == "elastic KV: refilling the cache failed: queue refused", "the queue's error is named");
        check(res == res0 && ev == ev0 && fills.empty(), "a failed queue publishes nothing and keeps every entry");
    }
    {   // a substitute is never picked twice in one pass: experts 2 and 0 came back on their own, so their slots take
        // the layer's free experts, one each, and a third slot of the layer finds none left
        std::vector<int32_t> res = {0, kOut, 2, kOut, 1, 3, kOut, kOut};
        Evicted ev = {{2, 4}, {0, 5}, {0, 6}};
        Device d;
        RegrowFills fills;
        std::string e;
        check(run(ev, res, 8, d, fills, e), "substitutes refill");
        check(res[1] == 4 && res[3] == 5, "each slot takes a different free expert");
        check(fills.size() == 2 && ev.empty(), "the slot with no free expert left drops its entry");
    }
    {   // nothing below the live count: no copy, no sync, the list unchanged
        std::vector<int32_t> res = res0;
        Evicted ev = {{0, 9}};
        Device d;
        d.fail_sync = true;   // never called
        RegrowFills fills;
        std::string e;
        check(run(ev, res, 8, d, fills, e) && fills.empty() && ev == Evicted({{0, 9}}) && !regrow_refill_due(ev, 8),
              "an entry past the live count waits for a grow");
    }
    {   // padding-only tail shrink: mapped_bytes == full_bytes < full_mapped_bytes leaves only the final slot
        // evicted above `live`, so regrow_refill_due() is false while regrow_needed() stays true until the
        // kReadPast tail granule is mapped again and the final slot is refilled.
        constexpr int64_t kFullBytes = 96ll << 20, kFullMapped = 98ll << 20;
        std::vector<int32_t> res = {0, kOut, 2, 3};
        Evicted ev = {{1, 95}};
        check(!regrow_refill_due(ev, 95), "padding-only tail eviction lies above live");
        check(regrow_needed(kFullBytes, kFullMapped, ev, 95), "regrow_needed stays true while padding tail is unmapped");
        check(!regrow_needed(kFullMapped, kFullMapped, ev, 95), "fully mapped with no live owed slot needs no regrow");
        Device d;
        RegrowFills fills;
        std::string e;
        check(regrow_needed(kFullMapped, kFullMapped, ev, 96) && regrow_refill_due(ev, 96),
              "once the padding tail remaps, the final slot is owed");
        check(run(ev, res, 96, d, fills, e) && res[1] == 95 && fills.size() == 1 && ev.empty(),
              "regrow_refill restores the final slot after the padding tail remaps");
        // Even with an empty eviction list, an unmapped tail/padding segment still needs regrow until full_mapped_bytes.
        check(regrow_needed(kFullBytes, kFullMapped, ev, 95),
              "regrow_needed stays true with empty evicted list while mapped_bytes < full_mapped_bytes");
        check(!regrow_needed(kFullMapped, kFullMapped, ev, 96),
              "regrow_needed clears once mapped_bytes reaches full_mapped_bytes with empty evicted list");
    }
    return failures == 0 ? 0 : 1;
}
