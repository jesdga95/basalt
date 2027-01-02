// tests/program/loan_moves_test.cpp - a prompt loan's table work: the re-lend split and the routed experts' trades.
// The lend sequence runs on a model of the cache (each slot holds an expert's bytes or a loan's buffers) through the
// same helpers the engine calls: no trade reads a slot of a loan still out, and every table entry names a slot that
// holds its expert.
#include "loan_moves.hpp"

#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

namespace {

uint64_t g_rng = 0;
uint64_t next_u64() {   // splitmix64: the same sequence on every compiler
    uint64_t z = (g_rng += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
int64_t below(int64_t n) { return (int64_t) (next_u64() % (uint64_t) n); }

constexpr int32_t kBuffers = -2;   // a slot that holds the prompt path's buffers, no expert

// The cache: `slot` per expert (negative: none), `bytes` per slot (the expert it holds, or kBuffers).
struct Cache {
    int32_t layers = 0, n = 0;
    std::vector<int32_t> slot, bytes;
    std::vector<float> use;
    std::vector<uint8_t> in_ram;
};

// the lend loop: every entry from `first` on is lent, its slot takes the loan's buffers
std::vector<LentEntry> lend_from(Cache& c, int64_t first) {
    std::vector<LentEntry> lent;
    for (size_t i = 0; i < c.slot.size(); ++i)
        if (c.slot[i] >= first) {
            lent.emplace_back((int32_t) i, c.slot[i]);
            c.bytes[(size_t) c.slot[i]] = kBuffers;
            c.slot[i] = -1;
        }
    return lent;
}

void refill(Cache& c, const std::vector<LentEntry>& lent) {
    for (const auto& [i, s] : lent) {
        c.bytes[(size_t) s] = i;
        c.slot[(size_t) i] = s;
    }
}

// every entry names a slot that holds its expert
bool table_true(const Cache& c) {
    for (size_t i = 0; i < c.slot.size(); ++i)
        if (c.slot[i] >= 0 && c.bytes[(size_t) c.slot[i]] != (int32_t) i) return false;
    return true;
}

struct FakeLoanEvents {
    std::vector<LoanEvent> batches;
    bool error = false;
    int joins = 0;
    size_t queries = 0;

    bool failed() const { return error; }
    LoanEvent query(size_t batch) {
        ++queries;
        if (batch >= batches.size()) return LoanEvent::Pending;
        const LoanEvent status = batches[batch];
        if (status == LoanEvent::Failed) error = true;
        return status;
    }
    void join() {
        ++joins;
        for (LoanEvent& status : batches)
            if (status == LoanEvent::Pending) status = LoanEvent::Landed;
    }
};

struct Outcome {
    bool reads_lent_slot = false;   // a trade copied from a slot of the loan still out
    bool table_ok = true;           // after the trades and the new loan
    bool sides_ok = true;           // every trade from `first` on to below it
    bool refill_ok = true;          // after the new loan's refill
    int64_t trades = 0, from_ram = 0;
};

// A re-lend that does not cover the old loan (from `first1`), with the new loan from `first2`, then its trades and its
// lend, as the engine's lend runs them.  `mask`: the trades see which entries the old loan still holds.
Outcome relend(Cache c, int64_t first1, int64_t first2, bool mask) {
    Outcome o;
    std::vector<LentEntry> lent = lend_from(c, first1);
    const LoanSplit sp = split_loan(lent, first2);
    refill(c, sp.back);
    for (const auto& [i, s] : sp.again) c.slot[(size_t) i] = s;   // back in the table, the slot still the old buffers
    std::vector<uint8_t> out(c.slot.size(), 0), lent_slot(c.bytes.size(), 0);
    for (const auto& [i, s] : sp.again) {
        out[(size_t) i] = 1;
        lent_slot[(size_t) s] = 1;
    }
    for (int32_t l = 0; l < c.layers; ++l) {
        const size_t at = (size_t) l * (size_t) c.n;
        std::vector<RoutedTrade> tr;
        plan_routed_trades(c.use.data() + at, c.slot.data() + at, c.in_ram.data() + at, mask ? out.data() + at : nullptr,
                           c.n, first2, tr);
        for (const RoutedTrade& t : tr) {
            const int32_t hot = (int32_t) at + t.hot, cold = (int32_t) at + t.cold;
            o.sides_ok = o.sides_ok && t.from >= first2 && t.to < first2 && t.to >= 0 && c.slot[(size_t) hot] == t.from &&
                         c.slot[(size_t) cold] == t.to;
            if (t.from_ram) {
                o.sides_ok = o.sides_ok && c.in_ram[(size_t) hot] != 0;
                ++o.from_ram;
            } else if (lent_slot[(size_t) t.from]) {
                o.reads_lent_slot = true;
            }
            c.bytes[(size_t) t.to] = t.from_ram ? hot : c.bytes[(size_t) t.from];
            c.slot[(size_t) hot] = t.to;
            c.slot[(size_t) cold] = t.from;
            ++o.trades;
        }
    }
    const std::vector<LentEntry> lent2 = lend_from(c, first2);
    o.table_ok = table_true(c);
    refill(c, lent2);
    o.refill_ok = table_true(c);
    return o;
}

Cache random_cache(int32_t layers, int32_t n, int32_t slots) {
    Cache c;
    c.layers = layers;
    c.n = n;
    const size_t experts = (size_t) layers * (size_t) n;
    c.slot.assign(experts, -1);
    c.bytes.assign((size_t) slots, -1);
    c.use.assign(experts, 0.0f);
    c.in_ram.assign(experts, 0);
    std::vector<int32_t> order(experts);
    for (size_t i = 0; i < experts; ++i) order[i] = (int32_t) i;
    for (size_t i = experts; i > 1; --i) std::swap(order[i - 1], order[(size_t) below((int64_t) i)]);
    for (int32_t s = 0; s < slots && (size_t) s < experts; ++s) {
        if (below(10) == 0) continue;   // an empty slot
        c.slot[(size_t) order[(size_t) s]] = s;
        c.bytes[(size_t) s] = order[(size_t) s];
    }
    for (size_t i = 0; i < experts; ++i) {
        c.use[i] = below(3) == 0 ? 0.0f : (float) below(1000) / 64.0f;
        c.in_ram[i] = below(8) != 0;
    }
    return c;
}

}  // namespace

int main() {
    // the split: the entries the next loan takes again, and the rest, in their order
    {
        const std::vector<LentEntry> lent = {{3, 90}, {7, 40}, {1, 75}, {9, 60}};
        const LoanSplit s = split_loan(lent, 60);
        CHECK(s.again.size() == 3 && s.back.size() == 1);
        if (s.again.size() == 3) CHECK(s.again[0] == LentEntry(3, 90) && s.again[1] == LentEntry(1, 75) && s.again[2] == LentEntry(9, 60));
        if (s.back.size() == 1) CHECK(s.back[0] == LentEntry(7, 40));
        CHECK(split_loan({}, 10).again.empty() && split_loan({}, 10).back.empty());
    }
    // the pairing: most-routed tail expert with the least-routed RAM-backed one below, while it is routed more
    {
        //                        0     1     2     3     4     5     6     7
        const float use[8] = {5.0f, 0.0f, 9.0f, 1.0f, 2.0f, 0.5f, 3.0f, 4.0f};
        const int32_t slot[8] = {12, 13, 11, 2, 3, 4, 5, -1};
        const uint8_t ram[8] = {1, 1, 1, 1, 1, 0, 1, 1};
        std::vector<RoutedTrade> t;
        CHECK(plan_routed_trades(use, slot, ram, nullptr, 8, 10, t) == 2);   // 0 and 2 (1 is not routed)
        CHECK(t.size() == 2);
        if (t.size() == 2) {   // 2 (9.0) with 3 (1.0), then 0 (5.0) with 4 (2.0); 5 has no RAM copy, 7 no slot
            CHECK(t[0].hot == 2 && t[0].cold == 3 && t[0].from == 11 && t[0].to == 2 && !t[0].from_ram);
            CHECK(t[1].hot == 0 && t[1].cold == 4 && t[1].from == 12 && t[1].to == 3 && !t[1].from_ram);
        }
        // a cold expert routed as much as the hot one stays
        const float flat[3] = {2.0f, 2.0f, 2.0f};
        const int32_t s3[3] = {0, 1, 9};
        const uint8_t r3[3] = {1, 1, 1};
        t.clear();
        CHECK(plan_routed_trades(flat, s3, r3, nullptr, 3, 5, t) == 1 && t.empty());
        // equally routed cold experts: the one in the later slot goes first
        const float ties[3] = {1.0f, 1.0f, 3.0f};
        t.clear();
        CHECK(plan_routed_trades(ties, s3, r3, nullptr, 3, 5, t) == 1 && t.size() == 1);
        if (t.size() == 1) CHECK(t[0].hot == 2 && t[0].cold == 1 && t[0].to == 1);
    }
    // a tail slot a loan still holds: its expert trades from its RAM copy, or not at all without one
    {
        const float use[4] = {8.0f, 6.0f, 1.0f, 0.5f};
        const int32_t slot[4] = {20, 21, 3, 4};
        const uint8_t ram[4] = {1, 0, 1, 1};
        const uint8_t out[4] = {1, 1, 0, 0};
        std::vector<RoutedTrade> t;
        CHECK(plan_routed_trades(use, slot, ram, out, 4, 10, t) == 2);
        CHECK(t.size() == 1);
        if (t.size() == 1) CHECK(t[0].hot == 0 && t[0].cold == 3 && t[0].from == 20 && t[0].to == 4 && t[0].from_ram);
    }
    // the issue's sequence: a part read alone left its loan out, the next part beside decoding slots lends a tail
    // inside it.  The tail's routed experts move below the new loan from RAM; no trade reads the old loan's buffers.
    {
        Cache c;
        c.layers = 1;
        c.n = 8;
        c.slot = {0, 1, 2, 3, 4, 5, 6, 7};
        c.bytes = {0, 1, 2, 3, 4, 5, 6, 7};
        c.use = {0.1f, 0.2f, 0.3f, 0.0f, 0.0f, 5.0f, 6.0f, 7.0f};
        c.in_ram = {1, 1, 1, 1, 1, 1, 1, 1};
        const Outcome fixed = relend(c, 3, 5, true);
        CHECK(!fixed.reads_lent_slot && fixed.table_ok && fixed.sides_ok && fixed.refill_ok);
        CHECK(fixed.trades == 3 && fixed.from_ram == 3);
        const Outcome old = relend(c, 3, 5, false);   // the trades blind to the loan: they copy its buffers
        CHECK(old.reads_lent_slot && !old.table_ok);
    }
    // random tables, both orders of the two loans' starts, across geometries
    {
        int64_t cases = 0, with_ram = 0, old_bad = 0;
        const int32_t geo[3][3] = {{1, 16, 12}, {3, 32, 70}, {4, 64, 200}};
        for (uint64_t seed = 1; seed <= 400; ++seed) {
            g_rng = seed;
            const int32_t* gm = geo[seed % 3];
            const Cache c = random_cache(gm[0], gm[1], gm[2]);
            const int64_t first1 = 1 + below(gm[2] - 1), first2 = 1 + below(gm[2] - 1);
            const Outcome o = relend(c, first1, first2, true);
            CHECK(!o.reads_lent_slot);
            CHECK(o.sides_ok);
            CHECK(o.table_ok);
            CHECK(o.refill_ok);
            ++cases;
            with_ram += o.from_ram > 0;
            const Outcome b = relend(c, first1, first2, false);
            old_bad += b.reads_lent_slot && !b.table_ok;
        }
        CHECK(with_ram > 50);   // the RAM path ran in many cases
        CHECK(old_bad > 50);    // and the old trades broke the table in many
        std::printf("loan_moves_test: %lld random re-lends, %lld moved experts from RAM, %lld broke without the mask\n",
                    (long long) cases, (long long) with_ram, (long long) old_bad);
    }
    // The worker claims a second batch during a window. Only later batches may change
    // order, and their slots must still receive the right expert's bytes.
    {
        const int32_t count = (int32_t) (3 * kLoanReturnBatch + 2);
        std::vector<LentEntry> entries;
        std::vector<uint8_t> weights(count);
        std::vector<const uint8_t*> blobs(count);
        for (int32_t i = 0; i < count; ++i) {
            entries.emplace_back(i, count - i - 1);
            weights[i] = (uint8_t) i;
            blobs[i] = &weights[i];
        }
        LoanReturnState state;
        state.begin(entries, entries.size());
        std::vector<int32_t> residency(count, -1), bytes(count, kBuffers);
        auto fill = [&](int32_t expert, int32_t slot, const uint8_t* blob) {
            CHECK(blob == &weights[expert]);
            CHECK(bytes[slot] == kBuffers);
            bytes[slot] = *blob;
            return true;
        };
        auto upload = [] { return true; };
        CHECK(state.copy_batch(blobs, fill));
        // A server without adaptive usage counts keeps the initial order.
        state.begin_window({});
        state.end_window({});
        CHECK(state.entries == entries);
        FakeLoanEvents partial{{LoanEvent::Landed, LoanEvent::Pending, LoanEvent::Pending, LoanEvent::Pending}};
        CHECK(!state.finish(false, partial, residency, upload));
        std::vector<float> usage(entries.size(), 0.0f);
        usage[count - 3] = 30.0f;   // frequent on an earlier request, unused now
        state.begin_window(usage);
        CHECK(state.copy_batch(blobs, fill));
        usage[1] += 1;
        usage[kLoanReturnBatch + 1] += 1;
        usage[count - 2] += 0.5f;
        usage[count - 1] += 0.5f;
        state.end_window(usage);
        for (size_t i = 0; i < 2 * kLoanReturnBatch; ++i) CHECK(state.entries[i] == entries[i]);
        CHECK(state.entries[2 * kLoanReturnBatch] == entries[count - 2]);
        CHECK(state.entries[2 * kLoanReturnBatch + 1] == entries[count - 1]);
        CHECK(state.entries[2 * kLoanReturnBatch + 2] == entries[2 * kLoanReturnBatch]);
        CHECK(state.reserves(count - 1) && residency.back() == -1);
        // A later window takes precedence. Ties keep the earlier window's order.
        state.begin_window(usage);
        usage[count - 1] += 1;
        state.end_window(usage);
        CHECK(state.entries[2 * kLoanReturnBatch] == entries[count - 1]);
        CHECK(state.entries[2 * kLoanReturnBatch + 1] == entries[count - 2]);
        CHECK(state.copy_batch(blobs, fill));
        partial.batches[1] = partial.batches[2] = LoanEvent::Landed;
        CHECK(!state.finish(false, partial, residency, upload));
        CHECK(residency.back() == 0 && residency[count - 3] == -1);
        CHECK(state.copy_batch(blobs, fill));
        CHECK(state.finish(true, partial, residency, upload) == entries.size());
        for (const auto& [expert, slot] : entries)
            CHECK(residency[expert] == slot && bytes[slot] == weights[expert]);
    }
    // A copy failure stops submission immediately. Even a successful copy in that batch
    // has no completion event and must stay unpublished.
    {
        LoanReturnState state;
        state.begin({{2, 0}, {0, 1}, {1, 2}}, 3);
        std::vector<const uint8_t*> blobs(3);
        int copies = 0;
        CHECK(!state.copy_batch(blobs, [&](int32_t, int32_t, const uint8_t*) { return ++copies != 2; }));
        CHECK(copies == 2);
        FakeLoanEvents failed{{}, true};
        std::vector<int32_t> residency(3, -1);
        int uploads = 0;
        CHECK(state.finish(false, failed, residency, [&] { ++uploads; return true; }) == 0);
        CHECK(!state.active() && failed.joins == 1 && uploads == 0);
        CHECK(residency == std::vector<int32_t>(3, -1));
    }
    // The return's initial order is based on the current prompt's histogram, with profile and expert ID breaking ties.
    {
        std::vector<LentEntry> ordered{{2, 12}, {4, 14}, {1, 11}, {0, 10}, {3, 13}};
        order_loan_return(ordered, {0, 3, 3, 2}, {1, 3, 0, 2});
        const std::vector<LentEntry> want{{2, 12}, {1, 11}, {3, 13}, {0, 10}, {4, 14}};
        CHECK(ordered == want);

        std::vector<LentEntry> lent;
        constexpr int count = (int) (2 * kLoanReturnBatch + 2);
        std::vector<int32_t> residency((size_t) count + 1, -1);
        for (int32_t i = 0; i < count; ++i) lent.emplace_back(i, count - i);
        order_loan_return(lent, {}, {});
        CHECK(loan_return_batch_end(0, lent.size()) == kLoanReturnBatch);
        CHECK(loan_return_batch_end(kLoanReturnBatch, lent.size()) == 2 * kLoanReturnBatch);
        CHECK(loan_return_batch_end(2 * kLoanReturnBatch, lent.size()) == lent.size());
        CHECK(loan_return_batch_end(lent.size(), lent.size()) == lent.size());
        auto check_prefix = [&](size_t landed) {
            for (size_t i = 0; i < lent.size(); ++i)
                CHECK(residency[(size_t) lent[i].first] == (i < landed ? lent[i].second : -1));
            CHECK(residency.back() == 0);
        };
        LoanReturnState state;
        int uploads = 0;
        auto upload = [&] { ++uploads; return true; };
        auto begin = [&] {
            residency.assign(residency.size(), -1);
            residency.back() = 0;
            uploads = 0;
            state.begin(lent, residency.size());
        };

        begin();
        FakeLoanEvents partial{{LoanEvent::Landed, LoanEvent::Pending, LoanEvent::Pending}};
        CHECK(!state.finish(false, partial, residency, upload));
        check_prefix(kLoanReturnBatch);
        CHECK(state.active() && state.reserves(0) && state.reserves((size_t) count - 1));
        CHECK(!state.reserves((size_t) count) && uploads == 1 && partial.joins == 0);
        CHECK(!state.finish(false, partial, residency, upload) && uploads == 1);
        // The next read must join before it can use the same slots.
        CHECK(state.finish(true, partial, residency, upload) == lent.size());
        check_prefix(lent.size());
        CHECK(!state.active() && !state.reserves(0) && uploads == 2 && partial.joins == 1);

        begin();
        FakeLoanEvents failed{{LoanEvent::Landed, LoanEvent::Failed, LoanEvent::Pending}};
        CHECK(state.finish(false, failed, residency, upload) == kLoanReturnBatch);
        check_prefix(kLoanReturnBatch);
        CHECK(!state.active() && state.protected_experts.empty() && uploads == 1);
        CHECK(state.landed == 0 && state.published == 0 && failed.queries == 2 && failed.joins == 1);
        CHECK(!state.finish(true, failed, residency, upload) && uploads == 1);

        // The multi-slot window entry waits on its first finish: a failure in the second batch
        // still joins the worker and publishes only the landed prefix (the engine then fails the turn).
        begin();
        FakeLoanEvents failed_wait{{LoanEvent::Landed, LoanEvent::Failed, LoanEvent::Pending}};
        CHECK(state.finish(true, failed_wait, residency, upload) == kLoanReturnBatch);
        check_prefix(kLoanReturnBatch);
        CHECK(!state.active() && state.protected_experts.empty() && uploads == 1);
        CHECK(failed_wait.joins >= 1);

        // Same instance, second finish: the failure is latched in place — no value, no re-upload,
        // no re-join, and the published prefix does not move. (Engine::finish_loan_return re-reports
        // job.failed from exactly this state on every later full wait.) A fresh instance then
        // recovers and publishes the whole return.
        const int joins_after_first = failed_wait.joins;
        const size_t queries_after_first = failed_wait.queries;
        CHECK(!state.finish(true, failed_wait, residency, upload));
        check_prefix(kLoanReturnBatch);
        CHECK(uploads == 1 && failed_wait.joins == joins_after_first &&
              failed_wait.queries == queries_after_first && !state.active());
        begin();
        FakeLoanEvents recovered{{LoanEvent::Landed, LoanEvent::Landed, LoanEvent::Landed}};
        CHECK(state.finish(true, recovered, residency, upload) == lent.size());
        check_prefix(lent.size());
        CHECK(uploads == 1 && !state.active() && state.protected_experts.empty());

        // The engine-boundary latch itself: a full multi-slot wait re-reports the kept failure
        // verbatim; every other combination proceeds. Deleting the guard the engine calls this
        // through fails the first check.
        CHECK(latched_loan_return_error(true, true, "injected loan copy failure (BASALT_TEST_LOAN_FAIL_BATCH)") ==
              std::optional<std::string>(
                  "expert loan return failed: injected loan copy failure (BASALT_TEST_LOAN_FAIL_BATCH)"));
        CHECK(!latched_loan_return_error(false, true, "boom"));
        CHECK(!latched_loan_return_error(true, false, "boom"));
        CHECK(!latched_loan_return_error(true, true, ""));

        begin();
        FakeLoanEvents partial_submit{{LoanEvent::Pending}, true};
        CHECK(state.finish(false, partial_submit, residency, upload) == kLoanReturnBatch);
        check_prefix(kLoanReturnBatch);
        CHECK(partial_submit.joins == 1 && uploads == 1 && !state.active());

        begin();
        FakeLoanEvents retry{{LoanEvent::Landed, LoanEvent::Pending, LoanEvent::Pending}};
        auto delayed_upload = [&] {
            ++uploads;
            check_prefix(uploads == 1 ? kLoanReturnBatch : lent.size());
            return uploads > 1;
        };
        CHECK(state.finish(false, retry, residency, delayed_upload) == lent.size());
        CHECK(uploads == 2 && retry.joins == 1 && !state.active() && state.protected_experts.empty());

        begin();
        FakeLoanEvents unavailable{{LoanEvent::Landed, LoanEvent::Failed, LoanEvent::Pending}};
        auto reject_upload = [&] { ++uploads; return false; };
        CHECK(state.finish(false, unavailable, residency, reject_upload) == kLoanReturnBatch);
        check_prefix(kLoanReturnBatch);
        CHECK(uploads == 2 && unavailable.joins == 1 && !state.active() && state.protected_experts.empty());
    }
    // own buffers: the read's bytes fit in free memory with the reserve left free after them, and the check never
    // wraps
    {
        CHECK(own_headroom(0, 4190, 4352) == (128ull << 20));
        CHECK(own_headroom(1, 4190, 4352) == (128ull << 20));
        CHECK(own_headroom(1, 11264, 11264) == (128ull << 20));
        CHECK(own_headroom(1, 11265, 11264) == (1ull << 30));
        CHECK(own_headroom(1, 33322, 11264) == (1ull << 30));
        CHECK(own_headroom(0, 33322, 11264) == (1ull << 30));
        CHECK(own_headroom(2, 4190, 4352) == (1ull << 30));
        CHECK(own_buffers_fit(1000, 100, 500));   // room to spare
        CHECK(own_buffers_fit(1000, 100, 900));   // exactly fits: need == free - reserve
        CHECK(!own_buffers_fit(1000, 100, 901));  // one byte over
        CHECK(!own_buffers_fit(100, 100, 1));     // free == reserve
        CHECK(!own_buffers_fit(99, 100, 1));      // free < reserve
        CHECK(!own_buffers_fit(1000, 100, 0));    // nothing to lay out
        CHECK(!own_buffers_fit(UINT64_MAX, UINT64_MAX - 1, UINT64_MAX));   // near UINT64_MAX: no wrap, false
        CHECK(own_buffers_fit(1000, 0, 1000));    // no reserve: every free byte is the read's
        CHECK(!own_buffers_fit(1000, 0, 1001));   // one byte over, with no reserve
        CHECK(!own_buffers_fit(0, 0, 1));         // nothing free and no reserve
    }
    // landed prefix from recorded batches: whole batches only, and never overflows near SIZE_MAX
    {
        CHECK(loan_return_landed_entries(0, 0) == 0);
        CHECK(loan_return_landed_entries(5, 0) == 0);
        CHECK(loan_return_landed_entries(0, 1) == 0);
        CHECK(loan_return_landed_entries(1, 1) == 1);
        CHECK(loan_return_landed_entries(2, 1) == 1);
        CHECK(loan_return_landed_entries(0, kLoanReturnBatch) == 0);
        CHECK(loan_return_landed_entries(1, kLoanReturnBatch) == kLoanReturnBatch);
        CHECK(loan_return_landed_entries(2, kLoanReturnBatch) == kLoanReturnBatch);
        const size_t n = 3 * kLoanReturnBatch + 2;
        CHECK(loan_return_landed_entries(0, n) == 0);
        CHECK(loan_return_landed_entries(1, n) == kLoanReturnBatch);
        CHECK(loan_return_landed_entries(2, n) == 2 * kLoanReturnBatch);
        CHECK(loan_return_landed_entries(3, n) == 3 * kLoanReturnBatch);
        CHECK(loan_return_landed_entries(4, n) == n);
        CHECK(loan_return_landed_entries(SIZE_MAX, n) == n);
        CHECK(loan_return_landed_entries(SIZE_MAX - 1, SIZE_MAX) == SIZE_MAX);
        const size_t full = SIZE_MAX / kLoanReturnBatch;
        CHECK(loan_return_landed_entries(full, SIZE_MAX) == full * kLoanReturnBatch);
        CHECK(loan_return_landed_entries(full + 1, SIZE_MAX) == SIZE_MAX);
    }
    // retaining lent slots below a new live count drops unmapped tail slots and clears an empty loan's chunk
    {
        std::vector<LentEntry> lent = {{1, 5}, {2, 10}, {3, -1}, {4, 15}};
        int64_t chunk = 4096;
        retain_lent_slots_below(lent, chunk, 10);
        const std::vector<LentEntry> want{{1, 5}};
        CHECK(lent == want && chunk == 4096);
        retain_lent_slots_below(lent, chunk, 6);
        CHECK(lent == want && chunk == 4096);
        retain_lent_slots_below(lent, chunk, 5);
        CHECK(lent.empty() && chunk == 0);
        lent = {{1, 0}};
        chunk = 2048;
        retain_lent_slots_below(lent, chunk, 1);
        CHECK(lent.size() == 1 && chunk == 2048);
        retain_lent_slots_below(lent, chunk, 0);
        CHECK(lent.empty() && chunk == 0);
        retain_lent_slots_below(lent, chunk, 10);
        CHECK(lent.empty() && chunk == 0);
    }
    // finish_partial: only the unpublished prefix below `landed` is published, kept slots are never named by
    // residency, unmapped or negative slots are left out, and the state clears for a fresh loan
    {
        const int count = (int) (2 * kLoanReturnBatch + 5);
        std::vector<LentEntry> lent;
        std::vector<uint8_t> weights(count);
        std::vector<int32_t> bytes(count + 16, -1), residency(count + 1, -1);
        for (int i = 0; i < count; ++i) {
            const int32_t s = count - 1 - i;   // slot order reversed against expert order
            lent.emplace_back(i, s);
            weights[i] = (uint8_t) (i + 1);
            bytes[s] = kBuffers;
            residency[i] = -1;
        }
        residency.back() = count + 5;
        LoanReturnState state;
        state.begin(lent, residency.size());
        for (const auto& [expert, slot] : lent) CHECK(state.reserves((size_t) expert));
        std::vector<const uint8_t*> blobs(count);
        for (int i = 0; i < count; ++i) blobs[i] = &weights[i];
        auto fill = [&](int32_t expert, int32_t slot, const uint8_t* blob) {
            CHECK(bytes[slot] == kBuffers || bytes[slot] == expert);
            bytes[slot] = *blob;
            return true;
        };
        CHECK(state.copy_batch(blobs, fill));   // batch 0 lands
        FakeLoanEvents ev{{LoanEvent::Landed, LoanEvent::Pending, LoanEvent::Pending, LoanEvent::Pending}};
        CHECK(!state.finish(false, ev, residency, [] { return true; }));
        // Batch 1 is also copied on the stream, and stops before batch 2.
        CHECK(state.copy_batch(blobs, fill));
        const size_t done = loan_return_landed_entries(2, state.entries.size());
        CHECK(done == 2 * kLoanReturnBatch);
        std::vector<LentEntry> keep = state.finish_partial(done, residency, count);
        CHECK(!state.active() && state.protected_experts.empty());
        CHECK(state.landed == 0 && state.published == 0);
        for (int i = 0; i < count; ++i) {
            const auto [expert, slot] = lent[i];
            if (i < (int) done) {
                CHECK(residency[expert] == slot && bytes[slot] == weights[expert]);
            } else {
                CHECK(residency[expert] == -1);
            }
        }
        CHECK(keep.size() == (size_t) count - done);
        for (size_t k = 0; k < keep.size(); ++k) {
            CHECK(keep[k] == lent[done + k]);
            CHECK(residency[keep[k].first] == -1);
            CHECK(bytes[keep[k].second] == kBuffers);
        }
        CHECK(residency.back() == count + 5);

        // A second stop on a fresh loan whose unlanded slots straddle a KV shrink's new live boundary: slots at or
        // past `live2` are dropped from `lent` and their experts stay non-resident, so a refusal's refill touches
        // only mapped slots and restores a consistent table.
        state.begin(keep, residency.size());
        const int64_t live2 = (int64_t) count - 20;
        std::vector<LentEntry> kept2 = state.finish_partial(0, residency, count);
        int64_t chunk = 8192;
        retain_lent_slots_below(kept2, chunk, live2);
        CHECK(chunk == 8192);
        for (const auto& [expert, slot] : kept2) {
            CHECK(slot >= 0 && slot < live2 && residency[expert] == -1);
        }
        for (size_t e = 0; e < residency.size(); ++e) {
            if (residency[e] < 0) continue;
            for (const auto& [expert, slot] : kept2) CHECK(residency[e] != slot || (int) e == expert);
        }
        // Synchronous return of the kept loan (refusal / cleanup): refills every kept slot from its RAM copy
        // and restores its table row; dropped tail slots' experts simply stay non-resident.
        for (size_t e = 0; e < (size_t) count; ++e)
            if (residency[e] >= live2) residency[e] = -1;   // as kv_fit_side retires host_res rows >= live
        std::vector<uint8_t> slot_used(bytes.size(), 0);
        for (size_t e = 0; e < (size_t) count; ++e)
            if (residency[e] >= 0) {
                CHECK(residency[e] < live2 && !slot_used[(size_t) residency[e]]);
                slot_used[(size_t) residency[e]] = 1;
            }
        for (const auto& entry : kept2) {
            CHECK(!slot_used[(size_t) entry.second]);
            slot_used[(size_t) entry.second] = 1;
        }
        for (const auto& [expert, slot] : kept2) {
            bytes[slot] = weights[expert];
            residency[expert] = slot;
        }
        kept2.clear();
        chunk = 0;
        CHECK(kept2.empty() && chunk == 0);
        for (size_t e = 0; e < (size_t) count; ++e)
            if (residency[e] >= 0) {
                CHECK(residency[e] < live2);
                CHECK(bytes[residency[e]] == weights[e]);
            }

        // `landed` below what is already published never republishes or hands back published slots; a full
        // `landed` returns nothing and leaves the state reusable.
        std::vector<int32_t> res2(count + 1, -1);
        state.begin(lent, res2.size());
        FakeLoanEvents ev0{{LoanEvent::Landed, LoanEvent::Pending, LoanEvent::Pending, LoanEvent::Pending}};
        CHECK(!state.finish(false, ev0, res2, [] { return true; }));
        CHECK(state.published == kLoanReturnBatch);
        std::vector<LentEntry> rest = state.finish_partial(10, res2, count);
        CHECK(rest.size() == (size_t) count - kLoanReturnBatch);
        for (int i = 0; i < (int) rest.size(); ++i)
            CHECK(rest[i] == lent[kLoanReturnBatch + i]);
        for (int i = 0; i < count; ++i)
            CHECK(res2[i] == (i < (int) kLoanReturnBatch ? lent[i].second : -1));

        state.begin(lent, res2.size());
        std::vector<LentEntry> none = state.finish_partial(SIZE_MAX, res2, 0);
        CHECK(none.empty() && !state.active());
        for (int i = 0; i < count; ++i) CHECK(res2[i] == lent[i].second);
        state.begin(lent, res2.size());
        FakeLoanEvents all{{LoanEvent::Landed, LoanEvent::Landed, LoanEvent::Landed}};
        CHECK(state.finish(true, all, res2, [] { return true; }) == (size_t) count);
    }
    if (g_fail == 0) std::printf("loan_moves_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
