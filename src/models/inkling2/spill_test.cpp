// src/models/inkling2/spill_test.cpp - the spill plan: nothing leaves when nothing is needed, the coldest experts leave
// first, slots are a permutation with the kept experts first, the bytes it frees cover what was asked net of the shared
// staging and the rounding, copies go back until a keep is free, a resume trims the caches only when it frees half,
// and a prompt chunk's staging plan puts every expert it reads in its slot.
#include "models/inkling2/plan_charge.hpp"
#include "models/inkling2/spill.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::inkling2;

namespace {
int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
}  // namespace

int main() {
    const int L = 4, E = 16;
    const uint64_t gran = 2u << 20;
    const std::vector<uint64_t> stride = {4479120, 4479120, 4479120, 8957952};
    // a profile: layer 0 hottest, expert e of layer l ranked by (l, e)
    std::vector<std::pair<int32_t, int32_t>> rank;
    for (int l = 0; l < L; ++l)
        for (int e = 0; e < E; ++e) rank.emplace_back(l, e);
    std::string err;
    SpillPlan p;
    expect(plan_spill(L, E, stride, gran, rank, 0, -1, p, err) && !p.any() && p.device == p.full && p.staging == 0, "no need, no spill");
    for (auto& s : p.slot) expect(s.empty(), "no slot maps without a spill");

    const uint64_t need = 100ull << 20;
    expect(plan_spill(L, E, stride, gran, rank, need, -1, p, err), "a need the experts cover");
    {
        const uint64_t prior_device = p.device;
        const int64_t prior_spilled = p.spilled;
        const uint64_t deficit = 3ull << 20, pool = 32ull << 20;
        const uint64_t retry_need = retry_spill_need(p.full, p.device, deficit, pool);
        SpillPlan retry;
        expect(plan_spill(L, E, stride, gran, rank, retry_need, -1, retry, err), "a changed startup budget can replan");
        expect(retry.device + deficit + vmm_margin(pool) <= prior_device && retry.spilled > prior_spilled,
               "retry gives back the measured deficit and mapping margin, including shared staging");
        const uint64_t impossible = retry_spill_need(p.full, p.device, p.device, pool);
        expect(!plan_spill(L, E, stride, gran, rank, impossible, -1, retry, err),
               "an impossible changed budget remains a refusal");
    }
    expect(p.any() && p.full >= p.device + need, "the bytes freed cover the need");
    expect(p.n_spill[3] > 0 && p.n_spill[0] == 0, "the coldest (last ranked) layer gives up first");
    for (int l = 0; l < L; ++l) {
        if (p.slot[(size_t) l].empty()) {
            expect(p.n_spill[(size_t) l] == 0, "a layer with no map keeps all");
            continue;
        }
        std::vector<int> seen(E, 0);
        for (int e = 0; e < E; ++e) {
            const int s = p.slot[(size_t) l][(size_t) e];
            expect(s >= 0 && s < E, "slot in range");
            if (s >= 0 && s < E) ++seen[(size_t) s];
        }
        for (int s = 0; s < E; ++s) expect(seen[(size_t) s] == 1, "slots are a permutation");
        // the spilled ones are the highest experts (the coldest by this profile) and take the last slots
        const int keep = E - p.n_spill[(size_t) l];
        for (int e = 0; e < E; ++e) expect((p.slot[(size_t) l][(size_t) e] >= keep) == (e >= keep), "kept experts first, RAM ones last");
        // the layer's own backing and the staging cover its slots and the zeroed guard after them
        const uint64_t own = ((uint64_t) keep * stride[(size_t) l] + gran - 1) / gran * gran;
        expect(own + p.staging >= (uint64_t) E * stride[(size_t) l] + kSlotGuard, "the staging covers the RAM slots and the guard");
    }
    // the diagnostic cap: at most `keep` experts stay
    expect(plan_spill(L, E, stride, gran, rank, 0, 40, p, err) && L * E - p.spilled <= 40, "the keep cap");
    // no profile: the highest numbered experts of every layer in turn
    expect(plan_spill(L, E, stride, gran, {}, 0, L * E - 8, p, err) && p.n_spill[0] == 2 && p.n_spill[3] == 2, "no profile: turns");
    // looped visit counts without a profile: single-visit layers spill before looped layers; a profile keeps its own order
    const std::vector<int> visits = {1, 1, 1, 3};
    expect(plan_spill(L, E, stride, gran, rank, need, -1, p, err, visits) && p.n_spill[3] > 0 && p.n_spill[0] == 0,
           "visits with profile: the profile's own cold order stands");
    expect(plan_spill(L, E, stride, gran, {}, 0, L * E - 9, p, err, visits) &&
               p.n_spill[0] == 3 && p.n_spill[1] == 3 && p.n_spill[2] == 3 && p.n_spill[3] == 0,
           "visits without profile: single-visit layers take turns first");
    expect(plan_spill(L, E, stride, gran, {}, 0, 10, p, err, visits) &&
               p.n_spill[0] == E && p.n_spill[1] == E && p.n_spill[2] == E && p.n_spill[3] == E - 10,
           "visits without profile: looped layer spills once single-visit layers are all in RAM");
    // the RAM pairs, the most routed first: the profile's order of the ones in RAM; without one, expert by expert with the
    // last layer first, more-visit layers ahead
    {
        const auto in_ram = [&](const SpillPlan& s, int l, int e) {
            return !s.slot[(size_t) l].empty() && s.slot[(size_t) l][(size_t) e] >= E - s.n_spill[(size_t) l];
        };
        const auto by_profile = [&](const SpillPlan& s, const std::vector<std::pair<int32_t, int32_t>>& r) {
            std::vector<std::pair<int32_t, int32_t>> o;
            for (const auto& [l, e] : r)
                if (in_ram(s, l, e)) o.emplace_back(l, e);
            return o;
        };
        const auto in_turn = [&](const SpillPlan& s, const std::vector<int>& v) {
            std::vector<std::pair<int32_t, int32_t>> o;
            for (int e = 0; e < E; ++e)
                for (int l = L - 1; l >= 0; --l)
                    if (in_ram(s, l, e)) o.emplace_back(l, e);
            std::stable_sort(o.begin(), o.end(), [&](const auto& a, const auto& b) {
                const int va = v.empty() ? 1 : std::max(1, v[(size_t) a.first]), vb = v.empty() ? 1 : std::max(1, v[(size_t) b.first]);
                return va > vb;
            });
            return o;
        };
        std::vector<std::pair<int32_t, int32_t>> shuffled = rank;
        std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937(7));
        bool ok = true;
        for (int64_t k : {1, 9, 23, 40, 63}) {
            const int64_t cap = L * E - k;
            ok = ok && plan_spill(L, E, stride, gran, rank, 0, cap, p, err) && (int64_t) p.ram.size() == p.spilled &&
                 p.ram == by_profile(p, rank);
            ok = ok && plan_spill(L, E, stride, gran, shuffled, 0, cap, p, err, visits) && p.ram == by_profile(p, shuffled);
            ok = ok && plan_spill(L, E, stride, gran, {}, 0, cap, p, err) && p.ram == in_turn(p, {});
            ok = ok && plan_spill(L, E, stride, gran, {}, 0, cap, p, err, visits) && p.ram == in_turn(p, visits);
        }
        expect(ok, "the RAM pairs, the most routed first");
        expect(plan_spill(L, E, stride, gran, rank, 0, -1, p, err) && p.ram.empty(), "no spill, no RAM pairs");
    }
    // the plan's device bytes and staging, against the sum over every layer, with mixed strides that round differently: a
    // cap at each count stops the plan at each step it can stop at (the rounding and the staging can keep it going past
    // the cap, or to every expert and a refusal, which leaves the plan's bytes as well)
    {
        std::mt19937 g(99);
        bool ok = true;
        for (int trial = 0; trial < 6 && ok; ++trial) {
            const int tl = 3 + (int) (g() % 6), te = 4 + (int) (g() % 13);
            std::vector<uint64_t> st((size_t) tl);
            for (uint64_t& s : st) s = 100000 + g() % 9000000;
            std::vector<std::pair<int32_t, int32_t>> pr;
            for (int l = 0; l < tl; ++l)
                for (int e = 0; e < te; ++e) pr.emplace_back(l, e);
            std::shuffle(pr.begin(), pr.end(), g);
            for (int profile = 0; profile < 2 && ok; ++profile)
                for (int64_t cap = tl * te - 1; cap >= 0 && ok; --cap) {
                    SpillPlan s;
                    plan_spill(tl, te, st, gran, profile ? pr : std::vector<std::pair<int32_t, int32_t>>{}, 0, cap, s, err);
                    uint64_t d = 0, staging = 0;
                    for (int l = 0; l < tl; ++l) {
                        const uint64_t all = (uint64_t) te * st[(size_t) l];
                        if (!s.n_spill[(size_t) l]) {
                            d += all;
                            continue;
                        }
                        const uint64_t own = ((uint64_t) (te - s.n_spill[(size_t) l]) * st[(size_t) l] + gran - 1) / gran * gran;
                        d += own;
                        staging = std::max(staging, (all + kSlotGuard + gran - 1) / gran * gran - own);
                    }
                    ok = s.spilled >= tl * te - cap && s.staging == staging && s.device == d + staging;
                }
        }
        expect(ok, "the running device bytes and staging match the sum over every layer at every step");
    }
    // more than the experts can give
    SpillPlan q;
    expect(!plan_spill(L, E, stride, gran, rank, p.full + 1, -1, q, err) && !err.empty(), "an impossible need fails");
    // a cap every expert meets, with nothing to free: none leave (one that left would free nothing until it covered the
    // staging, so the plan used to move several)
    for (int64_t cap : {(int64_t) L * E, (int64_t) L * E + 100})
        expect(plan_spill(L, E, stride, gran, rank, 0, cap, q, err) && !q.any() && q.device == q.full,
               "a cap at or above every expert, nothing needed: none leave");
    {   // resident sizes as the loader maps a layer that keeps every expert (rounded, with its read-past bytes): the plan's
        // bytes are the mapped bytes, and it frees no more than the need asks (unrounded sizes undercount what a spilled
        // layer frees, so they spill more)
        const uint64_t past = 4096;
        std::vector<uint64_t> res((size_t) L);
        uint64_t all = 0;
        for (int l = 0; l < L; ++l) all += res[(size_t) l] = ((uint64_t) E * stride[(size_t) l] + past + gran - 1) / gran * gran;
        bool exact = true, never_more = true, fewer = false;
        for (uint64_t need_mib = 8; need_mib <= 200; need_mib += 4) {
            SpillPlan a, b;
            const uint64_t need_b = need_mib << 20;
            const bool ok_a = plan_spill(L, E, stride, gran, rank, need_b, -1, a, err, {}, res);
            const bool ok_b = plan_spill(L, E, stride, gran, rank, need_b, -1, b, err);
            if (!ok_a) continue;
            uint64_t mapped = a.staging;
            for (int l = 0; l < L; ++l)
                mapped += a.n_spill[(size_t) l] ? ((uint64_t) (E - a.n_spill[(size_t) l]) * stride[(size_t) l] + gran - 1) / gran * gran
                                                : res[(size_t) l];
            exact = exact && a.full == all && a.device == mapped && all >= mapped + need_b;
            if (ok_b) {
                never_more = never_more && a.spilled <= b.spilled;
                fewer = fewer || a.spilled < b.spilled;
            }
        }
        expect(exact, "resident sizes: the plan's bytes are the mapped bytes and free the need");
        expect(never_more && fewer, "resident sizes: never more experts in RAM than unrounded sizes, fewer for some needs");
        SpillPlan bad;
        expect(!plan_spill(L, E, stride, gran, rank, 0, 0, bad, err, {}, std::vector<uint64_t>(3, 1)), "a resident size per layer");
    }
    {   // the refusal's shortfall in whole MiB, rounded up: 1000 bytes short is 1 MiB, not 0
        SpillPlan all;
        expect(plan_spill(L, E, stride, gran, rank, 0, 0, all, err), "every expert in RAM");
        const uint64_t most = all.full - all.device;   // what every expert in RAM frees
        expect(!plan_spill(L, E, stride, gran, rank, most + 1000, -1, q, err) &&
                   err.find(" 1 MiB short") != std::string::npos,
               "a shortfall under one MiB reads 1 MiB");
    }
    // the staging plan against a slot-by-slot model, over random copies and routing: every slot a chunk reads holds its
    // expert, every slot the products can read into (after a read or kept one) is staged or guarded, adjacent RAM slots go
    // in one copy, and a slot neither read nor reachable is left alone
    // fixed layouts: card, a RAM run, a guard after a read slot, an untouched one, a RAM run, card; a kept layer whose first
    // RAM slot is skipped; a layer all in RAM with nothing kept
    const auto same = [](const std::vector<StageOp>& a, const std::vector<StageOp>& b) {
        if (a.size() != b.size()) return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].kind != b[i].kind || a[i].slot != b[i].slot || a[i].n != b[i].n) return false;
        return true;
    };
    {
        const uint8_t card[8] = {1, 0, 0, 1, 0, 0, 0, 1}, want[8] = {1, 1, 1, 0, 0, 1, 1, 1};
        expect(same(stage_plan(8, card, want, true), {{StageOp::Card, 0, 1}, {StageOp::Ram, 1, 2}, {StageOp::Guard, 3, 1},
                                                      {StageOp::Ram, 5, 2}, {StageOp::Card, 7, 1}}),
               "stage plan: mixed copies with sparse routing");
        const uint8_t none[3] = {0, 0, 0}, mid[3] = {0, 1, 0};
        expect(same(stage_plan(3, none, mid, true), {{StageOp::Guard, 0, 1}, {StageOp::Ram, 1, 1}, {StageOp::Guard, 2, 1}}),
               "stage plan: a skipped slot after the kept ones is guarded");
        const uint8_t ram[5] = {0, 0, 0, 0, 0};
        expect(same(stage_plan(5, ram, nullptr, false), {{StageOp::Ram, 0, 5}}), "stage plan: a layer all in RAM is one copy");
    }
    std::mt19937 gen(12345);
    const auto next = [&] { return (uint32_t) gen(); };
    for (int trial = 0; trial < 20000; ++trial) {
        const int n = 1 + (int) (next() % 40);
        const bool kept = next() % 4 != 0;
        const int pc = (int) (next() % 3), pw = (int) (next() % 4);   // copy and routing densities
        std::vector<uint8_t> card((size_t) n), want((size_t) n);
        for (int j = 0; j < n; ++j) {
            card[(size_t) j] = pc == 0 ? 0 : pc == 1 ? (uint8_t) (next() % 2) : 1;
            want[(size_t) j] = pw == 3 ? 1 : (uint8_t) (next() % 4 < (uint32_t) pw + 1 ? 1 : 0);
        }
        const bool all = next() % 5 == 0;
        enum : uint8_t { Stale, Expert, Zero };
        std::vector<uint8_t> state((size_t) n, Stale);
        std::vector<int> touched((size_t) n, 0);
        bool ok = true, adjacent_ram = false;
        int last_ram_end = -1;
        for (const StageOp& op : stage_plan(n, card.data(), all ? nullptr : want.data(), kept)) {
            if (op.slot < 0 || op.n < 1 || op.slot + op.n > n) { ok = false; break; }
            if (op.kind != StageOp::Ram && op.n != 1) ok = false;
            for (int j = op.slot; j < op.slot + op.n; ++j) {
                ++touched[(size_t) j];
                state[(size_t) j] = op.kind == StageOp::Guard ? Zero : Expert;
                if (op.kind == StageOp::Ram && card[(size_t) j]) ok = false;    // a slot with a copy comes from the card
                if (op.kind == StageOp::Card && !card[(size_t) j]) ok = false;
            }
            if (op.kind == StageOp::Ram) {
                if (op.slot == last_ram_end) adjacent_ram = true;
                last_ram_end = op.slot + op.n;
            }
        }
        for (int j = 0; j < n; ++j) {
            const bool read = all || want[(size_t) j];
            const bool reachable = j > 0 ? (all || want[(size_t) j - 1]) : kept;
            if (touched[(size_t) j] > 1) ok = false;
            if (read && state[(size_t) j] != Expert) ok = false;
            if (!read && reachable && state[(size_t) j] != Zero) ok = false;
            if (!read && !reachable && state[(size_t) j] != Stale) ok = false;
        }
        expect(ok, "stage plan: read slots staged, reachable ones guarded, the rest untouched");
        expect(!adjacent_ram, "stage plan: adjacent RAM slots in one copy");
        if (!ok || adjacent_ram) break;
    }
    // the copies' layout: mixed strides, copies sharing a granule, copies over several, reclaim by whole granules
    {
        const uint64_t G = 2u << 20;
        const std::vector<uint64_t> st = {4479120, 4479120, 8957952, 4479120, 8957952, 4479120};
        const CopyLayout c = copy_layout(st, G);
        bool ok = c.at.size() == st.size() && c.at[0] == 0;
        for (size_t k = 0; k < st.size(); ++k) {
            ok = ok && c.at[k] % 256 == 0 && c.end[k] == c.at[k] + st[k];
            if (k > 0) ok = ok && c.at[k] >= c.end[k - 1] && c.at[k] - c.end[k - 1] < 256;
        }
        expect(ok, "copy layout: back to back, 256-byte aligned, no overlap");
        expect(c.pages(0) == 0 && c.pages(1) == 3 && c.bytes() == c.pages((int64_t) st.size()) * G, "copy layout: pages");
        const int64_t n = (int64_t) st.size();
        const uint64_t mapped = c.pages(n);
        expect(c.keep_for(n, mapped, 0) == n, "reclaim nothing: every copy stays");
        expect(c.keep_for(n, mapped, ~0ull) == 0, "reclaim more than all: every copy goes");
        for (uint64_t want = 1; want <= mapped * G; want += G / 3) {
            const int64_t m = c.keep_for(n, mapped, want);
            const uint64_t freed = (mapped - c.pages(m)) * G;
            // enough is freed, and keeping one more copy would not have freed enough
            expect(freed >= want && (m == n || (mapped - c.pages(m + 1)) * G < want), "reclaim: the fewest copies dropped");
        }
        // copies 0 and 1 share granule 2: dropping copy 1 alone frees granules 3..4, not granule 2
        expect(c.pages(1) == 3 && c.pages(2) == 5, "a shared granule stays while a copy uses it");
    }
    {   // give_back: a fake room and copies ranked hottest first; a demote drops the coldest until enough granules are free
        const uint64_t G = 2u << 20, copy = 3u << 20;   // copies straddle granules, so a drop may free one or two
        struct Card {
            CopyLayout lay;
            int64_t n = 0;
            uint64_t mapped = 0, room = 0;
            int calls = 0;
        };
        const auto fill = [&](Card& c, int64_t n, uint64_t room) {
            c.lay = copy_layout(std::vector<uint64_t>((size_t) n, copy), G);
            c.n = n;
            c.mapped = c.lay.pages(n);
            c.room = room;
            c.calls = 0;
        };
        const auto run = [](Card& c, uint64_t free, bool fail = false) {
            return give_back(free, [&] { return c.room; }, [&] { return c.n; }, [&](uint64_t bytes, uint64_t& freed) {
                ++c.calls;
                if (fail) return false;
                c.n = c.lay.keep_for(c.n, c.mapped, bytes);
                freed = (c.mapped - c.lay.pages(c.n)) * G;
                c.mapped -= freed / G;
                c.room += freed;
                return true;
            });
        };
        const uint64_t keep = 512ull << 20;
        Card c;
        fill(c, 300, 7ull << 20);   // a refused map: the card read again holds 7 MiB, not the counted room
        expect(run(c, keep) && c.room >= keep, "shortage: copies go back until the keep is free");
        expect(c.n < 300 && c.n > 0, "shortage: only as many copies as the keep needs");
        expect(c.room - G * 2 < keep, "shortage: the fewest copies go (one more drop frees at most two granules)");
        const int64_t after = c.n;
        expect(run(c, keep) && c.n == after, "a second pass with the keep free changes nothing");
        fill(c, 300, keep + G);
        expect(run(c, keep) && c.n == 300 && c.calls == 0, "no shortage: no demote, the set stays");
        fill(c, 4, 0);
        expect(run(c, keep) && c.n == 0 && c.room < keep, "every copy back and still short: stops with none left");
        fill(c, 4, 0);
        expect(!run(c, keep, true) && c.calls == 1, "a failed demote stops and says so");
    }
    {   // the caches a prompt keeps, and when a resume trims them
        const int64_t step = 8192, base = 32768, ctx = 262144;
        expect(kept_positions(1, step, base, ctx) == base, "keep: never below the base");
        expect(kept_positions(36986, step, base, ctx) == 40960 && kept_positions(40960, step, base, ctx) == 40960,
               "keep: whole steps");
        expect(kept_positions(ctx + 5, step, base, ctx) == ctx, "keep: never past the context");
        // a long conversation backed to 229376, then a compaction resumes at its 18553-token prefix with 18433 to read
        int64_t backed = 229376;
        const int64_t short_keep = kept_positions(18553 + 18433, step, base, ctx);
        expect(resume_trims(short_keep, backed), "a compaction to a sixth trims");
        expect(!resume_trims(kept_positions(224008 + 600, step, base, ctx), backed), "the next turn: no trim");
        expect(!resume_trims(kept_positions(200000, step, base, ctx), backed), "an edit a few turns back: no trim");
        expect(resume_trims(backed / 2, backed) && !resume_trims(backed / 2 + step, backed), "the rule: half or less");
        // two conversations on one prefix, alternating: one trim per switch to the short one, none while it goes on
        int trims = 0;
        for (int sw = 0; sw < 4; ++sw) {
            const bool to_short = sw % 2 == 0;
            const int64_t keep = to_short ? short_keep : kept_positions(229000, step, base, ctx);
            if (resume_trims(keep, backed)) {
                ++trims;
                backed = keep;
            } else {
                backed = std::max(backed, keep);   // the deeper one grows back
            }
            if (to_short)
                for (int64_t turn = 1; turn <= 8; ++turn) {   // the short one's turns go deeper by a step each
                    const int64_t k = kept_positions(short_keep + turn * step, step, base, ctx);
                    expect(!resume_trims(k, backed), "a conversation's own turns never trim");
                    backed = std::max(backed, k);
                }
        }
        expect(trims == 2, "alternating: one trim per switch to the shallow conversation");
    }
    {   // the plan's fixed charges: what a one-slot run shares is not the 64-slot figure
        expect(plan_batch_rows(1) == 16 && plan_batch_rows(2) == 32 && plan_batch_rows(20) == 320 && plan_batch_rows(64) == 320,
               "charge: a lone slot runs its own window, more slots pack up to the batch width");
        expect(shared_batch_slab(1) == 6710886, "charge: a one-slot run pays a sixteenth of the slab");
        expect(shared_batch_slab(20) == 134217728 && shared_batch_slab(64) == 134217728, "charge: 20 slots and up pay it whole");
        expect((kSharedFixedMiB << 20) + shared_batch_slab(64) == 896ull << 20, "charge: the batch width is 0.6.0's 896 MiB");
        expect(vmm_margin(0) == 16777216, "charge: the margin at the least");
        expect(vmm_margin(1543575552ull) == 47648727, "charge: the margin follows the mapped bytes (1472 MiB)");
        expect(vmm_margin(10ull << 30) == 134217728, "charge: the margin is capped");
        // #936: an 8 GB card, --max-context 94208, --kv fp8, one slot, 69 MiB short with 0.6.0's charges
        const uint64_t pool = 94208ull * 16384ull;   // the 8 full visits keep every position
        const uint64_t staging = 627ull << 20;       // one layer's experts, the shared staging
        const uint64_t session = 34ull << 20;        // one slot's own buffers
        const uint64_t shared_before = 896ull << 20, margin_before = 128ull << 20;
        const uint64_t shared_after = (kSharedFixedMiB << 20) + shared_batch_slab(1), margin_after = vmm_margin(pool);
        const uint64_t short_before = staging + session + shared_before + pool + margin_before;
        const uint64_t short_after = staging + session + shared_after + pool + margin_after;
        const uint64_t free_b = short_before - (69ull << 20);
        expect(short_before > free_b, "charge: the issue's card is short with the old charges");
        expect(short_after <= free_b && short_before - short_after >= 200ull << 20,
               "charge: the right-sized charges fit it with room");
        // the hint says what fits: the pool and its margin in what the staging leaves
        const auto pool_at = [&](int64_t positions) { return (uint64_t) positions * 16384ull; };
        const uint64_t room = free_b - staging - session - shared_after;
        const int64_t fits = fit_context(94208, room, 1024, pool_at);
        expect(fits > 0 && fits <= 94208 && fits % 1024 == 0, "charge: a context that fits is on the grid");
        expect(pool_at(fits) + vmm_margin(pool_at(fits)) <= room, "charge: the reported context fits");
        expect(fits == 94208 || pool_at(fits + 1024) + vmm_margin(pool_at(fits + 1024)) > room,
               "charge: and the next grid point does not");
        expect(fit_context(94208, room - (256ull << 20), 1024, pool_at) < fits, "charge: less room, less context");
        expect(fit_context(94208, 0, 1024, pool_at) == 0, "charge: no room, no context");
        expect(fit_context(94208, room + (64ull << 20), 1024, pool_at) == 94208, "charge: room for the asked context");
    }
    {   // the counted room a grow keeps, and an image lend's clamp
        const uint64_t M = kPlanMiB, batch = 128 * kBatchGraphMiB * M;   // a batch's graphs at their handle cap
        expect(elastic_keep(1, 0, 128 * M) == 320 * M, "keep: one slot, the driver's floor");
        expect(elastic_keep(0, 0, 128 * M) == elastic_keep(1, 0, 128 * M), "keep: no slots count as one");
        expect(elastic_keep(2, batch, 128 * M) == 864 * M, "keep: two slots and their batch graphs");
        expect(elastic_keep(1, 0, 256 * M) == 448 * M && elastic_keep(2, batch, 256 * M) == 992 * M,
               "keep: a driver that pages GPU memory");
        // --vram-reserve-mib 700: the step holds the reserve, the clamp stays the fixed image keep at any slot count
        const uint64_t reserve = 700 * M, fixed = kImageLendKeepMiB * M;
        expect(image_lend_clamp(true, elastic_keep(1, 0, 128 * M)) == fixed &&
                   image_lend_clamp(true, elastic_keep(2, batch, 128 * M)) == fixed, "lend: a reserve keeps the fixed clamp");
        expect(image_lend_keep(reserve, 200 * M, fixed) == fixed, "lend: a reserve, little room: the fixed clamp");
        expect(image_lend_keep(reserve, 600 * M, fixed) == 600 * M, "lend: a reserve, the room the card had");
        expect(image_lend_keep(reserve, 900 * M, fixed) == reserve, "lend: a reserve, never above what the step holds");
        // no reserve: the clamp is the elastic keep
        const uint64_t one = elastic_keep(1, 0, 128 * M), two = elastic_keep(2, batch, 128 * M);
        expect(image_lend_clamp(false, one) == one, "lend: no reserve, the elastic keep");
        expect(image_lend_keep(one, 200 * M, one) == one && image_lend_keep(one, 900 * M, one) == one, "lend: one slot");
        expect(image_lend_keep(two, 500 * M, two) == two, "lend: two slots, below the keep");
    }
    {   // cold-peer no-dup deduplication: peer takes the cold tail of spill.ram, main copies take the hot head with zero overlap
        const int ne = 8;
        const std::vector<std::pair<int32_t, int32_t>> ram = {{0, 1}, {1, 2}, {0, 3}, {2, 4}, {1, 5}, {2, 6}};
        const size_t n_ram = ram.size();
        // offer order is coldest-first (reverse of ram): first 2 offered go to peer -> {2, 6} and {1, 5}
        expect(peer_ram_index(n_ram, 0) == 5 && peer_ram_index(n_ram, 1) == 4 && peer_ram_index(n_ram, 5) == 0,
               "peer dedup: peer_ram_index maps offer order to coldest tail of spill.ram");
        std::vector<uint8_t> peer_held(3 * ne, 0);
        for (size_t i = 0; i < 2; ++i) {
            const auto& [l, e] = ram[peer_ram_index(n_ram, i)];
            peer_held[(size_t) l * ne + (size_t) e] = 1;
        }
        std::vector<uint8_t> has_copy(3 * ne, 0);
        has_copy[(size_t) ram[0].first * ne + (size_t) ram[0].second] = 1;   // hottest already copied on main
        const std::vector<size_t> cands = filter_copy_candidates(
            ram, (size_t) ne,
            [&](size_t pair) { return has_copy[pair] != 0; },
            [&](int32_t l, int32_t e) { return peer_held[(size_t) l * ne + (size_t) e] != 0; });
        const std::vector<size_t> want = {
            (size_t) ram[1].first * ne + (size_t) ram[1].second,
            (size_t) ram[2].first * ne + (size_t) ram[2].second,
            (size_t) ram[3].first * ne + (size_t) ram[3].second,
        };
        expect(cands == want, "peer dedup: copy_candidates excludes both existing copies and peer-held experts");
    }
    {   // the second card's slots start on 256 bytes and its products step in whole blocks: the stride keeps both
        const uint64_t nvfp4 = 144, blob = 4096 * nvfp4 + 16;
        for (const uint64_t align : {uint64_t{16}, uint64_t{256}}) {
            const uint64_t s = blob_stride(blob, align, {nvfp4, nvfp4});
            expect(s >= blob && s % align == 0 && s % nvfp4 == 0, "stride: whole blocks on an aligned start");
        }
        const uint64_t mixed = blob_stride(blob, 256, {nvfp4, 34});
        expect(mixed % 256 == 0 && mixed % nvfp4 == 0 && mixed % 34 == 0, "stride: whole blocks of both types");
    }
    if (failures) return 1;
    std::printf("spill plan: ok\n");
    return 0;
}
