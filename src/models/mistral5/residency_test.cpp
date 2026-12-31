// src/models/mistral5/residency_test.cpp - checks on_card_count / all_on_card accounting and graph keys across
// full -> partial lend -> incremental swaps -> full refill transitions, failed refreshes, and boundary cases.
#include "models/mistral5/residency.hpp"

#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using basalt::models::mistral5::DecodePlan;
using basalt::models::mistral5::ResidencyState;
using basalt::models::mistral5::append_batch_graph_key;
using basalt::models::mistral5::automatic_vram_placement;
using basalt::models::mistral5::single_window_graph_key;
using basalt::models::mistral5::single_window_graph_keys;
using basalt::models::mistral5::draft_graph_key;
using basalt::models::mistral5::draft_graph_keys;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

size_t recount(const std::vector<uint8_t>& v) {
    size_t n = 0;
    for (uint8_t x : v) n += x ? 1 : 0;
    return n;
}

std::vector<uint64_t> make_batch_key(uint64_t seg_keys, bool any_head, bool all_on_card) {
    std::vector<uint64_t> key{seg_keys};
    append_batch_graph_key(key, any_head, all_on_card);
    return key;
}

void run_full(ResidencyState& st, const std::vector<uint8_t>& next) {
    size_t next_on = st.begin_refresh(false);
    for (size_t i = 0; i < next.size(); ++i) st.update_entry(i, next[i], false, next_on);
    st.commit(next.size(), next_on);
}

void run_incremental(ResidencyState& st, const std::vector<uint8_t>& prev, const std::vector<uint8_t>& next) {
    size_t next_on = st.begin_refresh(true);
    for (size_t i = 0; i < next.size(); ++i) {
        if (next[i] != prev[i]) st.update_entry(i, next[i], true, next_on);
    }
    st.commit(next.size(), next_on);
}

void test_peer_window() {
    using basalt::models::mistral5::finish_peer_window;
    struct Peer {
        std::string calls;
        bool bad_post = false, bad_wait = false;
        bool settle(std::string& err) {
            calls += 's';
            if (bad_post) err = "post";
            return !bad_post;
        }
        void end(int stream) {
            check(stream == 7, "wait on the window's stream");
            calls += 'e';
            if (bad_wait) throw std::runtime_error("wait");
        }
    } peer;
    struct Window {
        Peer* pd;
        bool direct_on = true, off = false;
        std::string error;
        void fail(const std::string& why) { if (error.empty()) error = why; }
    } w{&peer, true, false, {}};
    check(!finish_peer_window(w, 7) && !w.direct_on && peer.calls == "se", "resident window releases the mailbox");
    check(!finish_peer_window(w, 7) && peer.calls == "se", "no wait without a post");
    w.direct_on = w.off = true;
    check(finish_peer_window(w, 7) && !w.direct_on && peer.calls == "sese", "next off-card window also waits once");
    w.off = false;
    w.direct_on = peer.bad_wait = true;
    check(!finish_peer_window(w, 7) && !w.direct_on && w.error == "wait", "resident wait failure latched");
    w.error.clear();
    w.direct_on = peer.bad_post = true;
    check(!finish_peer_window(w, 7) && !w.direct_on && w.error == "post" && peer.calls == "sesesese",
          "failed settle still fences and keeps the first error");
}

void test_decode_plan() {
    constexpr int draft = DecodePlan::kDraft;
    constexpr uint64_t blob = 3342336, pad = 4096, layer = 2 * blob + pad;
    const uint8_t ram = 0;
    const auto two_missing = [&](int, int e) {
        return DecodePlan::Source{e >= 2, e >= 2 ? nullptr : &ram};
    };
    DecodePlan p;
    for (int i = 1; i < DecodePlan::kDelay; ++i) check(!p.due(), "brief draft chains stay put");
    check(p.due() && !p.due(), "only one copy attempt");
    p.build(blob, pad, 3 * layer - 1, two_missing);
    check(p.size == 2 * layer && p.copies.size() == 4, "read-ahead padding must fit");
    check(p.reserved == ((1u << draft) | (1u << 1)) && !p.ready, "reserve the draft and first routed layer");
    if (p.copies.size() != 4) return;
    check(p.copies[1].offset == blob && p.copies[2].offset == layer, "padding after the last expert only");
    ResidencyState st;
    st.reset(2 + p.copies.size());
    const auto report = [&](bool tables, int64_t expected_slots, uint64_t expected_bytes) {
        int64_t slots = 2;
        uint64_t bytes = 2 * blob;
        st.report_copies(slots, bytes, p.size, tables);
        return slots == expected_slots && bytes == expected_bytes;
    };
    constexpr uint64_t allocated = 2 * blob + 2 * layer;
    p.publish(0);
    p.publish(1);
    p.publish(5);
    check(!p.ready, "incomplete layer stays hidden");
    check(report(true, 2, allocated), "an empty table preserves the tier's slots");
    run_full(st, {1, 1, 0, 0, 0, 0});
    check(report(true, 2, allocated), "charge both padded layers before the first layer completes");
    p.publish(2);
    check(p.ready == (1u << draft), "draft published independently");
    run_full(st, {1, 1, 1, 1, 0, 0});
    check(report(true, 4, allocated), "only published draft copies add slots");
    p.publish(4);
    check(p.ready == p.reserved && !DecodePlan::has(p.ready, 32), "only complete layers published");
    run_full(st, {1, 1, 1, 1, 1, 1});
    check(report(false, 2, allocated), "invalid tables add no slots");
    check(report(true, 6, allocated), "published copies count once");

    p = {};
    check(report(true, 2, 2 * blob), "release restores the tier report even before a table refresh");
    p.build(blob, pad, layer - 1, two_missing);
    check(!p.reserved && !p.size && p.copies.empty(), "a short allocation leaves all layers alone");
    p.build(blob, pad, 8 * layer, [&](int l, int e) {
        return l == draft && e == 1 ? DecodePlan::Source{} : two_missing(l, e);
    });
    check(!p.reserved && p.copies.empty(), "a missing draft source cancels the plan");
    p.build(blob, pad, layer, [&](int l, int e) {
        if (l == draft) return DecodePlan::Source{true, nullptr};
        return l == 1 && e == 1 ? DecodePlan::Source{} : two_missing(l, e);
    });
    check(p.size == layer && p.reserved == (1u << 2) && p.copies.size() == 2,
          "already resident draft, skip partly pinned layer without reserving it");
}

void test_resident_routes() {
    basalt::models::mistral5::ResidentRoutes routes;
    routes.reset(2);
    auto sample = [&](uint32_t a, uint32_t b, bool complete = true) {
        return routes.sample([&](uint32_t* dst, size_t n) {
            if (n != 2) return false;
            dst[0] = a;
            if (!complete) return false;
            dst[1] = b;
            return true;
        });
    };
    check(sample(0xfffffffeu, 7) && routes.delta == std::vector<uint32_t>{0xfffffffeu, 7}, "first route counts");
    check(!sample(0, 0, false), "a partial read publishes no interval");
    check(sample(1, 9) && routes.delta == std::vector<uint32_t>{3, 2}, "wrap and missed interval counted once");
    check(sample(1, 9) && routes.delta == std::vector<uint32_t>{0, 0}, "idle interval does not replay routes");
    routes.reset(2);
    check(sample(1, 9) && routes.delta == std::vector<uint32_t>{1, 9}, "reset drops the previous counters");
}

}  // namespace

void check_slot_changes() {
    using basalt::models::mistral5::SlotChanges;
    // Include a tail shorter than a block and changes spanning the boundary.
    for (int n : {1, 15, 16, 17, 31, 32, 33, 512}) {
        std::vector<int32_t> old(n, -1), primary(old), ram(old), peer(old);
        SlotChanges changes{primary, old, ram, old, peer, old};
        check(changes.next(0, n) == n, "unchanged maps");
        for (auto* map : {&primary, &ram, &peer}) {
            for (int j = 0; j < n; ++j) {
                (*map)[j] = 9;
                check(changes.next(0, n) == j, "main, RAM or peer slot moved");
                check(changes.next(j + 1, n) == n, "unchanged tail");
                (*map)[j] = -1;
            }
        }
        primary[0] = 5;
        peer[n - 1] = 7;
        check(changes.next(0, n) == 0, "first entry");
        if (n > 1) check(changes.next(1, n) == n - 1, "last entry after another change");
    }
}

int main() {
    check_slot_changes();
    test_resident_routes();
    test_peer_window();
    test_decode_plan();
    for (int64_t bucket : {1024, 2048, 8192, 16384, 262144}) {
        for (int steps = 1; steps <= 3; ++steps) {
            const auto gpu = draft_graph_key(bucket, steps, false, false);
            const auto ram = draft_graph_key(bucket, steps, true, true);
            const auto off = draft_graph_key(bucket, steps, false, true);
            check(off != gpu && off != ram && draft_graph_keys(off) == bucket, "doorbell and RAM policies distinguish drafts");
            check(gpu != ram, "different RAM policies need different graphs");
            check(draft_graph_keys(gpu) == bucket, "retain current GPU draft bucket");
            check(draft_graph_keys(ram) == bucket, "retain current RAM draft bucket");
            check(draft_graph_keys(ram) != 2 * bucket, "evict old bucket when context doubles");
        }
    }
    constexpr size_t kTotal = 8;

    // Empty table: never reports all_on_card.
    {
        ResidencyState empty;
        empty.reset(0);
        const size_t next = empty.begin_refresh(false);
        empty.commit(0, next);
        check(empty.on_card_count == 0 && !empty.all_on_card, "tab_n == 0 stays false");
    }

    // Main transition sequence: full (1) -> unchanged -> tab_n - 1 (0) -> partial lend (0)
    // -> incremental swaps (0) -> full refill via incremental (1) -> partial (0) -> full refill via rebuild (1).
    ResidencyState st;
    st.reset(kTotal);
    const std::vector<uint8_t> full(kTotal, 1);
    run_full(st, full);
    check(st.on_card_count == kTotal && st.on_card_count == recount(st.on_card), "initial full count matches recount");
    check(st.all_on_card, "initial full sets all_on_card");
    const uint64_t k_full = single_window_graph_key(262144, st.all_on_card, 1, 4);
    const std::vector<uint64_t> bk_full = make_batch_key(262144, true, st.all_on_card);

    // Unchanged incremental refresh keeps count and restores all_on_card.
    run_incremental(st, full, full);
    check(st.on_card_count == kTotal && st.on_card_count == recount(st.on_card), "unchanged incremental count");
    check(st.all_on_card, "unchanged incremental keeps all_on_card");

    // tab_n - 1 boundary: one expert off card flips both keys to 0.
    std::vector<uint8_t> minus_one = full;
    minus_one[3] = 0;
    run_incremental(st, full, minus_one);
    check(st.on_card_count == kTotal - 1 && st.on_card_count == recount(st.on_card), "tab_n - 1 count matches recount");
    check(!st.all_on_card, "tab_n - 1 clears all_on_card");
    const uint64_t k_part = single_window_graph_key(262144, st.all_on_card, 1, 4);
    const std::vector<uint64_t> bk_part = make_batch_key(262144, true, st.all_on_card);
    check(k_part != k_full, "single-window key flips 1 -> 0");
    check(bk_part != bk_full, "batch key flips 1 -> 0");

    // Partial lend (full rebuild after prompt_begin): 3 of 8 on card.
    const std::vector<uint8_t> lent{1, 0, 1, 0, 0, 1, 0, 0};
    run_full(st, lent);
    check(st.on_card_count == 3 && st.on_card_count == recount(st.on_card), "partial lend count matches recount");
    check(!st.all_on_card, "partial lend keeps all_on_card false");

    // Incremental slot swaps: promote 2, evict 1, plus redundant same-value updates.
    const std::vector<uint8_t> swapped{1, 1, 0, 0, 1, 1, 0, 0};
    {
        size_t next_on = st.begin_refresh(true);
        st.update_entry(0, 1, true, next_on);  // 1 -> 1 (unchanged)
        st.update_entry(1, 1, true, next_on);  // 0 -> 1
        st.update_entry(2, 0, true, next_on);  // 1 -> 0
        st.update_entry(3, 0, true, next_on);  // 0 -> 0 (unchanged)
        st.update_entry(4, 1, true, next_on);  // 0 -> 1
        st.commit(kTotal, next_on);
    }
    check(st.on_card_count == 4 && st.on_card_count == recount(st.on_card), "incremental swap count matches recount");
    check(!st.all_on_card, "incremental swap stays partial");

    // Incremental refill back to 8/8: all_on_card flips 0 -> 1 and keys return to k_full / bk_full.
    run_incremental(st, swapped, full);
    check(st.on_card_count == kTotal && st.on_card_count == recount(st.on_card), "incremental refill matches recount");
    check(st.all_on_card, "incremental refill flips all_on_card 0 -> 1");
    check(single_window_graph_key(262144, st.all_on_card, 1, 4) == k_full &&
              single_window_graph_key(262144, st.all_on_card, 1, 4) != k_part,
          "single-window key returns to 1 after incremental refill");
    check(make_batch_key(262144, true, st.all_on_card) == bk_full &&
              make_batch_key(262144, true, st.all_on_card) != bk_part,
          "batch key returns to 1 after incremental refill");

    // Full non-incremental refill (models reclaim + grow + prompt_begin): partial -> full (0 -> 1).
    const std::vector<uint8_t> partial5{1, 1, 1, 0, 1, 0, 1, 0};
    run_full(st, partial5);
    check(st.on_card_count == 5 && !st.all_on_card, "second partial lend clears all_on_card");
    run_full(st, full);
    check(st.on_card_count == kTotal && st.all_on_card, "full rebuild refill restores all_on_card 0 -> 1");
    check(single_window_graph_key(262144, st.all_on_card, 1, 4) == k_full, "single-window key restored after full rebuild");
    check(make_batch_key(262144, true, st.all_on_card) == bk_full, "batch key restored after full rebuild");

    // Failed full refresh from all_on_card == true resets all_on_card to false; full retry recovers.
    {
        size_t next_on = st.begin_refresh(false);
        st.update_entry(0, 1, false, next_on);
        st.update_entry(1, 0, false, next_on);
        st.fail();
        check(!st.all_on_card, "failed full refresh leaves all_on_card false");
        check(single_window_graph_key(262144, st.all_on_card, 1, 4) == k_part, "failed refresh uses partial single-window key");
        check(make_batch_key(262144, true, st.all_on_card) == bk_part, "failed refresh uses partial batch key");
        run_full(st, full);
        check(st.on_card_count == kTotal && st.all_on_card && st.on_card_count == recount(st.on_card),
              "full retry after failed full refresh restores 8/8");
    }

    // Failed incremental refresh resets all_on_card to false; full retry recovers cleanly.
    {
        size_t next_on = st.begin_refresh(true);
        st.update_entry(2, 0, true, next_on);
        st.fail();
        check(!st.all_on_card, "failed incremental refresh leaves all_on_card false");
        run_full(st, full);
        check(st.on_card_count == kTotal && st.all_on_card && st.on_card_count == recount(st.on_card),
              "full retry after failed incremental refresh restores 8/8");
    }

    // Single-window and batch key non-collision checks.
    for (int64_t keys : {int64_t{1024}, int64_t{262144}}) {
        for (int head : {0, 1, 16}) {
            for (int rows : {1, 4, 16}) {
                const uint64_t a = single_window_graph_key(keys, false, head, rows);
                const uint64_t b = single_window_graph_key(keys, true, head, rows);
                check(a != b && ((a >> 16) & 1u) == 0 && ((b >> 16) & 1u) == 1,
                      "single-window bit 16 distinguishes residency without collision");
                const uint64_t v = single_window_graph_key(keys, false, head, rows, 1), d = single_window_graph_key(keys, false, head, rows, 2);
                check(v != a && v != b && d != a && d != b && d != v && v != single_window_graph_key(keys, true, head, rows, 1),
                      "single-window bit 15 distinguishes the two-stage head without collision");
                check(single_window_graph_keys(a) == keys && single_window_graph_keys(b) == keys &&
                          single_window_graph_keys(v) == keys && single_window_graph_keys(d) == keys,
                      "single_window_graph_keys extracts exact keys bucket regardless of residency bit");
            }
        }
    }
    const auto b00 = make_batch_key(1024, false, false);
    const auto b01 = make_batch_key(1024, false, true);
    const auto b10 = make_batch_key(1024, true, false);
    const auto b11 = make_batch_key(1024, true, true);
    check(b00 != b01 && b00 != b10 && b00 != b11 && b01 != b10 && b01 != b11 && b10 != b11,
          "batch keys are distinct across all (any_head, all_on_card) pairs");

    // Automatic VRAM placement: only explicit VRAM/diagnostic overrides disable KV-tail lending;
    // host-RAM budgeting (--resident-budget-gib) leaves automatic VRAM placement enabled.
    check(automatic_vram_placement(0, false, -1, -1), "default placement is automatic");
    check(!automatic_vram_placement(64, false, -1, -1), "explicit --expert-cache disables automatic VRAM placement");
    check(!automatic_vram_placement(0, true, -1, -1), "--diag-tier-frozen disables automatic VRAM placement");
    check(!automatic_vram_placement(0, false, 0, -1), "--diag-tier-vram disables automatic VRAM placement");
    check(!automatic_vram_placement(0, false, -1, 0), "--diag-tier-ram disables automatic VRAM placement");

    std::printf(g_fail ? "FAIL (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
