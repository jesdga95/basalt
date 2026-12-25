// src/models/mistral5/residency_test.cpp - checks on_card_count / all_on_card accounting and graph keys across
// full -> partial lend -> incremental swaps -> full refill transitions, failed refreshes, and boundary cases.
#include "models/mistral5/residency.hpp"
#include "models/mistral5/split_graph.hpp"

#include <cstdio>
#include <memory>
#include <type_traits>
#include <vector>
namespace {
using basalt::models::mistral5::DecodePlan;
using basalt::models::mistral5::ResidencyState;
using basalt::models::mistral5::append_batch_graph_key;
using basalt::models::mistral5::single_window_graph_key;
using basalt::models::mistral5::single_window_graph_keys;
using basalt::models::mistral5::draft_graph_key;
using basalt::models::mistral5::draft_graph_keys;
using basalt::models::mistral5::draft_graph_keys;
using basalt::models::mistral5::SplitBatchGraphInput;
using basalt::models::mistral5::SplitGraphCache;
using basalt::models::mistral5::SplitGraphKey;
using basalt::models::mistral5::SplitGraphSet;
using basalt::models::mistral5::SplitHopTransport;
using basalt::models::mistral5::split_batch_graph_key;
using basalt::models::mistral5::split_decode_graph_key;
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
void test_split_decode_graph_key_fields() {
    // Every scalar in `fields` (in order), `keys` alone in `bucket`.
    const SplitGraphKey base = split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped);
    check(base.fields == std::vector<uint64_t>{1, 1, 0, 1, 2, 0, 0, 1} && base.bucket == std::vector<int64_t>{2048},
          "split_decode_graph_key stores every scalar in order and keys as the bucket");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) == base,
          "split_decode_graph_key is deterministic for identical scalars");
    check(split_decode_graph_key(1, 4096, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped).fields == base.fields &&
              split_decode_graph_key(1, 4096, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped).bucket == std::vector<int64_t>{4096},
          "decode keys change only the bucket when only keys change");
    check(split_decode_graph_key(0, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes card");
    check(split_decode_graph_key(1, 4096, true, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes keys bucket");
    check(split_decode_graph_key(1, 2048, false, false, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes all_on_card");
    check(split_decode_graph_key(1, 2048, true, true, 1, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes off_card");
    check(split_decode_graph_key(1, 2048, true, false, 2, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes head");
    check(split_decode_graph_key(1, 2048, true, false, 0, 2, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes head 0");
    check(split_decode_graph_key(1, 2048, true, false, 1, 3, 0, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes rows");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 1, false, SplitHopTransport::kAsyncMapped) != base &&
              split_decode_graph_key(1, 2048, true, false, 1, 2, 2, false, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes vhead");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 0, true, SplitHopTransport::kAsyncMapped) != base,
          "split_decode_graph_key distinguishes adapted");
    check(split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kLegacyMapped) != base &&
              split_decode_graph_key(1, 2048, true, false, 1, 2, 0, false, SplitHopTransport::kPeer) != base,
          "split_decode_graph_key distinguishes scalar copy_out transport");
}

void test_split_batch_graph_key_fields() {
    // Every staged scalar in `fields` (in order), the ordered segment-key list in `bucket`.
    SplitBatchGraphInput in;
    in.card = 0;
    in.session_ids = {11, 22};
    in.row0 = {0, 4};
    in.rows = {4, 2};
    in.heads = {1, 0};
    in.adapters = {-1, 3};
    in.positions = {31, 47};
    in.keys = {1024, 2048};
    in.all_on_card = true;
    in.off_card = false;
    in.total_rows = 6;
    in.copy_out = SplitHopTransport::kLegacyMapped;
    const SplitGraphKey bbase = split_batch_graph_key(in);
    check(bbase.fields == std::vector<uint64_t>{0, 11, 22, 0, 4, 4, 2, 1, 0, 0xFFFFFFFFull, 3, 31, 47, 1, 0, 6, 0} &&
              bbase.bucket == std::vector<int64_t>{1024, 2048},
          "split_batch_graph_key stores every staged scalar in order and segment keys as the bucket");
    check(split_batch_graph_key(in) == bbase, "split_batch_graph_key is deterministic for identical input");
    const auto mutated = [&](auto fn) {
        SplitBatchGraphInput m = in;
        fn(m);
        return split_batch_graph_key(m);
    };
    check(mutated([](SplitBatchGraphInput& m) { m.keys[1] = 1024; }).fields == bbase.fields,
          "batch keys change only the bucket when only segment keys change");
    check(mutated([](SplitBatchGraphInput& m) { m.card = 1; }) != bbase, "split_batch_graph_key distinguishes card");
    check(mutated([](SplitBatchGraphInput& m) { m.session_ids[0] = 12; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.session_ids[1] = 23; }) != bbase,
          "split_batch_graph_key distinguishes session ids");
    check(mutated([](SplitBatchGraphInput& m) { m.row0[0] = 1; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.row0[1] = 5; }) != bbase,
          "split_batch_graph_key distinguishes row ranges (row0)");
    check(mutated([](SplitBatchGraphInput& m) { m.rows[0] = 3; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.rows[1] = 3; }) != bbase,
          "split_batch_graph_key distinguishes row ranges (rows)");
    check(mutated([](SplitBatchGraphInput& m) { m.heads[0] = 0; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.heads[1] = 1; }) != bbase,
          "split_batch_graph_key distinguishes heads");
    check(mutated([](SplitBatchGraphInput& m) { m.adapters[0] = 3; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.adapters[1] = -1; }) != bbase,
          "split_batch_graph_key distinguishes adapters");
    check(mutated([](SplitBatchGraphInput& m) { m.positions[0] = 30; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.positions[1] = 48; }) != bbase,
          "split_batch_graph_key distinguishes staged positions");
    check(mutated([](SplitBatchGraphInput& m) { m.keys[0] = 512; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.keys[1] = 1024; }) != bbase,
          "split_batch_graph_key distinguishes segment keys");
    const SplitGraphKey swapped = mutated([](SplitBatchGraphInput& m) { std::swap(m.keys[0], m.keys[1]); });
    check(swapped != bbase && swapped.bucket == std::vector<int64_t>{2048, 1024},
          "split_batch_graph_key bucket order is the segment order");
    check(mutated([](SplitBatchGraphInput& m) { m.all_on_card = false; }) != bbase,
          "split_batch_graph_key distinguishes that card's all_on_card");
    check(mutated([](SplitBatchGraphInput& m) { m.off_card = true; }) != bbase,
          "split_batch_graph_key distinguishes that card's off_card");
    check(mutated([](SplitBatchGraphInput& m) { m.total_rows = 7; }) != bbase, "split_batch_graph_key distinguishes total_rows");
    check(mutated([](SplitBatchGraphInput& m) { m.copy_out = SplitHopTransport::kAsyncMapped; }) != bbase &&
              mutated([](SplitBatchGraphInput& m) { m.copy_out = SplitHopTransport::kPeer; }) != bbase,
          "split_batch_graph_key distinguishes copy_out");
}

void test_split_graph_cache_ownership() {
    static_assert(std::is_move_constructible_v<SplitGraphSet> && !std::is_copy_constructible_v<SplitGraphSet>,
                  "SplitGraphSet is move-only: a cache owns its graphs, they are never copied between cards/stages");
    static_assert(std::is_same_v<decltype(SplitGraphSet::finish_head), std::optional<basalt::core::CapturedGraph>>,
                  "finish_head is optional: only card 0's set may hold one");
    // One cache per card for decode and for serial batch, plus two stage caches:
    // none of these containers may share entries, marks or evictions.
    std::vector<std::unique_ptr<SplitGraphCache>> decode(2), serial(2), stage0, stage1;
    for (auto& c : decode) c = std::make_unique<SplitGraphCache>();
    for (auto& c : serial) c = std::make_unique<SplitGraphCache>();
    stage0.push_back(std::make_unique<SplitGraphCache>());
    stage1.push_back(std::make_unique<SplitGraphCache>());
    const SplitGraphKey k0 = split_decode_graph_key(0, 1024, true, false, 1, 1, 0, false, SplitHopTransport::kLegacyMapped);
    const SplitGraphKey k1 = split_decode_graph_key(1, 1024, true, false, 1, 1, 0, false, SplitHopTransport::kLegacyMapped);
    check(k0 != k1, "decode keys for different cards differ");
    // Card 0 alone may hold a finish_head: its set carries one, card 1's does not.
    SplitGraphSet head_set;
    head_set.finish_head = basalt::core::CapturedGraph{};
    const SplitGraphSet& inserted0 = decode[0]->insert(k0, std::move(head_set));
    check(inserted0.finish_head.has_value() && !inserted0.body.valid(), "card 0's set holds an (uncaptured) finish_head");
    SplitGraphSet plain;
    const SplitGraphSet& inserted1 = decode[1]->insert(k1, std::move(plain));
    check(!inserted1.finish_head.has_value(), "a nonzero card's set holds no finish_head");
    check(decode[0]->any_finish_head() && !decode[1]->any_finish_head(), "only the card-0 cache holds a finish_head");
    check(decode[0]->find(k0) != nullptr && decode[0]->find(k1) == nullptr && decode[1]->find(k0) == nullptr &&
              decode[1]->find(k1) != nullptr,
          "each card's cache finds only its own key");
    check(decode[0]->size() == 1 && decode[1]->size() == 1 && serial[0]->size() == 0 && serial[1]->size() == 0,
          "decode and serial-batch caches start independent");
    check(decode[0]->evict_bucket({2048}) == 1 && decode[0]->size() == 0 && decode[1]->size() == 1,
          "evicting one card's stale bucket leaves the other card's cache alone");
    // Stage caches are distinct: entries and marks do not leak between stages.
    stage0[0]->mark_direct(k0);
    stage1[0]->mark_nocapture(k0);
    check(stage0[0]->direct(k0) && !stage0[0]->nocapture(k0) && !stage1[0]->direct(k0) && stage1[0]->nocapture(k0),
          "direct/nocapture marks are per stage cache");
    stage0[0]->insert(k0, SplitGraphSet{});
    check(stage0[0]->find(k0) != nullptr && stage1[0]->find(k0) == nullptr && serial[0]->find(k0) == nullptr,
          "a stage-0 entry is invisible to stage 1 and to the serial batch cache");
    // Serial batch keys live in their own cache, not in the decode caches.
    SplitBatchGraphInput bin;
    bin.card = 0;
    bin.session_ids = {11};
    bin.row0 = {0};
    bin.rows = {1};
    bin.heads = {1};
    bin.adapters = {-1};
    bin.positions = {31};
    bin.keys = {1024};
    bin.total_rows = 1;
    const SplitGraphKey kb = split_batch_graph_key(bin);
    serial[0]->insert(kb, SplitGraphSet{});
    check(serial[0]->find(kb) != nullptr && decode[0]->find(kb) == nullptr && decode[1]->find(kb) == nullptr &&
              stage0[0]->find(kb) == nullptr,
          "a serial-batch entry is invisible to decode and stage caches");
    SplitBatchGraphInput bin2 = bin;
    bin2.keys = {2048};
    serial[0]->insert(split_batch_graph_key(bin2), SplitGraphSet{});
    check(serial[0]->size() == 2 && serial[0]->evict_bucket({1024}) == 1 && serial[0]->size() == 1 &&
              serial[0]->find(kb) != nullptr,
          "serial-batch evict_bucket keeps only the retained segment-key bucket");
    stage0[0]->clear();
    check(stage0[0]->size() == 0 && !stage0[0]->direct(k0) && serial[0]->size() == 1 && decode[1]->size() == 1,
          "clearing one stage cache leaves the other caches and marks alone");
}


}  // namespace

int main() {
    test_decode_plan();
    test_split_decode_graph_key_fields();
    test_split_batch_graph_key_fields();
    test_split_graph_cache_ownership();
    for (int64_t bucket : {1024, 2048, 8192, 16384, 262144}) {
        for (int steps = 1; steps <= 3; ++steps) {
            const auto gpu = draft_graph_key(bucket, steps, false);
            const auto ram = draft_graph_key(bucket, steps, true);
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

    std::printf(g_fail ? "FAIL (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
