// src/models/mistral5/split_test_optional.cpp - host tests of split planning: the blocks' ranges, bytes and cells, the local MoE
// and state indices, the cut's refusals and flags, and the room and need accounting, over synthetic geometries.
#include "basalt/kernels/mx_vhead.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"
#include "models/mistral5/split_test_fixtures.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

bool same_required_state(const SplitPlan& a, const SplitPlan& b) {
    return a.spec.fixed == b.spec.fixed && a.spec.layer == b.spec.layer && a.cut.first == b.cut.first &&
           a.cut.need == b.cut.need && a.cut.error == b.cut.error && a.layer_experts == b.layer_experts &&
           a.fixed_experts == b.fixed_experts && a.block_begin == b.block_begin && a.block_end == b.block_end &&
           a.moe_lo == b.moe_lo && a.tier_n == b.tier_n && a.gdp_lo == b.gdp_lo && a.gdp_n == b.gdp_n &&
           a.sdsa_lo == b.sdsa_lo && a.sdsa_n == b.sdsa_n && a.diag_same == b.diag_same;
}

bool same_required_plan(const SplitPlan& a, const SplitPlan& b) {
    return same_required_state(a, b) && a.spec.room == b.spec.room && a.room == b.room;
}


// Device VRAM only: transport enable/budgets and pinned host staging are not
// priced against a card's room.
uint64_t optional_card_bytes(const SplitOptionalCardPlan& c) {
    return c.vhead_proxy + c.vhead_scratch + c.window_device_bytes + c.prompt_device_bytes + c.batch_scratch +
           c.prefill_pass_bytes;
}

uint64_t optional_host_staging_bytes(const SplitOptionalCardPlan& c) {
    return c.window_host_staging + c.prompt_host_staging;
}

void clear_optional_transport(SplitOptionalCardPlan& c) {
    c.window_transport = 0;
    c.prompt_transport = 0;
    c.window_host_staging = 0;
    c.prompt_host_staging = 0;
    c.window_device_bytes = 0;
    c.prompt_device_bytes = 0;
}

uint64_t optional_max_bytes(const SplitOptionalPlan& p) {
    uint64_t most = 0;
    for (const SplitOptionalCardPlan& c : p.cards) most = std::max(most, optional_card_bytes(c));
    return most;
}

bool same_optional_bytes(const SplitOptionalPlan& a, const SplitOptionalPlan& b) {
    if (a.cards.size() != b.cards.size()) return false;
    for (size_t c = 0; c < a.cards.size(); ++c) {
        const SplitOptionalCardPlan& x = a.cards[c];
        const SplitOptionalCardPlan& y = b.cards[c];
        if (x.vhead_proxy != y.vhead_proxy || x.vhead_scratch != y.vhead_scratch ||
            x.window_transport != y.window_transport || x.prompt_transport != y.prompt_transport ||
            x.window_host_staging != y.window_host_staging || x.prompt_host_staging != y.prompt_host_staging ||
            x.window_device_bytes != y.window_device_bytes || x.prompt_device_bytes != y.prompt_device_bytes ||
            x.batch_scratch != y.batch_scratch || x.prefill_pass_bytes != y.prefill_pass_bytes)
            return false;
    }
    return true;
}

struct OptionalTestCase {
    Geometry g;
    Pack pack;
    std::vector<model::GpuCards::Card> cards;
    model::LoadRequest req;
};

OptionalTestCase make_optional_test_case(bool with_experts) {
    OptionalTestCase f;
    f.g = base_geometry();
    add_block(f.g, Kind::Gdp, true);
    add_block(f.g, Kind::Sdsa, false);
    f.pack = make_pack(f.g, kBlockBytes);
    f.cards = make_cards(2, 64 * kGiB);
    f.req = equal_request(2);
    f.req.gpus.diag_cut = with_experts ? 0 : 1;
    f.req.diag_tier_frozen = false;
    f.req.resident_budget = 0;
    f.req.expert_cache = 0;
    f.req.diag_tier_vram = -1;
    f.req.diag_tier_ram = -1;
    f.req.reproducible = false;
    if (with_experts) f.pack.experts.assign((size_t) f.g.n_moe, ExpertLayer{39, 39, 0, 8 * kMiB});
    return f;
}

SplitOptionalPlanInput optional_input(int cards) {
    SplitOptionalPlanInput in;
    in.enabled = true;
    in.p2p = true;
    in.window_rows = 64;
    in.prompt_rows = 4096;
    in.vram_resident.assign((size_t) cards, true);
    in.sector_resident.assign((size_t) cards, true);
    in.shared_pool = false;
    in.shared_cluster = false;
    in.fixed_tier = false;
    in.sector_capable = true;
    return in;
}

SplitOptionalPlan optional_plan_for(const OptionalTestCase& f, const SplitPlan& required,
                                    const std::vector<uint64_t>& free, int64_t ctx, int slots, int batch_rows, bool mtp,
                                    const SplitOptionalPlanInput& input) {
    return split_optional_plan_of(required, f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, free, f.cards,
                                  false, 256, 0, &input);
}

bool required_kv_matches(const OptionalTestCase& f, const SplitPlan& required, int64_t ctx, int slots) {
    const int state_slots = (f.req.diag_tier_frozen && slots > 1) ? slots : 1;
    if (required.spec.layer.size() != f.g.blocks.size() || required.layer_experts.size() != f.g.blocks.size())
        return false;
    for (size_t i = 0; i < f.g.blocks.size(); ++i) {
        const int moe = f.g.blocks[i].moe;
        const uint64_t expert = moe >= 0 && moe < (int) f.pack.experts.size()
                                    ? f.pack.experts[(size_t) moe].blob_bytes * (uint64_t) f.g.n_expert
                                    : 0;
        if (required.layer_experts[i] != expert) return false;
        const uint64_t want = block_weight_bytes(f.pack, f.g.blocks[i]) + expert +
                              block_kv_state_bytes(f.g, KvFmt::Fp8, f.g.blocks[i], ctx, state_slots, kRows);
        if (required.spec.layer[i] != want) return false;
    }
    return true;
}


void test_optional_hop_transport() {
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;   // a real, nonzero expert allocation without threshold drift
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const std::vector<uint64_t> free = equal_free(2, 64 * kGiB);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false, free,
                                                      f.cards, false, 256);
    check(required.ok(), "the per-hop fixture has a valid required split");
    if (!required.ok()) return;
    SplitOptionalPlanInput in = optional_input(2);
    const uint64_t window_b = (uint64_t) in.window_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    const uint64_t prompt_b = (uint64_t) in.prompt_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    const uint64_t slice_b =
        split_handoff_streams_bytes(std::min(in.prompt_rows, kSplitAsyncSliceRows), f.g.n_embd);

    in.p2p = false;   // the per-hop vector, not an all-pairs P2P flag, drives transport planning
    in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kAsyncMapped};
    const SplitOptionalPlan mixed = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(!mixed.prefill_pipeline && !mixed.batch_pipeline && mixed.cards[0].prompt_transport == 4 * prompt_b &&
              mixed.cards[1].prompt_transport == 2 * slice_b && mixed.cards[1].prompt_host_staging == 2 * slice_b &&
              mixed.cards[0].prompt_device_bytes == 0 && mixed.cards[1].prompt_device_bytes == 2 * prompt_b,
          "peer keeps its prompt budget and charges device buffers to the destination; async keeps a two-slice host budget");
    check(mixed.cards[0].window_transport == 4 * window_b && mixed.cards[1].window_transport == 4 * window_b &&
              mixed.cards[0].window_device_bytes == 0 && mixed.cards[1].window_device_bytes == 2 * window_b &&
              mixed.cards[1].window_host_staging == 2 * window_b,
          "each eligible hop gets its own transport allocation, peer device bytes on the destination");

    in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kLegacyMapped};
    const SplitOptionalPlan partial = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(!partial.prefill_pipeline && !partial.batch_pipeline,
          "a legacy hop keeps the serial path without disabling other hops' transport plan");
    check(partial.cards[0].window_transport == 4 * window_b && partial.cards[1].window_transport == 0 &&
              partial.cards[0].prompt_transport == 4 * prompt_b && partial.cards[1].prompt_transport == 0 &&
              partial.cards[1].prompt_device_bytes == 2 * prompt_b && partial.cards[0].prompt_device_bytes == 0 &&
              partial.cards[1].window_host_staging == 0 && partial.cards[1].prompt_host_staging == 0,
          "partial mesh accounting follows each hop rather than an all-pairs gate");

    in.hop_transport = {SplitHopTransport::kAsyncMapped, SplitHopTransport::kAsyncMapped};
    const SplitOptionalPlan mapped = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(!mapped.prefill_pipeline && !mapped.batch_pipeline && mapped.cards[0].prompt_transport == 2 * slice_b &&
              mapped.cards[1].prompt_transport == 2 * slice_b &&
              mapped.cards[0].prompt_host_staging == 2 * slice_b && mapped.cards[1].prompt_host_staging == 2 * slice_b &&
              mapped.cards[0].prompt_device_bytes == 0 && mapped.cards[1].prompt_device_bytes == 0 &&
              mapped.cards[0].window_device_bytes == 0 && mapped.cards[1].window_device_bytes == 0,
          "async-mapped hops keep their enable budget as host staging and charge no device VRAM");

    in.hop_transport = {SplitHopTransport::kLegacyMapped, SplitHopTransport::kLegacyMapped};
    const SplitOptionalPlan serial = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, in);
    check(!serial.prefill_pipeline && !serial.batch_pipeline && serial.cards[0].window_transport == 0 &&
              serial.cards[1].window_transport == 0 && serial.cards[0].prompt_transport == 0 &&
              serial.cards[1].prompt_transport == 0 && serial.cards[0].prompt_device_bytes == 0 &&
              serial.cards[1].prompt_device_bytes == 0 && serial.cards[0].prompt_host_staging == 0 &&
              serial.cards[1].prompt_host_staging == 0,
          "legacy-only hops retain the serial path and admit no optional transport buffers");
}


void test_prompt_path_reserve_real() {
    // Real PromptPath statics through model_mistral5 (real prompt.cpp), not the memory_plan_test stubs.
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    const int64_t ctx = 1024;
    const int home_rows = PromptPath::kHomeChunk;
    const int short_rows = 4096;
    const uint64_t home_buffer = PromptPath::buffer_bytes(g, ctx, home_rows);
    const uint64_t home_reserve = PromptPath::reserve_bytes(g, ctx);
    const uint64_t margin = home_reserve > home_buffer ? home_reserve - home_buffer : 0;
    const uint64_t row_bytes = PromptPath::pass_row_bytes(g);
    check(row_bytes == (uint64_t) kStreams * (uint64_t) g.n_embd * sizeof(float) + 2 * sizeof(int32_t),
          "real PromptPath pass_row_bytes follows the streams and row-table formula");
    check(home_reserve == home_buffer + 256 * kMiB,
          "real PromptPath home reservation is the home buffer plus the 256 MiB launch margin");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 1) == home_reserve,
          "real PromptPath one-pass home reservation equals reserve_bytes");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 3) == home_reserve + 2 * (uint64_t) home_rows * row_bytes,
          "real PromptPath three-pass home reservation adds two pass rows");
    const uint64_t short_buffer = PromptPath::buffer_bytes(g, ctx, short_rows);
    const uint64_t short_one = PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 1);
    check(short_one == short_buffer + margin,
          "real PromptPath different-row one-pass reservation preserves the home margin");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 2) == short_one + (uint64_t) short_rows * row_bytes,
          "real PromptPath two-pass different-row reservation adds one pass row");
    check(reserve_bytes_for_rows(g, ctx, home_rows, 3) == PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 3) &&
          reserve_bytes_for_rows(g, ctx, short_rows, 2) == PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 2),
          "the split planner's reserve_bytes_for_rows forwards the real PromptPath reservation");
    check(PromptPath::reserve_bytes_for_rows(g, ctx, home_rows, 0) == home_reserve,
          "real PromptPath clamps a zero pass count to one pass");
}

void test_optional_plan_preserves_required_state() {
    OptionalTestCase f = make_optional_test_case(true);
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const bool mtp = false;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, free,
                                                      f.cards, false, 256);
    check(required.ok(), "the optional fixture has a valid required split");
    if (!required.ok()) return;
    check(std::any_of(required.layer_experts.begin(), required.layer_experts.end(), [](uint64_t b) { return b > 0; }),
          "the fixture contains real planned expert residency");

    SplitOptionalPlanInput input = optional_input(2);
    SplitOptionalPlanInput off_input = input;
    off_input.enabled = false;
    check(required_kv_matches(f, required, ctx, slots),
          "the required plan's layer, KV, and expert bytes match independent recomputation from the fixture");
    const SplitPlan snapshot = required;   // snapshot before optional planning
    const SplitOptionalPlan on = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, input);
    check(same_required_plan(snapshot, required) && required_kv_matches(f, required, ctx, slots) &&
              on.prompt_rows == input.prompt_rows && input.prompt_rows != PromptPath::kHomeChunk,
          "optional-on preserves the required plan, rooms, KV/expert bytes, and non-home prompt rows");
    const SplitOptionalPlan off = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, off_input);
    check(same_required_plan(snapshot, required) && required_kv_matches(f, required, ctx, slots) &&
              off.prompt_rows == input.prompt_rows && optional_max_bytes(off) == 0 && !off.batch_pipeline &&
              !off.prefill_pipeline && !off.sector_packing && !off.automatic_copies && off.prefill_pass_count == 1,
          "optional-off preserves the required plan, rooms, KV/expert bytes, and prompt rows with zero optional storage");
    if (on.cards.size() != 2) {
        check(false, "the optional plan has one entry per card");
        return;
    }

    const uint64_t window_b = (uint64_t) input.window_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    const uint64_t prompt_b = (uint64_t) input.prompt_rows * (uint64_t) kStreams * (uint64_t) f.g.n_embd * sizeof(float);
    check(window_b == split_handoff_streams_bytes(input.window_rows, f.g.n_embd) &&
              on.cards[0].window_transport == 4 * window_b && on.cards[0].prompt_transport == 4 * prompt_b &&
              on.cards[0].window_device_bytes == 2 * window_b && on.cards[1].window_device_bytes == 2 * window_b &&
              on.cards[0].prompt_device_bytes == 2 * prompt_b && on.cards[1].prompt_device_bytes == 2 * prompt_b &&
              on.cards[0].window_host_staging == 0 && on.cards[1].window_host_staging == 0 &&
              on.cards[0].prompt_host_staging == 0 && on.cards[1].prompt_host_staging == 0,
          "peer transport uses actual rows and charges two destination device slots per hop, no host staging");
    for (int c = 0; c < 2; ++c) {
        check(on.cards[(size_t) c].batch_scratch == 0 && on.cards[(size_t) c].prefill_pass_bytes == 0 &&
                  on.cards[(size_t) c].prompt_transport == 4 * prompt_b &&
                  on.cards[(size_t) c].prompt_device_bytes == 2 * prompt_b &&
                  optional_host_staging_bytes(on.cards[(size_t) c]) == 0,
              "unlanded batch/prefill budgets stay zero while landed peer prompt transport is planned per hop");
    }
}

void test_optional_plan_sheds_in_priority_order() {
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;   // real expert bytes, small enough to keep threshold residency fixed
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const bool mtp = false;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, free,
                                                      f.cards, false, 256);
    check(required.ok(), "the priority fixture has a valid required split");
    if (!required.ok()) return;
    SplitOptionalPlanInput input = optional_input(2);
    const SplitOptionalPlan all = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, input);
    check(!all.batch_pipeline && !all.prefill_pipeline && all.automatic_copies && all.cards.size() == 2,
          "the priority fixture starts with the unlanded pipelines gated off and automatic copies enabled");
    if (all.cards.size() != 2) return;
    const uint64_t one_scratch = basalt::kernels::mx_vhead_scratch_bytes();
    check(all.cards[0].vhead_scratch == one_scratch, "vhead planning charges a single scratch, not a stage-1 copy");

    SplitOptionalPlan after_batch = all;  // batch pipeline is gated off: shedding it changes nothing
    SplitOptionalPlan after_prefill = after_batch;  // prefill pipeline likewise
    SplitOptionalPlan after_window = after_prefill;
    for (SplitOptionalCardPlan& c : after_window.cards) clear_optional_transport(c);
    SplitOptionalPlan after_vhead = after_window;
    for (SplitOptionalCardPlan& c : after_vhead.cards) {
        c.vhead_proxy = 0;
        c.vhead_scratch = 0;
    }
    const std::vector<SplitOptionalPlan> stages = {all, after_batch, after_prefill, after_window, after_vhead};
    for (int c = 0; c < 2; ++c) {
        for (size_t i = 0; i + 1 < stages.size(); ++i) {
            if (optional_card_bytes(stages[i].cards[(size_t) c]) == optional_card_bytes(stages[i + 1].cards[(size_t) c]))
                continue;
            check(optional_card_bytes(stages[i].cards[(size_t) c]) > optional_card_bytes(stages[i + 1].cards[(size_t) c]),
                  "each priority stage releases a nonzero bundle on every card that owns it");
        }
    }

    std::vector<uint64_t> keep(2, 0);
    for (int c = 0; c < 2; ++c) keep[(size_t) c] = free_bytes - required.room[(size_t) c];
    const auto at_spare = [&](int card, uint64_t spare) {
        std::vector<uint64_t> at_free = free;
        at_free[(size_t) card] = required.cut.need[(size_t) card] + keep[(size_t) card] + spare;
        SplitPlan on_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp, at_free,
                                                       f.cards, false, 256);
        check(on_required.ok() && required_kv_matches(f, on_required, ctx, slots) &&
                  same_required_state(required, on_required),
              "each threshold's required plan matches independent recomputation from the fixture");
        check(on_required.room[(size_t) card] == required.cut.need[(size_t) card] + spare &&
                  on_required.spec.room[(size_t) card] == on_required.room[(size_t) card],
              "each threshold preserves the requested room and spare exactly");
        const SplitPlan snapshot = on_required;   // snapshot before optional planning
        SplitOptionalPlanInput off_input = input;
        off_input.enabled = false;
        const SplitOptionalPlan got = optional_plan_for(f, on_required, at_free, ctx, slots, batch_rows, mtp, input);
        check(same_required_plan(snapshot, on_required) && required_kv_matches(f, on_required, ctx, slots) &&
                  got.prompt_rows == input.prompt_rows,
              "optional-on at each threshold preserves the required plan, rooms, KV/expert bytes, and prompt rows");
        const SplitOptionalPlan off = optional_plan_for(f, on_required, at_free, ctx, slots, batch_rows, mtp, off_input);
        check(same_required_plan(snapshot, on_required) && required_kv_matches(f, on_required, ctx, slots) &&
                  off.prompt_rows == input.prompt_rows && optional_max_bytes(off) == 0 && !off.batch_pipeline &&
                  !off.prefill_pipeline && !off.sector_packing && !off.automatic_copies && off.prefill_pass_count == 1,
              "optional-off at each threshold preserves the required plan, rooms, KV/expert bytes, and prompt rows with zero optional bytes");
        return got;
    };

    for (size_t i = 0; i < 4; ++i) {
        for (int c = 0; c < 2; ++c) {
            if (optional_card_bytes(stages[i].cards[(size_t) c]) == optional_card_bytes(stages[i + 1].cards[(size_t) c]))
                continue;
            for (int below = 0; below < 2; ++below) {
                const uint64_t spare = optional_card_bytes(stages[i].cards[(size_t) c]) - (below ? 1 : 0);
                const SplitOptionalPlan got = at_spare(c, spare);
                const SplitOptionalPlan& want = stages[below ? i + 1 : i];
                check(got.batch_pipeline == want.batch_pipeline && got.prefill_pipeline == want.prefill_pipeline &&
                          got.sector_packing == want.sector_packing && got.automatic_copies == want.automatic_copies &&
                          got.prefill_pass_count == want.prefill_pass_count && same_optional_bytes(got, want),
                      "individual and cumulative thresholds shed in batch, prefill, transport, fast-path order");
            }
        }
    }

    std::vector<uint64_t> low_free;
    for (int c = 0; c < 2; ++c) low_free.push_back(required.cut.need[(size_t) c] + keep[(size_t) c] - 1);
    const SplitPlan low_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, mtp,
                                                          low_free, f.cards, false, 256);
    const SplitOptionalPlan low = optional_plan_for(f, low_required, low_free, ctx, slots, batch_rows, mtp, input);
    check(!low_required.ok() && !low.batch_pipeline && !low.prefill_pipeline && !low.sector_packing &&
              !low.automatic_copies && low.prefill_pass_count == 1 && optional_max_bytes(low) == 0 &&
              low.prompt_rows == input.prompt_rows,
          "an infeasible required plan sheds every optional group without changing prompt rows");

    SplitOptionalPlanInput off_card = input;
    off_card.vram_resident[1] = false;
    check(!optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, off_card).batch_pipeline,
          "an off-card expert tier disables the batch pipeline");
    SplitOptionalPlanInput no_p2p = input;
    no_p2p.p2p = false;
    const SplitOptionalPlan serial = optional_plan_for(f, required, free, ctx, slots, batch_rows, mtp, no_p2p);
    check(!serial.batch_pipeline && !serial.prefill_pipeline, "without P2P both pipelines retain the serial path");

    OptionalTestCase release = make_optional_test_case(false);
    release.g.n_moe = 28;
    release.g.n_expert = 512;
    release.g.n_used = 10;
    release.g.n_latent = 768;
    release.g.n_ff_exp = 4096;
    release.g.mtp_layers = 1;
    release.pack.geo = release.g;
    release.pack.experts.assign((size_t) release.g.n_moe + 1, ExpertLayer{39, 39, 0, 8 * kMiB});
    const SplitPlan release_required = split_spec_required_of(release.pack, release.g, release.req, KvFmt::Fp8, ctx, 1, 0,
                                                              true, free, release.cards, false, 256);
    check(release_required.ok(), "the release-geometry optional fixture plans");
    if (!release_required.ok()) return;
    SplitOptionalPlanInput sector = optional_input(2);
    // This positive predicate is deliberately scoped to a future private, non-split tier with Task 11 capability.
    sector.shared_pool = false;
    sector.shared_cluster = false;
    const SplitOptionalPlan positive = optional_plan_for(release, release_required, free, ctx, 1, 0, true, sector);
    check(positive.sector_packing, "the post-Task-11 private-tier predicate admits eligible sector packing");
    const auto sector_off = [&](SplitOptionalPlanInput in, const char* what) {
        check(!optional_plan_for(release, release_required, free, ctx, 1, 0, true, in).sector_packing, what);
    };
    SplitOptionalPlanInput unwired;
    unwired.window_rows = sector.window_rows;
    unwired.prompt_rows = sector.prompt_rows;
    unwired.sector_resident.assign(2, true);
    unwired.sector_capable = true;
    check(!optional_plan_for(release, release_required, free, ctx, 1, 0, true, unwired).sector_packing,
          "default inputs keep sector packing disabled until the real tier capability is wired");
    SplitOptionalPlanInput wired = sector;
    wired.shared_pool = true;    // model_tier.cpp joins split tiers to split_pool_
    wired.shared_cluster = true; // profile_layers makes each split tier an ExpertTier split stage
    sector_off(wired, "the real split-tier wiring keeps sector packing disabled before Task 11");
    SplitOptionalPlanInput bad = sector;
    bad.shared_pool = true;
    sector_off(bad, "a shared expert pool disables sector packing");
    bad = sector;
    bad.shared_cluster = true;
    sector_off(bad, "a shared cluster or split stage disables sector packing");
    bad = sector;
    bad.fixed_tier = true;
    sector_off(bad, "a fixed expert tier disables sector packing");
    bad = sector;
    bad.sector_resident[0] = false;
    sector_off(bad, "an off-card or file-backed expert disables sector packing");
    bad = sector;
    bad.sector_capable = false;
    sector_off(bad, "missing sector hardware or pool capability disables sector packing");
    model::LoadRequest fixed_req = release.req;
    fixed_req.diag_tier_vram = 0;
    check(!split_optional_plan_of(release_required, release.pack, release.g, fixed_req, KvFmt::Fp8, ctx, 1, 0, true, free,
                                  release.cards, false, 256, 0, &sector).sector_packing,
          "the fixed-tier request flag is not bypassed by optional planning");

    std::vector<uint64_t> release_low_free;
    for (int c = 0; c < 2; ++c) {
        const uint64_t release_keep = free_bytes - release_required.room[(size_t) c];
        release_low_free.push_back(release_required.cut.need[(size_t) c] + release_keep - 1);
    }
    const SplitPlan release_low_required = split_spec_required_of(release.pack, release.g, release.req, KvFmt::Fp8, ctx, 1, 0,
                                                                  true, release_low_free, release.cards, false, 256);
    const SplitOptionalPlan release_low =
        optional_plan_for(release, release_low_required, release_low_free, ctx, 1, 0, true, sector);
    check(!release_low.sector_packing && !release_low.automatic_copies,
          "the final fast paths are shed after every byte-carrying group");
}

void test_split_vhead_budget_and_exact_logits() {
    // Eligible single-slot planning: the vhead proxy once on card 0 and one scratch, card 1 none.
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;
    const int64_t ctx = 1024;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, 1, 0, false, free, f.cards, false, 256);
    check(required.ok(), "the vhead budget fixture has a valid required split");
    if (!required.ok()) return;
    const SplitPlan snapshot = required;
    const SplitOptionalPlanInput input = optional_input(2);
    const SplitOptionalPlan single = optional_plan_for(f, required, free, ctx, 1, 0, false, input);
    const uint64_t proxy = basalt::kernels::mx_vproxy_bytes((int) f.g.n_embd, f.g.n_vocab);
    const uint64_t scratch = basalt::kernels::mx_vhead_scratch_bytes();
    check(basalt::kernels::mx_vhead_supported((int) f.g.n_embd, (int) f.g.n_vocab, kRows) &&
              !basalt::kernels::mx_vhead_supported((int) f.g.n_embd, (int) f.g.n_vocab, basalt::kernels::kMxVheadMaxCols + 1) &&
              single.cards.size() == 2 && single.cards[0].vhead_proxy == proxy &&
              single.cards[0].vhead_scratch == scratch && single.cards[1].vhead_proxy == 0 &&
              single.cards[1].vhead_scratch == 0 && same_required_plan(snapshot, required),
          "eligible split planning charges the vhead proxy and one scratch once on card 0, required state unchanged");
    // Multi-slot planning still charges only the single landed vhead scratch.
    const SplitPlan batch_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, 2, 64, false, free, f.cards, false, 256);
    check(batch_required.ok(), "the batch vhead budget fixture has a valid required split");
    if (!batch_required.ok()) return;
    const SplitOptionalPlan batched = optional_plan_for(f, batch_required, free, ctx, 2, 64, false, input);
    check(!batched.batch_pipeline && batched.cards.size() == 2 && batched.cards[0].vhead_proxy == proxy &&
              batched.cards[0].vhead_scratch == scratch,
          "multi-slot planning charges only the single landed vhead scratch");
    // Unsupported width: zero vhead charge and the required state exactly as computed for that geometry.
    OptionalTestCase bad = f;
    bad.g.n_embd = 1024;
    bad.pack.geo = bad.g;
    check(!basalt::kernels::mx_vhead_supported((int) bad.g.n_embd, (int) bad.g.n_vocab, kRows),
          "the unsupported-width fixture is outside mx_vhead's supported widths");
    const SplitPlan bad_required = split_spec_required_of(bad.pack, bad.g, bad.req, KvFmt::Fp8, ctx, 1, 0, false, free, bad.cards, false, 256);
    check(bad_required.ok(), "the unsupported-width fixture still has a valid required split");
    if (!bad_required.ok()) return;
    const SplitPlan bad_snapshot = bad_required;
    const SplitOptionalPlan bad_plan = optional_plan_for(bad, bad_required, free, ctx, 1, 0, false, input);
    check(bad_plan.cards.size() == 2 && bad_plan.cards[0].vhead_proxy == 0 && bad_plan.cards[0].vhead_scratch == 0 &&
              bad_plan.cards[1].vhead_proxy == 0 && bad_plan.cards[1].vhead_scratch == 0 &&
              same_required_plan(bad_snapshot, bad_required),
          "unsupported geometry charges no vhead storage and leaves the required state unchanged");
    // One byte short of the full optional bundle on card 0: shedding reaches vhead, required state unchanged.
    const uint64_t keep = free_bytes - batch_required.room[0];
    std::vector<uint64_t> at_free = free;
    at_free[0] = batch_required.cut.need[0] + keep + proxy + scratch - 1;
    const SplitPlan tight_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, 2, 64, false, at_free, f.cards, false, 256);
    check(tight_required.ok() && same_required_state(batch_required, tight_required),
          "the one-byte-short threshold preserves the required state");
    if (!tight_required.ok()) return;
    const SplitPlan tight_snapshot = tight_required;
    const SplitOptionalPlan tight = optional_plan_for(f, tight_required, at_free, ctx, 2, 64, false, input);
    check(same_required_plan(tight_snapshot, tight_required) && !tight.batch_pipeline &&
              tight.cards.size() == 2 && tight.cards[0].vhead_proxy == 0 && tight.cards[0].vhead_scratch == 0,
          "one byte short of the full bundle sheds vhead with the required state unchanged");
}


void test_split_hop_policy_partial_mesh() {
    // Three-card partial P2P mesh: 0->1 and 1->0 verified, 1->2 not verified, 2->1 verified,
    // return 2->0 not verified (0->2 verified). Forward hops and return hops[cards-1] must be
    // selected independently, with each ordered pair probed at most once.
    const std::vector<int> devs = {0, 1, 2};
    int calls[3][3] = {};
    const bool matrix[3][3] = {
        {false, true,  true },
        {true,  false, false},
        {false, true,  false},
    };
    const auto probe = [&](int src, int dst) -> bool {
        if (src >= 0 && src < 3 && dst >= 0 && dst < 3) ++calls[src][dst];
        return src >= 0 && src < 3 && dst >= 0 && dst < 3 ? matrix[src][dst] : false;
    };
    const std::vector<SplitHopTransport> policy = split_hop_policy(devs, false, probe, {true, true, true});
    check(policy.size() == 3 &&
              policy[0] == SplitHopTransport::kPeer &&
              policy[1] == SplitHopTransport::kAsyncMapped &&
              policy[2] == SplitHopTransport::kAsyncMapped,
          "partial 3-card mesh selects kPeer for 0->1 and kAsyncMapped for 1->2 and return 2->0");
    check(calls[0][1] == 1 && calls[1][0] == 1 && calls[1][2] == 1 && calls[2][1] == 1 &&
              calls[2][0] == 1 && calls[0][2] == 1,
          "each ordered adjacent/return pair is probed once");

    // Two-card ring shares ordered pairs between forward (0->1) and return (1->0): probe once per ordered pair.
    int calls2[2][2] = {};
    const auto probe2 = [&](int src, int dst) -> bool {
        if (src >= 0 && src < 2 && dst >= 0 && dst < 2) ++calls2[src][dst];
        return src != dst;
    };
    const std::vector<SplitHopTransport> p2 = split_hop_policy({0, 1}, false, probe2, {true, true});
    check(p2.size() == 2 && p2[0] == SplitHopTransport::kPeer && p2[1] == SplitHopTransport::kPeer &&
              calls2[0][1] == 1 && calls2[1][0] == 1,
          "two-card ring probes each ordered pair once across forward and return hops");

    // Optional storage shed on a single hop falls back to kLegacyMapped only on that hop.
    const std::vector<SplitHopTransport> shed = split_hop_policy(devs, false, probe, {true, false, true});
    check(shed.size() == 3 && shed[0] == SplitHopTransport::kPeer &&
              shed[1] == SplitHopTransport::kLegacyMapped && shed[2] == SplitHopTransport::kAsyncMapped,
          "shedding optional storage falls back to kLegacyMapped only on the shed hop");

    // --diag-gpu-same forces kLegacyMapped on every hop without probing peer access.
    int same_calls = 0;
    const std::vector<SplitHopTransport> same_p = split_hop_policy(
        devs, true, [&](int, int) { ++same_calls; return true; }, {true, true, true});
    check(same_p.size() == 3 && same_p[0] == SplitHopTransport::kLegacyMapped &&
              same_p[1] == SplitHopTransport::kLegacyMapped && same_p[2] == SplitHopTransport::kLegacyMapped &&
              same_calls == 0,
          "--diag-gpu-same selects kLegacyMapped for all hops without peer probing");

    // Actual-row byte accounting for prompt hops vs window_rows() accounting.
    Geometry g = base_geometry();
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Gdp, true);
    Pack pack = make_pack(g, kBlockBytes);
    const auto cards3 = make_cards(3, 64 * kGiB);
    model::LoadRequest req3 = equal_request(3);
    const std::vector<uint64_t> free3 = equal_free(3, 64 * kGiB);
    const SplitPlan req_plan = split_spec_required_of(pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256);
    check(req_plan.ok(), "3-card partial-mesh required split plans");
    if (req_plan.ok()) {
        SplitOptionalPlanInput in;
        in.enabled = true;
        in.window_rows = 16;
        in.prompt_rows = 352;
        in.hop_transport = policy;
        in.vram_resident.assign(3, true);
        const SplitOptionalPlan opt = split_optional_plan_of(
            req_plan, pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256, 0, &in);
        const uint64_t win_b = split_hop_bytes(16, g.n_embd, SplitHopTransport::kPeer);
        const uint64_t prompt_b = split_hop_bytes(352, g.n_embd, SplitHopTransport::kPeer);
        const uint64_t slice_b = split_handoff_streams_bytes(kSplitAsyncSliceRows, g.n_embd);
        const uint64_t win_stream = split_handoff_streams_bytes(16, g.n_embd);
        const uint64_t prompt_stream = split_handoff_streams_bytes(352, g.n_embd);
        check(!opt.prefill_pipeline && opt.cards.size() == 3 && prompt_b != win_b &&
                  opt.cards[0].window_transport == win_b && opt.cards[1].window_transport == win_b &&
                  opt.cards[2].window_transport == win_b &&
                  opt.cards[0].prompt_transport == prompt_b && opt.cards[1].prompt_transport == 2 * slice_b &&
                  opt.cards[2].prompt_transport == 2 * slice_b &&
                  opt.cards[0].prompt_device_bytes == 0 && opt.cards[1].prompt_device_bytes == 2 * prompt_stream &&
                  opt.cards[2].prompt_device_bytes == 0 && opt.cards[1].prompt_host_staging == 2 * slice_b &&
                  opt.cards[0].window_device_bytes == 0 && opt.cards[1].window_device_bytes == 2 * win_stream &&
                  opt.cards[2].window_device_bytes == 0,
              "peer hop accounts actual prompt_rows device bytes on the destination; async hops keep two-slice host budgets");
    }
}

void test_split_prompt_hop_budget_cap() {
    // The cap is a pure function of the planned per-hop prompt_transport budget, not the runtime chunk size.
    Geometry g = base_geometry();
    const int planned_rows = 352;
    const uint64_t budget = split_hop_bytes(planned_rows, g.n_embd, SplitHopTransport::kPeer);
    check(budget == split_hop_bytes(planned_rows, g.n_embd, SplitHopTransport::kAsyncMapped) &&
              split_prompt_hop_cap_rows(planned_rows, budget, g.n_embd) == planned_rows &&
              split_prompt_hop_cap_rows(planned_rows - 1, budget, g.n_embd) == planned_rows - 1 &&
              split_prompt_hop_cap_rows(16, budget, g.n_embd) == 16,
          "prompt hop cap keeps rows at and below the planned budget unchanged");
    check(split_prompt_hop_cap_rows(8192, budget, g.n_embd) == planned_rows &&
              split_prompt_hop_cap_rows(16384, budget, g.n_embd) == planned_rows &&
              split_hop_bytes(planned_rows, g.n_embd, SplitHopTransport::kPeer) <= budget &&
              split_hop_bytes(8192, g.n_embd, SplitHopTransport::kPeer) > budget &&
              split_handoff_streams_bytes(8192, g.n_embd) >
                  split_handoff_streams_bytes(planned_rows, g.n_embd),
          "prompt hop cap clamps rows above the planned budget, so oversized chunks use the legacy fallback");
    const uint64_t small_budget = split_hop_bytes(100, g.n_embd, SplitHopTransport::kAsyncMapped);
    check(split_prompt_hop_cap_rows(8192, small_budget, g.n_embd) == 100 &&
              split_prompt_hop_cap_rows(50, small_budget, g.n_embd) == 50 &&
              split_prompt_hop_cap_rows(planned_rows, budget, g.n_embd) == planned_rows,
          "prompt hop caps are independent per hop budget");
    check(split_prompt_hop_cap_rows(planned_rows, 0, g.n_embd) == 0 &&
              split_prompt_hop_cap_rows(planned_rows, budget, 0) == 0 &&
              split_prompt_hop_cap_rows(0, budget, g.n_embd) == 0 &&
              split_prompt_hop_cap_rows(-1, budget, g.n_embd) == 0,
          "prompt hop cap is zero for a shed budget or invalid rows/n_embd");
    check(split_card_keep_bytes(true, 256) == (512ull << 20) + (256ull << 20) &&
              split_card_keep_bytes(false, 256) == (512ull << 20) &&
              split_card_keep_bytes(true, 0) == (512ull << 20) &&
              split_card_keep_bytes(true, -1) == (512ull << 20) &&
              split_card_keep_bytes(false, 0) == (512ull << 20),
          "card keep adds reserve_mib only on card 0's device");

    // Planned budgets from split_optional_plan_of: a runtime chunk above planned prompt_rows is capped per hop.
    add_block(g, Kind::Gdp, true);
    add_block(g, Kind::Sdsa, false);
    add_block(g, Kind::Gdp, true);
    Pack pack = make_pack(g, kBlockBytes);
    const auto cards3 = make_cards(3, 64 * kGiB);
    model::LoadRequest req3 = equal_request(3);
    const std::vector<uint64_t> free3 = equal_free(3, 64 * kGiB);
    const SplitPlan req_plan = split_spec_required_of(pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256);
    check(req_plan.ok(), "prompt-hop budget fixture plans");
    if (req_plan.ok()) {
        SplitOptionalPlanInput in;
        in.enabled = true;
        in.window_rows = 16;
        in.prompt_rows = planned_rows;
        in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kAsyncMapped, SplitHopTransport::kAsyncMapped};
        in.vram_resident.assign(3, true);
        const SplitOptionalPlan opt = split_optional_plan_of(
            req_plan, pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256, 0, &in);
        const uint64_t slice_b = split_handoff_streams_bytes(kSplitAsyncSliceRows, g.n_embd);
        const uint64_t planned_stream = split_handoff_streams_bytes(planned_rows, g.n_embd);
        check(!opt.prefill_pipeline && opt.prompt_rows == planned_rows && opt.cards.size() == 3 &&
                  opt.cards[0].prompt_transport == budget && opt.cards[1].prompt_transport == 2 * slice_b &&
                  opt.cards[2].prompt_transport == 2 * slice_b &&
                  opt.cards[1].prompt_host_staging == 2 * slice_b && opt.cards[2].prompt_host_staging == 2 * slice_b &&
                  opt.cards[0].prompt_device_bytes == 0 && opt.cards[1].prompt_device_bytes == 2 * planned_stream &&
                  opt.cards[2].prompt_device_bytes == 0 &&
                  split_prompt_hop_cap_rows(8192, opt.cards[0].prompt_transport, g.n_embd) == planned_rows &&
                  slice_b <= opt.cards[1].prompt_transport && slice_b <= opt.cards[2].prompt_transport,
              "peer prompt budget caps runtime hops at planned rows; async budgets are two host slices");
        // A legacy hop sheds only its own prompt transport; other hops keep their planned budgets.
        SplitOptionalPlanInput shed_in = in;
        shed_in.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kLegacyMapped, SplitHopTransport::kAsyncMapped};
        const SplitOptionalPlan shed = split_optional_plan_of(
            req_plan, pack, g, req3, KvFmt::Fp8, 1024, 1, 0, false, free3, cards3, false, 256, 0, &shed_in);
        check(!shed.prefill_pipeline && shed.cards.size() == 3 &&
                  shed.cards[0].prompt_transport == budget && shed.cards[1].prompt_transport == 0 &&
                  shed.cards[2].prompt_transport == 2 * slice_b && shed.cards[0].window_transport > 0 &&
                  shed.cards[1].window_transport == 0 &&
                  split_prompt_hop_cap_rows(planned_rows, shed.cards[1].prompt_transport, g.n_embd) == 0,
              "a legacy hop sheds only its own planned prompt transport, so its prompt hop falls back");
    }

    // Tight free on card 0 sheds the transport group (window and prompt) before the fast paths, preserving required state.
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false, free,
                                                      f.cards, false, 256);
    check(required.ok(), "prompt-hop shed fixture has a valid required split");
    if (required.ok()) {
        SplitOptionalPlanInput input = optional_input(2);
        const SplitOptionalPlan all = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, input);
        check(!all.batch_pipeline && !all.prefill_pipeline && all.cards.size() == 2,
              "prompt-hop shed fixture starts with the unlanded pipelines gated off");
        if (all.cards.size() == 2) {
            SplitOptionalPlan after_window = all;
            for (SplitOptionalCardPlan& c : after_window.cards) clear_optional_transport(c);
            const uint64_t keep0 = free_bytes - required.room[0];
            std::vector<uint64_t> at_free = free;
            at_free[0] = required.cut.need[0] + keep0 + optional_card_bytes(all.cards[0]) - 1;
            const SplitPlan on_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false,
                                                                 at_free, f.cards, false, 256);
            check(on_required.ok() && same_required_state(required, on_required),
                  "prompt-hop shed threshold preserves the required plan");
            if (on_required.ok()) {
                const SplitPlan snapshot = on_required;
                const SplitOptionalPlan got = optional_plan_for(f, on_required, at_free, ctx, slots, batch_rows, false, input);
                check(same_required_plan(snapshot, on_required) && !got.batch_pipeline && !got.prefill_pipeline &&
                          got.prefill_pass_count == 1 && got.cards.size() == 2 &&
                          got.cards[0].prompt_transport == 0 && got.cards[1].prompt_transport == 0 &&
                          got.cards[0].window_transport == 0 && got.cards[1].window_transport == 0 &&
                          same_optional_bytes(got, after_window) &&
                          split_prompt_hop_cap_rows(input.prompt_rows, got.cards[0].prompt_transport, f.g.n_embd) == 0,
                      "tight free sheds the transport group, so prompt hops fall back to legacy");
            }
        }
    }
}


void test_async_prompt_host_staging_geometry() {
    // The reviewed geometry: 8192 rows, kStreams streams, 3072 floats, one
    // 16-row async slice. The old 4 * prompt_b charge was 1152 MiB/card of
    // device VRAM; the async hop is two pinned host slices (1.125 MiB).
    OptionalTestCase f = make_optional_test_case(true);
    f.pack.experts[0].blob_bytes = 4096;
    f.g.n_embd = 3072;
    f.pack.geo = f.g;
    const int64_t ctx = 1024;
    const int slots = 2, batch_rows = 64;
    const uint64_t free_bytes = 64 * kGiB;
    const std::vector<uint64_t> free = equal_free(2, free_bytes);
    const SplitPlan required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false, free,
                                                      f.cards, false, 256);
    check(required.ok(), "async-staging fixture has a valid required split");
    if (!required.ok()) return;
    SplitOptionalPlanInput input = optional_input(2);
    input.p2p = false;
    input.window_rows = 64;
    input.prompt_rows = 8192;
    input.hop_transport = {SplitHopTransport::kAsyncMapped, SplitHopTransport::kAsyncMapped};
    const uint64_t slice_b = split_handoff_streams_bytes(kSplitAsyncSliceRows, f.g.n_embd);
    const uint64_t window_b = split_handoff_streams_bytes(input.window_rows, f.g.n_embd);
    const uint64_t prompt_b = split_handoff_streams_bytes(input.prompt_rows, f.g.n_embd);
    check(kSplitAsyncSliceRows == 16 && slice_b == 589824 && 2 * slice_b == 1179648 && 4 * prompt_b == 1152 * kMiB,
          "reviewed geometry: one slice is 589824 bytes, two slices 1.125 MiB, old prompt charge 1152 MiB");
    const SplitOptionalPlan async = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, input);
    check(async.cards.size() == 2 && async.cards[0].prompt_transport == 2 * slice_b &&
              async.cards[1].prompt_transport == 2 * slice_b &&
              async.cards[0].prompt_host_staging == 2 * slice_b && async.cards[1].prompt_host_staging == 2 * slice_b &&
              async.cards[0].prompt_device_bytes == 0 && async.cards[1].prompt_device_bytes == 0 &&
              async.cards[0].window_host_staging == 2 * window_b && async.cards[1].window_host_staging == 2 * window_b &&
              async.cards[0].window_device_bytes == 0 && async.cards[1].window_device_bytes == 0,
          "async prompt hops charge only the two pinned slices as host staging, no device VRAM");
    // A peer hop into the same geometry still charges its destination buffers
    // to the destination card only.
    input.hop_transport = {SplitHopTransport::kPeer, SplitHopTransport::kAsyncMapped};
    const SplitOptionalPlan peer = optional_plan_for(f, required, free, ctx, slots, batch_rows, false, input);
    check(peer.cards.size() == 2 && peer.cards[0].prompt_transport == 4 * prompt_b &&
              peer.cards[0].prompt_device_bytes == 0 && peer.cards[1].prompt_device_bytes == 2 * prompt_b &&
              peer.cards[0].prompt_host_staging == 0 && peer.cards[1].prompt_host_staging == 2 * slice_b &&
              peer.cards[1].window_device_bytes == 2 * window_b,
          "peer prompt device buffers stay on the destination card in the reviewed geometry");
    // Tight on both cards down to exactly the vhead bundle: the async hops
    // survive, because their device charge is zero. Under the old charge
    // this spare would have shed the whole transport group.
    const uint64_t proxy = basalt::kernels::mx_vproxy_bytes((int) f.g.n_embd, f.g.n_vocab);
    const uint64_t scratch = basalt::kernels::mx_vhead_scratch_bytes();
    const uint64_t spare = proxy + scratch;
    input.hop_transport = {SplitHopTransport::kAsyncMapped, SplitHopTransport::kAsyncMapped};
    std::vector<uint64_t> at_free;
    for (int c = 0; c < 2; ++c)
        at_free.push_back(required.cut.need[(size_t) c] + (free_bytes - required.room[(size_t) c]) + spare);
    const SplitPlan tight_required = split_spec_required_of(f.pack, f.g, f.req, KvFmt::Fp8, ctx, slots, batch_rows, false,
                                                            at_free, f.cards, false, 256);
    check(tight_required.ok() && same_required_state(required, tight_required) &&
              tight_required.room[0] == tight_required.cut.need[0] + spare &&
              tight_required.room[1] == tight_required.cut.need[1] + spare,
          "tight async fixture preserves the required state at exactly the vhead spare");
    if (!tight_required.ok()) return;
    const SplitOptionalPlan tight = optional_plan_for(f, tight_required, at_free, ctx, slots, batch_rows, false, input);
    check(tight.cards.size() == 2 && tight.cards[0].vhead_proxy == proxy && tight.cards[0].vhead_scratch == scratch &&
              tight.cards[0].prompt_transport == 2 * slice_b && tight.cards[1].prompt_transport == 2 * slice_b &&
              tight.cards[0].prompt_host_staging == 2 * slice_b && tight.cards[1].prompt_host_staging == 2 * slice_b &&
              tight.cards[0].window_transport == 4 * window_b && tight.cards[1].window_transport == 4 * window_b &&
              tight.cards[0].prompt_device_bytes == 0 && tight.cards[1].prompt_device_bytes == 0 &&
              optional_card_bytes(tight.cards[0]) == spare && optional_card_bytes(tight.cards[1]) == 0 &&
              optional_host_staging_bytes(tight.cards[1]) == 2 * window_b + 2 * slice_b,
          "a tight non-P2P card keeps the async prompt-hop enable without shedding the ring for the old 1152 MiB charge");
}
}  // namespace

int main() {
    test_optional_hop_transport();
    test_prompt_path_reserve_real();
    test_optional_plan_preserves_required_state();
    test_optional_plan_sheds_in_priority_order();
    test_split_vhead_budget_and_exact_logits();
    test_split_hop_policy_partial_mesh();
    test_split_prompt_hop_budget_cap();
    test_async_prompt_host_staging_geometry();
    return fail ? 1 : 0;
}
