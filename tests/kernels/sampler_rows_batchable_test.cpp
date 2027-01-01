// tests/kernels/sampler_rows_batchable_test.cpp - which sampled rows may share one wide sampler call (CPU only).
//
// A decode batch draws every slot in one call only when each slot is a plain sampled row and all slots draw the same way
// but for their seed and draw index.  Anything a request carries of its own (a bias, a mask, a history, drawn drafts, a
// thinking temperature, xtc) keeps its slot drawing alone, and so does a difference in the shared settings.
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

using basalt::kernels::SamplerParams;
int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("sampler_rows_batchable_test: FAIL %s\n", what);
    ++fails;
}

}  // namespace

int run_sampler_rows_batchable_test() {
    using namespace basalt::kernels;
    SamplerParams plain;
    plain.top_k = 0, plain.top_p = 1.0f, plain.min_p = 0.005f, plain.temperature = 0.8f;
    check(sampler_rows_batchable(plain), "a plain sampled row batches");
    float bias = 0;
    uint32_t mask = 0;
    int id = 0;
    float prob = 0;
    int32_t off = 0;
    uint64_t u = 0;
    const auto alone = [&](auto edit, const char* what) {
        SamplerParams p = plain;
        edit(p);
        check(!sampler_rows_batchable(p), what);
    };
    alone([](SamplerParams& p) { p.greedy = true; }, "a greedy row draws alone");
    alone([](SamplerParams& p) { p.temperature = 0.0f; }, "a row at temperature 0 draws alone");
    alone([](SamplerParams& p) { p.penalty_last_n = 64; }, "a row with a penalty window draws alone");
    alone([](SamplerParams& p) { p.think_temperature = 0.6f; }, "a row with a thinking temperature draws alone");
    alone([&](SamplerParams& p) { p.logit_bias = &bias; }, "a row with a logit bias draws alone");
    alone([&](SamplerParams& p) { p.allow_mask = &mask; }, "a row with an allowed-token mask draws alone");
    alone([&](SamplerParams& p) { p.top_ids = &id; }, "a row that keeps its list draws alone");
    alone([](SamplerParams& p) { p.n_top = 4; }, "a row that asks for its list draws alone");
    alone([&](SamplerParams& p) { p.drafts = &id; }, "a row with drafts draws alone");
    alone([&](SamplerParams& p) { p.q_ids = &id; }, "a row with proposal ids draws alone");
    alone([&](SamplerParams& p) { p.q_p = &prob; }, "a row with proposal probabilities draws alone");
    alone([](SamplerParams& p) { p.n_drawn = 1; }, "a row with drawn drafts draws alone");
    alone([](SamplerParams& p) { p.draw_drafts = true; }, "a row that lets its drafter draw draws alone");
    alone([](SamplerParams& p) { p.xtc_prob = 0.3f; }, "a row with xtc draws alone");
    alone([&](SamplerParams& p) { p.row_offsets = &off; }, "a row with draw offsets draws alone");
    alone([&](SamplerParams& p) { p.row_seeds = &u; }, "a row with row seeds draws alone");
    alone([&](SamplerParams& p) { p.row_counters = &u; }, "a row with row counters draws alone");

    SamplerParams b = plain;
    b.seed = 7, b.counter = 12345;
    check(sampler_rows_share(plain, b), "rows that differ in seed and draw index share a call");
    const auto apart = [&](auto edit, const char* what) {
        SamplerParams q = plain;
        edit(q);
        check(!sampler_rows_share(plain, q), what);
    };
    apart([](SamplerParams& p) { p.top_k = 200; }, "rows with another top_k do not share");
    apart([](SamplerParams& p) { p.top_p = 0.9f; }, "rows with another top_p do not share");
    apart([](SamplerParams& p) { p.min_p = 0.05f; }, "rows with another min_p do not share");
    apart([](SamplerParams& p) { p.temperature = 1.0f; }, "rows with another temperature do not share");
    apart([](SamplerParams& p) { p.min_keep = 2; }, "rows with another min_keep do not share");
    apart([](SamplerParams& p) { p.tfs_z = 0.5f; }, "rows with another tfs_z do not share");
    apart([](SamplerParams& p) { p.typical_p = 0.5f; }, "rows with another typical_p do not share");
    apart([](SamplerParams& p) { p.top_a = 0.1f; }, "rows with another top_a do not share");
    apart([](SamplerParams& p) { p.xtc_prob = 0.2f; }, "rows with another xtc_prob do not share");
    apart([](SamplerParams& p) { p.xtc_thresh = 0.2f; }, "rows with another xtc_thresh do not share");
    apart([](SamplerParams& p) { p.dyna_low = 0.5f; }, "rows with another dyna_low do not share");
    apart([](SamplerParams& p) { p.dyna_high = 1.5f; }, "rows with another dyna_high do not share");
    apart([](SamplerParams& p) { p.dyna_exp = 2.0f; }, "rows with another dyna_exp do not share");
    apart([](SamplerParams& p) { p.smooth_factor = 0.3f; }, "rows with another smooth_factor do not share");
    apart([](SamplerParams& p) { p.smooth_curve = 2.0f; }, "rows with another smooth_curve do not share");

    const int V = 262144;
    check(sampler_list_len(0, V) > kSamplerNarrowMax, "top_k 0 over a full vocabulary is a wide list");
    check(sampler_list_len(200, V) > kSamplerNarrowMax, "top_k 200 is a wide list");
    check(sampler_list_len(kSamplerNarrowMax, V) <= kSamplerNarrowMax, "a list of the narrow limit is narrow");
    check(sampler_list_len(0, 17) == 17 && sampler_list_len(-1, 17) == 17 &&
          sampler_list_len(18, 17) == 17 && sampler_list_len(16, 17) == 16,
          "a small vocabulary bounds the list even without a top-k limit");

    // A rejected draft resumes from the accepted prefix, never the discarded suffix.
    const int32_t prompt[] = {5, 7}, proposed[] = {7, 9, 12, 13}, resumed[] = {5, 7, 7, 9}, corrected[] = {0, 3};
    int32_t first[16], next[8];
    penalty_rows(prompt, 2, proposed, 4, 4, first);
    penalty_rows(resumed, 4, corrected, 2, 4, next);
    const int32_t prefix[] = {-1, 5, 7, 7, 5, 7, 7, 9};
    const int32_t suffix[] = {7, 7, 9, 0, 7, 9, 0, 3};
    check(std::equal(prefix, prefix + 8, first) && std::equal(suffix, suffix + 8, next),
          "a resumed history retains repeats and token zero, dropping both rejected drafts");
    std::printf("sampler_rows_batchable_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
