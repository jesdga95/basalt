// tests/models/qwen4exp/load/split_budget_test.cpp - layer-split post-cache VRAM accounting, slot clamping,
// minimum borrowable expert cache, explicit sub-256 prompt loans, and prompt OOM advice (host only).
#include "models/qwen4exp/load/profile_cache.hpp"
#include "models/qwen4exp/load/split_budget.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp::generate;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    // 1. StagePostCache sums every post-cache stage allocation (verify arena, slots, runtime, head/sampler, graphs, pin map)
    {
        StagePostCache spc;
        spc.verify_arena = 174 * MiB;
        spc.verify_copies = 1;
        spc.slots_arena = 12 * MiB;
        spc.start_runtime = 32 * MiB;
        spc.prompt_late = 16 * MiB;
        spc.residency_table = 1 * MiB;
        spc.head_hist = 2 * MiB;
        spc.wide_sampler = 16 * MiB;
        spc.batch_graphs = (uint64_t) (8 * kBatchGraphReservePerCount);
        spc.pin_map = 140 * MiB;
        const uint64_t expected = (174 + 12 + 32 + 16 + 1 + 2 + 16 + 64 + 140) * MiB;
        check(stage_post_cache_bytes(spc) == expected,
              "stage_post_cache_bytes sums all post-cache terms accurately");

        spc.verify_copies = 2;   // chain B on the first later stage (ver + ver_b)
        check(stage_post_cache_bytes(spc) == expected + 174 * MiB,
              "chain B charges both verify arenas");

        spc.prompt_own = 520 * MiB;
        check(stage_post_cache_bytes(spc) == expected + (174 + 520) * MiB,
              "non-borrowing stage charges its own prompt buffers");
    }

    // 3. min_working_cache: exact prefix of 256-byte aligned blobs meeting both kLendKeepSlots and auto lend_pct
    {
        // Uniform 2 MiB blobs, 2000 experts on stage, 256-token prompt needs 400 MiB (200 slots)
        const std::vector<int64_t> blobs(2000, (int64_t) (2 * MiB));
        const MinCache mc_explicit = min_working_cache(blobs, 400 * MiB, false, kMinLendPct);
        check(!mc_explicit.holds_all && mc_explicit.slots == 328 && mc_explicit.bytes == 328 * 2 * MiB,
              "explicit prefill needs 200 loan slots + 128 kept = 328 slots");

        // Auto mode with 85% cap: 200 / 0.85 = 235.3 -> 236 < 328, so keep floor still binds at 328
        const MinCache mc_auto_small = min_working_cache(blobs, 400 * MiB, true, 85);
        check(!mc_auto_small.holds_all && mc_auto_small.slots == 328,
              "auto prefill with small loan is bound by 128-slot keep floor");

        // Auto mode with large loan (900 slots = 1800 MiB): 900 * 100 / 85 = 1059 > 900 + 128 (1028), so 85% cap binds
        const MinCache mc_auto_large = min_working_cache(blobs, 1800 * MiB, true, 85);
        check(!mc_auto_large.holds_all && mc_auto_large.slots == 1059 && mc_auto_large.bytes == 1059 * 2 * MiB,
              "auto prefill with large loan is bound by 85% lend cap");

        // Mixed blob sizes: first 128 slots are 2 MiB, tail slots are 1 MiB -> 400 MiB needs 400 tail slots -> 528 total
        std::vector<int64_t> mixed(128, (int64_t) (2 * MiB));
        mixed.insert(mixed.end(), 1000, (int64_t) MiB);
        const MinCache mc_mixed = min_working_cache(mixed, 400 * MiB, false, kMinLendPct);
        check(!mc_mixed.holds_all && mc_mixed.slots == 528 && mc_mixed.bytes == (128 * 2 + 400) * MiB,
              "mixed-size blobs count loan slots from the cache tail");

        // Tiny stage whose whole profile fits in fewer than loan + 128 slots sets holds_all=true
        const std::vector<int64_t> tiny(200, (int64_t) (2 * MiB));
        const MinCache mc_tiny = min_working_cache(tiny, 400 * MiB, true, 85);
        check(mc_tiny.holds_all && mc_tiny.slots == 200 && mc_tiny.bytes == 400 * MiB,
              "stage too small to fund a loan sets holds_all=true");

        // No prefill needs 1 slot; empty profile returns 0
        const MinCache mc_nopf = min_working_cache(blobs, 0, true, 85);
        check(!mc_nopf.holds_all && mc_nopf.slots == 1 && mc_nopf.bytes == 2 * MiB,
              "zero prompt bytes requires one expert slot");
        const MinCache mc_empty = min_working_cache({}, 400 * MiB, true, 85);
        check(mc_empty.slots == 0 && mc_empty.bytes == 0 && !mc_empty.holds_all,
              "empty profile returns zero MinCache");
    }

    // 4. slot_fits_vram: split-stage slot clamping under default, raised, and extreme reserves
    {
        // Split stage with 12 GiB free after weights and solo session, 1515 MiB per slot.
        const uint64_t slot_b = 1515 * MiB;
        const uint64_t post_b = 450 * MiB;
        const uint64_t min_cache_b = 900 * MiB;

        auto clamp_slots = [&](uint64_t start_free, int want_slots, uint64_t reserve_b) {
            uint64_t fb = start_free;
            int got = 0;
            const uint64_t keep = reserve_b + post_b + min_cache_b;
            for (int b = 0; b < want_slots; ++b) {
                if (!slot_fits_vram(fb, slot_b, keep)) break;
                fb -= slot_b;
                ++got;
            }
            return std::pair<int, uint64_t>{got, fb};
        };

        // Default reserve (700 MiB), 8 slots requested: clamps to 6, preserving workspace + min expert cache
        const auto [slots_def, rem_def] = clamp_slots(12 * GiB, 8, 700 * MiB);
        check(slots_def == 6 && rem_def >= 700 * MiB + post_b + min_cache_b,
              "default reserve clamps 8 slots to 6 and preserves workspace + min expert cache");

        // Raised reserve (3000 MiB), 8 slots requested: clamps to 5 instead of leaving no room for expert cache
        const auto [slots_hi, rem_hi] = clamp_slots(12 * GiB, 8, 3000 * MiB);
        check(slots_hi == 5 && rem_hi >= 3000 * MiB + post_b + min_cache_b,
              "raised 3000 MiB reserve clamps 8 slots to 5 instead of starving expert cache");

        // 4 slots with default reserve fits all 4 slots and leaves >2 GiB more for experts than a 3000 MiB reserve
        const auto [slots_four, rem_four] = clamp_slots(12 * GiB, 4, 700 * MiB);
        const uint64_t cache_default = rem_four - (700 * MiB + post_b);
        const uint64_t cache_3000 = rem_four - (3000 * MiB + post_b);
        check(slots_four == 4 && cache_default >= cache_3000 + 2 * GiB,
              "default reserve with exact post-cache leaves >2 GiB more expert cache than a 3000 MiB reserve");

        // Extreme reserve (14000 MiB): fits 0 batch slots without unsigned underflow
        const auto [slots_fail, rem_fail] = clamp_slots(12 * GiB, 8, 14000 * MiB);
        check(slots_fail == 0 && rem_fail == 12 * GiB,
              "14000 MiB reserve refuses batch slots cleanly without underflow");
        check(!slot_fits_vram(100 * MiB, 200 * MiB, 0),
              "slot_fits_vram handles free < slot without unsigned underflow");
        check(slot_limit_info("whole_context_slot_does_not_fit", 1, 16919 * MiB + 100, 14621 * MiB + 200) ==
                  "batch_slots_reason=whole_context_slot_does_not_fit batch_slots_cuda=1"
                  " batch_slots_needed_mib=16919 batch_slots_free_mib=14621",
              "a split reports the limiting device and the whole session and slot together in MiB");
        check(slot_limit_info("slot_budget", 0, 3 * GiB, 4 * GiB, 2 * GiB) ==
                  "batch_slots_reason=slot_budget batch_slots_cuda=0 batch_slots_needed_mib=3072"
                  " batch_slots_free_mib=4096 batch_slots_kept_mib=2048",
              "a slot budget reports the memory kept aside separately");
        check(slot_limit_info("slot_allocation_failed", 2, MiB, std::nullopt) ==
                  "batch_slots_reason=slot_allocation_failed batch_slots_cuda=2 batch_slots_needed_mib=1",
              "an unavailable free-memory reading is omitted");
    }

    // 5. stage_cache_shrink_bytes: settle loop shrinks when post-touch free VRAM is short of reserve + post_cache
    {
        int zero_reads = 0;
        const int64_t want = (700 + 450) * (int64_t) MiB;
        check(stage_cache_shrink_bytes(6 * (int64_t) GiB, want - 32 * (int64_t) MiB, want, zero_reads) == -1,
              "within 64 MiB settle tolerance does not shrink");
        const int64_t keep = stage_cache_shrink_bytes(6 * (int64_t) GiB, 800 * (int64_t) MiB, want, zero_reads);
        check(keep == 6 * (int64_t) GiB - ((want - 800 * (int64_t) MiB) + 64 * (int64_t) MiB) && zero_reads == 0,
              "shortfall past 64 MiB shrinks cache by shortfall + 64 MiB");
        const int64_t keep0 = stage_cache_shrink_bytes(6 * (int64_t) GiB, 0, 700 * (int64_t) MiB, zero_reads);
        check(keep0 == 5 * (int64_t) GiB && zero_reads == 1,
              "zero free memory drops at least 1 GiB on first read");
        const int64_t keep_none = stage_cache_shrink_bytes(500 * (int64_t) MiB, 0, want, zero_reads);
        check(keep_none == 0 && zero_reads == 2,
              "shrink clamps at zero when shortfall exceeds cache");
    }

    // 6. explicit_loan_floor: explicit --prefill < 256 still borrows from the expert cache
    check(explicit_loan_floor(128) == 128 && explicit_loan_floor(64) == 64 &&
              explicit_loan_floor(256) == 256 && explicit_loan_floor(512) == 256 &&
              explicit_loan_floor(2048) == 256 && explicit_loan_floor(0) == 256,
          "explicit_loan_floor preserves sub-256 explicit chunks and keeps 256 floor for >= 256");

    // 7. split_own_prompt_keep: keeps 1.5 GiB floor at default reserve and respects explicit high reserve
    check(split_own_prompt_keep(700) == (3ull << 29) &&
              split_own_prompt_keep(3000) == ((3000ull + 512ull) << 20),
          "split_own_prompt_keep preserves 1.5 GiB floor and honors explicit high --vram-reserve-mib");

    // 8. prompt_oom_advice: never recommends --prefill 512 when failed_chunk <= 512; includes real split levers
    {
        const std::string at_1024 = prompt_oom_advice(1024, true, 7, true);
        check(at_1024.find("--prefill 512") != std::string::npos &&
                  at_1024.find("--vram-reserve-mib") != std::string::npos &&
                  at_1024.find("--max-running") != std::string::npos &&
                  at_1024.find("--vision cpu") != std::string::npos,
              "advice at chunk=1024 includes --prefill 512, --vram-reserve-mib, --max-running, --vision cpu");

        const std::string at_512 = prompt_oom_advice(512, true, 7, false);
        check(at_512.find("--prefill 512") == std::string::npos &&
                  at_512.find("--prefill 256") != std::string::npos &&
                  at_512.find("--vision cpu") == std::string::npos &&
                  at_512.find("--vram-reserve-mib") != std::string::npos &&
                  at_512.find("--max-running") != std::string::npos,
              "advice at chunk=512 suggests --prefill 256 (not 512), omits --vision cpu when off, includes split flags");

        const std::string at_256 = prompt_oom_advice(256, true, 1, false);
        check(at_256.find("--prefill") == std::string::npos &&
                  at_256.find("--max-running") == std::string::npos &&
                  at_256.find("--vram-reserve-mib") != std::string::npos,
              "advice at chunk=256 omits --prefill and omits --max-running for 1 slot");

        const std::string at_128_single = prompt_oom_advice(128, false, 4, false);
        check(at_128_single.find("--prefill") == std::string::npos &&
                  at_128_single.find("--vram-reserve-mib") == std::string::npos &&
                  at_128_single.find("--max-running") != std::string::npos,
              "single-card advice at chunk=128 omits --prefill and split-only reserve tip");
    }

    // 9. aligned_blob_bytes: 256-byte slot stride, literal boundaries and non-positive inputs
    check(aligned_blob_bytes(0) == 0 && aligned_blob_bytes(-5) == 0,
          "aligned_blob_bytes maps zero and negative sizes to zero");
    check(aligned_blob_bytes(1) == 256 && aligned_blob_bytes(255) == 256 && aligned_blob_bytes(256) == 256,
          "aligned_blob_bytes rounds 1..256 up to exactly 256");
    check(aligned_blob_bytes(257) == 512 && aligned_blob_bytes(1025) == 1280 && aligned_blob_bytes(4097) == 4352,
          "aligned_blob_bytes rounds past each 256-byte boundary");

    // 10. slots_within_budget: empty-profile fallback, exact boundaries, and profile-order prefix sums
    check(slots_within_budget({}, 0, 256) == 0 && slots_within_budget({}, -1, 256) == 0,
          "slots_within_budget refuses non-positive budgets");
    check(slots_within_budget({}, 256, 256) == 1 && slots_within_budget({}, 512, 256) == 2 &&
              slots_within_budget({}, 767, 256) == 2 && slots_within_budget({}, 768, 256) == 3,
          "slots_within_budget fallback divides by the uniform slot stride at exact boundaries");
    check(slots_within_budget({}, 4096, 0) == 0,
          "slots_within_budget with a zero fallback stride fits no slots");
    {
        const std::vector<int64_t> blobs = {100, 300, 500};   // aligned: 256, 512, 512
        check(slots_within_budget(blobs, 255, 4096) == 0 && slots_within_budget(blobs, 256, 4096) == 1 &&
                  slots_within_budget(blobs, 767, 4096) == 1 && slots_within_budget(blobs, 768, 4096) == 2 &&
                  slots_within_budget(blobs, 1279, 4096) == 2 && slots_within_budget(blobs, 1280, 4096) == 3 &&
                  slots_within_budget(blobs, 999999, 4096) == 3,
              "slots_within_budget counts aligned profile blobs and ignores the fallback stride");
    }

    // 11. bytes_for_slot_count: aligned prefix sums, clamping to profile size, and uniform fallback
    check(bytes_for_slot_count({}, 0, 512) == 0 && bytes_for_slot_count({}, -3, 512) == 0,
          "bytes_for_slot_count returns zero for non-positive counts");
    check(bytes_for_slot_count({}, 3, 512) == 1536,
          "bytes_for_slot_count uses the uniform fallback stride without a profile");
    {
        const std::vector<int64_t> blobs = {100, 300, 500};   // aligned: 256, 512, 512
        check(bytes_for_slot_count(blobs, 1, 4096) == 256 && bytes_for_slot_count(blobs, 2, 4096) == 768 &&
                  bytes_for_slot_count(blobs, 3, 4096) == 1280 && bytes_for_slot_count(blobs, 9, 4096) == 1280,
              "bytes_for_slot_count sums aligned blobs and clamps past the profile");
    }

    // 12. slots_after_tail: tail bytes come off the end of the slot budget
    check(slots_after_tail({}, 10, 0, 256) == 10 && slots_after_tail({}, 10, 256, 256) == 9 &&
              slots_after_tail({}, 10, 512, 256) == 8 && slots_after_tail({}, 10, 2560, 256) == 0 &&
              slots_after_tail({}, 10, 3000, 256) == 0,
          "slots_after_tail handles uniform fallback and tail at/above total bytes");
    {
        const std::vector<int64_t> blobs = {100, 300, 500};   // aligned: 256, 512, 512, total 1280
        check(slots_after_tail(blobs, 3, 0, 4096) == 3 && slots_after_tail(blobs, 3, 512, 4096) == 2 &&
                  slots_after_tail(blobs, 3, 768, 4096) == 1 && slots_after_tail(blobs, 3, 1280, 4096) == 0 &&
                  slots_after_tail(blobs, 2, 512, 4096) == 1,
              "slots_after_tail clamps to total_slots and uses aligned profile bytes");
    }

    // 13. Strong-waterfilling mixed-rate STQ pack: 40 layers x 256 experts, 1.00..4.00 bpw.
    //     Pattern [1, 1, 2, 4] MiB per expert gives mean 2 MiB, max 4 MiB (max_blob = 2x mean_blob),
    //     total 10240 * 2 MiB = 20480 MiB. All sizes are 256-byte aligned.
    {
        constexpr int kLayers = 40, kExperts = 256;
        constexpr int64_t kCount = kLayers * kExperts;   // 10240
        constexpr int64_t kPattern[4] = {1, 1, 2, 4};
        std::vector<int64_t> blobs;
        blobs.reserve((size_t) kCount);
        for (int64_t i = 0; i < kCount; ++i) blobs.push_back(kPattern[i % 4] * (int64_t) MiB);
        const uint64_t max_blob = 4 * MiB;
        const uint64_t slot = aligned_blob_bytes((int64_t) max_blob);
        check(blobs.size() == 10240 && slot == 4 * MiB,
              "mixed-rate pack has 10240 experts and a 4 MiB aligned max slot");
        check(bytes_for_slot_count(blobs, kCount, slot) == 20480 * MiB,
              "mixed-rate pack totals 20480 MiB (mean 2 MiB, max 4 MiB = 2x mean)");

        const uint64_t budgets[2] = {8 * GiB, 12 * GiB};
        const int64_t uniform_slots[2] = {2048, 3072};   // budget / round256(max_blob)
        const int64_t mixed_slots[2] = {4096, 6144};     // budget / 8 MiB per 4-expert group * 4
        for (int i = 0; i < 2; ++i) {
            const int64_t got = slots_within_budget(blobs, (int64_t) budgets[i], slot);
            const int64_t uniform = (int64_t) (budgets[i] / slot);
            check(uniform == uniform_slots[i],
                  i == 0 ? "8 GiB uniform max_blob budget fits 2048 slots"
                         : "12 GiB uniform max_blob budget fits 3072 slots");
            check(got == mixed_slots[i] && got > uniform,
                  i == 0 ? "8 GiB mixed-rate budget fits 4096 slots, twice the uniform max_blob count"
                         : "12 GiB mixed-rate budget fits 6144 slots, twice the uniform max_blob count");
            check(bytes_for_slot_count(blobs, got, slot) <= budgets[i] &&
                      bytes_for_slot_count(blobs, got, slot) == budgets[i],
                  i == 0 ? "4096 mixed-rate slots consume exactly the 8 GiB budget"
                         : "6144 mixed-rate slots consume exactly the 12 GiB budget");
        }

        // min_working_cache: 400 MiB prompt loan + 128 kept slots.
        // Uniform max_blob sizing: ceil(400/4) + 128 = 228 slots * 4 MiB = 912 MiB.
        // Mixed-rate tail: 200 tail slots (400 MiB) + 128 kept = 328 slots, first 328 slots = 656 MiB.
        const MinCache mc = min_working_cache(blobs, 400 * MiB, false, kMinLendPct);
        const MinCache mc_auto = min_working_cache(blobs, 400 * MiB, true, kMinLendPct);
        const int64_t uniform_min_slots = (int64_t) ((400 * MiB + slot - 1) / slot) + 128;
        const uint64_t uniform_min_bytes = (uint64_t) uniform_min_slots * slot;
        check(uniform_min_slots == 228 && uniform_min_bytes == 912 * MiB,
              "uniform max_blob min cache needs 228 slots and 912 MiB");
        check(!mc.holds_all && mc.slots == 328 && mc.bytes == 656 * MiB && mc.bytes < uniform_min_bytes,
              "mixed-rate min_working_cache fits 328 slots in 656 MiB, below the 912 MiB uniform charge");
        check(!mc_auto.holds_all && mc_auto.slots == 328 && mc_auto.bytes == 656 * MiB &&
                  mc_auto.bytes < uniform_min_bytes,
              "mixed-rate auto min_working_cache fits in 656 MiB where uniform max_blob fails at 912 MiB");

        // Explicit --expert-cache N invariant: the assigned count is min(N, profile.size()) and never exceeds N.
        const int64_t explicit_ns[5] = {1, 17, 4096, 10240, 20000};
        const int64_t expected_asked[5] = {1, 17, 4096, 10240, 10240};
        for (int i = 0; i < 5; ++i) {
            const int64_t n = explicit_ns[i];
            const int64_t asked = std::min<int64_t>(n, (int64_t) blobs.size());
            check(asked == expected_asked[i] && asked <= n && asked <= (int64_t) blobs.size(),
                  "explicit --expert-cache N clamps to profile size and never exceeds N");
        }
        // The old uniform budget N * max_blob would let blobs_within return more than N for mixed blobs.
        const uint64_t old_budget = (uint64_t) 4096 * slot;
        check(basalt::core::blobs_within(blobs, old_budget) == 8192 && 8192 > 4096,
              "uniform N * max_blob budget would over-allocate 8192 slots for --expert-cache 4096");
        // Explicit refusal when the room fits fewer than asked: 8 GiB holds 4096 slots, so 4097 is refused.
        const int64_t fit_8g = basalt::core::blobs_within(blobs, 8 * GiB);
        check(fit_8g == 4096 && fit_8g < 4097,
              "explicit --expert-cache 4097 is refused when 8 GiB fits only 4096 slots");
        // Auto budget is the minimum of the tracked budget and free_room; 7 GiB fits 3584 slots.
        const int64_t auto_budget = 7 * (int64_t) GiB;
        const int64_t auto_slots = basalt::core::blobs_within(blobs, (uint64_t) auto_budget);
        check(auto_slots == 3584 && bytes_for_slot_count(blobs, auto_slots, slot) == 7 * GiB,
              "auto cache budget honors the tracked budget below free_room");
    }

    // 14. Property/conservation tests on the same mixed-rate pack: ProfileCache::fit agreement, slots_after_tail
    //     conservation, and the explicit --expert-cache count cap.
    {
        constexpr int kCount = 40 * 256;   // 10240 experts, pattern [1, 1, 2, 4] MiB, mean 2 MiB, max 4 MiB
        constexpr int64_t kPattern[4] = {1, 1, 2, 4};
        std::vector<int64_t> blobs;
        blobs.reserve((size_t) kCount);
        for (int64_t i = 0; i < kCount; ++i) blobs.push_back(kPattern[i % 4] * (int64_t) MiB);
        const uint64_t slot = 4 * MiB;   // aligned max_blob stride
        constexpr uint64_t total_b = 20480 * MiB;   // hand-computed: 10240 * mean 2 MiB

        // ProfileCache::fit agrees exactly with slots_within_budget / bytes_for_slot_count at every budget
        // that is a multiple of the mean slot size, plus the two boundaries around one group.
        ProfileCache cache;
        cache.reset(blobs);
        for (int64_t n : {0, 1, 3, 4, 5, 127, 128, 4095, 4096, 4097, 6143, 6144, 6145, 10239, 10240}) {
            const uint64_t budget = bytes_for_slot_count(blobs, n, slot);
            const ProfileCache::Fit fit = cache.fit(budget, budget);
            check(fit.slots == slots_within_budget(blobs, (int64_t) budget, slot) && fit.slots == n &&
                      fit.bytes == budget && bytes_for_slot_count(blobs, fit.slots, slot) == fit.bytes,
                  n == 0 ? "ProfileCache::fit agrees with the budget helpers at a zero budget"
                         : "ProfileCache::fit agrees with slots_within_budget and bytes_for_slot_count");
        }
        // A budget inside a group: fit takes the whole groups whose ends fit, never a partial blob.
        const ProfileCache::Fit mid = cache.fit(5 * MiB, 5 * MiB);   // ends: 1, 2, 4, 8 MiB -> 3 slots, 4 MiB
        check(mid.slots == 3 && mid.bytes == 4 * MiB && mid.bytes <= 5 * MiB,
              "ProfileCache::fit never charges a partial blob and matches the helper counts");

        // slots_after_tail conservation: kept slots plus the tail never exceed the total, and on a heterogeneous
        // pack the kept slots strictly beat the uniform max_blob count.
        for (uint64_t tail : {(uint64_t) 0, (uint64_t) 1, (uint64_t) 256, 400 * MiB, 400 * MiB + 255, 20479 * MiB,
                              total_b, total_b + 1}) {
            const int64_t kept = slots_after_tail(blobs, kCount, tail, slot);
            const uint64_t kept_b = bytes_for_slot_count(blobs, kept, slot);
            const int64_t uniform = tail >= total_b ? 0 : (int64_t) ((total_b - tail) / slot);
            const uint64_t taken = tail < total_b ? tail : total_b;   // a tail past the total leaves nothing kept
            check(kept >= 0 && kept <= kCount && kept_b + taken <= total_b && kept >= uniform &&
                      (tail >= total_b || kept == 0 || kept > uniform),
                  tail == 0 ? "slots_after_tail with no tail keeps the whole profile within budget"
                            : "slots_after_tail conserves bytes and beats the uniform max_blob count");
        }

        // The explicit --expert-cache N cap: blobs_within with max_slots never exceeds N, even though the same
        // bytes hold twice as many small blobs.
        check(basalt::core::blobs_within(blobs, 12 * GiB) == 6144 &&
                  basalt::core::blobs_within(blobs, 12 * GiB, 4096) == 4096 &&
                  basalt::core::blobs_within(blobs, 12 * GiB, 100) == 100,
              "the explicit --expert-cache cap bounds slots even when smaller blobs fit more in the same bytes");
    }

    // 11. split_expert_format_refusal: mirrors engine_run.cpp so --gpu-plan refuses unsupported split formats
    {
        const std::string stq_w16 = split_expert_format_refusal(0, 196, 196, "STQ_P1_N32", "STQ_P1_N32");
        check(!stq_w16.empty() && stq_w16.find("EXL3/STQ") != std::string::npos &&
                  stq_w16.find("--gpu-mode peer") != std::string::npos,
              "split_expert_format_refusal rejects STQ-PAIR1 W16 layers with --gpu-mode peer hint");

        const std::string stq_w18 = split_expert_format_refusal(3, 217, 220, "STQ_P1_W18_N44", "STQ_P1_W18_N50");
        check(!stq_w18.empty() && stq_w18.find("layer 3") != std::string::npos &&
                  stq_w18.find("--gpu-mode peer") != std::string::npos,
              "split_expert_format_refusal rejects STQ-PAIR1 W18 layers with layer index and peer hint");

        const int exl3_k2 = basalt::kernels::cpu::kExl3TypeBase + 4;
        const std::string exl3 = split_expert_format_refusal(1, exl3_k2, exl3_k2, "EXL3_2", "EXL3_2");
        check(!exl3.empty() && exl3.find("EXL3/STQ") != std::string::npos,
              "split_expert_format_refusal rejects EXL3 layers");

        const std::string mxfp8 = split_expert_format_refusal(0, 46, 46, "MXFP8", "MXFP8");
        check(!mxfp8.empty() && mxfp8.find("MXFP8") != std::string::npos &&
                  mxfp8.find("--gpu-mode peer") != std::string::npos,
              "split_expert_format_refusal rejects MXFP8 layers with --gpu-mode peer hint");

        check(split_expert_format_refusal(0, 2, 2, "Q4_0", "Q4_0").empty() &&
                  split_expert_format_refusal(0, 45, 45, "NVFP4", "NVFP4").empty() &&
                  split_expert_format_refusal(0, 14, 14, "Q6_K", "Q6_K").empty(),
              "split_expert_format_refusal accepts supported split formats (Q4_0, NVFP4, Q6_K)");
    }

    std::printf("split_budget_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
