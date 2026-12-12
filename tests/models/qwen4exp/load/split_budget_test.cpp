// tests/models/qwen4exp/load/split_budget_test.cpp - layer-split post-cache VRAM accounting, slot clamping,
// minimum borrowable expert cache, explicit sub-256 prompt loans, and prompt OOM advice (host only).
#include "models/qwen4exp/load/split_budget.hpp"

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
                  " batch_slots_reason=whole_context_slot_does_not_fit batch_slots_cuda=1"
                  " batch_slots_needed_mib=16919 batch_slots_free_mib=14621",
              "a split reports the limiting device and the whole session and slot together in MiB");
        check(slot_limit_info("slot_budget", 0, 3 * GiB, 4 * GiB, 2 * GiB) ==
                  " batch_slots_reason=slot_budget batch_slots_cuda=0 batch_slots_needed_mib=3072"
                  " batch_slots_free_mib=4096 batch_slots_kept_mib=2048",
              "a slot budget reports the memory kept aside separately");
        check(slot_limit_info("slot_allocation_failed", 2, MiB, std::nullopt) ==
                  " batch_slots_reason=slot_allocation_failed batch_slots_cuda=2 batch_slots_needed_mib=1",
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

    std::printf("split_budget_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
