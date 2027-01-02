// tests/models/qwen4exp/pin_plan_test.cpp - the host bytes a server locks after the expert cache is sized, which the
// cache's estimate charges: the checkpoint pool as the start reserves it (every session's part, the chains' demand, the
// save's block) and the RAM copy of the experts under each residency mode, loan, peer tier and RAM bound (host only).
#include "models/qwen4exp/load/pin_plan.hpp"
#include "models/qwen4exp/load/profile_cache.hpp"
#include "models/qwen4exp/serve/prompt_chunks.hpp"

#include <cstdio>

using namespace basalt::models::qwen4exp::generate;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static void check_prompt_chunks() {
    using basalt::models::qwen4exp::serve::PromptHead;
    using basalt::models::qwen4exp::serve::alone_part_rows;
    using basalt::models::qwen4exp::serve::prompt_chunk_floor;
    using basalt::models::qwen4exp::serve::can_overlap_ple;
    using basalt::program::GpuMode;
    using basalt::models::qwen4exp::serve::beside_loan_limit;

    for (int cap : {4096, 8192, 16384}) {
        check(alone_part_rows(cap, true, 0, 83259, false, 2048) == cap, "a cold read can yield at a full chunk");
        check(alone_part_rows(cap, true, 16406, 83259, false, 2048) == 65536, "a restored prefix keeps the wide grid");
        check(alone_part_rows(cap, true, 0, 83259, true, 2048) == 65536, "media blocks keep the wide grid");
        check(alone_part_rows(cap, false, 0, 83259, false, 2048) == 65536, "a discrete card keeps the wide grid");
    }
    for (int cap : {0, 1024, 2048, 4095, 6144, 12288, 32768, 65536})
        check(alone_part_rows(cap, true, 0, 83259, false, 2048) == 65536, "other widths keep the wide grid");
    check(alone_part_rows(4096, true, 0, 32816, false, 2048) == 65536, "a new last chunk would fall below the threshold");
    check(alone_part_rows(4096, true, 0, 66599, false, 2048) == 65536, "the existing short last chunk keeps its path");
    check(alone_part_rows(4096, true, 0, 32816, false, 1840) == 4096, "the active threshold admits equality");
    check(alone_part_rows(4096, true, 0, 65536 + 32816, false, 2048) == 65536, "a full leading part keeps the tail");
    check(alone_part_rows(4096, true, 0, 49921, false, 1024) == 65536, "a narrow expert tail keeps its kernel");
    check(alone_part_rows(4096, true, 0, 66559, false, 1024) == 65536, "a fused tail one row short keeps the grid");
    check(alone_part_rows(4096, true, 0, 66560, false, 1024) == 4096, "a full fused tail allows the shorter grid");
    check(prompt_chunk_floor(1024, 64) == 1024, "an expert cutoff above the window limit takes precedence");
    check(alone_part_rows(4096, true, 0, 8192, false, prompt_chunk_floor(2048, 4096)) == 65536,
          "a new part must not be read as short windows");
    check(prompt_chunk_floor(2048, INT64_MAX) > 16384, "a large window limit disables all narrow grids");
    check(alone_part_rows(4096, true, 0, 0, false, 2048) == 65536, "an empty part has no cut");
    using basalt::models::qwen4exp::serve::split_mtp_chunks;
    for (int rows : {0, 8192, 12288, 16383})
        check(!split_mtp_chunks(rows, 8192, 2048), "a short read stays whole between MTP windows");
    check(!split_mtp_chunks(16384, 8192, 4097), "a full half chunk must still stream");
    check(!split_mtp_chunks(20500, 8192, 2048), "a new cut must not leave a twenty-row tail");
    check(split_mtp_chunks(16384, 8192, 4096), "the shortest eligible read can split exactly at the floor");
    check(!split_mtp_chunks(20481, 8192, 1024), "the last fused chunk cannot shrink to a single row");
    for (int tail = 0; tail < 8192; ++tail) {
        const int rows = 16384 + tail;
        const bool split = split_mtp_chunks(rows, 8192, 2048);
        const int last = (rows - 1) % (split ? 4096 : 8192) + 1;
        if ((last < 2048 && last != tail) || (!split && (tail <= 4096 || tail >= 6144))) {
            check(false, "halving the grid must preserve the expert path of every tail");
            break;
        }
    }

    check(beside_loan_limit(1216, true, 3000, 0) == 1216, "a backed loan beside decoding slots stops at the cap");
    check(beside_loan_limit(1216, true, 3000, 2500) == 500, "the KV's share leaves the backed slots still live");
    check(beside_loan_limit(1216, true, 3000, 4000) == 0, "no backed slot is left once the KV took them all");
    check(beside_loan_limit(1216, false, 0, 4000) == 1216, "an unbacked loan is not cut to RAM copies nobody keeps");
    check(can_overlap_ple(GpuMode::One, 1000, 1000, 2100, 2100), "the pinned copy covers the loan and KV tail");
    check(!can_overlap_ple(GpuMode::One, 1000, 999, 2100, 2100), "a partially registered copy keeps one pass");
    check(!can_overlap_ple(GpuMode::One, 0, 0, 0, 0), "no RAM copy keeps one pass");
    check(!can_overlap_ple(GpuMode::One, 1000, 1000, 2099, 2100), "a hole in the loan keeps one pass");
    for (auto mode : {GpuMode::Peer, GpuMode::Split, GpuMode::Tensor})
        check(!can_overlap_ple(mode, 1000, 1000, 2100, 2100), "multiple cards keep their own plan");
    const auto parts = [](int64_t tokens, int64_t cap, PromptHead head = PromptHead::OverlapPle) {
        const auto [width, first] = one_card_chunks(tokens, cap, head);
        return basalt::prefill::chunk_list(tokens, width, first);
    };
    using Rows = std::vector<int64_t>;
    check(parts(16384, 65536) == Rows{16384}, "a short read stays whole");
    check(parts(16385, 65536) == Rows{8192, 8193}, "both chunks reach the streaming threshold");
    check(parts(16669, 65536) == Rows{8192, 8477}, "the first chunk ends on the grid");
    const auto [width, first] = one_card_chunks(16669, 65536, PromptHead::OverlapPle);
    check(width == 8704 && first == 8192, "the loan covers the longer second chunk on the grid");
    check(admission_chunk(16385, 65536, PromptHead::OverlapPle) == 16384, "the last token can leave one full unsplit part");
    check(admission_chunk(65050, 65536, PromptHead::OverlapPle) == 48896, "admission reserves the longer second chunk");
    check(admission_chunk(16385, 65536, PromptHead::None) == 16640, "explicit chunk admission stays on the grid");
    check(admission_chunk(8193, 8192, PromptHead::LongOnly) == 4352, "a small cap keeps its balanced estimate");
    check(one_card_chunks(8193, 65536, PromptHead::OverlapPle).second == 0, "the next short read clears the first chunk");
    check(parts(32768, 65536) == Rows{16384, 16384}, "two equal reads at the boundary");
    check(parts(65536, 65536) == Rows{16384, 49152}, "one extra pass at the ceiling");
    check(parts(66610, 65536) == parts(66610, 65536, PromptHead::LongOnly), "a longer read keeps its grid");
    check(parts(16669, 65536, PromptHead::LongOnly) == Rows{16669}, "a read without direct I/O stays whole");
    check(parts(16669, 65536, PromptHead::None) == Rows{16669}, "an explicit ceiling stays in force");
    check(parts(65536, 32768) == parts(65536, 32768, PromptHead::LongOnly), "a smaller cap keeps the long plan");
    check(parts(65536, 65536, PromptHead::None) == Rows{65536}, "an explicit size does not get a head chunk");
    bool fits = true;
    for (int64_t n = 16385; n <= 65536; ++n) {
        const auto [chunk, head] = one_card_chunks(n, 65536, PromptHead::OverlapPle);
        const int64_t a = head > 0 ? head : chunk, b = n - a;
        fits = fits && a >= 8192 && a <= 16384 && a % 256 == 0 && b >= a && b <= chunk && chunk % 256 == 0 &&
               chunk - b < 256;
    }
    check(fits, "every split fits two streamed chunks with less than a grid step of slack");
}

int main() {
    check_prompt_chunks();
    constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
    check(host_expert_bound(45 * GiB, false, false, 0, false) == 45 * GiB, "the full arena keeps every expert");
    check(host_expert_bound(45 * GiB, true, false, 0, false) == 0, "mapped experts alone take no arena");
    check(host_expert_bound(45 * GiB, true, true, GiB, false) == GiB, "an explicit cap bounds the host copy");
    check(host_expert_bound(45 * GiB, true, true, 0, true) == 0, "a skipped resident copy takes no RAM");
    check(host_expert_bound(45 * GiB, true, true, 0, false) == 45 * GiB, "unbounded copies keep the full upper bound");
    check(host_expert_bound(GiB, true, true, 2 * GiB, false) == GiB, "a larger budget holds at most the expert set");

    check(resident_arena_budget(13 * GiB, 9 * GiB, true) == 9 * GiB &&
              resident_copy_target(8 * GiB, 13 * GiB, 0, 9 * GiB, true) == 8 * GiB,
          "a pinned arena can shrink even when the whole expert copy fits");
    check(resident_arena_budget(13 * GiB, 9 * GiB, false) == 13 * GiB, "pageable budgets are not capped at free RAM");
    check(resident_arena_budget(0, 9 * GiB, true) == 0, "automatic sizing has no explicit budget to reduce");
    check(resident_copy_target(13 * GiB, 14 * GiB, 0, 11 * GiB, true) == 11 * GiB,
          "a pinned budget cannot promise the whole copy above the available room");
    check(resident_copy_target(13 * GiB, 8 * GiB, 0, 11 * GiB, true) == 8 * GiB, "a smaller budget holds");
    check(resident_copy_target(13 * GiB, 14 * GiB, 0, 16 * GiB, true) == 13 * GiB, "only the complement needs a copy");
    check(resident_copy_target(13 * GiB, 0, 12 * GiB, 11 * GiB, true) == 11 * GiB, "the automatic target still fits");
    check(resident_copy_target(13 * GiB, 14 * GiB, 0, 11 * GiB, false) == 13 * GiB, "a forced pageable copy may go further");

    // the checkpoint pool: one session's 63 MiB part, the solo chain and one batch slot
    const uint64_t demand_blocks = basalt::program::conv_cache::pool_most(1, 1) + 1;
    const CheckpointBlocks cp = checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 1, 1);
    check(cp.keep == demand_blocks && cp.pinned == 63 * MiB * demand_blocks,
          "the chains' demand and the save's block, under a larger limit");
    const CheckpointBlocks big = checkpoint_blocks(63 * MiB, {63 * MiB}, 1ull << 40, 1, 1);
    check(big.pinned == cp.pinned, "a larger limit the chains cannot fill changes nothing");
    const CheckpointBlocks bind = checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 64, 64);
    check(bind.pool == 4096 / 63 - 1 && bind.pinned == 63 * MiB * (4096 / 63), "a binding limit: what it fits, the save's block in it");
    const CheckpointBlocks split = checkpoint_blocks(90 * MiB, {60 * MiB, 30 * MiB}, 4096 * MiB, 1, 1);
    check(split.pinned == 90 * MiB * demand_blocks, "a layer split: every stage's part, as many blocks of each");
    const CheckpointBlocks small = checkpoint_blocks(63 * MiB, {0}, 4096 * MiB, 1, 1);
    check(small.pool > 0 && small.pinned == 0, "a part too small to pool is not locked");
    check(checkpoint_blocks(63 * MiB, {63 * MiB}, 100 * MiB, 1, 1).pool == 0, "a limit under two checkpoints: no pool");
    check(checkpoint_blocks(63 * MiB, {63 * MiB}, 4096 * MiB, 0, 1).pinned == 0, "checkpoints off");
    // the serve start's top-up: counts whole checkpoints fitting in the load's reserved blocks
    const uint64_t sb = 63 * MiB + 4108;
    const CheckpointBlocks solo_whole = checkpoint_blocks(sb, {sb}, 4096 * MiB, 1, 0);
    const size_t serve_pool = basalt::program::conv_cache::pool_checkpoints(4096 * MiB, sb, 1, 4);
    check(checkpoint_topup({sb}, solo_whole.keep, sb, 4096 * MiB, 1, 4) == (serve_pool + 1 - solo_whole.keep) * sb,
          "whole-state blocks reserved by load are credited 1-for-1 in top-up");
    check(checkpoint_topup({31 * MiB, 31 * MiB}, 7, sb, 4096 * MiB, 1, 4) == (serve_pool + 1) * sb,
          "half-sized per-rank blocks hold zero whole states and are never overcounted");
    check(checkpoint_topup({sb}, serve_pool + 1, sb, 4096 * MiB, 1, 4) == 0, "a load that holds them all: no top-up");
    check(checkpoint_topup({}, 0, sb, 100 * MiB, 1, 4) == 0, "a limit under two checkpoints: no pool, no top-up");
    // Unaligned split rounding matches CheckpointPool::states_in_piece
    const uint64_t u = 2 * MiB + 1;
    const uint64_t u_step = (u + 4095) / 4096 * 4096;
    check(checkpoint_states_held({2 * u}, 1, u) == 1 && checkpoint_states_held({u_step + u}, 1, u) == 2,
          "pin_plan held-state count matches CheckpointPool page-rounded splitting");
    // a layer split under a binding limit: smaller first-card blocks cannot satisfy larger whole-state top-up
    const CheckpointBlocks split_solo = checkpoint_blocks(60 * MiB, {30 * MiB, 30 * MiB}, 100 * MiB, 1, 0);
    const uint64_t first = 30 * MiB + 4108;
    check(checkpoint_topup({30 * MiB, 30 * MiB}, split_solo.keep, first, 100 * MiB, 1, 4) > 0 &&
              checkpoint_topup({30 * MiB, 30 * MiB}, split_solo.keep, 60 * MiB + 4108, 100 * MiB, 1, 4) == 0,
          "a split under a binding limit: the first card's checkpoints fit a pool the stages' sum would not");

    // the experts: 3000 MiB of them, a profile of 1 MiB blobs that covers them all, 2000 MiB of cache room
    PinFacts base;
    base.experts_in_ram = true;
    base.pin = true;
    base.expert_bytes = 3000 * MiB;
    base.cache_room = 2000 * MiB;
    base.profile_blobs.assign(3000, (int64_t) MiB);
    base.ram_known = true;
    base.pinnable = 64 * GiB;
    base.ram_reserve = 2 * GiB;
    check(pinned_after_cache(base).experts == 1000 * MiB, "the experts no cache slot holds");
    PinFacts lend = base;
    lend.prompt_lends = true;
    lend.lend_auto = true;
    check(pinned_after_cache(lend).experts == 2800 * MiB, "an automatic chunk borrows 90% of the slots at most");
    lend.lend_auto = false;
    check(pinned_after_cache(lend).experts == 2872 * MiB, "an explicit chunk borrows all but the slots a loan leaves");
    // the loan takes the cache's last slots: here the profile's colder, larger blobs
    PinFacts heavy = base;
    heavy.expert_bytes = 5000 * MiB;
    heavy.cache_room = 3800 * MiB;
    heavy.profile_blobs.assign(200, (int64_t) MiB);
    heavy.profile_blobs.insert(heavy.profile_blobs.end(), 1800, (int64_t) (2 * MiB));
    heavy.prompt_lends = true;
    heavy.lend_auto = true;
    check(pinned_after_cache(heavy).experts == 1200 * MiB + 3600 * MiB, "a heavy suffix: the borrowed slots' own bytes");
    heavy.lend_auto = false;
    check(pinned_after_cache(heavy).experts == 1200 * MiB + 3672 * MiB, "a heavy suffix, an explicit chunk past 90%");
    PinFacts tail = base;
    tail.kv_tail_bytes = 300 * MiB;
    check(pinned_after_cache(tail).experts == 1300 * MiB, "the elastic KV's tail keeps its experts in RAM without a prompt loan");
    tail.prompt_lends = true;
    tail.lend_auto = true;
    check(pinned_after_cache(tail).experts == 3000 * MiB, "the tail and the loan together, no more than the cache holds");
    PinFacts tiny = base;
    tiny.cache_room = 100 * MiB;
    tiny.prompt_lends = true;
    check(pinned_after_cache(tiny).experts == 2900 * MiB, "a cache under the slots a loan leaves lends none");
    // a short profile of mixed sizes: 2 GiB of experts, which slots of the largest blob would take 5 GiB for
    PinFacts shortp = base;
    shortp.expert_bytes = 17 * GiB;
    shortp.cache_room = 10 * GiB;
    shortp.profile_blobs = {(int64_t) GiB, (int64_t) (GiB / 4), (int64_t) (GiB / 4), (int64_t) (GiB / 4), (int64_t) (GiB / 4)};
    ProfileCache cache;
    cache.reset(shortp.profile_blobs);
    const auto fit = cache.fit(2 * GiB, GiB + GiB / 2);
    check(fit.slots == 5 && fit.bytes == 2 * GiB && fit.full == 3, "mixed sizes: two largest slots hold five ranked pairs");
    check(cache.fit(10 * GiB, 3 * GiB).full == 5, "the KV tail uses spare room before taking a slot");
    check(cache.fit(GiB - 1, 0).slots == 0, "a large first pair cannot be skipped for smaller pairs");
    cache.reset({1, 257, 1, 512});
    const auto rounded = cache.fit(1024, 767);
    check(rounded.slots == 3 && rounded.full == 1 && rounded.bytes == 1024, "round each ranked pair to its slot stride");
    check(cache.fit(1024, 0).full == 0, "the KV tail exhausts the available room");
    const auto exact = cache.fit(1536, 767, 2);
    check(exact.slots == 2 && exact.full == 1 && exact.bytes == 768, "an explicit count caps both bytes and slots");
    check(cache.fit(1536, 1536, 2).full == 2, "unused room leaves the requested slots in place");
    check(cache.fit(767, 767, 2).slots == 1, "an explicit request one byte short cannot hold both slots");
    check(cache.fit(4096, 4096, 10).slots == 4, "a request beyond the profile ends at its last pair");
    check(cache.fit(1536, 1536, -1).slots == 4, "automatic sizing still uses every ranked slot that fits");
    for (uint64_t budget : {0, 255, 256, 257, 767, 768, 769, 1023, 1024, 1025, 1535, 1536, 1537})
        check(cache.fit(budget, budget).slots == basalt::core::blobs_within({1, 257, 1, 512}, budget),
              "the plan matches the loader at padded slot boundaries");
    cache.reset({512, 512, 512});
    check(cache.fit(1024, 512).slots == 2 && cache.fit(1024, 512).full == 1, "uniform profile keeps the original counts");
    check(pinned_after_cache(shortp).experts == 15 * GiB, "a short profile: only its experts are held, not the slots' room");
    shortp.kv_tail_bytes = 5 * GiB;
    check(pinned_after_cache(shortp).experts == 17 * GiB, "a loan takes back no more than the cache holds");
    PinFacts none = base;
    none.profile_blobs.clear();
    check(pinned_after_cache(none).experts == 3000 * MiB, "no profile: nothing is filled at the start, the whole copy is kept");
    PinFacts ranked = shortp;
    ranked.kv_tail_bytes = 0;
    ranked.cache_room = 3 * GiB;
    ranked.profile_blobs = {(int64_t) GiB, (int64_t) GiB, (int64_t) (2 * GiB), (int64_t) (GiB / 2)};
    check(pinned_after_cache(ranked).experts == 15 * GiB, "the fill stops at the first blob past the room, in profile order");
    PinFacts budget = lend;
    budget.resident_budget = 700 * MiB;
    check(pinned_after_cache(budget).experts == 700 * MiB, "a resident budget bounds the copy");
    PinFacts tight = base;
    tight.pinnable = 3000 * MiB;
    tight.ram_reserve = 1000 * MiB;
    tight.checkpoints = 1500 * MiB;
    const PinBytes tb = pinned_after_cache(tight);
    check(tb.checkpoints == 1500 * MiB && tb.experts == 500 * MiB, "tight RAM: the pool is reserved first, the copy takes the rest");
    PinFacts topup = tight;
    topup.checkpoint_topup = 800 * MiB;
    const PinBytes ub = pinned_after_cache(topup);
    check(ub.checkpoints == 2300 * MiB && ub.experts == 500 * MiB,
          "the slots' top-up is mapped too, but takes only the RAM the copy leaves");
    PinFacts peer = base;
    peer.peer_exclusive = true;
    peer.peer_room = 300 * MiB;
    check(pinned_after_cache(peer).experts == 700 * MiB, "experts only the peer holds have no RAM copy");
    peer.peer_room = 5000 * MiB;
    peer.profile_blobs.assign(2500, (int64_t) MiB);
    check(pinned_after_cache(peer).experts == 500 * MiB, "the peer holds no more than the profile fills it with past the cache");
    peer.peer_exclusive = false;
    check(pinned_after_cache(peer).experts == 1000 * MiB, "without --peer-exclusive the peer's experts keep their RAM copy");
    PinFacts mmap = base;
    mmap.experts_in_ram = false;
    mmap.checkpoints = cp.pinned;
    const PinBytes mb = pinned_after_cache(mmap);
    check(mb.experts == 0 && mb.checkpoints == cp.pinned, "the file mapping locks no experts, the checkpoints still");
    PinFacts unpinned = base;
    unpinned.pin = false;
    check(pinned_after_cache(unpinned).experts == 0, "an unlocked RAM copy maps nothing");
    PinFacts split_mmap = mmap;
    split_mmap.checkpoints = split.pinned;
    check(pinned_after_cache(split_mmap).total() == split.pinned, "a layer split with the file mapping: its whole pool");
    // the loan's count rule, which the prompt path's planner uses too
    check(lend_slots_most(2000, 90) == 1800 && lend_slots_most(2000, 100) == 1872 && lend_slots_most(100, 90) < 0,
          "the loan's count: the share, the slots it leaves");

    // frozen discrete accounting: full 90% auto loan plus elastic tail and scaled host-allocation probe drop
    {
        PinFacts disc;
        disc.experts_in_ram = true;
        disc.pin = true;
        disc.expert_bytes = 10240 * 1688 * 1024ull;
        disc.cache_room = 24 * GiB;
        disc.profile_blobs.assign(10240, 1688 * 1024ll);
        disc.prompt_lends = true;
        disc.lend_auto = true;
        disc.kv_tail_bytes = 2900 * MiB;
        disc.ram_known = true;
        disc.pinnable = 96 * GiB;
        disc.ram_reserve = 2 * GiB;
        disc.checkpoints = 632 * MiB;
        const PinBytes db = pinned_after_cache(disc);
        const uint64_t expected_probe = (uint64_t) ((double) (64 * MiB) * (double) (disc.expert_bytes + 632 * MiB) / (double) GiB);
        check(db.experts == disc.expert_bytes && db.checkpoints == 632 * MiB &&
                  late_pin_charge(disc, db, 64 * MiB, GiB) == expected_probe,
              "discrete card accounting keeps full loan plan and scaled probe charge");
    }

    // unified 64 GiB with 8 GiB carve-out: full VRAM fit skips duplicate expert pin while keeping checkpoints charged
    {
        PinFacts uma64;
        uma64.integrated = true;
        uma64.experts_in_ram = true;
        uma64.pin = true;
        uma64.expert_bytes = 10240 * 1688 * 1024ull;
        uma64.cache_room = 26 * GiB;
        uma64.profile_blobs.assign(10240, 1688 * 1024ll);
        uma64.prompt_lends = true;
        uma64.lend_auto = true;
        uma64.loan_slot_cap = 1637;
        uma64.kv_tail_bytes = 2900 * MiB;
        uma64.ram_known = true;
        uma64.pinnable = 30 * GiB;
        uma64.ram_reserve = 4 * GiB;
        uma64.checkpoints = 632 * MiB;
        const PinBytes b = pinned_after_cache(uma64);
        check(b.experts == 0 && b.checkpoints == 632 * MiB && late_pin_charge(uma64, b, GiB, GiB) == 632 * MiB,
              "64 GiB unified with 8 GiB carve-out: full fit omits duplicate experts and charges checkpoints directly");

        // explicit resident budget stays honored on an integrated GPU
        PinFacts explicit_budget = uma64;
        explicit_budget.resident_budget = 2 * GiB;
        check(pinned_after_cache(explicit_budget).experts == 2 * GiB,
              "integrated GPU honors explicit resident budget when sizing pin plan");

        // partial residency copies only the experts no slot holds: neither the prompt loan's nor the elastic KV's slots
        PinFacts partial = uma64;
        partial.cache_room = 8000 * (1688 * 1024ull);
        partial.kv_tail_bytes = 0;
        partial.lent_backed = lent_slots_backed(true, true, false);
        const PinBytes pb = pinned_after_cache(partial);
        const uint64_t expected_experts = 2240ull * (1688 * 1024ull);
        check(pb.experts == expected_experts && pb.checkpoints == 632 * MiB &&
                  late_pin_charge(partial, pb, GiB, GiB) == 632 * MiB,
              "integrated partial fit copies only the experts outside the cache and avoids probe double-charge");
        PinFacts partial_tail = partial;
        partial_tail.kv_tail_bytes = 2900 * MiB;
        check(pinned_after_cache(partial_tail).experts == expected_experts, "integrated partial fit: no copy of the KV's tail");
        PinFacts partial_explicit = partial;
        partial_explicit.lend_auto = false;
        check(pinned_after_cache(partial_explicit).experts == expected_experts,
              "integrated partial fit: no copy for an explicit prefill chunk's loan");
        PinFacts partial_budget = partial_tail;
        partial_budget.resident_budget = 8 * GiB;
        partial_budget.lent_backed = lent_slots_backed(true, true, true);
        check(pinned_after_cache(partial_budget).experts == 8 * GiB, "integrated partial fit: an explicit budget is kept whole");

        // the same placement on a discrete GPU: the loan, clamped to its cap, and the tail keep their copies
        PinFacts partial_discrete = partial;
        partial_discrete.integrated = false;
        partial_discrete.lent_backed = lent_slots_backed(false, true, false);
        check(pinned_after_cache(partial_discrete).experts == (2240ull + 1637ull) * (1688 * 1024ull),
              "discrete partial fit clamps automatic loan to cap");
        partial_discrete.lend_auto = false;
        check(pinned_after_cache(partial_discrete).experts ==
                  (2240ull + (uint64_t) lend_slots_most(8000, 100)) * (1688 * 1024ull),
              "explicit prefill chunk is not clamped by automatic loan cap");

        check(!lent_slots_backed(true, true, false) && lent_slots_backed(true, false, false) &&
                  lent_slots_backed(true, true, true) && lent_slots_backed(false, true, false),
              "borrowed slots go unbacked only on one integrated GPU without a budget");
    }

    // unified 128 GiB with 96 GiB carve-out and 128 GiB without carve-out/commit limit
    {
        PinFacts uma128;
        uma128.integrated = true;
        uma128.experts_in_ram = true;
        uma128.pin = true;
        uma128.expert_bytes = 17 * GiB;
        uma128.cache_room = 90 * GiB;
        uma128.profile_blobs.assign(17, (int64_t) GiB);
        uma128.prompt_lends = true;
        uma128.lend_auto = true;
        uma128.loan_slot_cap = 1637;
        uma128.checkpoints = 512 * MiB;
        uma128.checkpoint_topup = 128 * MiB;
        const PinBytes b = pinned_after_cache(uma128);
        check(b.experts == 0 && b.checkpoints == 640 * MiB && late_pin_charge(uma128, b, GiB, GiB) == 640 * MiB,
              "128 GiB unified with 96 GiB carve-out: omits duplicate experts and keeps checkpoint top-up");
    }

    // automatic --ple-io ram selection on integrated GPUs
    {
        AutoPleInputs uma64;
        uma64.integrated = true;
        uma64.table_bytes = 11 * GiB;
        uma64.expert_bytes = 17 * GiB;
        uma64.carveout_free = 5 * GiB;
        uma64.ram_available = 41 * GiB;
        uma64.commit_available = 43 * GiB;
        uma64.ram_reserve = 4 * GiB;
        check(auto_ple_in_ram(uma64), "auto PLE ram enabled on 64 GiB unified (8 GiB carve-out) with headroom");

        AutoPleInputs explicit_flag = uma64;
        explicit_flag.ple_io_given = true;
        check(!auto_ple_in_ram(explicit_flag), "auto PLE ram never overrides explicit --ple-io");

        AutoPleInputs discrete = uma64;
        discrete.integrated = false;
        check(!auto_ple_in_ram(discrete), "auto PLE ram stays off on discrete GPU");

        AutoPleInputs tight_commit = uma64;
        tight_commit.commit_available = 37 * GiB;
        check(!auto_ple_in_ram(tight_commit), "auto PLE ram stays direct when OS commit lacks 6 GiB margin");

        AutoPleInputs tight_phys = uma64;
        tight_phys.ram_available = 32 * GiB;
        check(!auto_ple_in_ram(tight_phys), "auto PLE ram stays direct when physical RAM lacks 6 GiB margin");

        AutoPleInputs tight32 = uma64;
        tight32.carveout_free = 2 * GiB;
        tight32.ram_available = 24 * GiB;
        tight32.commit_available = 30 * GiB;
        tight32.ram_reserve = 2 * GiB;
        check(!auto_ple_in_ram(tight32), "auto PLE ram stays direct on 32 GiB unified machine");

        AutoPleInputs carve96 = uma64;
        carve96.carveout_free = 94 * GiB;
        carve96.ram_available = 24 * GiB;
        carve96.commit_available = 40 * GiB;
        carve96.ram_reserve = 4 * GiB;
        check(auto_ple_in_ram(carve96), "auto PLE ram enabled on 128 GiB unified (96 GiB carve-out) when commit fits");
        carve96.commit_available = 30 * GiB;
        check(!auto_ple_in_ram(carve96), "auto PLE ram stays direct on 96 GiB carve-out when commit is tight");

        AutoPleInputs unified128 = uma64;
        unified128.carveout_free = 0;
        unified128.ram_available = 115 * GiB;
        unified128.commit_available = std::nullopt;
        unified128.ram_reserve = 2 * GiB;
        check(auto_ple_in_ram(unified128), "auto PLE ram enabled on 128 GiB unified system without commit cap");

        AutoPleInputs overflow = unified128;
        overflow.ram_reserve = ~uint64_t{0} - GiB;
        check(!auto_ple_in_ram(overflow), "auto PLE ram guards against unsigned overflow");
    }

    check(max_auto_prefill_chunk(1, true, false, 2 * MiB) == 16384 &&
              max_auto_prefill_chunk(1, true, true, 2 * MiB) == 32768 &&
              max_auto_prefill_chunk(1, false, false, 2 * MiB) == 65536,
          "shared automatic prefill chunk cap");

    check(check_file_tier_ssd_warning(19 * GiB, true, false),
          "file-backed non-TP load runs the SSD warning check");
    check(!check_file_tier_ssd_warning(19 * GiB, true, true),
          "tensor mode skips the file-tier SSD warning check");
    check(!check_file_tier_ssd_warning(19 * GiB, false, false),
          "arena mode without mmap_experts skips the SSD warning check");
    check(!check_file_tier_ssd_warning(0, true, false),
          "unknown model size skips the SSD warning check");

    std::printf("pin_plan_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
