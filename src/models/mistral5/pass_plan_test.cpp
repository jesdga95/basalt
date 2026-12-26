// src/models/mistral5/pass_plan_test.cpp - the chunks of a prompt pass: a pass handed more rows than its slots hold takes as many
// chunks as it has slots (the rest is the next pass's), the short last chunk takes the stream made for it only when it fits that
// stream, and a window-sized last chunk is left to the window kernels; the slots are those the room beside the buffers holds.
#include "models/mistral5/pass_plan.hpp"

#include <cstdio>
#include <vector>

namespace {
using basalt::models::mistral5::grid_lead;
using basalt::models::mistral5::pass_chunks;
using basalt::models::mistral5::pass_serves;
using basalt::models::mistral5::plan_prompt_begin;
using basalt::models::mistral5::prompt_chunk_from;
using basalt::models::mistral5::prompt_demand_available;
using basalt::models::mistral5::prompt_need;
using basalt::models::mistral5::prompt_use_demand;
using basalt::models::mistral5::PromptBeginPlan;
using basalt::models::mistral5::protect_loan;
using basalt::models::mistral5::room_after;
using basalt::models::mistral5::room_chunks;
using basalt::models::mistral5::staging_need;
using basalt::models::mistral5::whole_rest;

int failures = 0;
void expect(int got, int want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: %d chunks, expected %d\n", what, got, want);
        ++failures;
    }
}

void expect_mib(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: %llu MiB, expected %llu\n", what, (unsigned long long) got, (unsigned long long) want);
        ++failures;
    }
}

constexpr int R = 16384, W = 16;

// main's choice, written out (before the short last chunk's stream existed): two lines of Session::prefill_step
int main_chunks(int rows, int chunk, int cap, int window_rows) {
    int chunks = std::max(1, std::min(cap, (rows + chunk - 1) / chunk));
    if (chunks > 1 && rows - (chunks - 1) * chunk <= window_rows) --chunks;
    return chunks;
}

// Where the chunks of a read [from, to) end when it comes in calls that end at multiples of `call` rows. On the grid they are the same however
// many chunks a call brings, and wherever the read starts.
std::vector<int64_t> chunk_ends(int64_t from, int64_t to, int call) {
    std::vector<int64_t> ends;
    while (from < to) {
        const int64_t stop = std::min(to, (from / call + 1) * call);
        for (int64_t at = from + grid_lead(from, (int) (stop - from), R); at < stop; at += R)
            if (at > from) ends.push_back(at);
        ends.push_back(from = stop);
    }
    return ends;
}
}  // namespace

int main() {
    for (const int64_t from : {0, 1, 200, 12768, R - 200, R, R + 200, 20000, 2 * R, 3 * R - 1, 3 * R, 3 * R + 5000, 7 * R + 9})
        for (const int64_t rows : {1, 300, 5000, R, R + 1, 40000, 3 * R, 100000, 9 * R + 77})
            for (const int pass : {2, 3})
                if (chunk_ends(from, from + rows, pass * R) != chunk_ends(from, from + rows, R)) {
                    std::printf("FAIL: a read of %lld rows at %lld: other chunks with %d a call\n", (long long) rows, (long long) from, pass);
                    ++failures;
                }
    // open buffers serve the read's next rows, or are opened anew
    expect(pass_serves(R, R, 1, 1, 0, false), 1, "one chunk more in a pass of one");
    expect(pass_serves(3 * R, R, 1, 1, 0, false), 0, "three chunks: the pass was asked for one");
    expect(pass_serves(3 * R, R, 1, 3, 0, false), 1, "three chunks, but there was room for one only");
    expect(pass_serves(2 * R, R, 3, 3, 0, false), 1, "fewer chunks than the pass holds");
    expect(pass_serves(R + 2000, R, 1, 1, 2000, false), 0, "a short last piece the pass was not asked for");
    expect(pass_serves(R + 2000, R, 1, 1, 2000, true), 1, "asked for with it, given or not");
    expect(pass_serves(R + 5000, R, 1, 1, 0, false), 0, "a longer last piece is a chunk of its own");
    // the rows a call brings follow the room the passes find, down and up again
    expect(room_after(3 * R, R, 3 * R, R, 3 * R), R, "room for one chunk only: one a call");
    expect(room_after(3 * R, 2 * R, 3 * R, R, 3 * R), 2 * R, "room for two");
    expect(room_after(R, 2 * R, 2 * R, R, 3 * R), 3 * R, "as many as asked for again: the next call tries a whole pass");
    expect(room_after(3 * R, R, R, R, 3 * R), 3 * R, "a short read says nothing about the room");
    expect(room_after(3 * R, R / 2, R, R, 3 * R), R, "half a chunk of room: a call still brings one");
    expect(room_after(3 * R, 7 * R / 2, 7 * R / 2, R, 3 * R), 3 * R, "a short last piece in narrow buffers of its own: never more than a pass");
    expect(room_after(2 * R, 7 * R / 2, 7 * R / 2, R, 3 * R), 3 * R, "nor on the way up");
    expect(room_after(3 * R, 3 * R, 7 * R / 2, R, 3 * R), 3 * R, "room for a pass, not for the piece past it: a pass still");
    expect(room_after(3 * R, 5 * R / 2, 7 * R / 2, R, 3 * R), 2 * R, "room for less than a pass");
    // a rest that narrow buffers leave
    expect(whole_rest(3 * 8192 + 74, 8192, 3, 320), 2, "74 rows past a pass of narrow chunks go with the last one of them");
    expect(whole_rest(3 * 8192 + 400, 8192, 3, 320), 3, "a longer rest is a chunk anyway");
    expect(whole_rest(3 * 8192, 8192, 3, 320), 3, "nothing left");
    expect(whole_rest(8192 + 74, 8192, 1, 320), 1, "a pass of one chunk has none to give up");
    // no stream for a short chunk
    expect(pass_chunks(R, R, 1, 0, W), 1, "one chunk");
    expect(pass_chunks(2 * R + 3000, R, 1, 0, W), 1, "one slot, more rows: the next pass takes the rest");
    expect(pass_chunks(2 * R, R, 3, 0, W), 2, "three slots, two chunks");
    expect(pass_chunks(3 * R, R, 3, 0, W), 3, "three slots, three chunks");
    expect(pass_chunks(3 * R + 5, R, 3, 0, W), 3, "three slots, more rows than slots hold: all three slots");
    expect(pass_chunks(3 * R + 2847, R, 2, 0, W), 2, "two slots of three chunks and a piece: both slots (a card that can lend one extra stream)");
    expect(pass_chunks(R + W, R, 2, 0, W), 1, "a window-sized last chunk goes to the window kernels");
    expect(pass_chunks(R + W + 1, R, 2, 0, W), 2, "one row over a window");
    // one slot and a stream for the short last chunk
    expect(pass_chunks(R + 4000, R, 1, 4096, W), 2, "a chunk and a piece that fits");
    expect(pass_chunks(R + 4096, R, 1, 4096, W), 2, "the piece is as long as the stream");
    expect(pass_chunks(R + 4097, R, 1, 4096, W), 1, "the piece is one row over the stream");
    expect(pass_chunks(2 * R + 100, R, 1, 4096, W), 1, "two chunks and a bit: the second would go in the short slot, a full chunk does not fit it");
    // three slots and a short one
    expect(pass_chunks(3 * R + 2000, R, 3, 2048, W), 4, "three chunks and a piece that fits");
    expect(pass_chunks(3 * R + 2048, R, 3, 2048, W), 4, "three chunks and a piece as long as the stream");
    expect(pass_chunks(3 * R + 2049, R, 3, 2048, W), 3, "three chunks and a piece one row over the stream");
    expect(pass_chunks(3 * R + W, R, 3, 2048, W), 3, "three chunks and a window-sized piece");
    // fewer full slots than whole chunks, with the short one kept
    expect(pass_chunks(2 * R + 3000, R, 2, 3072, W), 3, "two slots and the short one, two chunks and a piece");
    expect(pass_chunks(3 * R + 3000, R, 2, 3072, W), 2, "two slots and the short one, three chunks and a piece: the short slot would take a full chunk");
    // a short stream that is not used or does not fit
    expect(pass_chunks(R + 4000, R, 2, 4096, W), 2, "a chunk and a piece with two full slots: the short stream is not used");
    expect(pass_chunks(4 * R, R, 3, 4096, W), 3, "four whole chunks, three slots: the remainder is a whole chunk and does not fit the short stream");
    // with no short stream the choice is main's, for every number of rows and slots
    for (int rows = 1; rows <= 6 * R; rows += 331)
        for (int cap = 1; cap <= 3; ++cap)
            if (pass_chunks(rows, R, cap, 0, W) != main_chunks(rows, R, cap, W)) {
                std::printf("FAIL: %d rows, %d slots: %d chunks, main takes %d\n", rows, cap, pass_chunks(rows, R, cap, 0, W), main_chunks(rows, R, cap, W));
                ++failures;
            }
    // at most the full slots and the short one, and the short one only for rows that fit its stream
    for (int rows = 1; rows <= 6 * R; rows += 331)
        for (int cap = 1; cap <= 3; ++cap)
            for (int tail = 0; tail <= 4096; tail += 1024) {
                const int n = pass_chunks(rows, R, cap, tail, W);
                const int last = std::min(R, rows - (n - 1) * R);
                if (n > cap + (tail > 0 ? 1 : 0) || (n > cap && last > tail)) {
                    std::printf("FAIL: %d rows, %d slots, short stream %d: %d chunks, the last holds %d rows\n", rows, cap, tail, n, last);
                    ++failures;
                }
            }
    // every pass takes at least one chunk
    for (int rows = 1; rows <= 5 * R + 5000; rows += 997)
        for (int cap = 1; cap <= 3; ++cap)
            for (int tail = 0; tail <= 4096; tail += 2048)
                if (pass_chunks(rows, R, cap, tail, W) < 1) {
                    std::printf("FAIL: no chunk for %d rows, %d slots, tail %d\n", rows, cap, tail);
                    ++failures;
                }
    // the room beside the buffers (MiB): a floor of 512, buffers that take 1476 of a 3018 budget (their products share 1542) and
    // 1874 of staging leave 1722 of 5584 free, six streams of 288, and four chunks hold the rows. With the budget in full the
    // spare is 179 and every chunk is its own pass.
    constexpr uint64_t M = 1ull << 20;
    expect(room_chunks(5584 * M, (512 + 1476 + 1874) * M, 288 * M, 4, 64), 4, "the buffers as allocated: the four chunks in one pass");
    expect(room_chunks(5584 * M, (512 + 3018 + 1874) * M, 288 * M, 4, 64), 1, "the budget in full: one chunk a pass");
    expect(room_chunks(5584 * M, (512 + 1476 + 1874) * M, 288 * M, 9, 64), 6, "more chunks than the room holds: the streams that fit");
    expect(room_chunks(5584 * M, (512 + 1476 + 1874) * M, 288 * M, 9, 3), 3, "at most `most` chunks");
    expect(room_chunks(100 * M, 200 * M, 288 * M, 4, 64), 1, "less free than held: one chunk");
    expect(room_chunks(287 * M, 0, 288 * M, 4, 64), 1, "a stream short of a second chunk");
    expect(room_chunks(288 * M, 0, 288 * M, 4, 64), 2, "exactly one more stream");
    expect(room_chunks(5584 * M, 0, 288 * M, 0, 64), 1, "no chunk count: one");
    // the staging is one block: a loan and the memory beside it that hold it only together do not fit it (MiB, a floor of 512)
    expect_mib(staging_need(3900, 3950, 2300, 512, 3500), 1650 + 3500, "2.2 GiB lent, 1.6 GiB beside: the loan grows to the staging");
    expect_mib(staging_need(3900, 1650, 0, 512, 3500), 1650 + 3500, "nothing lent yet: the first lend holds the staging");
    expect_mib(staging_need(3900, 5200, 3550, 512, 3500), 5150, "the loan holds the staging: what is there (5200) is enough");
    expect_mib(staging_need(3900, 4000, 0, 512, 3500), 3900, "no loan: free memory holds the staging");
    expect_mib(staging_need(3900, 4100, 1000, 512, 3500), 3900, "the memory beside a small loan holds the staging with the floor's");
    expect_mib(staging_need(7000, 1650, 0, 512, 3500), 7000, "wide buffers ask for more than the staging");
    expect_mib(staging_need(600, 700, 0, 512, 0), 600, "no expert off the card, no staging");
    // a prompt fits when the sum holds the need and one of the two blocks the staging, and only then
    for (uint64_t need = 500; need <= 9000; need += 170)
        for (uint64_t avail = 0; avail <= 9000; avail += 230)
            for (uint64_t loan = 0; loan <= avail; loan += 190)
                for (uint64_t staging = 0; staging <= need; staging += 410) {
                    const bool fits = avail >= staging_need(need, avail, loan, 512, staging);
                    if (fits != (avail >= need && (loan >= staging || avail - loan + 512 >= staging))) {
                        std::printf("FAIL: need %llu, avail %llu, loan %llu, staging %llu: fits %d\n", (unsigned long long) need,
                                    (unsigned long long) avail, (unsigned long long) loan, (unsigned long long) staging, (int) fits);
                        ++failures;
                    }
                }
    // prompt_need with direct peer staging: subtracts shared-layout savings and skips VMM-block expansion when free VRAM
    // above the floor holds staging, while keeping the single-block fallback when free VRAM above the floor does not.
    expect_mib(prompt_need(5103, 2037, 0, 2340, 2372, 6945, 0, 512, true), 5406, "15K direct staging fits with 0 lent");
    expect_mib(prompt_need(5103, 2037, 0, 2340, 2372, 6945, 0, 512, false), 7443, "15K non-direct keeps unshared budget");
    expect_mib(prompt_need(5103, 2037, 1152, 2340, 2372, 6945, 0, 512, true), 6558, "48K direct staging fits with 0 lent");
    expect_mib(prompt_need(5103, 2037, 1224, 2340, 2372, 6945, 0, 512, true), 6630, "100K direct staging fits with 0 lent");
    expect_mib(prompt_need(1000, 2000, 0, 2340, 2372, 6945, 0, 512, true), 2340, "savings > own clamps to zero");
    expect_mib(prompt_need(5103, 4000, 0, 2340, 2372, 3500, 1500, 512, true), 2000 + 2372,
               "direct staging tight VRAM: beside 2000 < 2372 triggers VMM-loan block fallback");
    expect_mib(prompt_need(5103, 4000, 0, 2340, 2372, 3872, 1500, 512, true), 3443,
               "direct staging beside == stage_room keeps base need without forcing loan growth");
    expect_mib(prompt_need(5103, 2037, 0, 2340, 2372, 4000, 2000, 512, true), 5406,
               "direct staging base > beside + stage_room keeps base need");
    expect_mib(prompt_need(5103, 2037, 0, 2340, 2372, 4000, 2000, 512, false), 7443,
               "non-direct beside + floor 2512 >= 2372 keeps base unshared need");
    expect_mib(prompt_need(5103, 2037, 0, 0, 0, 2000, 0, 512, true), 3066, "all experts on card: no staging");
    // protect_loan: direct staging requires outside VRAM to cover need_outside when loan <= savings.
    const auto expect_bool = [&](bool got, bool want, const char* what) {
        if (got != want) {
            std::printf("FAIL: %s: %d, expected %d\n", what, (int) got, (int) want);
            ++failures;
        }
    };
    expect_bool(protect_loan(0, 2037, 7457, 7000, true), false, "no loan: nothing to protect");
    expect_bool(protect_loan(2037, 2037, 7000, 7000, true), true, "direct loan == savings and outside fits");
    expect_bool(protect_loan(1000, 2037, 6999, 7000, true), false, "direct loan <= savings but outside short by 1");
    expect_bool(protect_loan(1000, 2037, 6000, 7000, false), true, "non-direct loan <= savings ignores outside check");
    expect_bool(protect_loan(2038, 2037, 9000, 7000, true), false, "loan > savings never protected");
    // Exhaustive invariant across 0..100K-style ranges, external-loan (direct=false), and low-VRAM boundaries.
    for (uint64_t own = 0; own <= 6000; own += 1000)
        for (uint64_t sav = 0; sav <= 3000; sav += 1000)
            for (uint64_t extra = 0; extra <= 1400; extra += 700)
                for (uint64_t staging = 0; staging <= 2400; staging += 1200)
                    for (uint64_t avail = 0; avail <= 7000; avail += 1000)
                        for (uint64_t loan = 0; loan <= avail; loan += 1000) {
                            const uint64_t stage_room = staging > 0 ? staging + 32 : 0;
                            const uint64_t got = prompt_need(own, sav, extra, staging, stage_room, avail, loan, 512, true);
                            const uint64_t base = (own > sav ? own - sav : 0) + extra + staging;
                            const bool fits = avail >= got;
                            const bool want_fits = avail >= base && (loan >= stage_room || avail - loan >= stage_room);
                            if (fits != want_fits) {
                                std::printf("FAIL: direct invariant own=%llu sav=%llu extra=%llu st=%llu av=%llu ln=%llu\n",
                                            (unsigned long long) own, (unsigned long long) sav, (unsigned long long) extra,
                                            (unsigned long long) staging, (unsigned long long) avail, (unsigned long long) loan);
                                ++failures;
                            }
                        }
    // demand-staged medium-prompt dispatch cutoffs (128/129, 320/321, 1024/1025) and unaffected peer/TP2/resident routes
    const bool solo_demand = prompt_demand_available(false, true, false);
    const bool peer_demand = prompt_demand_available(false, true, true);
    const bool tp2_demand = prompt_demand_available(true, false, false);
    const bool no_tier_demand = prompt_demand_available(false, false, false);
    expect(solo_demand, 1, "single-card tier enables demand staging");
    expect(peer_demand, 0, "peer cards disable demand staging");
    expect(tp2_demand, 0, "TP2 disables demand staging");
    expect(no_tier_demand, 0, "missing tier disables demand staging");
    // Session::chunk_from(): rows <= cutoff stay on decode windows (stable across single-card placement changes)
    expect(prompt_chunk_from(false, true, solo_demand, W), 128, "single-card experts-off cutoff");
    expect(prompt_chunk_from(false, false, solo_demand, W), 128, "single-card all-on-card keeps stable 128 cutoff");
    expect(prompt_chunk_from(false, true, peer_demand, W), 320, "peer experts-off keeps 320 cutoff");
    expect(prompt_chunk_from(false, false, peer_demand, W), 320, "peer all-on-card keeps stable 320 cutoff");
    expect(prompt_chunk_from(true, true, tp2_demand, W), 320, "TP2 experts-off keeps 320 cutoff");
    expect(prompt_chunk_from(true, false, tp2_demand, W), 32, "TP2 all-on-card keeps 2*kRows cutoff");
    expect(128 <= prompt_chunk_from(false, true, solo_demand, W), 1, "solo 128 stays in decode windows");
    expect(129 <= prompt_chunk_from(false, true, solo_demand, W), 0, "solo 129 enters demand prompt path");
    expect(320 <= prompt_chunk_from(false, true, peer_demand, W), 1, "peer 320 stays in decode windows");
    expect(321 <= prompt_chunk_from(false, true, peer_demand, W), 0, "peer 321 enters pipelined prompt path");
    expect(320 <= prompt_chunk_from(true, true, tp2_demand, W), 1, "TP2 320 stays in decode windows");
    expect(321 <= prompt_chunk_from(true, true, tp2_demand, W), 0, "TP2 321 enters pipelined prompt path");
    expect(prompt_use_demand(129, solo_demand), 1, "solo 129 uses demand staging");
    expect(prompt_use_demand(320, solo_demand), 1, "solo 320 uses demand staging");
    expect(prompt_use_demand(321, solo_demand), 1, "solo 321 uses demand staging");
    expect(prompt_use_demand(1024, solo_demand), 1, "solo 1024 uses demand staging");
    expect(prompt_use_demand(1025, solo_demand), 0, "solo 1025 switches to pipelined staging");
    expect(prompt_use_demand(321, peer_demand), 0, "peer 321 stays pipelined");
    expect(prompt_use_demand(1024, peer_demand), 0, "peer 1024 stays pipelined");
    // Reused PromptPath transitions across 128/129, 320/321, and 1024/1025
    constexpr int kMin = 512;
    {
        const PromptBeginPlan p = plan_prompt_begin(false, false, 0, R, 129, kMin, R, solo_demand);
        expect(p.want, 512, "fresh 129 allocates 512-row demand buffers");
        expect(p.want_demand, 1, "fresh 129 enables demand");
        expect(p.reuse, 0, "fresh 129 does not reuse");
    }
    {
        const PromptBeginPlan p320 = plan_prompt_begin(true, true, 512, R, 320, kMin, R, solo_demand);
        expect(p320.reuse, 1, "open 512 demand reuses for 320");
        const PromptBeginPlan p321 = plan_prompt_begin(true, true, 512, R, 321, kMin, R, solo_demand);
        expect(p321.reuse, 1, "open 512 demand reuses for 321");
    }
    {
        const PromptBeginPlan p1024 = plan_prompt_begin(true, true, 512, R, 1024, kMin, R, solo_demand);
        expect(p1024.reuse, 0, "open 512 demand widens for 1024");
        expect(p1024.want, 1024, "1024 opens 1024-row demand buffers");
        expect(p1024.want_demand, 1, "1024 stays demand");
        expect(p1024.reset_fit, 0, "1024 does not reset fit");
    }
    {
        // Crossing 1024 -> 1025 on a reused demand PromptPath (even if fit had shrunk to 512) must re-open pipelined and reset fit.
        const PromptBeginPlan p1025 = plan_prompt_begin(true, true, 1024, 512, 1025, kMin, R, solo_demand);
        expect(p1025.reuse, 0, "1024->1025 re-opens out of demand mode");
        expect(p1025.want_demand, 0, "1024->1025 switches to pipelined");
        expect(p1025.reset_fit, 1, "1024->1025 resets fit to kMaxChunk");
        expect(p1025.want, 1536, "1025 rounds to 1536 pipelined rows");
    }
    {
        // Already-open pipelined buffers stay open for shorter subsequent chunks (<= 1024) without re-allocating.
        const PromptBeginPlan p_tail = plan_prompt_begin(true, false, R, R, 1024, kMin, R, solo_demand);
        expect(p_tail.reuse, 1, "open pipelined reuses for 1024 tail");
        const PromptBeginPlan p_med = plan_prompt_begin(true, false, R, R, 321, kMin, R, solo_demand);
        expect(p_med.reuse, 1, "open pipelined reuses for 321 tail");
    }
    if (failures == 0) std::printf("mistral5_pass_plan_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
