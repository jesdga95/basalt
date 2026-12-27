// src/models/mistral5/pass_plan_test.cpp - the chunks of a prompt pass: a pass handed more rows than its slots hold takes as many
// chunks as it has slots (the rest is the next pass's), the short last chunk takes the stream made for it only when it fits that
// stream, and a window-sized last chunk is left to the window kernels; the slots are those the room beside the buffers holds.
#include "models/mistral5/pass_plan.hpp"

#include <cstdio>
#include <vector>

namespace {
using basalt::models::mistral5::chunk_by_chunk;
using basalt::models::mistral5::grid_lead;
using basalt::models::mistral5::kv_pass_need;
using basalt::models::mistral5::kv_stage_bytes;
using basalt::models::mistral5::kv_stage_serves;
using basalt::models::mistral5::pass_chunks;
using basalt::models::mistral5::pass_serves;
using basalt::models::mistral5::prompt_chunk_from;
using basalt::models::mistral5::prompt_need;
using basalt::models::mistral5::prompt_peer_resident;
using basalt::models::mistral5::prompt_room_shortfall;
using basalt::models::mistral5::protect_loan;
using basalt::models::mistral5::room_after;
using basalt::models::mistral5::room_chunks;
using basalt::models::mistral5::rows_to_come;
using basalt::models::mistral5::stage_assign_slot;
using basalt::models::mistral5::stage_slot_pos;
using basalt::models::mistral5::StageSlot;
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
    // where a read runs as chunks: 320 rows, two windows on a resident tensor pair, 1,024 rows beside a peer that holds enough
    expect(prompt_chunk_from(false, false, W), 320, "one card, or a peer that holds little");
    expect(prompt_chunk_from(true, false, W), 2 * W, "a resident tensor pair");
    expect(prompt_chunk_from(false, true, W), 1024, "a peer placement with most experts on the cards");
    // 14,336 experts, 512 a layer
    expect(prompt_peer_resident(10752, 14336, 128, 512), true, "75% on the cards, 25% of a layer on the peers");
    expect(prompt_peer_resident(10751, 14336, 128, 512), false, "one expert short on the cards");
    expect(prompt_peer_resident(10752, 14336, 127, 512), false, "one home short on the peers");
    expect(prompt_peer_resident(14336, 14336, 0, 512), false, "every expert on the main card");
    expect(prompt_peer_resident(0, 0, 0, 0), false, "no experts");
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
    // a read's chunks go one by one, each a routed read when that pays, only where no pass could share the staging among them
    const auto alone = [](int rows, int chunk, int held, int asked) { return chunk_by_chunk(rows, chunk, held, pass_serves(rows, chunk, held, asked, 0, false)); };
    expect(alone(5000, R, 3, 3), 1, "a short read in a pass's buffers");
    expect(alone(3 * R, R, 1, 1), 0, "a long read after the 16,084 rows up to the grid line: opened for one chunk, a pass of three is due");
    expect(alone(3 * R, R, 1, 3), 1, "a long read, but there was room for one chunk only");
    expect(alone(3 * R, R, 3, 3), 0, "a long read in a pass's buffers");
    expect(alone(R, 8192, 1, 2), 1, "a chunk in halves for want of room");
    expect(alone(R, 8192, 2, 2), 0, "both halves in one pass");
    expect(chunk_by_chunk(3 * R, R, 1, false), 0, "a routed read's buffers never serve a longer read");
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
    // the rest of a call is judged by its own rows
    expect(rows_to_come(2 * R + 5000, 0, 3 * R), 2 * R + 5000, "a call's first pass: all it brings");
    expect(rows_to_come(2 * R + 5000, 2 * R, 3 * R), 5000, "after two chunks: the 5,000 rows left");
    expect(rows_to_come(7 * (int64_t) R, 0, 3 * R), 3 * R, "more than a pass takes: a pass");
    expect(rows_to_come(7 * (int64_t) R, 6 * R, 3 * R), R, "the last chunk of seven");
    expect(rows_to_come(2 * R, 2 * R + 200, 3 * R), 0, "the window tail brings no chunk");
    expect(chunk_by_chunk(rows_to_come(2 * R + 5000, 2 * R, 3 * R), R, 2, true), 1, "that rest may be a routed read in buffers for two chunks");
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
    // prompt_room_shortfall: checks total room + contiguous single-block staging after deducting KV growth (MiB).
    expect_mib(prompt_room_shortfall(1500, 1800, 32, 3000, 512, 0, 0, 0, true, 300), 0,
               "shared layout avoids needless parking for direct staging");
    expect_mib(prompt_room_shortfall(1500, 1800, 32, 1800, 512, 0, 1500, 0, true, 300), 32,
               "direct staging cannot count the floor as contiguous room");
    expect_mib(prompt_room_shortfall(1500, 1800, 32, 4000, 512, 0, 0, 0), 0, "ample free room fits chunk and staging");
    expect_mib(prompt_room_shortfall(1500, 3500, 32, 2000, 512, 0, 3000, 0), 532,
               "total fits across free+arena, but neither single block fits contiguous staging");
    expect_mib(prompt_room_shortfall(1500, 3500, 32, 2000, 512, 1100, 3000, 0), 0,
               "dropping ext slots expands contiguous free room past staging");
    expect_mib(prompt_room_shortfall(1500, 1000, 32, 3000, 512, 0, 0, 2000), 1500,
               "homes-on-card: KV growth eats free room below own + staging");
    expect_mib(prompt_room_shortfall(1500, 3500, 32, 1000, 512, 0, 4000, 2500), 2500,
               "copies-only: KV growth consumes free room and shrinks arena below prompt need");
    expect_mib(prompt_room_shortfall(1500, 1000, 32, 500, 512, 200, 300, 1800), 2500,
               "KV growth exceeds all buckets");
    expect_mib(prompt_room_shortfall(1500, 0, 32, 1500, 512, 0, 0, 0), 0, "no staging needed: no stage_room charged");
    // Exhaustive equivalence: shortfall == 0 iff post-growth total fits AND (staging == 0 or one contiguous block holds it).
    for (uint64_t own = 400; own <= 2000; own += 400)
        for (uint64_t stg = 0; stg <= 2400; stg += 600)
            for (uint64_t fr = 0; fr <= 3200; fr += 800)
                for (uint64_t ext = 0; ext <= 1200; ext += 600)
                    for (uint64_t ar = 0; ar <= 3200; ar += 800)
                        for (uint64_t kv = 0; kv <= 2400; kv += 800) {
                            const uint64_t got = prompt_room_shortfall(own, stg, 32, fr, 512, ext, ar, kv);
                            uint64_t f = fr, e = ext, a = ar, r = kv;
                            auto sub = [&](uint64_t& b) { const uint64_t u = std::min(b, r); b -= u; r -= u; };
                            sub(f); sub(e); sub(a);
                            const bool ok = r == 0 && (f + e + a >= own + stg) &&
                                            (stg == 0 || f + e + 512 >= stg + 32 || a >= stg + 32);
                            if ((got == 0) != ok) {
                                std::printf("FAIL: shortfall(%llu,%llu,%llu,%llu,%llu,%llu)=%llu expected ok=%d\n",
                                            (unsigned long long) own, (unsigned long long) stg, (unsigned long long) fr,
                                            (unsigned long long) ext, (unsigned long long) ar, (unsigned long long) kv,
                                            (unsigned long long) got, (int) ok);
                                ++failures;
                            }
                        }
    // Host-KV prompt staging: absolute sizing (528 B/row FP8/INT8), anti-thrash coverage, split staging indexing,
    // and direct-peer slot placement.
    constexpr size_t kRowB = 528;
    constexpr int64_t kCtx = 1048576;
    expect_mib(kv_stage_bytes(0, kCtx, kRowB), 0, "nonpositive extent requests zero bytes");
    expect_mib(kv_stage_bytes(-16, kCtx, kRowB), 0, "negative extent requests zero bytes");
    expect_mib(kv_stage_bytes(250000, kCtx, kRowB), 132000000ull, "250K absolute staging bytes");
    expect_mib(kv_stage_bytes(500000 + 512, kCtx, kRowB), 264270336ull, "500K + 512 tiny append");
    expect_mib(kv_stage_bytes(1000000 + 2048, kCtx, kRowB), 529081344ull, "1M + 2048 tiny append");
    expect_mib(kv_stage_bytes(kCtx + 8192, kCtx, kRowB), 553648128ull, "clamps to context");
    expect_mib(kv_stage_bytes(kCtx, kCtx, SIZE_MAX / 4), 0, "overflow returns zero");
    // Coverage, executable-pass sizing, and anti-thrash rules (including text-before-image and narrow passes).
    expect_mib((uint64_t) kv_pass_need(196608 + 1024, 1024, 1024, 1, 0, 64, 320, false, false), 197632,
               "text span before image preserves exact pass end");
    expect_mib((uint64_t) kv_pass_need(16384 + 49152, 49152, 16384, 1, 0, 64, 320, false, false), 32768,
               "3-chunk request narrowed to 1-chunk pass trims need to 1 chunk");
    expect_mib((uint64_t) kv_pass_need(16384 + 49152, 49152, 16384, 3, 0, 64, 320, true, false), 32768,
               "routed pass trims need to single chunk");
    expect_mib((uint64_t) kv_pass_need(212992 + 20480, 20480, 16384, 1, 4096, 64, 320, false, false), 233472,
               "riding tail stays included in pass need");
    expect_mib((uint64_t) kv_pass_need(50000, 1000, 1024, 2, 0, 64, 320, false, true), 50000,
               "grouped image call keeps exact group end");
    expect_bool(kv_stage_serves(197632, 212992, 0), true, "existing image-headroom stage covers following text span");
    expect_bool(kv_stage_serves(197632, 197632, 1000000), true, "fallback pass stage covers current span");
    expect_bool(kv_stage_serves(214016, 197632, 1000000), false, "next pass below failed whole-read target retries");
    expect_bool(kv_stage_serves(250000, 250000, 0), true, "covered extent served");
    expect_bool(kv_stage_serves(250001, 250000, 0), false, "uncovered extent reopens when no prior miss");
    expect_bool(kv_stage_serves(17384, 17384, 0), true, "image + text within headroom served without reopen");
    expect_bool(kv_stage_serves(520000, 250000, 520000), true, "equal prior miss suppresses thrash");
    expect_bool(kv_stage_serves(600000, 250000, 520000), true, "larger than prior miss suppresses thrash");
    expect_bool(kv_stage_serves(300000, 250000, 520000), false, "smaller uncovered request retries");
    expect_bool(kv_stage_serves(100000, 0, 200000), false, "smaller than failed min retries");
    expect_bool(kv_stage_serves(200000, 0, 200000), true, "equal to failed min suppresses thrash");
    // stage_slot_pos: base and extension buffers stay strictly disjoint and in-bounds across both banks.
    constexpr size_t kSlotB = 1024;
    for (int base_n : {10, 0}) {
        const int ext_n = base_n > 0 ? 4 : 6;
        const int total_n = base_n + ext_n;
        std::vector<int> seen_base(2 * (size_t) std::max(base_n, 1), 0), seen_ext(2 * (size_t) ext_n, 0);
        for (int b = 0; b < 2; ++b) {
            for (int k = 0; k < total_n; ++k) {
                const StageSlot s = stage_slot_pos(b, k, base_n, ext_n, kSlotB);
                expect_bool(s.ext, k >= base_n, "base vs ext buffer selection");
                const size_t idx = s.offset / kSlotB;
                expect_bool(s.offset % kSlotB == 0, true, "slot aligned to slot_bytes");
                if (!s.ext) {
                    expect_bool(idx < (size_t) (2 * base_n) && seen_base[idx] == 0, true, "unique in-bounds base slot");
                    seen_base[idx] = 1;
                } else {
                    expect_bool(idx < (size_t) (2 * ext_n) && seen_ext[idx] == 0, true, "unique in-bounds ext slot");
                    seen_ext[idx] = 1;
                }
            }
        }
    }
    // stage_assign_slot: direct peer staging keeps every peer expert in base (< base_n) while overflowing host experts
    // into ext first; later-bank displaced saves pack from the back without colliding with front slots.
    {
        const int base_n = 8, ext_n = 5, total_n = base_n + ext_n;
        // Mix of 6 peer experts (host=false) and 7 host experts (host=true) in interleaved order.
        int front = 0, back = total_n;
        std::vector<int> used((size_t) total_n, 0);
        for (int i = 0; i < total_n; ++i) {
            const bool is_host = (i % 2 == 0);   // 7 host, 6 peer
            const int slot = stage_assign_slot(false, false, true, is_host, base_n, front, back);
            expect_bool(slot >= 0 && slot < total_n && used[(size_t) slot] == 0, true, "direct-peer slot unique");
            used[(size_t) slot] = 1;
            if (!is_host) expect_bool(slot < base_n, true, "peer expert stays in cudaMalloc base staging");
        }
        expect_bool(front == back, true, "direct-peer assignment fills exact slot count");
        // Displaced saves on layer >= banks go to the back, normal experts to the front, no collisions.
        front = 0, back = total_n;
        std::fill(used.begin(), used.end(), 0);
        for (int i = 0; i < total_n; ++i) {
            const bool save = (i % 3 == 0);
            const int slot = stage_assign_slot(save, true, false, true, base_n, front, back);
            expect_bool(slot >= 0 && slot < total_n && used[(size_t) slot] == 0, true, "saved-back slot unique");
            used[(size_t) slot] = 1;
        }
        expect_bool(front == back, true, "saved-back assignment fills exact slot count");
    }
    if (failures == 0) std::printf("mistral5_pass_plan_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
