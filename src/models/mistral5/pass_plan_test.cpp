// src/models/mistral5/pass_plan_test.cpp - the chunks of a prompt pass: a pass handed more rows than its slots hold takes as many
// chunks as it has slots (the rest is the next pass's), the short last chunk takes the stream made for it only when it fits that
// stream, and a window-sized last chunk is left to the window kernels; the slots are those the room beside the buffers holds.
#include "models/mistral5/pass_plan.hpp"

#include <cstdio>

namespace {
using basalt::models::mistral5::kPromptChunkFromOffCard;
using basalt::models::mistral5::kPromptChunkFromPeer;
using basalt::models::mistral5::pass_chunks;
using basalt::models::mistral5::prompt_chunk_from;
using basalt::models::mistral5::room_chunks;
using basalt::models::mistral5::staging_need;

int failures = 0;
void expect(int got, int want, const char* what) {
    if (got != want) {
        std::printf("FAIL: %s: %d chunks, expected %d\n", what, got, want);
        ++failures;
    }
}

void expect_true(bool got, const char* what) {
    if (!got) {
        std::printf("FAIL: %s\n", what);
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
}  // namespace

int main() {
    // a read runs in chunks above 1,024 rows with experts off the card on a peer placement while the expert tier is not frozen
    // (the tier may fetch and promote the experts the window path relies on), above 320 rows with experts off the card on one
    // card, in tensor mode or with --diag-tier-frozen (the frozen tier does not fetch or promote), else above two decode
    // windows (all experts on the card)
    expect(kPromptChunkFromPeer, 1024, "peer off-card unfrozen chunk threshold");
    expect(kPromptChunkFromOffCard, 320, "single-card off-card chunk threshold");
    expect(prompt_chunk_from(true, true, false, W), 1024, "peer off-card unfrozen: short reads stay on decode windows");
    expect(prompt_chunk_from(true, true, false, 31), 1024, "peer off-card unfrozen: threshold does not follow the window size");
    expect(prompt_chunk_from(true, true, true, W), 320, "peer off-card frozen: keeps the 320-row cutoff");
    expect(prompt_chunk_from(true, true, true, 31), 320, "peer off-card frozen: threshold does not follow the window size");
    expect(prompt_chunk_from(true, false, false, W), 320, "single-card off-card unfrozen: keeps the 320-row cutoff");
    expect(prompt_chunk_from(true, false, false, 31), 320, "single-card off-card unfrozen: threshold does not follow the window size");
    expect(prompt_chunk_from(true, false, true, W), 320, "single-card off-card frozen: keeps the 320-row cutoff");
    expect(prompt_chunk_from(true, false, true, 31), 320, "single-card off-card frozen: threshold does not follow the window size");
    expect(prompt_chunk_from(false, false, false, W), 2 * W, "on-card unfrozen: threshold is two windows");
    expect(prompt_chunk_from(false, false, false, 31), 62, "on-card unfrozen: threshold follows the window size");
    expect(prompt_chunk_from(false, false, true, W), 2 * W, "on-card frozen: threshold is two windows");
    expect(prompt_chunk_from(false, false, true, 31), 62, "on-card frozen: threshold follows the window size");
    expect(prompt_chunk_from(false, true, false, W), 2 * W, "on-card with a peer tier: threshold is still two windows");
    expect(prompt_chunk_from(false, true, true, W), 2 * W, "on-card with a peer tier, frozen: threshold is still two windows");
    // dispatch boundary: rows <= cutoff stay on decode windows, rows > cutoff run as chunks
    for (int window : {W, 31}) {
        const int peer = prompt_chunk_from(true, true, false, window);
        expect_true(1024 <= peer, "peer off-card unfrozen: 1,024 rows stay on decode windows");
        expect_true(1025 > peer, "peer off-card unfrozen: 1,025 rows run as a chunk");
        expect_true(1026 > peer, "peer off-card unfrozen: 1,026 rows run as a chunk");
        const int peer_frozen = prompt_chunk_from(true, true, true, window);
        expect_true(320 <= peer_frozen, "peer off-card frozen: 320 rows stay on decode windows");
        expect_true(321 > peer_frozen, "peer off-card frozen: 321 rows run as a chunk");
        expect_true(1024 > peer_frozen, "peer off-card frozen: 1,024 rows run as a chunk");
        expect_true(1025 > peer_frozen, "peer off-card frozen: 1,025 rows run as a chunk");
        expect_true(1026 > peer_frozen, "peer off-card frozen: 1,026 rows run as a chunk");
        for (bool frozen : {false, true}) {
            const int single = prompt_chunk_from(true, false, frozen, window);
            expect_true(320 <= single, "single-card off-card: 320 rows stay on decode windows");
            expect_true(321 > single, "single-card off-card: 321 rows run as a chunk");
            expect_true(1024 > single, "single-card off-card: 1,024 rows run as a chunk");
            expect_true(1025 > single, "single-card off-card: 1,025 rows run as a chunk");
            expect_true(1026 > single, "single-card off-card: 1,026 rows run as a chunk");
            const int on = prompt_chunk_from(false, false, frozen, window);
            expect(on, 2 * window, "on-card: cutoff is two windows");
            expect_true(2 * window <= on, "on-card: a two-window read stays on decode windows");
            expect_true(2 * window + 1 > on, "on-card: one row over two windows runs as a chunk");
            expect_true(1024 > on, "on-card: 1,024 rows run as a chunk");
            expect_true(1025 > on, "on-card: 1,025 rows run as a chunk");
            expect_true(1026 > on, "on-card: 1,026 rows run as a chunk");
        }
    }
    for (bool frozen : {false, true}) {
        expect_true(32 <= prompt_chunk_from(false, false, frozen, W), "on-card W=16: 32 rows stay on decode windows");
        expect_true(33 > prompt_chunk_from(false, false, frozen, W), "on-card W=16: 33 rows run as a chunk");
        expect_true(32 <= prompt_chunk_from(false, false, frozen, 31), "on-card W=31: 32 rows stay on decode windows");
        expect_true(62 <= prompt_chunk_from(false, false, frozen, 31), "on-card W=31: 62 rows stay on decode windows");
        expect_true(63 > prompt_chunk_from(false, false, frozen, 31), "on-card W=31: 63 rows run as a chunk");
    }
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
    if (failures == 0) std::printf("mistral5_pass_plan_test: all passed\n");
    return failures == 0 ? 0 : 1;
}
