// src/models/mistral5/prompt_pass_test.cpp - adjacent prompt pieces can share staging.
#include "models/mistral5/prompt_pass.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_cpu_plan.hpp"

#include "models/mistral5/prompt_refill.hpp"

#include <cstdio>

using namespace basalt::models::mistral5;

namespace {

constexpr int piece = 16384, half = piece / 2;

// A peer window tail can follow one or several complete pieces, or be the entire remaining read.
static_assert(prompt_bulk_rows(1024, piece, kPromptChunkFromPeer) == 1024);
static_assert(prompt_bulk_rows(piece + 1024, piece, kPromptChunkFromPeer) == piece);
static_assert(prompt_bulk_rows(2 * piece + 1024, piece, kPromptChunkFromPeer) == 2 * piece);
static_assert(prompt_bulk_rows(piece + 1025, piece, kPromptChunkFromPeer) == piece + 1025);
static_assert(prompt_bulk_rows(piece + 321, piece, kPromptChunkFrom) == piece + 321);
static_assert(prompt_lookahead(piece + 81, piece, true) == piece + 81);

// A peer pass or long RAM read still uses both banks when available, but never queues
// layer one ahead of the first expert products. An external loan leaves only one bank.
constexpr bool check_transfers() {
    for (int banks : {1, 2}) {
        for (int rows : {0, 10240, 10241, 14855, 14856, 16384}) {
            const auto peer = prompt_transfers(banks, true, rows);
            if (peer.ahead != 1 || !peer.at_router) return false;
            const auto ram = prompt_transfers(banks, false, rows);
            if (rows > 10240) {
                if (ram.ahead != 1 || !ram.at_router) return false;
            } else if (ram.ahead != banks || ram.at_router) return false;
        }
    }
    return true;
}
static_assert(check_transfers());

constexpr PromptPass plan(int remaining, int capacity = 5, int width = half, bool alone = true) {
    return prompt_pass(prompt_lookahead(remaining, piece, alone), piece, width, capacity);
}

// A short stream can hold the end of a joined solo read, but not an intervening full chunk.
bool check_rides() {
    const auto take = [](int n, int width, int cap, bool joined, int ride, int available) {
        const int offered = prompt_pass_rows(n, piece, width, cap, joined, available ? ride : 0);
        return std::min(offered, width * pass_chunks(offered, width, cap, available, 16));
    };
    return take(piece + 321, piece, 1, false, 321, 512) == piece + 321 &&
           take(2 * piece + 4096, piece, 2, true, 4096, 4096) == 2 * piece + 4096 &&
           take(2 * piece + 321, half, 4, false, 321, 512) == 2 * piece + 321 &&
           take(4 * piece + 321, half, 8, true, 321, 512) == 4 * piece + 321 &&
           take(3 * piece + 321, piece, 2, true, 321, 512) == 2 * piece &&
           take(piece + 321, piece, 1, false, 321, 0) == piece &&
           take(piece + 513, piece, 1, false, 513, 512) == piece &&
           take(2 * piece, piece, 1, false, 321, 512) == piece &&
           take(piece + 16, piece, 1, false, 0, 512) == piece;
}

static_assert(prompt_capture(9530, 9545, 0, 9545, 8192, 3, 16).rows_in(1) == 1338);
static_assert(prompt_capture(8192, 8210, 0, 8210, 8192, 3, 16).rows_in(0) == 8192);
static_assert(prompt_capture(8193, 8210, 0, 8210, 8192, 3, 16).chunk < 0);
static_assert(prompt_capture(8150, 8210, 0, 8192, 8192, 3, 16).chunk < 0);
static_assert(prompt_capture(42100, 42128, 32768, 9360, 8192, 3, 16).rows_in(1) == 1140);
static_assert(prompt_capture(4050, 4096, 0, 4096, 4096, 17, 16).chunk < 0);

static_assert(prompt_windows(400, 0, true, true, false));
static_assert(!prompt_windows(401, 0, true, true, false));
static_assert(!prompt_windows(321, 0, false, true, false));
static_assert(!prompt_windows(321, 0, true, false, false));
static_assert(prompt_windows(321, 703, true, true, false));
static_assert(!prompt_windows(321, 704, true, true, false));

static_assert(prompt_windows(768, 256, true, true, true));
static_assert(!prompt_windows(769, 0, true, true, true));
static_assert(!prompt_windows(768, 257, true, true, true));
static_assert(!prompt_windows(600, 0, false, true, true));
static_assert(!prompt_windows(600, 0, true, false, true));

// The server holds back the last token for sampling.
static_assert(plan(16465 - 1).chunks == 2);
static_assert(plan(16466 - 1).rows == piece + 81 && plan(16466 - 1).chunks == 3);
static_assert(plan(16559 - 1).rows == piece + 174);
static_assert(plan(24577 - 1).rows == piece + half);
static_assert(plan(32407 - 1, 3).rows == 3 * half && plan(32407 - 1, 4).rows == 32406);
static_assert(plan(2 * piece + 80).rows == 2 * piece && plan(2 * piece + 80).chunks == 4);
static_assert(plan(2 * piece + 81, 4).rows == piece && plan(2 * piece + 81, 5).rows == 2 * piece + 81);
static_assert(plan(32980 - 1).chunks == 5 && plan(32980 - 1).rows == 32979);
static_assert(plan(56018 - 1, 4).rows == 2 * piece && plan(56018 - 1 - 2 * piece, 4).rows == piece + 6865);

// Apply the session's capacity and window limits to either planner.
int taken(int rows, int width, int capacity) {
    if (rows <= 320) return std::min(rows, 16);
    int n = std::min(capacity, (rows + width - 1) / width);
    if (n > 1 && rows - (n - 1) * width <= 16) --n;
    return std::min(rows, n * width);
}

// The previous planner could attach only the final half-piece to an existing pair.
int previous(int remaining, int width, int capacity, bool alone) {
    const bool tail = alone && width == half && remaining > piece + 80 && remaining <= piece + half;
    return taken(tail ? remaining : std::min(remaining, piece), width, capacity);
}

static_assert(plan(5 * half + 80, 6).rows == 2 * piece);
static_assert(plan(5 * half + 81, 5).rows == 2 * piece);
static_assert(plan(5 * half + 81, 6).rows == 5 * half + 81);
static_assert(plan(3 * piece, 6).rows == 3 * piece);
static_assert(plan(3 * piece + 1, 6).rows == 2 * piece);

static_assert(joined_pass(4 * piece, piece, half, 8).rows == 4 * piece);
static_assert(joined_pass(4 * piece, piece, half, 7).rows < 4 * piece);
static_assert(joined_pass(3 * piece + 321, piece, half, 7).rows == 3 * piece + 321);
static_assert(joined_pass(3 * piece + 320, piece, half, 7).rows <= 3 * piece);

bool refill_check() {
    struct Tier {
        struct Location { const void* dev; };
        uint8_t blob[4]{};
        bool pinned = true;
        bool closed_wanted(int) const { return false; }
        Location locate(int, int e) const { return {e < 4 ? nullptr : blob}; }
        const uint8_t* pinned_blob(int, int e) const { return pinned ? blob + e : nullptr; }
    } tier;
    PromptRefill r;
    if (r.plan(tier, 3) || r.count || !r.plan(tier, 5) || r.count != 4) return false;
    uint8_t first[4]{}, rest[6]{};
    for (int n = 0; n < 10; ++n) {
        auto* p = r.ptr(first, rest, 5, n / 5, n % 5, 1);
        if (p != (n < 4 ? first + n : rest + (n - 4))) return false;
    }
    tier.pinned = false;
    if (r.plan(tier, 5) || r.count) return false;
    return r.final_pass(half, half, half, half + 16, true, 0, 0, 16) &&
           !r.final_pass(half, half, half, half + 17, true, 0, 0, 16) &&
           !r.final_pass(half, half, half, half, false, 1, 0, 16);
}

// A three-buffer pass may regroup whole chunks. Keep all short tails unchanged.
bool check(int remaining, int width, int capacity, bool alone) {
    const PromptPass p = plan(remaining, capacity, width, alone);
    const int first = previous(remaining, width, capacity, alone);
    const int second = previous(remaining - first, width, capacity, alone);
    const int got = taken(p.rows, width, capacity);
    if (alone && width * 4 == piece && remaining >= 2 * piece)
        return got == (capacity >= 8 ? first + second : first);
    const bool eligible = alone && width == half && remaining > piece + half;
    if (eligible && capacity >= 6 && remaining > 5 * half + 80 && remaining <= 3 * piece) {
        const int third = previous(remaining - first - second, width, capacity, alone);
        return got == first + second + third && got == remaining;
    }
    if (eligible && capacity == 3 && (remaining % half == 0 || remaining % half > 320))
        return got == 3 * half;
    if (!eligible || capacity < 4) return got == first;
    const bool fits = first + second <= capacity * width;
    return got == (fits ? first + second : first);
}

// Keep live rows, the guard chunk and any bytes past the aligned end
// outside every temporary buffer.
constexpr int64_t chunk_bytes = 4096LL * (3 * 3072 + 2) * 4;
constexpr int64_t high = 1043037;
constexpr auto offset(int n, int64_t p, int64_t end = high, int64_t stride = 6544) {
    return prompt_tail_offset(4096, n, n * 4096, p, end, high, stride, chunk_bytes);
}
static_assert(offset(3, 36864) > 0 && offset(3, 36864) % 256 == 0);
static_assert(offset(3, 36864) + 3 * chunk_bytes <= high * 6544);
static_assert(offset(3, 966656) == 0 && offset(3, 966656 - 7 * 4096) > 0);
static_assert(!offset(3, 1) && !offset(3, -4096) && !offset(3, high));
static_assert(!offset(3, 0, 524287) && !offset(3, 0, high + 1));
static_assert(!offset(3, 0, high, 0) && !offset(3, 0, high, INT64_MAX));
static_assert(!offset(1, 0) && !offset(5, 0));
static_assert(!prompt_tail_offset(4096, 3, 12287, 0, high, high, 6544, chunk_bytes));
static_assert(!prompt_tail_offset(8192, 2, 16384, 0, high, high, 6544, chunk_bytes));
static_assert(!prompt_tail_offset(4096, 3, 12288, 0, high, high, 6544, chunk_bytes - 1));
static_assert(!prompt_tail_offset(4096, 3, 12288, 0, high, high, 6544, INT64_MAX));

bool check_tail() {
    for (const int stride : {1040, 5408, 6544, 10768})
        for (int cap = 2; cap <= 4; ++cap)
            for (int end = 524288; end <= high; end += 29) {
                for (int p = 0; p < end; p += cap * 4096) {
                    const auto off = offset(cap, p, end, stride);
                    const auto first = (int64_t) (p + (2 * cap + 1) * 4096) * stride;
                    const auto last = (int64_t) end * stride;
                    if (!off && (first + 255) / 256 * 256 + cap * chunk_bytes <= last) return false;
                    if (off && (off % 256 || off < first || off + cap * chunk_bytes > last)) return false;
                }
            }
    return true;
}

}  // namespace

int main() {
    if (!check_tail() || !refill_check() || !check_rides()) return 1;
    int32_t bounds[513];
    PromptSet late;
    late.set();
    for (int i = 0; i <= 512; ++i) bounds[i] = i;
    for (int workers : {0, 1, 2, 8, 15, 32, 128}) {
        const auto picked = prompt_cpu_plan(bounds, late, workers);
        const int expected = workers < 2 ? 0 : std::min(kHostRows, 8 * workers);
        if ((int) picked.count() != expected || picked[expected]) return 1;
    }
    // A larger group must stay on device. Omitting the host tiles preserves the following offsets.
    for (int i = 1; i <= 512; ++i) bounds[i] += 2;
    const auto small = prompt_cpu_plan(bounds, late, 4);
    if (small[0] || !small[1] || small.count() != 32) return 1;
    prompt_cpu_omit(small, bounds);
    if (bounds[1] != 3 || bounds[33] != 3 || bounds[512] != 482) return 1;
    for (const bool alone : {false, true})
        for (const int width : {512, 4096, 7168, half, piece})
            for (const int capacity : {1, 2, 3, 4, 5, 6, 7, 8, 32})
                for (int n = 1; n <= 4 * piece; ++n)
                    if (!check(n, width, capacity, alone)) {
                        std::printf("failed at %d rows, width %d, capacity %d, alone %d\n", n, width, capacity, (int) alone);
                        return 1;
                    }
    std::puts("Mistral 5 prompt pass checks passed");
    return 0;
}
