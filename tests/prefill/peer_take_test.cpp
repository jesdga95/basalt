// tests/prefill/peer_take_test.cpp - the split of a layer's RAM experts between the main card and a second card (host only).
#include "basalt/prefill/moe_iq.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::prefill::iq::macs_per_sm_cycle;
using basalt::prefill::kMmqMacsPerSmCycle;
using basalt::prefill::main_kernel_rates;
using basalt::prefill::peer_plan;
using basalt::prefill::peer_take;
using basalt::prefill::share_rates;
using basalt::prefill::ShareRates;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                     \
        }                                                                 \
    } while (0)

int main() {
    const double blob = 8e6, in_row = 4608, out_row = 16384;
    // no rates: everything stays on the main card
    CHECK(peer_take(ShareRates{}, std::vector<int64_t>(100, 40), 0, 0, 0, blob, in_row, out_row) == 0);
    // equal links, products far faster than the bus, few rows: the bytes split about evenly
    {
        const ShareRates r{30e9, 30e9, 1e12, 1e12};
        const int k = peer_take(r, std::vector<int64_t>(300, 4), 0, 0, 0, blob, in_row, out_row);
        CHECK(k >= 140 && k <= 150);
    }
    // a link half as fast takes about a third
    {
        const ShareRates r{30e9, 15e9, 1e12, 1e12};
        const int k = peer_take(r, std::vector<int64_t>(300, 4), 0, 0, 0, blob, in_row, out_row);
        CHECK(k >= 95 && k <= 105);
    }
    // the second card's products bind: it takes what its rows allow, less than the bytes alone would give it
    {
        const ShareRates bus{30e9, 30e9, 1e12, 1e12}, slow{30e9, 30e9, 1e7, 2e5};
        const std::vector<int64_t> rows(300, 250);
        const int kb = peer_take(bus, rows, 0, 0, 0, blob, in_row, out_row);
        const int ks = peer_take(slow, rows, 0, 0, 0, blob, in_row, out_row);
        CHECK(ks < kb);
        CHECK(ks > 0);
    }
    // its own experts' rows already fill the second card: it takes no RAM expert
    {
        const ShareRates r{30e9, 30e9, 1e7, 1e6};
        CHECK(peer_take(r, std::vector<int64_t>(50, 10), 100, 0, 100000, blob, in_row, out_row) == 0);
    }
    // nothing to take
    CHECK(peer_take(ShareRates{30e9, 30e9, 1e12, 1e12}, {}, 10, 0, 10, blob, in_row, out_row) == 0);
    // full-duplex once-per-layer activation transfer lets the second card take at least as many RAM experts
    {
        const ShareRates r{60e9, 60e9, 2e6, 2e6};
        const std::vector<int64_t> rows(120, 320);
        const int k_half = peer_take(r, rows, 115 * 320, 0, 133 * 320, 18e6, 5760, 20480, 0.04, -1.0, -1.0);
        const int k_full = peer_take(r, rows, 115 * 320, 0, 133 * 320, 18e6, 5760, 20480, 0.04, -1.0, 16384.0 * 5760.0);
        CHECK(k_full > k_half);
        CHECK(k_full <= (int) rows.size());
    }
    // a recorded DeepSeek 4.1 layer (IQ1_S gate/up, IQ2_XXS down) behind a slow second link, with no head start: priced at
    // moe_iq's rate the main card keeps most of what it would hand over at MMQ's
    {
        const std::vector<int64_t> rows{
            70, 18, 112, 427, 1238, 8, 16, 687, 56, 5831, 5, 479, 45, 10, 5, 5, 198, 193, 142, 5, 9, 36,
            122, 9, 321, 22, 49, 1320, 7, 31, 240, 41, 22, 6, 83, 26, 182, 143, 316, 163, 108, 24, 13,
            53, 490, 33, 11, 8, 13, 15, 36, 33, 14, 222, 5, 83, 12, 853, 11, 7, 13, 39, 358, 18, 1373,
            694, 73, 551, 846, 66, 13, 92, 7102, 16, 5, 21, 6, 71, 103, 53, 811, 18, 27, 11, 21, 80, 47,
            6, 10, 9, 125, 2262, 956, 11, 5, 99, 9, 21, 417, 783, 6, 40, 29, 17, 8, 28, 125, 23, 692,
            115, 293, 35, 23, 17, 276, 184, 113, 321, 13, 475, 20, 1198, 17, 7, 13, 35, 209, 10, 7, 29,
            28, 171, 26, 16, 57, 11, 11, 320, 424, 76, 10, 353, 48, 22, 224, 10, 10, 7, 14, 407, 793,
            94, 21, 671, 18, 20, 55, 928, 592, 111, 23, 36, 38, 1451, 105, 18, 8, 25, 56, 73, 15, 14,
            36, 14, 65, 11, 9, 62, 54, 184, 11, 83, 361, 798, 93, 103, 172, 48, 931, 8};
        const ShareRates mmq = share_rates(63.008e9, 2.929e11, 7.876e9, 2.621e11, 5120, 2304);
        const auto take = [&](double macs, double blob_bytes, double out_cap = -1.0) {
            return peer_take(main_kernel_rates(mmq, macs), rows, 0, 0, 2150, blob_bytes, 5760, 20480, 0, -1.0, 8192.0 * 5760.0, out_cap,
                             0.0, /*add_return=*/true);
        };
        CHECK(take(kMmqMacsPerSmCycle, 7649280) == 9);
        CHECK(take(macs_per_sm_cycle(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS), 7649280) == 3);
        // Q2_K's rate is close enough to MMQ's that its larger experts keep their split; at twice MMQ's rate they
        // would lose it behind a link that is not the limit
        CHECK(take(kMmqMacsPerSmCycle, 11612160) == 9);
        CHECK(take(macs_per_sm_cycle(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K), 11612160) == 9);
        const ShareRates wider = share_rates(63.008e9, 2.929e11, 15.752e9, 2.621e11, 5120, 2304);
        const auto take_q2k = [&](double macs) {
            return peer_take(main_kernel_rates(wider, macs), rows, 0, 0, 2150, 11612160, 5760, 20480, 0, -1.0, 8192.0 * 5760.0, -1.0,
                             0.0, /*add_return=*/true);
        };
        CHECK(take_q2k(macs_per_sm_cycle(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K)) == 21);
        CHECK(take_q2k(2 * kMmqMacsPerSmCycle) == 9);
        // only the main card's products are repriced
        const ShareRates iq = main_kernel_rates(mmq, 2 * kMmqMacsPerSmCycle);
        CHECK(iq.rows0 == 2 * mmq.rows0 && iq.rows1 == mmq.rows1);
        CHECK(iq.link0 == mmq.link0 && iq.link1 == mmq.link1 && iq.sm_hz0 == mmq.sm_hz0);
        CHECK(main_kernel_rates(mmq, kMmqMacsPerSmCycle).rows0 == mmq.rows0);
    }
    // another layer of that prompt: with the rows' way back added to the experts' time on its link, the second card takes
    // fewer behind a slow link; behind a link as fast as the main card's, its products are the limit
    {
        const std::vector<int64_t> rows{
            258, 13, 188, 10, 77, 452, 7, 41, 1813, 56, 94, 364, 20, 6, 78, 1923, 1021, 108, 124, 28, 62,
            309, 2144, 32, 54, 54, 83, 20, 37, 96, 431, 11, 197, 1097, 15, 633, 28, 8, 206, 13, 191, 44,
            224, 1781, 165, 9, 63, 1691, 16, 992, 13, 403, 14, 106, 8, 314, 8, 9, 584, 48, 135, 743, 13,
            29, 9, 570, 296, 12, 85, 56, 723, 11, 53, 11, 809, 41, 7, 100, 49, 2924, 11, 1226, 55, 898,
            60, 45, 8, 116, 704, 11, 18, 1732, 210, 9, 78, 11, 1293, 22, 9, 174, 659, 36, 667, 12, 23, 13,
            90, 51, 21, 51, 1606, 12, 34, 43, 132, 264, 138, 55, 9, 7, 92, 10, 7, 8, 101, 16, 538, 171,
            23, 78, 13, 24, 55, 44, 156, 746, 12, 93, 24, 66, 35, 156, 1361, 1390, 1178, 100, 511, 14,
            382, 29, 14, 51, 473, 29, 10, 285, 36, 13, 8, 573, 19, 95, 11, 61, 8, 54, 12, 21, 92, 576, 8,
            94, 639, 55, 39, 25, 50, 11, 7, 131, 15};
        const double macs = macs_per_sm_cycle(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS);
        const auto take = [&](double link0, double link1, double out_cap, bool add_return = true) {
            const ShareRates r = main_kernel_rates(share_rates(link0, 2.929e11, link1, 2.621e11, 5120, 2304), macs);
            return peer_take(r, rows, 0, 0, 2021, 7649280, 5760, 20480, 0, -1.0, 8192.0 * 5760.0, out_cap,
                             0.0, add_return);
        };
        CHECK(take(63.008e9, 7.876e9, -1.0) == 8);
        CHECK(take(63.008e9, 7.876e9, -1.0, false) == 15);
        CHECK(take(63.008e9, 63.008e9, -1.0) == 43);
        // room for the row sums changes nothing while the second card returns no more rows than the layer has tokens
        CHECK(take(63.008e9, 7.876e9, 8192.0 * 20480.0) == 8);
    }
    // with `add_return` the row sums are priced only when they are fewer bytes than the rows
    {
        const ShareRates r{30e9, 10e9, 1e12, 2e6}, reversed{10e9, 30e9, 1e12, 2e6};
        const std::vector<int64_t> none;
        const double rows = 1000, act = 100 * in_row, t_prod = rows / 2e6, t_in = act / 30e9 + act / 10e9;
        const auto seconds = [&](const ShareRates& x, double cap) {
            return peer_plan(x, none, 0, 0, (int64_t) rows, blob, in_row, out_row, 0, -1.0, act, cap, 0.0, /*add_return=*/true)
                .best_seconds;
        };
        const double raw = t_in + std::max(t_prod, rows * out_row / 10e9);
        CHECK(std::abs(seconds(r, -1.0) - raw) < 1e-12);
        CHECK(seconds(r, 2 * rows * out_row) == seconds(r, -1.0));
        CHECK(seconds(r, rows * out_row) == seconds(r, -1.0));
        CHECK(std::abs(seconds(r, 0.5 * rows * out_row) - (t_in + t_prod + 0.5 * rows * out_row / 10e9)) < 1e-12);
        // the main card's link carries the rows too, so it can be the slower one
        CHECK(std::abs(seconds(reversed, -1.0) - raw) < 1e-12);
        // a cap equal to the rows' bytes: only `add_return` treats it as no reduction
        const std::vector<int64_t> four(4, 256);
        const double a = 2048 * in_row, cap = 2048 * out_row;
        CHECK(peer_take(reversed, four, 0, 0, 1536, blob, in_row, out_row, 0, -1.0, a, cap) == 1);
        CHECK(peer_take(reversed, four, 0, 0, 1536, blob, in_row, out_row, 0, -1.0, a, cap, 0.0, /*add_return=*/true) == 2);
    }
    // a mixed expert's rate lies between its formats' rates, nearer the gate/up format's
    {
        const double up = macs_per_sm_cycle(GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_S), down = macs_per_sm_cycle(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K);
        const double mixed = macs_per_sm_cycle(GGML_TYPE_IQ1_S, GGML_TYPE_Q2_K);
        CHECK(mixed < up && mixed > down);
        CHECK(mixed > macs_per_sm_cycle(GGML_TYPE_Q2_K, GGML_TYPE_IQ1_S));
    }
    if (g_fail == 0) std::printf("peer_take_test: ok\n");
    return g_fail ? 1 : 0;
}
