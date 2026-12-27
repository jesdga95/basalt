// tests/prefill/peer_take_test.cpp - the split of a layer's RAM experts between the main card and a second card (host only).
#include "basalt/prefill/moe_iq.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <cstdio>

using basalt::prefill::iq::macs_per_sm_cycle;
using basalt::prefill::kMmqMacsPerSmCycle;
using basalt::prefill::main_kernel_rates;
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
        const auto take = [&](double macs, double blob_bytes) {
            return peer_take(main_kernel_rates(mmq, macs), rows, 0, 0, 2150, blob_bytes, 5760, 20480, 0, -1.0, 8192.0 * 5760.0);
        };
        CHECK(take(kMmqMacsPerSmCycle, 7649280) == 13);
        CHECK(take(macs_per_sm_cycle(GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS), 7649280) == 3);
        // Q2_K runs no faster than its MMQ price allows for, so its larger experts keep their split
        CHECK(take(kMmqMacsPerSmCycle, 11612160) == 16);
        CHECK(take(macs_per_sm_cycle(GGML_TYPE_Q2_K, GGML_TYPE_Q2_K), 11612160) == 16);
        // only the main card's products are repriced
        const ShareRates iq = main_kernel_rates(mmq, 2 * kMmqMacsPerSmCycle);
        CHECK(iq.rows0 == 2 * mmq.rows0 && iq.rows1 == mmq.rows1);
        CHECK(iq.link0 == mmq.link0 && iq.link1 == mmq.link1 && iq.sm_hz0 == mmq.sm_hz0);
        CHECK(main_kernel_rates(mmq, kMmqMacsPerSmCycle).rows0 == mmq.rows0);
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
