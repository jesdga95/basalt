// tests/prefill/share_rates_test.cpp - the layer's share rates from two cards' rates and the geometry (host only).
#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

using basalt::prefill::kMmqMacsPerSmCycle;
using basalt::prefill::resolve_link;
using basalt::prefill::share_rates;
using basalt::prefill::peer_plan;
using basalt::prefill::peer_take;
using basalt::prefill::SharePlan;
using basalt::prefill::ShareRates;

static int g_fail = 0;
#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                    \
        }                                                                 \
    } while (0)

int main() {
    // links and the main card's clock pass through; rows come from the geometry and both cards' clocks
    const ShareRates r = share_rates(30e9, 4.0e11, 15e9, 1.5e11, 4096, 1024);
    CHECK(r.link0 == 30e9);
    CHECK(r.link1 == 15e9);
    CHECK(r.sm_hz0 == 4.0e11);
    CHECK(r.rows0 == 4.0e11 * kMmqMacsPerSmCycle / (3.0 * 4096 * 1024));
    CHECK(r.rows1 == 1.5e11 * kMmqMacsPerSmCycle / (3.0 * 4096 * 1024));
    // hand-computed pin: 3 * 4096 * 1024 = 12582912 MACs, rows = clock * 128 / macs
    CHECK(r.rows0 == 4069010.4166666665);
    CHECK(r.rows1 == 1525878.90625);
    // Either card can be the only one with a calibration. Keep the other card's estimate
    // and the main clock (used separately to price the work before routing).
    const ShareRates main_cal = share_rates(r.link0, r.sm_hz0, r.link1, 1.5e11, 4096, 1024, 2e6, 0);
    CHECK(main_cal.rows0 == 2e6 && main_cal.rows1 == r.rows1);
    CHECK(main_cal.sm_hz0 == r.sm_hz0);
    const ShareRates peer_cal = share_rates(r.link0, r.sm_hz0, r.link1, 1.5e11, 4096, 1024, 0, 3e6);
    CHECK(peer_cal.rows0 == r.rows0 && peer_cal.rows1 == 3e6);
    const ShareRates both = share_rates(r.link0, r.sm_hz0, r.link1, 1.5e11, 4096, 1024, 2e6, 3e6);
    CHECK(both.rows0 == main_cal.rows0 && both.rows1 == peer_cal.rows1);
    // a zero rate prices zero rows and keeps the zeros the current body leaves
    const ShareRates zero = share_rates(0.0, 0.0, 0.0, 0.0, 4096, 1024);
    CHECK(zero.link0 == 0.0 && zero.link1 == 0.0 && zero.rows0 == 0.0 && zero.rows1 == 0.0 && zero.sm_hz0 == 0.0);
    // a zero main clock keeps the links but prices no main-card rows
    const ShareRates slow = share_rates(30e9, 0.0, 15e9, 1.5e11, 4096, 1024);
    CHECK(slow.link0 == 30e9 && slow.link1 == 15e9 && slow.sm_hz0 == 0.0);
    CHECK(slow.rows0 == 0.0);
    CHECK(slow.rows1 == 1.5e11 * kMmqMacsPerSmCycle / (3.0 * 4096 * 1024));
    // peer_plan reports the same winning k as peer_take, for every rate the file exercises
    const std::vector<int64_t> ram_rows{10, 20, 30};
    const int64_t main_rows = 5, peer_rows = 7;
    const double main_bytes = 1e6, blob = 4e6, in_row = 1000, out_row = 2000;
    const int64_t all = 60;
    auto checks = [&](const ShareRates& rr) {
        const SharePlan p = peer_plan(rr, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row);
        CHECK(peer_take(rr, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row) == p.take);
        if (p.take > 0) {
            CHECK(p.take <= (int) ram_rows.size());
            CHECK(p.best_seconds > 0);
        }
    };
    checks(r);
    checks(zero);
    checks(slow);
    // peer_blob defaults to blob: no peer_blob argument is identical to an explicit one
    CHECK(peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row) ==
          peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, blob));
    // a zero price for the second card's expert bytes cannot make it less useful
    {
        const ShareRates free_r{30e9, 30e9, 1e12, 1e12};
        const std::vector<int64_t> free_rows{300, 4};
        const int k_default = peer_take(free_r, free_rows, 0, 0, 0, blob, in_row, out_row);
        const int k_free = peer_take(free_r, free_rows, 0, 0, 0, blob, in_row, out_row, 0, 0.0);
        CHECK(k_free >= k_default);
        const SharePlan p_default = peer_plan(free_r, free_rows, 0, 0, 0, blob, in_row, out_row);
        const SharePlan p_free = peer_plan(free_r, free_rows, 0, 0, 0, blob, in_row, out_row, 0, 0.0);
        CHECK(p_free.none_seconds < p_default.none_seconds);
    }

    // none_seconds is the k = N corner: t for taking every ram_row, computed by hand here
    {
        const double p_rows = peer_rows + all;
        const double m_rows = main_rows;
        const double m_bytes = main_bytes + p_rows * out_row;
        const double p_bytes = ram_rows.size() * blob + p_rows * (in_row + out_row);
        const double hand_none = std::max(std::max(m_bytes / r.link0, m_rows / r.rows0),
                                           std::max(p_bytes / r.link1, p_rows / r.rows1));
        const SharePlan p = peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row);
        CHECK(p.none_seconds == hand_none);

        // the same corner with the peer paying nothing for its own experts
        const double hand_free = std::max(std::max(m_bytes / r.link0, m_rows / r.rows0),
                                          std::max(p_rows * (in_row + out_row) / r.link1, p_rows / r.rows1));
        const SharePlan p_free = peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, 0.0);
        CHECK(p_free.none_seconds == hand_free);

        // once-per-layer activation transfer with full-duplex rx/tx on the second card
        const double act_bytes = 25.0 * in_row;
        const double in_b = std::min(act_bytes, p_rows * in_row);
        const double t_in = in_b / r.link0 + in_b / r.link1;
        const double p_bus = std::max((double) ram_rows.size() * blob, p_rows * out_row);
        const double hand_fd = std::max(std::max(m_bytes / r.link0, m_rows / r.rows0),
                                        t_in + std::max(p_bus / r.link1, p_rows / r.rows1));
        const SharePlan p_fd = peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes);
        CHECK(p_fd.none_seconds == hand_fd);
        CHECK(peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes) == p_fd.take);

        // `add_return`: the rows' way back is added to the experts' time on the second card's link
        const double p_sum = (double) ram_rows.size() * blob / r.link1 + p_rows * out_row / r.link1;
        const double hand_add = std::max(std::max(m_bytes / r.link0, m_rows / r.rows0), t_in + std::max(p_sum, p_rows / r.rows1));
        const SharePlan p_add = peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes,
                                          -1.0, 0.0, /*add_return=*/true);
        CHECK(p_add.none_seconds == hand_add);
        CHECK(p_add.none_seconds > p_fd.none_seconds);

        // peer-side reduction caps return bytes at out_cap_bytes and prices the serial return transfer
        const double out_cap = 25.0 * out_row;
        const double ret_cap = std::min(out_cap, p_rows * out_row);
        const double m_bytes_cap = main_bytes + ret_cap;
        const double t_ret = ret_cap / std::min(r.link0, r.link1);
        const double hand_cap = std::max(std::max(m_bytes_cap / r.link0, m_rows / r.rows0),
                                         t_in + std::max((double) ram_rows.size() * blob / r.link1, p_rows / r.rows1) + t_ret);
        const SharePlan p_cap =
            peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes, out_cap);
        CHECK(p_cap.none_seconds == hand_cap);
        CHECK(peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes, out_cap) ==
              p_cap.take);

        // peer_lead = 0 and negative values match the default; positive peer_lead discounts peer staging time
        const SharePlan p_cap0 =
            peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes, out_cap, 0.0);
        const SharePlan p_cap_neg =
            peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes, out_cap, -0.5);
        CHECK(p_cap0.take == p_cap.take && p_cap0.none_seconds == p_cap.none_seconds);
        CHECK(p_cap_neg.take == p_cap.take && p_cap_neg.none_seconds == p_cap.none_seconds);

        const double peer_lead = 0.5 * (double) ram_rows.size() * blob / r.link1;
        const double p_link_lead = std::max(0.0, (double) ram_rows.size() * blob / r.link1 - peer_lead);
        const double hand_lead = std::max(std::max(m_bytes_cap / r.link0, m_rows / r.rows0),
                                          t_in + std::max(p_link_lead, p_rows / r.rows1) + t_ret);
        const SharePlan p_lead =
            peer_plan(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes, out_cap, peer_lead);
        CHECK(p_lead.none_seconds == hand_lead);
        CHECK(p_lead.none_seconds < p_cap.none_seconds);
        CHECK(peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row, 0, -1.0, act_bytes, out_cap, peer_lead) ==
              p_lead.take);

        // when the second card is link-bound, pre-staging lead lets it take at least as many RAM experts
        const ShareRates link_bound{30e9, 30e9, 1e12, 1e12};
        const std::vector<int64_t> many_ram(16, 100);
        const int k_no_lead = peer_take(link_bound, many_ram, 100, 0, 0, blob, in_row, out_row, 0.0, -1.0, act_bytes, out_cap, 0.0);
        const int k_with_lead = peer_take(link_bound, many_ram, 100, 0, 0, blob, in_row, out_row, 0.0, -1.0, act_bytes, out_cap, 4.0 * blob / link_bound.link1);
        CHECK(k_with_lead > k_no_lead);
    }

    // A pre-staging head start can pay for the expert but never for returning the rows.
    // The main card alone takes 80/8 = 10 s. The peer pays 4/8 + 4/2 = 2.5 s for input,
    // up to 16/2 = 8 s for the expert, then 8/2 = 4 s for the unreduced return.
    {
        const ShareRates links{8, 2, 128, 128};
        const auto plan = [&](double ahead) {
            return peer_plan(links, {4}, 0, 0, 0, 80, 1, 2, 0, 16, 4, 8, ahead, /*add_return=*/true);
        };
        const SharePlan cold = plan(0), staged = plan(8), early = plan(16);
        CHECK(cold.take == 0 && cold.best_seconds == 10 && cold.none_seconds == 14.5);
        CHECK(staged.take == 1 && staged.best_seconds == 6.5);
        CHECK(early.take == staged.take && early.best_seconds == staged.best_seconds);
        // A 6 s head start pays for 6 of the 8 s: 2.5 + 2 + 4.
        CHECK(plan(6).best_seconds == 8.5);
        // On a 1 B/s main link the return lands at 8/1 = 8 s, after the 4 s on the peer link: 4/1 + 4/2 + 8 = 14.
        const SharePlan slow_main = peer_plan({1, 2, 128, 128}, {4}, 0, 0, 0, 80, 1, 2, 0, 16, 4, 8, 8, true);
        CHECK(slow_main.take == 1 && slow_main.best_seconds == 14);
    }

    // resolve_link: a driver-reported link wins; a missing one (integrated
    // card) falls back to the measured copy rate, in either ordinal order.
    CHECK(resolve_link(30e9, 63e9) == 30e9);
    CHECK(resolve_link(0.0, 63e9) == 63e9);
    CHECK(resolve_link(0.0, 0.0) == 0.0);
    // Both directions of a pair get both links resolved, whichever card is
    // integrated: reported[2] = driver rates, measured[2] = copy benches.
    for (const auto& order : {std::array<double, 2>{30e9, 0.0}, std::array<double, 2>{0.0, 30e9}}) {
        const std::array<double, 2> measured{63e9, 63e9};
        double link[2];
        for (int i = 0; i < 2; ++i) link[i] = resolve_link(order[i], measured[i]);
        CHECK(link[0] > 0.0 && link[1] > 0.0);
        for (int c = 0; c < 2; ++c) {
            const ShareRates rr = share_rates(link[c], 4.0e11, link[1 - c], 1.5e11, 4096, 1024);
            CHECK(rr.link0 > 0.0 && rr.link1 > 0.0);
            // With both links resolved the planner can take rows; with one
            // direction left at 0 it must take none.
            const SharePlan p = peer_plan(rr, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row);
            CHECK(p.take == peer_take(rr, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row));
        }
        ShareRates unresolved = share_rates(order[0], 4.0e11, order[1], 1.5e11, 4096, 1024);
        CHECK(peer_take(unresolved, ram_rows, main_rows, main_bytes, peer_rows, blob, in_row, out_row) == 0);
    }

    if (g_fail == 0) std::printf("share_rates_test: ok\n");
    return g_fail ? 1 : 0;
}
