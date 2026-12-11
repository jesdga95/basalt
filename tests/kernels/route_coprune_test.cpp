// tests/kernels/route_coprune_test.cpp - CPU reference invariants for route_coprune_cpu and coprune_report.
#include "basalt/core/route_report.hpp"
#include "basalt/kernels/route_lossy.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_core_floor_free_reuse_and_utility() {
    // 2 tokens, k=4, k_min=2, w_min=0.25.
    // Token 0: experts {10, 11, 12, 13}, weights {0.50, 0.30, 0.15, 0.05} -> core = {10, 11}.
    // Token 1: experts {20, 21, 10, 12}, weights {0.55, 0.25, 0.05, 0.15} -> core = {20, 21}.
    // Expert 10 is core in token 0 -> free reuse keeps token 1's occurrence (weight 0.05 < w_min).
    // Expert 12 is non-core everywhere, U(12) = 0.15 + 0.15 = 0.30 >= 0.25 -> kept in both tokens.
    // Expert 13 is singleton non-core, U(13) = 0.05 < 0.25 -> dropped, token 0 renormalized back to 1.0.
    // Token 1 loses 0 entries -> its weights stay bit-identical.
    int32_t ids[8] = {10, 11, 12, 13, 20, 21, 10, 12};
    float w[8] = {0.50f, 0.30f, 0.15f, 0.05f, 0.55f, 0.25f, 0.05f, 0.15f};
    const float w1_orig[4] = {w[4], w[5], w[6], w[7]};
    unsigned long long c[4] = {};

    route_coprune_cpu(ids, w, 8, 4, 2, 0.25f, c);

    check(ids[0] == 10 && ids[1] == 11 && ids[2] == 12 && ids[3] == -1, "token 0 drops only singleton 13");
    check(w[3] == 0.0f, "dropped entry weight is 0");
    check(std::fabs((w[0] + w[1] + w[2]) - 1.0f) < 1e-6f, "token 0 L1 mass preserved after pruning");
    check(std::fabs(w[0] - 0.50f * (1.0f / 0.95f)) < 1e-6f, "token 0 renormalized weight exact");

    check(ids[4] == 20 && ids[5] == 21 && ids[6] == 10 && ids[7] == 12, "token 1 keeps core, free-reuse 10, and shared 12");
    for (int j = 0; j < 4; ++j)
        check(std::memcmp(&w[4 + j], &w1_orig[j], sizeof(float)) == 0, "unpruned token weights stay bit-identical");

    check(c[0] == 8 && c[1] == 1 && c[2] == 6 && c[3] == 5, "counters track entries, drops, and distinct experts");
    const std::string rep = basalt::core::coprune_report(c, 2, 0.25f, 2);
    check(rep.find("route-coprune 2:0.25:2:") == 0 && rep.find("distinct experts 6 -> 5") != std::string::npos,
          "coprune_report formats summary line");
}

void test_tie_breaking_and_predropped() {
    // Token 0 has a pre-dropped entry (-1) and an exact weight tie on slots 1 and 2 (k_min=2 -> slots 0 and 1 are core).
    int32_t ids[4] = {7, 8, 9, -1};
    float w[4] = {0.50f, 0.20f, 0.20f, 0.0f};
    unsigned long long c[4] = {};

    route_coprune_cpu(ids, w, 4, 4, 2, 0.50f, c);

    check(ids[0] == 7 && ids[1] == 8 && ids[2] == -1 && ids[3] == -1, "tie breaks to lower slot and pre-dropped stays -1");
    check(w[2] == 0.0f && w[3] == 0.0f, "dropped and pre-dropped weights are 0");
    check(std::fabs((w[0] + w[1]) - 0.90f) < 1e-6f, "renormalization preserves pre-pruning active L1 sum (0.90)");
    check(c[0] == 4 && c[1] == 1 && c[2] == 3 && c[3] == 2, "pre-dropped -1 excluded from raw distinct and new drops");
}

void test_invalid_params_noop() {
    int32_t ids[4] = {1, 2, 3, 4};
    float w[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    unsigned long long c[4] = {};

    route_coprune_cpu(ids, w, 4, 4, 0, 0.2f, c);
    route_coprune_cpu(ids, w, 4, 4, 4, 0.2f, c);
    route_coprune_cpu(ids, w, 4, 4, 2, 0.0f, c);
    route_coprune_cpu(ids, w, 4, 4, 2, 1.5f, c);
    check(ids[0] == 1 && ids[3] == 4 && c[0] == 0, "out-of-range params leave inputs untouched");
}

void test_random_invariants() {
    std::mt19937 rng(20261211);
    struct Geom { int experts, k, k_min; float w_min; };
    constexpr Geom kGeoms[] = {{512, 10, 4, 0.16f}, {256, 8, 3, 0.18f}, {384, 6, 2, 0.20f}, {512, 16, 6, 0.14f}};

    for (int it = 0; it < 500; ++it) {
        const Geom& g = kGeoms[it % 4];
        const int nt = 2 + (int) (rng() % 7);
        const int n = nt * g.k;
        std::vector<int32_t> ids(n), orig_ids(n);
        std::vector<float> w(n), orig_w(n);
        const int pool = g.k + 4 + (int) (rng() % 48);
        for (int t = 0; t < nt; ++t) {
            std::set<int32_t> used;
            float s = 0.0f;
            for (int j = 0; j < g.k; ++j) {
                int32_t e = (int32_t) (rng() % pool) * 7 % g.experts;
                while (!used.insert(e).second) e = (e + 1) % g.experts;
                ids[t * g.k + j] = e;
                const float v = 0.01f + (float) (rng() % 1000) / 1000.0f;
                w[t * g.k + j] = v;
                s += v;
            }
            for (int j = 0; j < g.k; ++j) w[t * g.k + j] /= s;
        }
        orig_ids = ids;
        orig_w = w;
        unsigned long long c[4] = {};
        route_coprune_cpu(ids.data(), w.data(), n, g.k, g.k_min, g.w_min, c);

        std::set<int32_t> raw_set(orig_ids.begin(), orig_ids.end());
        std::set<int32_t> kept_set;
        std::set<int32_t> dropped_set;
        for (int t = 0; t < nt; ++t) {
            int kept_t = 0;
            float sum_after = 0.0f, sum_before = 0.0f;
            for (int j = 0; j < g.k; ++j) {
                const int i = t * g.k + j;
                sum_before += orig_w[i];
                if (ids[i] >= 0) {
                    ++kept_t;
                    sum_after += w[i];
                    kept_set.insert(ids[i]);
                } else {
                    check(w[i] == 0.0f, "dropped entry must have weight 0");
                    dropped_set.insert(orig_ids[i]);
                }
            }
            check(kept_t >= g.k_min, "zero starvation: every token retains at least k_min experts");
            check(std::fabs(sum_after - sum_before) < 1e-5f, "per-token L1 mass preserved");
        }
        for (int32_t e : dropped_set)
            check(kept_set.count(e) == 0, "window coherence: an expert is either kept everywhere or dropped everywhere");
        check(c[2] == raw_set.size() && c[3] == kept_set.size(), "distinct expert counters match exact sets");
    }
}

}  // namespace

int main() {
    test_core_floor_free_reuse_and_utility();
    test_tie_breaking_and_predropped();
    test_invalid_params_noop();
    test_random_invariants();
    if (g_fail != 0) {
        std::printf("route_coprune_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("route_coprune_test: ok\n");
    return 0;
}
