// tests/core/route_ssd_tail_test.cpp - host-only deterministic tests for progressive SSD-aware --route-tail-skip.
#include "basalt/kernels/route_lossy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

namespace {

int fail(const char* msg) {
    std::fprintf(stderr, "route_ssd_tail_test: FAIL: %s\n", msg);
    return 1;
}

constexpr uint8_t kTierGpu = 0, kTierRam = 1, kTierFile = 2;

// Host mirror of route_tail_skip_kernel (using std::fmaf to match device FMA rounding).
void simulate_window(const std::vector<int32_t>& ids, const std::vector<float>& w, const std::vector<int32_t>& t0,
                     int k, int R, float file_frac, std::vector<uint8_t>& dropped_out, long& ram_drop, long& file_drop,
                     long& rank0_drop) {
    using namespace basalt::kernels;
    const int n = (int) ids.size();
    float ram_cap = 0.0f, static_single = 0.0f, static_budget = 0.0f, ssd_scale = 0.0f;
    if (file_frac > 0.0f) route_ssd_tail_params(R, k, file_frac, ram_cap, static_single, static_budget, ssd_scale);
    std::vector<uint8_t> tier(n, kTierGpu), tail(n, 0);
    std::vector<int> rk(n, 0);
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        rk[i] = route_weight_rank(w.data(), i, k);
        if (e >= 0 && e < (int32_t) t0.size() && t0[e] < 0)
            tier[i] = t0[e] == ResidentTabs::kInFile ? kTierFile : kTierRam;
        if (!(ssd_scale > 0.0f)) tail[i] = rk[i] >= R ? 1 : 0;
    }
    if (ssd_scale > 0.0f) {
        for (int base = 0; base + k <= n; base += k) {
            float wsum = 0.0f;
            if (!route_token_weight_sum(w.data(), base, k, n, wsum)) continue;
            float wtail2 = 0.0f, wr = 0.0f;
            for (int j = 0; j < k; ++j) {
                const float wj = w[base + j];
                if (rk[base + j] >= R) wtail2 = std::fmaf(wj, wj, wtail2);
                if (rk[base + j] == R) wr = wj;
            }
            const float ssd_budget = static_budget * wsum, file_single = static_single * wsum;
            const float ssd_budget2 = ssd_scale * wtail2, ssd_single2 = ssd_scale * (wr * wr);
            for (int j = 0; j < k; ++j) {
                const int i = base + j;
                const float wi = w[i];
                if (tier[i] != kTierFile || rk[i] == 0 || !(wi <= file_single && wi * wi <= ssd_single2)) continue;
                float cum = wi, cum2 = wi * wi;
                for (int q = 0; q < k; ++q) {
                    const int idx = base + q;
                    if (idx != i && tier[idx] == kTierFile && (w[idx] < wi || (w[idx] == wi && idx > i))) {
                        cum += w[idx];
                        cum2 = std::fmaf(w[idx], w[idx], cum2);
                    }
                }
                if (cum <= ssd_budget && cum2 <= ssd_budget2) tail[i] = 1;
            }
            for (int j = 0; j < k; ++j) {
                const int i = base + j;
                const float wi = w[i];
                if (tier[i] != kTierRam || rk[i] < R || !(wi <= ram_cap * wsum)) continue;
                float ssd_u = 0.0f, ssd_u2 = 0.0f, cum = wi, cum2 = wi * wi;
                for (int q = 0; q < k; ++q) {
                    const int idx = base + q;
                    const float wq = w[idx];
                    if (tier[idx] == kTierFile && tail[idx] != 0) {
                        ssd_u += wq;
                        ssd_u2 = std::fmaf(wq, wq, ssd_u2);
                    } else if (idx != i && tier[idx] == kTierRam && (wq < wi || (wq == wi && idx > i))) {
                        cum += wq;
                        cum2 = std::fmaf(wq, wq, cum2);
                    }
                }
                if (!(ssd_u > 0.0f) || (ssd_u + cum <= ssd_budget && ssd_u2 + cum2 <= wtail2)) tail[i] = 1;
            }
        }
    }
    dropped_out.assign(n, 0);
    for (int i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        const bool miss = e >= 0 && e < (int32_t) t0.size() && t0[e] < 0;
        const bool drop = route_tail_drop(ids.data(), tail.data(), n, i, miss);
        dropped_out[i] = drop ? 1 : 0;
        if (!drop) continue;
        if (rk[i] == 0) ++rank0_drop;
        if (t0[e] == ResidentTabs::kInFile) ++file_drop;
        else ++ram_drop;
    }
}

}  // namespace

int run_route_ssd_tail_test() {
    using namespace basalt::kernels;
    int checks = 0;

    // 1. Parameter monotonicity & bounds across MoE geometries.
    for (int k : {6, 8, 10, 16}) {
        for (float f : {0.01f, 0.05f, 0.15f, 0.35f, 0.50f, 0.80f, 1.0f}) {
            float prev_rc = 1.01f, prev_sb = 1.01f;
            for (int R = 1; R < k; ++R) {
                float rc, ss, sb, sc;
                route_ssd_tail_params(R, k, f, rc, ss, sb, sc);
                if (!(rc >= 0.0f && rc <= 1.0f / (float) (R + 1) + 1e-6f)) return fail("ram_cap out of bounds");
                if (!(sb > 0.0f && sb <= 0.50f + 1e-6f && ss > 0.0f && ss <= sb + 1e-6f)) return fail("static caps out of bounds");
                if (!(sc >= 1.0f && sc <= 1.50f + 1e-6f)) return fail("ssd_scale out of [1.0, 1.5]");
                if (R > 1 && (rc > prev_rc + 1e-6f || sb > prev_sb + 1e-6f)) return fail("non-monotonic in R");
                prev_rc = rc; prev_sb = sb; ++checks;
            }
        }
        float prev_rc = 1.01f, prev_sc = 1.0f, prev_sb = 0.0f;
        for (float f : {0.01f, 0.05f, 0.15f, 0.35f, 0.65f, 0.80f, 1.0f}) {
            float rc, ss, sb, sc;
            route_ssd_tail_params(k - 1, k, f, rc, ss, sb, sc);
            if (rc > prev_rc + 1e-6f || sc < prev_sc - 1e-6f || sb < prev_sb - 1e-6f) return fail("non-monotonic in file_frac");
            prev_rc = rc; prev_sc = sc; prev_sb = sb; ++checks;
        }
    }

    // 2. Fixed-seed simulation at 0% (RAM-only), 50%, and 80% SSD for k=6 and k=8.
    std::mt19937 rng(20261230);
    for (int k : {6, 8}) {
        const int E = 256, R = k - 1;
        std::vector<int32_t> t_ram(E, -1);
        for (int e = 0; e < 32; ++e) t_ram[e] = e;
        long r0_old = 0, r0_new = 0, ram_d = 0, file_d = 0;
        for (int it = 0; it < 500; ++it) {
            std::vector<int32_t> ids(k);
            std::vector<float> w(k);
            for (int j = 0; j < k; ++j) { ids[j] = (int32_t) (rng() % E); w[j] = 0.02f + (float) (rng() % 1000) / 1000.0f; }
            std::vector<uint8_t> d0;
            simulate_window(ids, w, t_ram, k, R, 0.0f, d0, ram_d, file_d, r0_old);
            for (int j = 0; j < k; ++j) {
                bool any_non_tail = false;
                for (int q = 0; q < k; ++q) any_non_tail |= ids[q] == ids[j] && route_weight_rank(w.data(), q, k) < R;
                if ((d0[j] != 0) != (t_ram[ids[j]] < 0 && route_weight_rank(w.data(), j, k) >= R && !any_non_tail))
                    return fail("0% SSD mismatch vs rank-only");
            }
            ++checks;
        }
        for (float f : {0.50f, 0.80f}) {
            std::vector<int32_t> t_ssd(E, -1);
            const int n_gpu = 16, n_file = (int) std::lround((double) (E - n_gpu) * (double) f);
            for (int e = 0; e < n_gpu; ++e) t_ssd[e] = e;
            for (int e = E - n_file; e < E; ++e) t_ssd[e] = ResidentTabs::kInFile;
            long old_ram = 0, old_file = 0, ssd_ram = 0, ssd_file = 0;
            r0_old = r0_new = 0;
            for (int it = 0; it < 500; ++it) {
                std::vector<int32_t> ids(k);
                std::vector<float> w(k);
                for (int j = 0; j < k; ++j) {
                    ids[j] = (int32_t) (rng() % E);
                    w[j] = std::pow(0.80f, (float) j) * (0.85f + 0.3f * (float) (rng() % 100) / 100.0f);
                }
                std::vector<uint8_t> d_old, d_ssd;
                simulate_window(ids, w, t_ssd, k, R, 0.0f, d_old, old_ram, old_file, r0_old);
                simulate_window(ids, w, t_ssd, k, R, f, d_ssd, ssd_ram, ssd_file, r0_new);
                float rc, ss, sb, sc, wsum = 0.0f, wtail2 = 0.0f, dw = 0.0f, dw2 = 0.0f;
                bool any_ssd = false;
                route_ssd_tail_params(R, k, f, rc, ss, sb, sc);
                for (int j = 0; j < k; ++j) {
                    wsum += w[j];
                    if (route_weight_rank(w.data(), j, k) >= R) wtail2 = std::fmaf(w[j], w[j], wtail2);
                    if (d_ssd[j]) {
                        dw += w[j];
                        dw2 = std::fmaf(w[j], w[j], dw2);
                        any_ssd |= t_ssd[ids[j]] == ResidentTabs::kInFile;
                    }
                }
                if (any_ssd && (dw > sb * wsum + 1e-5f || dw2 > sc * wtail2 + 1e-5f))
                    return fail("per-token dropped weight exceeded linear or L2 budget");
            }
            if (r0_new != 0 || ssd_file <= old_file || ssd_ram >= old_ram) return fail("SSD shift invariant failed");
            ++checks;
        }
    }

    // 3. NaN / +Inf / negative / zero-sum rejection.
    for (const std::vector<float>& r : {std::vector<float>{0.5f, std::numeric_limits<float>::quiet_NaN(), 0.1f, 0.1f, 0.1f, 0.1f},
                                        {0.5f, std::numeric_limits<float>::infinity(), 0.1f, 0.1f, 0.1f, 0.1f},
                                        {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},
                                        {-0.1f, 0.5f, 0.2f, 0.2f, 0.1f, 0.1f}}) {
        float wsum = 0.0f;
        if (route_token_weight_sum(r.data(), 0, 6, 6, wsum)) return fail("invalid row accepted");
        ++checks;
    }

    // 4-7. Targeted edge invariants: peaked cumulative L2 cap, SSD-first RAM backoff, cross-token rank-0 rescue, peaked k=10 guard.
    std::vector<uint8_t> d;
    long rd = 0, fd = 0, r0 = 0;
    simulate_window({1, 2, 3, 4, 5, 6, 7, 8}, {0.55f, 0.07f, 0.07f, 0.07f, 0.06f, 0.06f, 0.06f, 0.06f},
                    std::vector<int32_t>(64, ResidentTabs::kInFile), 8, 7, 0.80f, d, rd, fd, r0);
    if (fd != 1 || d[7] != 1 || d[6] != 0 || r0 != 0) return fail("peaked-token cumulative L2 cap failed");
    ++checks;

    std::vector<int32_t> t_mix(64, -1);
    t_mix[20] = ResidentTabs::kInFile;
    rd = fd = r0 = 0;
    simulate_window({1, 20, 2, 3, 4, 5}, {0.49f, 0.07f, 0.16f, 0.12f, 0.10f, 0.06f}, t_mix, 6, 5, 0.806f, d, rd, fd, r0);
    if (d[1] != 1 || d[5] != 0 || fd != 1 || rd != 0) return fail("SSD-first RAM backoff failed");
    ++checks;

    rd = fd = r0 = 0;
    simulate_window({1, 20, 2, 3, 4, 5, 20, 6, 7, 8, 9, 10},
                    {0.50f, 0.05f, 0.15f, 0.12f, 0.10f, 0.08f, 0.50f, 0.10f, 0.10f, 0.10f, 0.10f, 0.10f},
                    std::vector<int32_t>(64, ResidentTabs::kInFile), 6, 5, 0.80f, d, rd, fd, r0);
    if (d[1] != 0 || d[6] != 0 || r0 != 0) return fail("shared SSD expert dropped despite rank-0 in another token");
    ++checks;

    rd = fd = r0 = 0;
    simulate_window({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                    {0.45f, 0.20f, 0.12f, 0.08f, 0.05f, 0.04f, 0.03f, 0.015f, 0.010f, 0.005f},
                    std::vector<int32_t>(64, ResidentTabs::kInFile), 10, 9, 0.85f, d, rd, fd, r0);
    if (fd != 1 || d[9] != 1 || d[8] != 0 || d[4] != 0 || r0 != 0) return fail("peaked k=10 R=9 guard failed");
    ++checks;

    std::printf("route_ssd_tail_test: ok (%d checks)\n", checks);
    return 0;
}
