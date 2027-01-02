// tests/kernels/route_good_lossy_parity.cpp - verify route_good_lossy against a double-precision CPU reference.
//
//     build/route_good_lossy_parity [--bench]
#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int kMaxExperts = 512, kMaxK = 16, kMaxT = 37;
struct Geometry {
    int experts, top, gate;
    float scale;
};
constexpr Geometry kGeoms[] = {
    {512, 10, 1, 3.16f},   // Mistral 5
    {512, 16, 1, 2.5f},    // Sigmoid, k=16
    {384, 6, 0, 1.5f},     // SqrtSoftplus, k=6
};

double cpu_score(float x, int gate) {
    if (gate == 0) return std::sqrt(x > 20.0f ? (double) x : std::log1p(std::exp((double) x)));
    return gate == 1 ? 1.0 / (1.0 + std::exp(-(double) x)) : (double) x;
}

float gpu_score_ref(float x, int gate) {
    if (gate == 0) return sqrtf(x > 20.f ? x : logf(1.f + expf(x)));
    return gate == 1 ? 1.f / (1.f + expf(-x)) : x;
}

void build_topk(const std::vector<float>& logits, const float* bias, int nt, int ne, int k, int gate, float scale,
                std::vector<int32_t>& ids, std::vector<float>& w) {
    ids.resize((size_t) nt * k);
    w.resize((size_t) nt * k);
    for (int t = 0; t < nt; ++t) {
        std::vector<int> ord(ne);
        std::iota(ord.begin(), ord.end(), 0);
        std::vector<float> ss(ne), bb(ne);
        for (int e = 0; e < ne; ++e) {
            const float s = gpu_score_ref(logits[(size_t) t * ne + e], gate);
            const float b = bias ? s + bias[e] : s;
            ss[e] = std::isnan(b) ? 0.f : s;
            bb[e] = std::isnan(b) ? -INFINITY : b;
        }
        std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](int a, int c) {
            return bb[a] > bb[c] || (bb[a] == bb[c] && a < c);
        });
        float d = 0.f;
        for (int j = 0; j < k; ++j) d += ss[ord[j]];
        for (int j = 0; j < k; ++j) {
            ids[(size_t) t * k + j] = ord[j];
            w[(size_t) t * k + j] = ss[ord[j]] / (d + 1e-20f) * scale;
        }
    }
}

void cpu_ref(const std::vector<float>& logits, const float* bias, const std::vector<std::vector<int32_t>>& tabs, int nt,
             int k, int ne, int gate, float scale, float share, float gap, std::vector<int32_t>& ids,
             std::vector<float>& w, std::vector<int32_t>& orig_ids, std::vector<float>& orig_p, unsigned long long* counts) {
    auto held = [&](int e) {
        for (const auto& t : tabs)
            if (t[e] >= 0) return true;
        return false;
    };
    orig_ids = ids;
    orig_p.assign((size_t) nt * k, 0.0f);
    for (int t0 = 0; t0 < nt; t0 += kRouteGoodLossyRows) {
        const int T = std::min(kRouteGoodLossyRows, nt - t0);
        std::vector<uint8_t> cand((size_t) T * k, 0), swap((size_t) T * k, 0), miss((size_t) T * k, 0);
        for (int t = 0; t < T; ++t) {
            const int gt = t0 + t;
            const size_t base = (size_t) gt * k;
            std::vector<double> s(k, 0.0), b(k, 0.0), p(k, 0.0);
            std::vector<uint8_t> b_ok(k, 0), named(ne, 0);
            double d = 0.0;
            for (int j = 0; j < k; ++j) {
                const int e = ids[base + j];
                if (e >= 0 && e < ne) {
                    const double v = cpu_score(logits[(size_t) gt * ne + e], gate);
                    if (std::isfinite(v)) s[j] = v;
                    const double vb = bias ? s[j] + (double) bias[e] : s[j];
                    b_ok[j] = std::isfinite(v) && std::isfinite(vb);
                    if (b_ok[j]) b[j] = vb;
                    miss[t * k + j] = !held(e);
                    named[e] = 1;
                }
                d += s[j];
            }
            if (!std::isfinite(d) || d <= 0.0) continue;
            for (int j = 0; j < k; ++j) {
                p[j] = s[j] / d;
                orig_p[base + j] = (float) p[j];
            }
            if (share > 0.f) {
                double acc = 0.0;
                std::vector<uint8_t> taken(k, 0);
                for (;;) {
                    int lo = -1;
                    for (int j = 0; j < k; ++j)
                        if (miss[t * k + j] && !taken[j] && (lo < 0 || p[j] <= p[lo])) lo = j;
                    if (lo < 0 || acc + p[lo] > (double) share) break;
                    acc += p[lo];
                    taken[lo] = 1;
                    cand[t * k + lo] = 1;
                }
            }
            if (gap > 0.f) {
                for (int j = 0; j < k; ++j) {
                    if (!miss[t * k + j] || cand[t * k + j] || !b_ok[j]) continue;
                    int bc = -1;
                    double bb = -INFINITY, bs = 0.0;
                    for (int c = 0; c < ne; ++c) {
                        if (!held(c) || named[c]) continue;
                        const double vc = cpu_score(logits[(size_t) gt * ne + c], gate);
                        const double vbc = bias ? vc + (double) bias[c] : vc;
                        if (!std::isfinite(vc) || !std::isfinite(vbc)) continue;
                        if (bc < 0 || vbc > bb || (vbc == bb && (vc > bs || (vc == bs && c < bc)))) {
                            bc = c;
                            bb = vbc;
                            bs = vc;
                        }
                    }
                    if (bc >= 0 && b[j] - bb <= (double) gap * d) {
                        ids[base + j] = bc;
                        w[base + j] = (float) (std::min(bs, s[j]) / (d + 1e-20) * (double) scale);
                        swap[t * k + j] = 1;
                        named[bc] = 1;
                    }
                }
            }
        }
        std::vector<uint8_t> cpu_active(ne, 0);
        if (share > 0.f) {
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < k; ++j) {
                    const int e = ids[(size_t) (t0 + t) * k + j];
                    if (miss[t * k + j] && !cand[t * k + j] && !swap[t * k + j] && e >= 0 && e < ne) cpu_active[e] = 1;
                }
        }
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < k; ++j) {
                const size_t idx = (size_t) (t0 + t) * k + j;
                const bool drop = share > 0.f && cand[t * k + j] && !cpu_active[ids[idx]];
                if (drop) {
                    ids[idx] = -1;
                    w[idx] = 0.f;
                }
                counts[6] += 1;
                counts[7] += miss[t * k + j] ? 1 : 0;
                counts[8] += drop ? 1 : 0;
                counts[9] += swap[t * k + j] ? 1 : 0;
            }
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_good_lossy_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261224);
    const size_t max_entries = (size_t) kMaxT * kMaxK;
    float *d_log = nullptr, *d_bias = nullptr, *d_w = nullptr, *d_orig_p = nullptr;
    int32_t *d_ids = nullptr, *d_orig_ids = nullptr, *d_tab[ResidentTabs::kMax] = {};
    unsigned long long* d_cnt = nullptr;
    cudaMalloc(&d_log, (size_t) kMaxT * kMaxExperts * sizeof(float));
    cudaMalloc(&d_bias, (size_t) kMaxExperts * sizeof(float));
    cudaMalloc(&d_ids, max_entries * sizeof(int32_t));
    cudaMalloc(&d_orig_ids, max_entries * sizeof(int32_t));
    cudaMalloc(&d_w, max_entries * sizeof(float));
    cudaMalloc(&d_orig_p, max_entries * sizeof(float));
    cudaMalloc(&d_cnt, 16 * sizeof(unsigned long long));
    for (auto*& t : d_tab) cudaMalloc(&t, (size_t) kMaxExperts * sizeof(int32_t));

    constexpr int kTs[] = {1, 2, 3, 4, 8, 16, 32, 37};
    long id_bad = 0, orig_id_bad = 0, cnt_bad = 0, dup_bad = 0, zero_gap_bad = 0, cap_bad = 0, inv_bad = 0, veto_ok = 0;
    double max_abs_w = 0.0, max_rel_w = 0.0, max_abs_p = 0.0;
    unsigned long long tot_entries = 0, tot_miss = 0, tot_drop = 0, tot_swap = 0;

    // 1. Adversarial negative-bias check: gap = 1e-7 must yield 0 swaps even when held experts have higher s(c) > s_miss.
    {
        constexpr int ne = 512, k = 10, nt = 4;
        std::vector<float> logits((size_t) nt * ne), bias(ne);
        std::vector<std::vector<int32_t>> tabs(1, std::vector<int32_t>(ne, -1));
        for (int e = 0; e < 110; ++e) tabs[0][e] = e;
        std::uniform_real_distribution<float> dl(-2.f, 2.f);
        for (float& x : logits) x = dl(rng);
        for (int e = 0; e < ne; ++e) bias[e] = e < 110 ? -0.45f : 0.06f;
        for (int t = 0; t < nt; ++t) {
            logits[(size_t) t * ne + 0] = 2.0f;    // held 0: s ~ 0.88, b = 0.43
            logits[(size_t) t * ne + 200] = 0.0f;  // cold 200: s = 0.50, b = 0.56 (chosen over 0)
        }
        std::vector<int32_t> ids, want_ids, want_orig;
        std::vector<float> w, want_w, orig_p;
        build_topk(logits, bias.data(), nt, ne, k, 1, 3.16f, ids, w);
        want_ids = ids;
        want_w = w;
        unsigned long long want_cnt[16] = {};
        cpu_ref(logits, bias.data(), tabs, nt, k, ne, 1, 3.16f, 0.0f, 1e-7f, want_ids, want_w, want_orig, orig_p, want_cnt);

        ResidentTabs held;
        cudaMemcpy(d_tab[0], tabs[0].data(), ne * 4, cudaMemcpyHostToDevice);
        held.add(d_tab[0]);
        cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 16 * 8);
        route_good_lossy(d_log, d_bias, held, nt, k, ne, 1, 3.16f, 0.0f, 1e-7f, d_ids, d_w, d_orig_ids, d_orig_p, d_cnt, nullptr);
        std::vector<int32_t> gi(ids.size());
        unsigned long long c[16] = {};
        cudaMemcpy(gi.data(), d_ids, ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c, d_cnt, sizeof c, cudaMemcpyDeviceToHost);
        zero_gap_bad += (c[9] != 0 || want_cnt[9] != 0 || gi != ids);
    }

    // 2. Randomized cross-geometry parity suite vs FP64 CPU reference.
    for (int it = 0; it < 1200; ++it) {
        const Geometry& g = kGeoms[it % 3];
        const int ne = g.experts, k = g.top, nt = kTs[it % (int) std::size(kTs)];
        const int ntab = 1 + (int) (rng() % ResidentTabs::kMax);
        const bool with_bias = (it % 5) != 0;
        std::vector<std::vector<int32_t>> tabs(ntab, std::vector<int32_t>(ne, -1));
        for (auto& tb : tabs)
            for (int e = 0; e < ne; ++e)
                if ((rng() % (4 + ntab)) == 0) tb[e] = e;
        std::vector<float> logits((size_t) nt * ne), bias(ne, 0.f);
        std::uniform_real_distribution<float> dl(-2.5f, 2.5f), db(-0.55f, 0.15f);
        for (float& x : logits) x = dl(rng);
        for (float& x : bias) x = db(rng);
        if ((it % 2) == 0 && nt > 1) {
            for (int t = 1; t < nt; ++t)
                for (int e = 0; e < 32; ++e) logits[(size_t) t * ne + e] = logits[(size_t) e] + 0.05f * ((t & 1) ? 1.f : -1.f);
        }
        std::vector<int32_t> ids, want_ids, want_orig, got_ids((size_t) nt * k), got_orig((size_t) nt * k);
        std::vector<float> w, want_w, want_p, got_w((size_t) nt * k), got_p((size_t) nt * k);
        build_topk(logits, with_bias ? bias.data() : nullptr, nt, ne, k, g.gate, g.scale, ids, w);

        const int mode = it % 4;
        const float share = (mode == 1 || mode == 3) ? (0.08f + 0.45f * ((float) (it % 7) / 6.f)) : 0.f;
        const float gap = (mode == 2 || mode == 3) ? (it % 9 == 0 ? 1e-6f : 0.01f + 0.16f * ((float) (it % 5) / 4.f)) : 0.f;

        want_ids = ids;
        want_w = w;
        unsigned long long want_cnt[16] = {};
        cpu_ref(logits, with_bias ? bias.data() : nullptr, tabs, nt, k, ne, g.gate, g.scale, share, gap, want_ids, want_w,
                want_orig, want_p, want_cnt);

        ResidentTabs held;
        for (int q = 0; q < ntab; ++q) {
            cudaMemcpy(d_tab[q], tabs[q].data(), (size_t) ne * 4, cudaMemcpyHostToDevice);
            held.add(d_tab[q]);
        }
        cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        if (with_bias) cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 16 * 8);

        route_good_lossy(d_log, with_bias ? d_bias : nullptr, held, nt, k, ne, g.gate, g.scale, share, gap, d_ids, d_w,
                         d_orig_ids, d_orig_p, d_cnt, nullptr);

        unsigned long long got_cnt[16] = {};
        cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_orig.data(), d_orig_ids, got_orig.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_w.data(), d_w, got_w.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_p.data(), d_orig_p, got_p.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got_cnt, d_cnt, sizeof got_cnt, cudaMemcpyDeviceToHost);

        for (size_t i = 0; i < got_ids.size(); ++i) {
            id_bad += got_ids[i] != want_ids[i];
            orig_id_bad += got_orig[i] != want_orig[i];
            const double aw = std::abs((double) got_w[i] - (double) want_w[i]);
            const double rw = std::abs((double) want_w[i]) > 1e-12 ? aw / std::abs((double) want_w[i]) : aw;
            max_abs_w = std::max(max_abs_w, aw);
            max_rel_w = std::max(max_rel_w, rw);
            max_abs_p = std::max(max_abs_p, std::abs((double) got_p[i] - (double) want_p[i]));
            if (got_ids[i] >= 0 && got_ids[i] != want_orig[i] && got_w[i] > w[i] + 1e-6f) ++cap_bad;
        }
        for (int t = 0; t < nt; ++t) {
            std::vector<int32_t> seen;
            for (int j = 0; j < k; ++j)
                if (got_ids[(size_t) t * k + j] >= 0) seen.push_back(got_ids[(size_t) t * k + j]);
            std::sort(seen.begin(), seen.end());
            dup_bad += std::adjacent_find(seen.begin(), seen.end()) != seen.end();
        }
        for (int c = 6; c <= 9; ++c) cnt_bad += got_cnt[c] != want_cnt[c];
        if (share > 0.f && gap > 0.f && want_cnt[8] > 0 && want_cnt[9] > 0) ++veto_ok;
        tot_entries += want_cnt[6];
        tot_miss += want_cnt[7];
        tot_drop += want_cnt[8];
        tot_swap += want_cnt[9];
    }

    // 3. Multi-chunk Stage-2 + Stage-3 veto-lift check (T = 37).
    {
        constexpr int ne = 512, k = 10, nt = 37;
        std::vector<float> logits((size_t) nt * ne, -10.f), bias(ne, 0.f);
        std::vector<std::vector<int32_t>> tabs(1, std::vector<int32_t>(ne, -1));
        for (int e = 0; e < 20; ++e) tabs[0][e] = e;
        for (int t = 0; t < nt; ++t) {
            for (int e = 0; e < 9; ++e) logits[(size_t) t * ne + e] = 3.0f;
            logits[(size_t) t * ne + 100] = -1.0f;
            if (t == 1) {
                logits[(size_t) t * ne + 100] = 2.0f;
                logits[(size_t) t * ne + 19] = 1.95f;
            }
            if (t == 32) logits[(size_t) t * ne + 100] = 2.5f;
        }
        std::vector<int32_t> ids, want_ids, want_orig, got_ids((size_t) nt * k);
        std::vector<float> w, want_w, want_p;
        build_topk(logits, bias.data(), nt, ne, k, 1, 3.16f, ids, w);
        want_ids = ids;
        want_w = w;
        unsigned long long wc[16] = {}, gc[16] = {};
        cpu_ref(logits, bias.data(), tabs, nt, k, ne, 1, 3.16f, 0.05f, 0.05f, want_ids, want_w, want_orig, want_p, wc);

        ResidentTabs held;
        cudaMemcpy(d_tab[0], tabs[0].data(), ne * 4, cudaMemcpyHostToDevice);
        held.add(d_tab[0]);
        cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 16 * 8);
        route_good_lossy(d_log, nullptr, held, nt, k, ne, 1, 3.16f, 0.05f, 0.05f, d_ids, d_w, d_orig_ids, d_orig_p, d_cnt, nullptr);
        cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gc, d_cnt, sizeof gc, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < got_ids.size(); ++i) id_bad += got_ids[i] != want_ids[i];
        bool t0_dropped = false, t1_swapped = false, t32_kept = false;
        for (int j = 0; j < k; ++j) {
            t0_dropped |= got_ids[j] == -1;
            t1_swapped |= got_ids[k + j] == 19;
            t32_kept |= got_ids[32 * k + j] == 100;
        }
        id_bad += !(t0_dropped && t1_swapped && t32_kept);
        for (int c = 6; c <= 9; ++c) cnt_bad += gc[c] != wc[c];
    }

    // 4. Token-order / window-width invariance when share == 0: row `probe` must match T=1 bit-for-bit across T=3, 16, 37.
    {
        constexpr int ne = 512, k = 10, max_nt = 37;
        std::vector<float> logits((size_t) max_nt * ne), bias(ne);
        std::vector<int32_t> tab(ne, -1);
        for (int e = 0; e < 128; ++e) tab[e] = e;
        std::uniform_real_distribution<float> dl(-2.f, 2.f), db(-0.4f, 0.1f);
        for (float& x : logits) x = dl(rng);
        for (float& x : bias) x = db(rng);
        std::vector<int32_t> ids;
        std::vector<float> w;
        build_topk(logits, bias.data(), max_nt, ne, k, 1, 3.16f, ids, w);
        ResidentTabs held;
        cudaMemcpy(d_tab[0], tab.data(), ne * 4, cudaMemcpyHostToDevice);
        held.add(d_tab[0]);
        cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice);

        std::vector<int32_t> ref_id(k);
        std::vector<float> ref_w(k);
        cudaMemcpy(d_log, logits.data() + (size_t) 5 * ne, (size_t) ne * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, ids.data() + (size_t) 5 * k, (size_t) k * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data() + (size_t) 5 * k, (size_t) k * 4, cudaMemcpyHostToDevice);
        route_good_lossy(d_log, d_bias, held, 1, k, ne, 1, 3.16f, 0.f, 0.08f, d_ids, d_w, nullptr, nullptr, nullptr, nullptr);
        cudaMemcpy(ref_id.data(), d_ids, (size_t) k * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ref_w.data(), d_w, (size_t) k * 4, cudaMemcpyDeviceToHost);

        for (int nt : {6, 16, 37}) {
            std::vector<int32_t> gi((size_t) nt * k);
            std::vector<float> gw((size_t) nt * k);
            cudaMemcpy(d_log, logits.data(), (size_t) nt * ne * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_ids, ids.data(), (size_t) nt * k * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), (size_t) nt * k * 4, cudaMemcpyHostToDevice);
            route_good_lossy(d_log, d_bias, held, nt, k, ne, 1, 3.16f, 0.f, 0.08f, d_ids, d_w, nullptr, nullptr, nullptr, nullptr);
            cudaMemcpy(gi.data(), d_ids, gi.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(gw.data(), d_w, gw.size() * 4, cudaMemcpyDeviceToHost);
            for (int j = 0; j < k; ++j)
                inv_bad += gi[(size_t) 5 * k + j] != ref_id[j] || std::memcmp(&gw[(size_t) 5 * k + j], &ref_w[j], 4) != 0;
        }
    }

    std::printf(
        "route_good_lossy_parity: %llu entries (%llu miss, %llu drop, %llu swap), bad id=%ld orig=%ld cnt=%ld dup=%ld "
        "zero_gap=%ld cap=%ld inv=%ld, max_abs_w=%.2e max_rel_w=%.2e max_abs_p=%.2e\n",
        tot_entries, tot_miss, tot_drop, tot_swap, id_bad, orig_id_bad, cnt_bad, dup_bad, zero_gap_bad, cap_bad, inv_bad,
        max_abs_w, max_rel_w, max_abs_p);

    if (bench) {
        ResidentTabs held;
        std::vector<int32_t> htab(512, -1);
        for (int e = 0; e < 110; ++e) htab[e] = e;
        cudaMemcpy(d_tab[0], htab.data(), 512 * 4, cudaMemcpyHostToDevice);
        held.add(d_tab[0]);
        cudaStream_t s;
        cudaStreamCreate(&s);
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        constexpr int kRuns = 2000;
        int32_t* d_ids_ring = nullptr;
        float* d_w_ring = nullptr;
        cudaMalloc(&d_ids_ring, (size_t) kRuns * 16 * 10 * 4);
        cudaMalloc(&d_w_ring, (size_t) kRuns * 16 * 10 * 4);
        struct BenchArm {
            const char* name;
            float share, gap;
        };
        constexpr BenchArm arms[] = {
            {"share=0.4 gap=0", 0.4f, 0.f}, {"share=0 gap=0.04", 0.f, 0.04f}, {"share=0.4 gap=0.04", 0.4f, 0.04f}};
        for (int nt : {1, 3, 16}) {
            std::vector<float> logits((size_t) nt * 512, 0.f), bias(512, -0.05f);
            for (float& x : logits) x = (float) (rng() % 100) / 50.f - 1.f;
            std::vector<int32_t> ids;
            std::vector<float> w;
            build_topk(logits, bias.data(), nt, 512, 10, 1, 3.16f, ids, w);
            cudaMemcpy(d_log, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_bias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice);
            const size_t stride = (size_t) nt * 10;
            std::vector<int32_t> init_ids((size_t) kRuns * stride);
            std::vector<float> init_w((size_t) kRuns * stride);
            for (int i = 0; i < kRuns; ++i) {
                std::copy(ids.begin(), ids.end(), init_ids.begin() + (size_t) i * stride);
                std::copy(w.begin(), w.end(), init_w.begin() + (size_t) i * stride);
            }
            for (const auto& arm : arms) {
                cudaMemcpy(d_ids_ring, init_ids.data(), init_ids.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w_ring, init_w.data(), init_w.size() * 4, cudaMemcpyHostToDevice);
                for (int i = 0; i < 64; ++i)
                    route_good_lossy(d_log, d_bias, held, nt, 10, 512, 1, 3.16f, arm.share, arm.gap, d_ids_ring, d_w_ring,
                                     d_orig_ids, d_orig_p, d_cnt, s);
                cudaMemcpy(d_ids_ring, init_ids.data(), init_ids.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_w_ring, init_w.data(), init_w.size() * 4, cudaMemcpyHostToDevice);
                cudaStreamSynchronize(s);
                cudaEventRecord(a, s);
                for (int i = 0; i < kRuns; ++i)
                    route_good_lossy(d_log, d_bias, held, nt, 10, 512, 1, 3.16f, arm.share, arm.gap,
                                     d_ids_ring + (size_t) i * stride, d_w_ring + (size_t) i * stride, d_orig_ids, d_orig_p,
                                     d_cnt, s);
                cudaEventRecord(b, s);
                cudaEventSynchronize(b);
                float ms = 0.f;
                cudaEventElapsedTime(&ms, a, b);
                std::printf("route_good_lossy_parity: bench (512, 10) T=%-2d %-17s: %.2f us/call\n", nt, arm.name,
                            1000.0 * ms / kRuns);
            }
        }
        cudaFree(d_w_ring);
        cudaFree(d_ids_ring);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        cudaStreamDestroy(s);
    }

    for (auto* t : d_tab) cudaFree(t);
    cudaFree(d_cnt);
    cudaFree(d_orig_p);
    cudaFree(d_orig_ids);
    cudaFree(d_w);
    cudaFree(d_ids);
    cudaFree(d_bias);
    cudaFree(d_log);

    const bool ok = id_bad == 0 && orig_id_bad == 0 && cnt_bad == 0 && dup_bad == 0 && zero_gap_bad == 0 && cap_bad == 0 &&
                    inv_bad == 0 && veto_ok > 0 && max_rel_w < 1e-4 && max_abs_p < 1e-5 && tot_drop > 0 && tot_swap > 0;
    return ok ? 0 : 1;
}
