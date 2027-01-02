// tests/kernels/router_geometry_test.cpp - the router at expert counts that are not a multiple of 32 (expert-pruned MoE
// checkpoints), and at the counts that are, against a plain host rule.
//
//     build/router_geometry_test
//
// Random gates and tokens at several expert counts, gates, with and without a bias, T = 1..70 (the generic and the
// prompt logits paths). The chosen ids must be exactly the host's top-k of the biased scores (the lower index wins a
// tie), and the weights must match the host's to float rounding. A second pass hands router_select logits with exact
// ties and NaNs, where only the rule decides.
#include "basalt/core/pinned.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

template <typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(const std::vector<T>& h) {
        cudaMalloc(&p, h.size() * sizeof(T));
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    explicit Dev(size_t n) { cudaMalloc(&p, n * sizeof(T)); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    std::vector<T> down(size_t n) const {
        std::vector<T> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

double score(double x, RouterGate g) {
    if (g == RouterGate::SqrtSoftplus) return std::sqrt(std::log1p(std::exp(x)));
    if (g == RouterGate::Sigmoid) return 1.0 / (1.0 + std::exp(-x));
    return x;
}

struct Pick {
    std::vector<int> ids;
    std::vector<double> w;
};

// the host's choice from one token's logits
Pick host_pick(const float* logits, const float* bias, const RouterArgs& a) {
    const int n = a.n_expert;
    std::vector<double> s(n), b(n);
    for (int e = 0; e < n; ++e) {
        s[e] = std::isnan(logits[e]) ? 0.0 : score(logits[e], a.gate);
        // Softmax ranks the FP32 sum of logit and bias. Two sums can tie even when
        // their FP64 values differ. Keep the unbiased weight calculation in FP64.
        const float offset = bias ? bias[e] : 0.f;
        const double rank = a.gate == RouterGate::Softmax ? logits[e] + offset : s[e] + offset;
        b[e] = std::isnan(logits[e]) ? -INFINITY : rank;
    }
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return b[x] > b[y]; });
    Pick r;
    double sum = 0, mx = s[idx[0]];
    for (int k = 0; k < a.k; ++k) {
        r.ids.push_back(idx[k]);
        sum += a.gate == RouterGate::Softmax ? std::exp(s[idx[k]] - mx) : s[idx[k]];
    }
    for (int k = 0; k < a.k; ++k)
        r.w.push_back((a.gate == RouterGate::Softmax ? std::exp(s[idx[k]] - mx) : s[idx[k]]) / (sum + (a.gate == RouterGate::Softmax ? 0 : 1e-20)) *
                      a.weight_scale);
    return r;
}

long g_bad = 0, g_checked = 0;

void compare(const char* what, int n_expert, int k, int gate, bool has_bias, int T, const std::vector<int32_t>& ids,
             const std::vector<float>& w, const std::vector<Pick>& want, bool tolerate_ties) {
    for (int t = 0; t < T; ++t) {
        ++g_checked;
        bool ok = true;
        for (int j = 0; j < k; ++j) {
            ok = ok && ids[(size_t) t * k + j] == want[t].ids[j];
            ok = ok && std::fabs(w[(size_t) t * k + j] - want[t].w[j]) <= 2e-5 * std::max(1.0, std::fabs(want[t].w[j]));
        }
        if (!ok && !tolerate_ties) {
            if (g_bad++ < 12)
                std::printf("MISMATCH %s ne=%d k=%d gate=%d bias=%d T=%d t=%d\n", what, n_expert, k, gate, (int) has_bias, T, t);
        } else if (!ok) {
            ++g_bad;
        }
    }
}

// The 512-expert sigmoid route, including a repeated token at a different offset and a tied row.
bool test_select() {
    constexpr int NE = 512, K = 10, T = 64;
    RouterArgs a;
    a.n_expert = NE, a.k = K, a.gate = RouterGate::Sigmoid, a.weight_scale = 1.25f;
    std::mt19937 rng(871);
    auto sample = [&] { return ((int) (rng() >> 8) - 8388608) / 8388608.f; };
    std::vector<float> l(T * NE), bias(NE);
    for (float& v : l) v = sample() * 2;
    for (float& v : bias) v = sample() / 32;
    std::fill_n(l.data(), NE, 0.25f);
    std::fill_n(bias.data(), 32, 0.5f);
    Dev<float> dx(l), db(bias), dw(T * K);
    Dev<int32_t> di(T * K);
    cudaStream_t st;
    cudaStreamCreate(&st);
    auto run = [&](int n, int offset) {
        router_select(dx.p + offset * NE, db.p, n, a, di.p, dw.p, st);
    };
    run(T, 0);
    cudaStreamSynchronize(st);
    const auto ids = di.down(T * K);
    const auto w = dw.down(T * K);
    const auto hash = [](const auto& v) {
        return basalt::core::fnv1a64(reinterpret_cast<const uint8_t*>(v.data()), v.size() * 4);
    };
    double abs_err = 0, rel = 0;
    bool ok = true;
    for (int t = 0; t < T; ++t) {
        const Pick want = host_pick(l.data() + t * NE, bias.data(), a);
        for (int j = 0; j < K; ++j) {
            ok &= ids[t * K + j] == want.ids[j];
            const double err = std::fabs(w[t * K + j] - want.w[j]);
            abs_err = std::max(abs_err, err);
            rel = std::max(rel, err / want.w[j]);
        }
    }
    std::printf("select vs FP64 max abs %.3g relative %.3g ids %016llx weights %016llx\n", abs_err, rel,
                (unsigned long long) hash(ids), (unsigned long long) hash(w));
    // Compare the fused selection and latent projection against the same tokens' independent calls.
    constexpr int D = 3072, L = 768;
    std::vector<float> x(32 * D);
    std::vector<uint16_t> lat(L * D);
    for (float& v : x) v = sample();
    for (auto& code : lat) {
        const float v = sample() / 32.f;
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        code = (uint16_t) (bits >> 16);
    }
    Dev<float> input(x), fused(32 * L), ref(32 * L);
    Dev<uint16_t> gate(lat);
    bf16_gemv_fp32_mmvf_multi(input.p, D, gate.p, ref.p, L, D, L, 32, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    const auto expected = ref.down(32 * L);
    for (int n : {1, 2, 3, 4, 6, 8, 12, 16, 32}) {
        cudaMemsetAsync(di.p, 0xff, n * K * sizeof(int32_t), st);
        cudaMemsetAsync(dw.p, 0xff, n * K * sizeof(float), st);
        cudaMemsetAsync(fused.p, 0xff, n * L * sizeof(float), st);
        router_select_latent(dx.p, db.p, n, a.weight_scale, di.p, dw.p, input.p, gate.p, fused.p, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        ok &= std::memcmp(di.down(n * K).data(), ids.data(), n * K * sizeof(int32_t)) == 0;
        ok &= std::memcmp(dw.down(n * K).data(), w.data(), n * K * sizeof(float)) == 0;
        ok &= std::memcmp(fused.down(n * L).data(), expected.data(), n * L * sizeof(float)) == 0;
    }
    std::printf("fused selection and latent projection: %s\n", ok ? "ok" : "FAIL");
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    for (int n : {1, 4, 16, 32, 64}) {
        const int off = T - n;
        run(n, off);
        cudaStreamSynchronize(st);
        ok &= std::memcmp(di.down(n * K).data(), ids.data() + off * K, n * K * sizeof(int32_t)) == 0;
        ok &= std::memcmp(dw.down(n * K).data(), w.data() + off * K, n * K * sizeof(float)) == 0;
        cudaEventRecord(start, st);
        for (int i = 0; i < 1000; ++i) run(n, off);
        cudaEventRecord(stop, st);
        cudaEventSynchronize(stop);
        float ms;
        cudaEventElapsedTime(&ms, start, stop);
        const double bytes = 4. * (NE * (n + 1) + 2 * n * K);
        std::printf("select n=%d %.3f us, %.2f effective GB/s\n", n, ms, bytes / (1000. * ms));
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(st);
    return ok && hash(ids) == 0x7e8c0b6bda6386baull && hash(w) == 0x3cdc1775669fde67ull && abs_err < 1e-6 &&
           cudaGetLastError() == cudaSuccess;
}

// A BF16 gate with three groups of four columns per thread. The FP32 gate holds the same values.
bool bf16_logits() {
    constexpr int E = 3072, NE = 512, T = 32;
    RouterArgs a;
    a.n_embd = E, a.n_expert = NE, a.k = 10, a.gate = RouterGate::Sigmoid;
    std::mt19937 rng(305);
    auto sample = [&] { return ((int) (rng() >> 8) - 8388608) / 8388608.f; };
    std::vector<float> gate(NE * E), x(T * E);
    std::vector<uint16_t> codes(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        const float v = sample() / 32.f;
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        u &= 0xffff0000u;
        codes[i] = (uint16_t) (u >> 16);
        std::memcpy(&gate[i], &u, sizeof(u));
    }
    for (float& v : x) v = sample();
    Dev<float> dx(x), dw(gate), y(NE * T), ref(NE * T);
    Dev<uint16_t> w(codes);
    router_logits(dx.p, dw.p, T, a, ref.p, nullptr);
    router_logits_bf16(dx.p, w.p, T, a, y.p, nullptr);
    auto expected = ref.down(NE * T), actual = y.down(NE * T);
    const size_t bytes = actual.size() * sizeof(float);
    // First eight tokens on the general BF16 kernel.
    const uint64_t hash = basalt::core::fnv1a64(reinterpret_cast<const uint8_t*>(actual.data()), 8 * NE * sizeof(float));
    double max_abs = 0., max_rel = 0.;
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < NE; ++e) {
            double sum = 0.;
            for (int i = 0; i < E; ++i) sum += (double) x[t * E + i] * gate[e * E + i];
            const double err = std::fabs(sum - actual[t * NE + e]);
            max_abs = std::max(max_abs, err);
            if (sum != 0.) max_rel = std::max(max_rel, err / std::fabs(sum));
        }
    }
    std::printf("BF16 router vs FP64: max abs %.3e relative %.3e, hash %016llx\n", max_abs, max_rel, (unsigned long long) hash);
    if (hash != 0xeb0f0bcf2787a8ddull || std::memcmp(actual.data(), expected.data(), bytes) || max_abs > 1e-5) return false;
    for (int n : {1, 2, 3, 4, 8, 16, 31}) {
        if (n <= 4) {
            cudaMemset(y.p, 0xff, n * NE * sizeof(float));
            router_logits_3072(dx.p + (T - n) * E, w.p, n, y.p, nullptr);
            if (std::memcmp(y.down(n * NE).data(), expected.data() + (T - n) * NE, (size_t) n * NE * sizeof(float))) return false;
            cudaMemset(y.p, 0xff, n * NE * sizeof(float));
        }
        router_logits_bf16(dx.p + (T - n) * E, w.p, n, a, y.p, nullptr);
        if (std::memcmp(y.down(n * NE).data(), expected.data() + (T - n) * NE, (size_t) n * NE * sizeof(float))) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool test_lookahead_mean_gate() {
    auto host_ahead = [](const float* logits, const float* bias, const RouterArgs& a, int k_ahead) {
        const int n = a.n_expert;
        std::vector<float> b(n);
        double sum_all = 0.0;
        int cnt = 0;
        for (int e = 0; e < n; ++e) {
            const float s = (a.gate == RouterGate::SqrtSoftplus)
                                ? std::sqrt(logits[e] > 20.f ? logits[e] : std::log1p(std::exp(logits[e])))
                                : (a.gate == RouterGate::Sigmoid ? 1.f / (1.f + std::exp(-logits[e])) : logits[e]);
            const float v = bias ? s + bias[e] : s;
            b[e] = std::isnan(v) ? -INFINITY : v;
            if (std::isfinite(b[e])) {
                sum_all += (double) b[e];
                ++cnt;
            }
        }
        const float mu = cnt > 0 ? (float) (sum_all / (double) cnt) : 0.f;
        double sum_sq = 0.0;
        for (int e = 0; e < n; ++e)
            if (std::isfinite(b[e])) {
                const float d = b[e] - mu;
                sum_sq += (double) (d * d);
            }
        const float sigma = cnt >= 2 ? std::sqrt((float) (sum_sq / (double) cnt)) : 0.f;
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return b[x] > b[y]; });
        std::vector<int32_t> out(k_ahead, -1);
        if (a.k == 1) {
            if (std::isfinite(b[idx[0]]) &&
                (n == 1 || (cnt >= 2 && sigma > 0.f && (b[idx[0]] - mu) >= kRouterAheadSpanSigma * sigma)))
                out[0] = idx[0];
            return out;
        }
        const float b_hi = b[idx[0]], b_lo = b[idx[a.k - 1]];
        if (std::isfinite(b_hi) && std::isfinite(b_lo) && b_hi > b_lo && cnt >= 2 && sigma > 0.f) {
            const float span = b_hi - b_lo;
            if (span >= kRouterAheadSpanSigma * sigma) {
                float sum = 0.f;
                for (int r = 0; r < a.k; ++r) sum += b[idx[r]] - b_lo;
                for (int r = 0; r < k_ahead; ++r) {
                    const float margin = b[idx[r]] - b_lo;
                    if (margin * (float) a.k >= sum && margin >= kRouterAheadMarginSigma * sigma) out[r] = idx[r];
                }
            }
        }
        return out;
    };
    auto to_bf16 = [](const std::vector<float>& f) {
        std::vector<uint16_t> u(f.size());
        for (size_t i = 0; i < f.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &f[i], sizeof(bits));
            u[i] = (uint16_t) (bits >> 16);
        }
        return u;
    };
    // 1. Controlled distributions (Softmax with zero gate_next so biased score == bias_next) + affine invariance.
    {
        constexpr int NE = 100, D = 256, K = 8, KA = 7;
        RouterArgs a;
        a.n_expert = NE;
        a.n_embd = D;
        a.k = K;
        a.gate = RouterGate::Softmax;
        a.weight_scale = 1.f;
        struct Case { const char* name; std::vector<float> top; int want_keep; };
        const std::vector<Case> cases = {
            {"linear", {8, 7, 6, 5, 4, 3, 2, 1}, 4},
            {"sharp5", {10, 9.5f, 9.2f, 9.0f, 8.8f, 1.0f, 0.8f, 0.5f}, 5},
            {"sharp2", {10, 9.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, 2},
            {"dom1",   {10, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, 1},
            {"flat",   {3, 3, 3, 3, 3, 3, 3, 3}, 0},
            {"allnan", {NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN}, 0},
        };
        const std::vector<float> x(D, 1.f), g0((size_t) NE * D, 0.f);
        Dev<float> dx(x), dg0(g0), dl(NE), dla(NE), dw(K);
        Dev<int32_t> di(K), dia(KA), dia_sep(KA);
        for (const auto& c : cases) {
            std::vector<float> bnext(NE, c.name[0] == 'a' ? NAN : (c.name[0] == 'f' ? 3.f : -10.f));
            for (int r = 0; r < K; ++r) bnext[7 + r * 3] = c.top[r];
            Dev<float> db(bnext);
            router_with_lookahead(dx.p, dg0.p, nullptr, dg0.p, db.p, 1, a, KA, dl.p, dla.p, di.p, dia.p, dw.p, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;
            const auto got = dia.down(KA);
            // Also verify standalone router_select_ahead (used by mixed BF16/FP32 fallback) matches bit-for-bit.
            router_select_ahead(dla.p, db.p, 1, a, KA, dia_sep.p, nullptr);
            if (cudaGetLastError() != cudaSuccess || dia_sep.down(KA) != got) {
                std::printf("router_select_ahead mismatch on %s\n", c.name);
                return false;
            }
            int kept = 0;
            for (int r = 0; r < KA; ++r) {
                if (got[r] >= 0) ++kept;
                const int32_t exp_id = (r < c.want_keep) ? (7 + r * 3) : -1;
                if (got[r] != exp_id) {
                    std::printf("lookahead_mean_gate %s r=%d got=%d want=%d\n", c.name, r, got[r], exp_id);
                    return false;
                }
            }
            if (kept != c.want_keep) return false;
            // Affine invariance: b' = 3.7 * b + 100.0 yields identical ahead_ids.
            if (c.want_keep > 0) {
                std::vector<float> baff(NE);
                for (int e = 0; e < NE; ++e) baff[e] = 3.7f * bnext[e] + 100.f;
                Dev<float> dba(baff);
                router_with_lookahead(dx.p, dg0.p, nullptr, dg0.p, dba.p, 1, a, KA, dl.p, dla.p, di.p, dia.p, dw.p, nullptr);
                if (cudaGetLastError() != cudaSuccess || dia.down(KA) != got) {
                    std::printf("lookahead_mean_gate affine invariance failed on %s\n", c.name);
                    return false;
                }
            }
        }
        // Low-span / uncertain token: top-k tightly bunched relative to full-layer sigma must emit 0.
        {
            std::vector<float> bflat(NE);
            for (int e = 0; e < NE; ++e) bflat[e] = -2.0f + 4.0f * (float) e / (float) NE;
            for (int r = 0; r < K; ++r) bflat[r] = 2.50f - 0.03f * (float) r;
            Dev<float> db(bflat);
            router_with_lookahead(dx.p, dg0.p, nullptr, dg0.p, db.p, 1, a, KA, dl.p, dla.p, di.p, dia.p, dw.p, nullptr);
            if (cudaGetLastError() != cudaSuccess) return false;
            const auto got = dia.down(KA);
            for (int r = 0; r < KA; ++r) {
                if (got[r] != -1) {
                    std::printf("lookahead_mean_gate low-span emitted r=%d id=%d\n", r, got[r]);
                    return false;
                }
            }
        }
    }
    // 2. Bitwise identity on layer L (FP32 and BF16) + exact host_ahead match across T={1,4,8} and ne={100,256}.
    std::mt19937 rng(20270102);
    std::normal_distribution<float> nrm(0.f, 1.f);
    for (int ne : {100, 256}) {
        for (int nd : {256, 5120}) {
            for (int T : {1, 4, 8}) {
                RouterArgs a;
                a.n_expert = ne;
                a.n_embd = nd;
                a.k = 8;
                a.gate = RouterGate::SqrtSoftplus;
                a.weight_scale = 1.5f;
                constexpr int KA = 7;
                std::vector<float> x((size_t) T * nd), g((size_t) ne * nd), gn((size_t) ne * nd), b(ne), bn(ne);
                for (auto& v : x) v = nrm(rng);
                for (auto& v : g) v = nrm(rng) * 1.5f / std::sqrt((float) nd);
                for (auto& v : gn) v = nrm(rng) * 1.5f / std::sqrt((float) nd);
                for (auto& v : b) v = nrm(rng) * 0.05f;
                for (auto& v : bn) v = nrm(rng) * 0.05f;
                // FP32
                {
                    Dev<float> dx(x), dg(g), dgn(gn), db(b), dbn(bn);
                    Dev<float> dl_ref((size_t) T * ne), dw_ref((size_t) T * a.k);
                    Dev<int32_t> di_ref((size_t) T * a.k);
                    router(dx.p, dg.p, db.p, T, a, dl_ref.p, di_ref.p, dw_ref.p, nullptr);
                    Dev<float> dl((size_t) T * ne), dla((size_t) T * ne), dw((size_t) T * a.k);
                    Dev<int32_t> di((size_t) T * a.k), dia((size_t) T * KA);
                    router_with_lookahead(dx.p, dg.p, db.p, dgn.p, dbn.p, T, a, KA, dl.p, dla.p, di.p, dia.p, dw.p, nullptr);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    const auto lref = dl_ref.down((size_t) T * ne), lgot = dl.down((size_t) T * ne);
                    const auto iref = di_ref.down((size_t) T * a.k), igot = di.down((size_t) T * a.k);
                    const auto wref = dw_ref.down((size_t) T * a.k), wgot = dw.down((size_t) T * a.k);
                    if (std::memcmp(lref.data(), lgot.data(), lref.size() * 4) != 0 || iref != igot ||
                        std::memcmp(wref.data(), wgot.data(), wref.size() * 4) != 0) {
                        std::printf("lookahead FP32 layer-L bitwise mismatch ne=%d nd=%d T=%d\n", ne, nd, T);
                        return false;
                    }
                    const auto la = dla.down((size_t) T * ne);
                    const auto ag = dia.down((size_t) T * KA);
                    Dev<int32_t> dia_sep((size_t) T * KA);
                    router_select_ahead(dla.p, dbn.p, T, a, KA, dia_sep.p, nullptr);
                    if (cudaGetLastError() != cudaSuccess || dia_sep.down((size_t) T * KA) != ag) {
                        std::printf("router_select_ahead BF16 parity mismatch ne=%d nd=%d T=%d\n", ne, nd, T);
                        return false;
                    }
                    for (int t = 0; t < T; ++t) {
                        const auto want = host_ahead(la.data() + (size_t) t * ne, bn.data(), a, KA);
                        for (int r = 0; r < KA; ++r)
                            if (ag[(size_t) t * KA + r] != want[r]) {
                                std::printf("lookahead FP32 ahead mismatch ne=%d nd=%d T=%d t=%d r=%d\n", ne, nd, T, t, r);
                                return false;
                            }
                    }
                }
                // BF16
                {
                    const auto gb = to_bf16(g), gnb = to_bf16(gn);
                    Dev<float> dx(x), db(b), dbn(bn);
                    Dev<uint16_t> dg(gb), dgn(gnb);
                    Dev<float> dl_ref((size_t) T * ne), dw_ref((size_t) T * a.k);
                    Dev<int32_t> di_ref((size_t) T * a.k);
                    router_bf16(dx.p, dg.p, db.p, T, a, dl_ref.p, di_ref.p, dw_ref.p, nullptr);
                    Dev<float> dl((size_t) T * ne), dla((size_t) T * ne), dw((size_t) T * a.k);
                    Dev<int32_t> di((size_t) T * a.k), dia((size_t) T * KA);
                    router_bf16_with_lookahead(dx.p, dg.p, db.p, dgn.p, dbn.p, T, a, KA, dl.p, dla.p, di.p, dia.p, dw.p, nullptr);
                    if (cudaGetLastError() != cudaSuccess) return false;
                    const auto lref = dl_ref.down((size_t) T * ne), lgot = dl.down((size_t) T * ne);
                    const auto iref = di_ref.down((size_t) T * a.k), igot = di.down((size_t) T * a.k);
                    const auto wref = dw_ref.down((size_t) T * a.k), wgot = dw.down((size_t) T * a.k);
                    if (std::memcmp(lref.data(), lgot.data(), lref.size() * 4) != 0 || iref != igot ||
                        std::memcmp(wref.data(), wgot.data(), wref.size() * 4) != 0) {
                        std::printf("lookahead BF16 layer-L bitwise mismatch ne=%d nd=%d T=%d\n", ne, nd, T);
                        return false;
                    }
                    const auto la = dla.down((size_t) T * ne);
                    const auto ag = dia.down((size_t) T * KA);
                    Dev<int32_t> dia_sep((size_t) T * KA);
                    router_select_ahead(dla.p, dbn.p, T, a, KA, dia_sep.p, nullptr);
                    if (cudaGetLastError() != cudaSuccess || dia_sep.down((size_t) T * KA) != ag) {
                        std::printf("router_select_ahead BF16 parity mismatch ne=%d nd=%d T=%d\n", ne, nd, T);
                        return false;
                    }
                    for (int t = 0; t < T; ++t) {
                        const auto want = host_ahead(la.data() + (size_t) t * ne, bn.data(), a, KA);
                        for (int r = 0; r < KA; ++r)
                            if (ag[(size_t) t * KA + r] != want[r]) {
                                std::printf("lookahead BF16 ahead mismatch ne=%d nd=%d T=%d t=%d r=%d\n", ne, nd, T, t, r);
                                return false;
                            }
                    }
                }
            }
        }
    }
    std::printf("lookahead_mean_gate: PASS\n");
    return true;
}

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("router_geometry_test: no CUDA device, skipped\n");
        return 77;
    }
    if (!test_select() || !bf16_logits()) return 1;
    // A bias smaller than half an ulp leaves the eighth place tied. One ulp breaks the tie.
    {
        constexpr int NE = 384, K = 8;
        RouterArgs a;
        a.n_expert = NE, a.k = K, a.gate = RouterGate::Softmax;
        std::vector<float> logits(NE), bias(NE);
        std::fill_n(logits.data(), K - 1, 2.f);
        logits[K - 1] = logits[NE - 1] = 1.f;
        Dev<float> dl(logits), dw(K);
        Dev<int32_t> di(K);
        for (float offset : {0x1p-25f, 0x1p-23f}) {
            bias[NE - 1] = offset;
            Dev<float> db(bias);
            router_select(dl.p, db.p, 1, a, di.p, dw.p, nullptr);
            if (cudaGetLastError() != cudaSuccess) return 1;
            const Pick want = host_pick(logits.data(), bias.data(), a);
            if (want.ids.back() != (offset == 0x1p-25f ? K - 1 : NE - 1)) return 1;
            compare("biased softmax", NE, K, (int) a.gate, true, 1, di.down(K), dw.down(K), {want}, false);
        }
    }
    // The largest selection spans exactly as many ranks as there are warp maxima.
    // First distribute tied winners across all warps, then put them all in the last warp.
    {
        constexpr int NE = 512, K = 16, T = 2;
        RouterArgs a;
        a.n_expert = NE, a.k = K, a.gate = RouterGate::Sigmoid, a.weight_scale = 1.25f;
        std::vector<float> logits(T * NE, -2.f);
        for (int j = 0; j < K; ++j) {
            logits[32 * j + 31 - j] = 1.f;
            logits[2 * NE - 1 - j] = 0.125f * j;
        }
        Dev<float> dl(logits), dw(T * K);
        Dev<int32_t> di(T * K);
        router_select(dl.p, nullptr, T, a, di.p, dw.p, nullptr);
        if (cudaGetLastError() != cudaSuccess) return 1;
        const std::vector<Pick> want = {host_pick(logits.data(), nullptr, a), host_pick(logits.data() + NE, nullptr, a)};
        compare("select", NE, K, (int) a.gate, false, T, di.down(T * K), dw.down(T * K), want, false);
    }
    std::mt19937 rng(20261219);
    std::normal_distribution<float> nrm(0.f, 1.f);
    const int counts[] = {16, 24, 40, 96, 100, 112, 120, 128, 160, 200, 256, 384, 480, 512};
    const int ks[] = {1, 4, 8};
    for (int ne : counts)
        for (int k : ks)
            for (int g = 0; g < 3; ++g)
                for (int has_bias = 0; has_bias < 2; ++has_bias)
                  for (int nd_embd : {256, 2304, 3072}) {   // 2304 and 3072 take the wide logits paths from 32 and 64 tokens
                    RouterArgs a;
                    a.n_expert = ne;
                    a.n_embd = nd_embd;
                    a.k = k;
                    a.gate = (RouterGate) g;
                    a.weight_scale = 1.25f;
                    std::vector<float> gate((size_t) ne * nd_embd), bias(ne);
                    for (auto& v : gate) v = nrm(rng) * 1.5f / std::sqrt((float) nd_embd);   // logits of order 1: no float ties in the sigmoid
                    for (auto& v : bias) v = nrm(rng) * 0.05f;
                    for (int T : {1, 3, 17, 40, 70}) {
                        std::vector<float> x((size_t) T * nd_embd);
                        for (auto& v : x) v = nrm(rng);
                        Dev<float> dg(gate), db(bias), dx(x), dl((size_t) T * ne), dw((size_t) T * k);
                        Dev<int32_t> di((size_t) T * k);
                        router(dx.p, dg.p, has_bias ? db.p : nullptr, T, a, dl.p, di.p, dw.p, nullptr);
                        if (cudaGetLastError() != cudaSuccess) {
                            std::printf("CUDA error ne=%d\n", ne);
                            return 1;
                        }
                        const auto logits = dl.down((size_t) T * ne);
                        std::vector<Pick> want;
                        for (int t = 0; t < T; ++t) want.push_back(host_pick(&logits[(size_t) t * ne], has_bias ? bias.data() : nullptr, a));
                        compare("router", ne, k, g, has_bias, T, di.down((size_t) T * k), dw.down((size_t) T * k), want, false);
                    }
                    // router_select on ties and NaNs: the lower index wins, a NaN expert is never chosen ahead of a number
                    {
                        const int T = 5;
                        std::vector<float> logits((size_t) T * ne);
                        for (int t = 0; t < T; ++t)
                            for (int e = 0; e < ne; ++e) {
                                float v = (float) (int) (rng() % 5) * 0.5f;   // a handful of equal scores
                                if (t == 3 && e % 7 == 0) v = NAN;
                                logits[(size_t) t * ne + e] = v;
                            }
                        for (int e = 0; e < ne; ++e) logits[(size_t) 4 * ne + e] = NAN;   // every expert NaN: ids 0..k-1
                        Dev<float> dl(logits), dw((size_t) T * k), db(bias);
                        Dev<int32_t> di((size_t) T * k);
                        router_select(dl.p, has_bias ? db.p : nullptr, T, a, di.p, dw.p, nullptr);
                        if (cudaGetLastError() != cudaSuccess) {
                            std::printf("CUDA error select ne=%d\n", ne);
                            return 1;
                        }
                        std::vector<Pick> want;
                        for (int t = 0; t < T; ++t) want.push_back(host_pick(&logits[(size_t) t * ne], has_bias ? bias.data() : nullptr, a));
                        // the all-NaN token has no finite weights to compare: only its ids
                        auto ids = di.down((size_t) T * k);
                        auto w = dw.down((size_t) T * k);
                        for (int j = 0; j < k; ++j) {
                            w[(size_t) 4 * k + j] = (float) want[4].w[j];
                            if (std::isnan(w[(size_t) 4 * k + j])) w[(size_t) 4 * k + j] = 0.f;
                        }
                        for (int j = 0; j < k; ++j)
                            if (std::isnan(want[4].w[j])) want[4].w[j] = 0.0;
                        compare("select", ne, k, g, has_bias, T, ids, w, want, false);
                    }
                }
    if (!test_lookahead_mean_gate()) return 1;
    std::printf("router_geometry_test: %ld tokens checked, %ld bad\n", g_checked, g_bad);
    return g_bad ? 1 : 0;
}
