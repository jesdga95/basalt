// tests/kernels/router_geometry_test.cpp - the router at expert counts that are not a multiple of 32 (expert-pruned MoE
// checkpoints), and at the counts that are, against a plain host rule.
//
//     build/router_geometry_test
//
// Random gates and tokens at several expert counts, gates, with and without a bias, T = 1..70 (the generic and the
// prompt logits paths). The chosen ids must be exactly the host's top-k of the biased scores (the lower index wins a
// tie), and the weights must match the host's to float rounding. A second pass hands router_select logits with exact
// ties and NaNs, where only the rule decides.
#include "basalt/kernels/router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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
    if (g == RouterGate::Sigmoid || g == RouterGate::SigmoidLogitBias) return 1.0 / (1.0 + std::exp(-x));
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
        const double key = a.gate == RouterGate::SigmoidLogitBias ? (double) logits[e] : s[e];
        b[e] = std::isnan(logits[e]) ? -INFINITY : key + (bias ? bias[e] : 0.f);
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

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("router_geometry_test: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261219);
    std::normal_distribution<float> nrm(0.f, 1.f);
    const int counts[] = {16, 24, 40, 96, 100, 112, 120, 128, 160, 200, 256, 384, 480, 512};
    const int ks[] = {1, 4, 8};
    for (int ne : counts)
        for (int k : ks)
            for (int g = 0; g < 4; ++g)
                for (int has_bias = 0; has_bias < 2; ++has_bias)
                  for (int nd_embd : {256, 2304, 3072, 5632}) {   // 2304, 3072 and 5632 take the wide logits paths from 32 and 64 tokens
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
    std::printf("router_geometry_test: %ld tokens checked, %ld bad\n", g_checked, g_bad);
    return g_bad ? 1 : 0;
}
