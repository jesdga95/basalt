// tests/kernels/sampler_parity.cpp - the test for the sampler chain.
//
// THE CHECK THAT MATTERS IS THAT THE ORDER IS OBSERVABLE.  A sampler in the wrong order still returns a valid token, so
// "it produced a token" proves nothing; and because temperature is MONOTONIC it does not change which tokens `top_k`
// keeps, so a top-k-only fixture cannot see the order either.  What it changes is `top_p`'s CUT: at T < 1 the
// distribution sharpens, the cumulative mass reaches p sooner, and fewer tokens survive.
//
// So this builds a fixture where that happens, computes the greedy pick under BOTH orders, and requires them to
// DIFFER - then requires the kernel to agree with the specified one.  Without the first half, the test would pass
// against either order.
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// The host reference for the specified order: top_k -> top_p -> temperature -> argmax.
// `temp_first` swaps the first and last stages, which is the intuitive-but-wrong order.
int reference_pick(const std::vector<float>& l, const basalt::kernels::SamplerParams& p, bool temp_first) {
    const int nv = (int) l.size();
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto val = [&](int v) { return temp_first ? l[(size_t) v] * inv_t : l[(size_t) v]; };

    std::vector<int> ids;
    const int k = p.top_k > 0 ? p.top_k : nv;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1;
        float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            if (best < 0 || val(v) > bv) { best = v; bv = val(v); }
        }
        taken[(size_t) best] = 1;
        ids.push_back(best);
    }
    if (p.top_p < 1.0f) {
        float mx = val(ids[0]);
        for (int v : ids) mx = std::fmax(mx, val(v));
        double sum = 0;
        for (int v : ids) sum += std::exp((double) val(v) - (double) mx);
        double cum = 0;
        int cut = (int) ids.size();
        for (size_t i = 0; i < ids.size(); ++i) {
            cum += std::exp((double) val(ids[i]) - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = (int) i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < (int) ids.size() ? p.min_keep : (int) ids.size();
        ids.resize((size_t) cut);
    }
    return ids[0];      // greedy: the largest SURVIVING logit, and `ids` is in descending order
}

// The number of survivors AFTER top_p, in the given order - the quantity the order actually changes.
int reference_cut(const std::vector<float>& l, const basalt::kernels::SamplerParams& p, bool temp_first) {
    const int nv = (int) l.size();
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto val = [&](int v) { return temp_first ? l[(size_t) v] * inv_t : l[(size_t) v]; };
    const int k = p.top_k > 0 ? p.top_k : nv;
    std::vector<int> ids;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            if (best < 0 || val(v) > bv) { best = v; bv = val(v); }
        }
        taken[(size_t) best] = 1; ids.push_back(best);
    }
    if (p.top_p < 1.0f) {
        float mx = val(ids[0]);
        for (int v : ids) mx = std::fmax(mx, val(v));
        double sum = 0;
        for (int v : ids) sum += std::exp((double) val(v) - (double) mx);
        double cum = 0;
        int cut = (int) ids.size();
        for (size_t i = 0; i < ids.size(); ++i) {
            cum += std::exp((double) val(ids[i]) - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = (int) i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < (int) ids.size() ? p.min_keep : (int) ids.size();
        return cut;
    }
    return (int) ids.size();
}

int run(const char* name, const std::vector<float>& logits, int n_tokens, const basalt::kernels::SamplerParams& p,
        const std::vector<int>& want, const std::vector<int>& hist = {}, int hist_len = 0) {
    float* d_l = nullptr;
    int* d_o = nullptr;
    check(cudaMalloc(&d_l, logits.size() * sizeof(float)), "malloc logits");
    check(cudaMalloc(&d_o, (size_t) n_tokens * sizeof(int)), "malloc out");
    check(cudaMemcpy(d_l, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    // -1 in every output slot first: a row the kernel leaves unwritten can never match (a verify window reads
    // every row, so "no output" is a wrong answer, not a skipped one)
    check(cudaMemset(d_o, 0xFF, (size_t) n_tokens * sizeof(int)), "fill out");
    int* d_h = nullptr;
    if (hist_len > 0) {
        check(cudaMalloc(&d_h, hist.size() * sizeof(int)), "malloc hist");
        check(cudaMemcpy(d_h, hist.data(), hist.size() * sizeof(int), cudaMemcpyHostToDevice), "copy hist");
    }
    basalt::kernels::sample_tokens(d_l, n_tokens, (int) (logits.size() / n_tokens), d_h, hist_len, p, d_o,
                                   nullptr);
    std::vector<int> got((size_t) n_tokens);
    check(cudaMemcpy(got.data(), d_o, got.size() * sizeof(int), cudaMemcpyDeviceToHost), "back");
    int bad = 0;
    for (int t = 0; t < n_tokens; ++t) if (got[(size_t) t] != want[(size_t) t]) ++bad;
    std::printf("  %-34s %s (%d of %d differ)", name, bad ? "*** WRONG ***" : "matches", bad, n_tokens);
    if (bad) std::printf("   first: want %d got %d", want[0], got[0]);
    std::printf("\n");
    cudaFree(d_l);
    cudaFree(d_o);
    if (d_h) cudaFree(d_h);
    return bad;
}

// The Philox draw, host side - a transcription of the kernel's `philox_uniform` so the SAMPLED pick (not
// just the greedy argmax) can be pinned against a reference.  `__umulhi(a, b)` is the high half of a 32x32
// multiply, spelled `(uint32_t)(((uint64_t) a * b) >> 32)` here.
struct PhiloxRound {
    uint32_t& c0; uint32_t& c1; uint32_t& c2; uint32_t& c3;
    void step(uint32_t k0, uint32_t k1) const {
        const uint32_t hi0 = (uint32_t) (((uint64_t) 0x9E3779B9u * c0) >> 32);
        const uint32_t hi1 = (uint32_t) (((uint64_t) 0xBB67AE85u * c2) >> 32);
        const uint32_t lo0 = 0x9E3779B9u * c0;
        const uint32_t lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
    }
};

float host_philox_uniform(uint64_t seed, uint64_t counter) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32);
    uint32_t c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    PhiloxRound r{c0, c1, c2, c3};
    for (int i = 0; i < 10; ++i) r.step((uint32_t) i, 0u);
    return (float) (c0 >> 8) * (1.0f / 16777216.0f);
}

int wide_reference(const std::vector<float>& l, const std::vector<int>& hist, const basalt::kernels::SamplerParams& p,
                   int row);

// The full SAMPLED chain, host side, in llama.cpp's order: penalties on the raw logits during the top_k selection
// (ties to the lowest index), top_p's cut in double over the top_k list, the min_p prefix cut on its survivors, the
// temperature, and one Philox draw at (seed, counter + row).  One penalties stage.
int sampled_reference(const std::vector<float>& l, const std::vector<int>& hist,
                      const basalt::kernels::SamplerParams& p, int row) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    auto count = [&](int v) { int c = 0; for (int h : hist) if (h == v) ++c; return c; };
    const int nv = (int) l.size();
    const int k = (p.top_k > 0 && p.top_k < nv) ? p.top_k : nv;   // as given; 0 (off) and wider: the whole row
    if (k > 64) return wide_reference(l, hist, p, row);             // the wide path's chunked sums
    std::vector<int> sel_ids;
    std::vector<float> sel_logit;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            const float s = penal(l[(size_t) v], count(v));
            if (best < 0 || s > bv) { best = v; bv = s; }
        }
        taken[(size_t) best] = 1;
        sel_ids.push_back(best); sel_logit.push_back(bv);
    }
    // llama.cpp's order: top_p over the whole top_k list, then min_p on its survivors
    const int n_sel = (int) sel_ids.size();
    int n_keep = n_sel;
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < n_sel; ++i) sum += std::exp((double) sel_logit[(size_t) i] - (double) sel_logit[0]);
        double cum = 0.0;
        int cut = n_sel;
        for (int i = 0; i < n_sel; ++i) {
            cum += std::exp((double) sel_logit[(size_t) i] - (double) sel_logit[0]) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < n_sel ? p.min_keep : n_sel;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel_logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel_logit[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto scaled = [&](int i) { return sel_logit[(size_t) i] * inv_t; };   // one penalties stage, before
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += std::exp((double) scaled(i) - (double) smx);
    const float u = host_philox_uniform(p.seed, p.counter + (uint64_t) row);
    double cum = 0.0;
    int pick = sel_ids[(size_t) (n_keep - 1)];
    for (int i = 0; i < n_keep; ++i) {
        cum += std::exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel_ids[(size_t) i]; break; }
    }
    return pick;
}

// The sampled chain's kept list, host side, as `sampled_reference` builds it: the top_k list in selection order cut
// by top_p, then by min_p.
std::vector<int> kept_reference(const std::vector<float>& l, const std::vector<int>& hist,
                                const basalt::kernels::SamplerParams& p) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    const int nv = (int) l.size();
    std::vector<int> cnt((size_t) nv, 0);
    if (p.penalty_last_n > 0) {
        const int n = (int) hist.size(), from = n > p.penalty_last_n ? n - p.penalty_last_n : 0;
        for (int i = from; i < n; ++i)
            if (hist[(size_t) i] >= 0 && hist[(size_t) i] < nv) ++cnt[(size_t) hist[(size_t) i]];
    }
    const int KMAX = 64;
    const int k = std::min(nv, (p.top_k > 0 && p.top_k < KMAX) ? p.top_k : KMAX);
    std::vector<int> ids;
    std::vector<float> sel;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            const float x = penal(l[(size_t) v], cnt[(size_t) v]);
            if (best < 0 || x > bv) { best = v; bv = x; }
        }
        taken[(size_t) best] = 1;
        ids.push_back(best); sel.push_back(bv);
    }
    const int n_sel = (int) sel.size();
    int n_keep = n_sel;
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < n_sel; ++i) sum += std::exp((double) sel[(size_t) i] - (double) sel[0]);
        double cum = 0.0;
        int cut = n_sel;
        for (int i = 0; i < n_sel; ++i) {
            cum += std::exp((double) sel[(size_t) i] - (double) sel[0]) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < n_sel ? p.min_keep : n_sel;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel[(size_t) i] < thresh) { n_keep = i; break; }
    }
    ids.resize((size_t) n_keep);
    return ids;
}

// Survivors after the min_p + top_p cuts, in the sampled chain - the quantity an order or a threshold
// actually changes, used to assert a fixture can SEE the feature before asserting the kernel matches.
int sampled_cut(const std::vector<float>& l, const std::vector<int>& hist, const basalt::kernels::SamplerParams& p) {
    auto penal = [&](float logit, int count) {
        if (count <= 0) return logit;
        if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
        logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
        return logit;
    };
    auto count = [&](int v) { int c = 0; for (int h : hist) if (h == v) ++c; return c; };
    const int nv = (int) l.size();
    const int k = (p.top_k > 0 && p.top_k < nv) ? p.top_k : nv;
    std::vector<float> sel;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = -1; float bv = 0;
        for (int v = 0; v < nv; ++v) {
            if (taken[(size_t) v]) continue;
            const float s = penal(l[(size_t) v], count(v));
            if (best < 0 || s > bv) { best = v; bv = s; }
        }
        taken[(size_t) best] = 1; sel.push_back(bv);
    }
    int n_minp = (int) sel.size();
    if (p.min_p > 0.0f) {
        const float thresh = sel[0] + std::log(p.min_p);
        for (int i = 0; i < (int) sel.size(); ++i)
            if (sel[(size_t) i] < thresh) { n_minp = i; break; }
    }
    if (p.top_p >= 1.0f) return n_minp;
    double sum = 0.0;
    for (int i = 0; i < n_minp; ++i) sum += std::exp((double) sel[(size_t) i] - (double) sel[0]);
    double cum = 0.0;
    int cut = n_minp;
    for (int i = 0; i < n_minp; ++i) {
        cum += std::exp((double) sel[(size_t) i] - (double) sel[0]) / sum;
        if (cum >= (double) p.top_p) { cut = i + 1; break; }
    }
    if (cut < p.min_keep) cut = p.min_keep < n_minp ? p.min_keep : n_minp;
    return cut;
}

// ---- the kernel's own semantics, for the fixtures ----
//
// `sampled_reference` picks the first unpicked logit even when it is -inf or NaN; the kernels never pick either, and
// a round that finds nothing stores id 0 with a -inf logit (and later rounds treat id 0 as taken, as the kernels do)
// The mirror below follows the kernels, so rows with -inf, NaN, +inf and more requested than finite logits
// can be pinned exactly.  On rows without those it is `sampled_reference`.
struct SelList {
    std::vector<int> ids;
    std::vector<float> logit;
};

// The top_k list for one row: `window` is the counted history (the row's last penalty_last_n).
SelList mirror_select(const float* l, int nv, const std::vector<int>& window, const basalt::kernels::SamplerParams& p,
                      int k) {
    std::vector<float> s((size_t) nv);
    for (int v = 0; v < nv; ++v) {
        int c = 0;
        for (int h : window) c += h == v;
        float x = l[v];
        if (c > 0) {
            if (x <= 0.0f) x *= p.penalty_repeat; else x /= p.penalty_repeat;
            x -= (float) c * p.penalty_freq + (c > 0 ? 1.0f : 0.0f) * p.penalty_present;
        }
        s[(size_t) v] = x;
    }
    SelList out;
    std::vector<char> taken((size_t) nv, 0);
    for (int i = 0; i < k; ++i) {
        int best = nv;
        float bv = -std::numeric_limits<float>::infinity();
        for (int v = 0; v < nv; ++v)
            if (!taken[(size_t) v] && s[(size_t) v] > bv) { bv = s[(size_t) v]; best = v; }
        const int id = best < nv ? best : 0;
        taken[(size_t) id] = 1;
        out.ids.push_back(id);
        out.logit.push_back(bv);
    }
    return out;
}

// The tail over a list (its first `k` entries): top_p, min_p, temperature, the Philox draw.
int mirror_pick(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, int row) {
    int n_keep = k;
    float mx = sel.logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel.logit[(size_t) i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sel.logit[(size_t) i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel.logit[(size_t) i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel.logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel.logit[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    auto scaled = [&](int i) { return sel.logit[(size_t) i] * inv_t; };
    float smx = scaled(0);
    for (int i = 1; i < n_keep; ++i) smx = std::fmax(smx, scaled(i));
    double sum = 0.0;
    for (int i = 0; i < n_keep; ++i) sum += std::exp((double) scaled(i) - (double) smx);
    const float u = host_philox_uniform(p.seed, p.counter + (uint64_t) row);
    double cum = 0.0;
    int pick = sel.ids[(size_t) (n_keep > 0 ? n_keep - 1 : 0)];
    for (int i = 0; i < n_keep; ++i) {
        cum += std::exp((double) scaled(i) - (double) smx) / sum;
        if ((double) u < cum) { pick = sel.ids[(size_t) i]; break; }
    }
    return pick;
}

int sampled_k(int top_k, int nv) { return (top_k > 0 && top_k < nv) ? top_k : nv; }

// The whole row in the selection order, as `mirror_select` would list it with k = nv: the selectable pairs (not NaN,
// not -inf) by value, a tie to the lower id (-0 and +0 compare equal), then the sentinels (-inf, id 0).  A sort, so a
// row of the engine's vocabulary is listed in full.
SelList mirror_sorted(const float* l, int nv, const std::vector<int>& window, const basalt::kernels::SamplerParams& p) {
    std::vector<float> s((size_t) nv);
    std::vector<int> cnt((size_t) nv, 0);
    for (int h : window)
        if (h >= 0 && h < nv) ++cnt[(size_t) h];
    for (int v = 0; v < nv; ++v) {
        float x = l[v];
        const int c = cnt[(size_t) v];
        if (c > 0) {
            if (x <= 0.0f) x *= p.penalty_repeat; else x /= p.penalty_repeat;
            x -= (float) c * p.penalty_freq + (c > 0 ? 1.0f : 0.0f) * p.penalty_present;
        }
        s[(size_t) v] = x;
    }
    std::vector<int> ids;
    for (int v = 0; v < nv; ++v)
        if (s[(size_t) v] > -std::numeric_limits<float>::infinity()) ids.push_back(v);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return s[(size_t) a] > s[(size_t) b]; });
    SelList out;
    for (int v : ids) {
        out.ids.push_back(v);
        out.logit.push_back(s[(size_t) v]);
    }
    while ((int) out.ids.size() < nv) {
        out.ids.push_back(0);
        out.logit.push_back(-std::numeric_limits<float>::infinity());
    }
    return out;
}

// The final probability of `q` under the tail over a list (its first `k` entries), in double: top_p, min_p,
// temperature as mirror_pick runs them; 0 outside the survivors.
double mirror_prob(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, int q) {
    int n_keep = k;
    float mx = sel.logit[0];
    for (int i = 1; i < k; ++i) mx = std::fmax(mx, sel.logit[(size_t) i]);
    if (p.top_p < 1.0f) {
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += std::exp((double) sel.logit[(size_t) i] - (double) mx);
        double cum = 0.0;
        int cut = k;
        for (int i = 0; i < k; ++i) {
            cum += std::exp((double) sel.logit[(size_t) i] - (double) mx) / sum;
            if (cum >= (double) p.top_p) { cut = i + 1; break; }
        }
        if (cut < p.min_keep) cut = p.min_keep < k ? p.min_keep : k;
        n_keep = cut;
    }
    if (p.min_p > 0.0f) {
        const float thresh = sel.logit[0] + std::log(p.min_p);
        for (int i = 0; i < n_keep; ++i)
            if (sel.logit[(size_t) i] < thresh) { n_keep = i; break; }
    }
    const float inv_t = 1.0f / p.temperature;   // the scaled logit is a float product, as in the kernel
    double smx = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_keep; ++i) smx = std::fmax(smx, (double) (sel.logit[(size_t) i] * inv_t));
    double sum = 0.0, pq = 0.0;
    for (int i = 0; i < n_keep; ++i) {
        const double e = std::exp((double) (sel.logit[(size_t) i] * inv_t) - smx);
        sum += e;
        if (sel.ids[(size_t) i] == q) pq = e;
    }
    return n_keep > 0 ? pq / sum : 0.0;
}

// The wide path (sampler_wide_*_kernel) over a list's first k entries: the chain of mirror_pick with its sums chunked
// as the kernels run them.  Chunk c of a length n is [c C, (c + 1) C), C = ceil(n / 1024), summed in order; the 1,024
// chunk sums are combined by the scan kernel's fixed tree (an inclusive scan of 32 per warp by shuffles up 1, 2, 4, 8,
// 16, the same over the 32 warp totals); a cumulative value is its chunk's prefix plus its run in the chunk, and a
// crossing is tested against the threshold times the total.
constexpr int kWideChunks = 1024;

struct WideSums {
    std::vector<double> pre;   // each chunk's prefix
    double total = 0.0;
};

WideSums wide_sums(const std::vector<double>& e, int n) {
    const int C = (n + kWideChunks - 1) / kWideChunks;
    std::vector<double> incl((size_t) kWideChunks, 0.0);
    for (int c = 0; c < kWideChunks; ++c) {
        const int lo = std::min(n, c * C), hi = std::min(n, lo + C);
        double s = 0.0;
        for (int i = lo; i < hi; ++i) s += e[(size_t) i];
        incl[(size_t) c] = s;
    }
    auto scan32 = [](double* v) {
        for (int off = 1; off < 32; off <<= 1) {
            double nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = l >= off ? v[l] + v[l - off] : v[l];
            std::copy(nxt, nxt + 32, v);
        }
    };
    for (int w = 0; w < 32; ++w) scan32(incl.data() + 32 * w);
    double tot[32];
    for (int w = 0; w < 32; ++w) tot[w] = incl[(size_t) (32 * w + 31)];
    scan32(tot);
    WideSums out;
    out.pre.assign((size_t) kWideChunks, 0.0);
    for (int c = 0; c < kWideChunks; ++c) {
        const int w = c >> 5, l = c & 31;
        out.pre[(size_t) c] = (w > 0 ? tot[w - 1] : 0.0) + (l > 0 ? incl[(size_t) c - 1] : 0.0);
    }
    out.total = tot[31];
    return out;
}

// the first i < n whose cumulative value meets thr (strict: thr < cum; else cum >= thr), or n
int wide_first(const std::vector<double>& e, int n, const WideSums& ws, double thr, bool strict) {
    const int C = (n + kWideChunks - 1) / kWideChunks;
    for (int c = 0; c < kWideChunks; ++c) {
        const int lo = std::min(n, c * C), hi = std::min(n, lo + C);
        double cum = ws.pre[(size_t) c];
        for (int i = lo; i < hi; ++i) {
            cum += e[(size_t) i];
            if (strict ? thr < cum : cum >= thr) return i;
        }
    }
    return n;
}

// the kept prefix, the temperature pass's terms (e) and their sums, as the wide path leaves them
int wide_tail(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, std::vector<double>& e, WideSums& s2) {
    const float x0 = sel.logit[0];
    e.assign((size_t) k, 0.0);
    int cut = k, below = k;
    if (p.top_p < 1.0f) {
        for (int i = 0; i < k; ++i) e[(size_t) i] = std::exp((double) sel.logit[(size_t) i] - (double) x0);
        const WideSums s1 = wide_sums(e, k);
        cut = wide_first(e, k, s1, (double) p.top_p * s1.total, false);
    }
    if (p.min_p > 0.0f) {
        const float thresh = x0 + std::log(p.min_p);
        for (int i = 0; i < k; ++i)
            if (sel.logit[(size_t) i] < thresh) { below = i; break; }
    }
    int n_keep = cut < k ? cut + 1 : k;
    if (n_keep < p.min_keep) n_keep = p.min_keep < k ? p.min_keep : k;
    n_keep = std::min(n_keep, below);
    const float inv_t = p.temperature > 0.0f ? 1.0f / p.temperature : 0.0f;
    const float smx = x0 * inv_t;
    for (int i = 0; i < n_keep; ++i) e[(size_t) i] = std::exp((double) (sel.logit[(size_t) i] * inv_t) - (double) smx);
    s2 = wide_sums(e, n_keep);
    return n_keep;
}

int mirror_pick_wide(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, int row) {
    if (!(sel.logit[0] > -std::numeric_limits<float>::infinity())) return 0;
    std::vector<double> e;
    WideSums s2;
    const int n_keep = wide_tail(sel, k, p, e, s2);
    const double u = (double) host_philox_uniform(p.seed, p.counter + (uint64_t) row);
    const int found = wide_first(e, n_keep, s2, u * s2.total, true);
    const int pi = found < n_keep ? found : (n_keep > 0 ? n_keep - 1 : 0);
    return sel.logit[(size_t) pi] > -std::numeric_limits<float>::infinity() ? sel.ids[(size_t) pi] : 0;
}

double mirror_prob_wide(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, int q) {
    std::vector<double> e;
    WideSums s2;
    const int n_keep = wide_tail(sel, k, p, e, s2);
    for (int i = 0; i < n_keep; ++i)
        if (sel.ids[(size_t) i] == q) return e[(size_t) i] / s2.total;
    return 0.0;
}

int wide_reference(const std::vector<float>& l, const std::vector<int>& hist, const basalt::kernels::SamplerParams& p,
                   int row) {
    const int nv = (int) l.size();
    const int k = (p.top_k > 0 && p.top_k < nv) ? p.top_k : nv;
    return mirror_pick_wide(mirror_sorted(l.data(), nv, hist, p), k, p, row);
}

// the path the engine takes for a list of k: the top_k kernels up to 64, the wide path past it
int mirror_pick_any(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, int row) {
    return k > 64 ? mirror_pick_wide(sel, k, p, row) : mirror_pick(sel, k, p, row);
}
double mirror_prob_any(const SelList& sel, int k, const basalt::kernels::SamplerParams& p, int q) {
    return k > 64 ? mirror_prob_wide(sel, k, p, q) : mirror_prob(sel, k, p, q);
}

// The probe (sample_tokens_probe): the same picks as sample_tokens, bit for bit; each row's query probability against
// the double reference; a row's probability the same whatever the window it is in.  Real vocabulary, random rows.
int probe_parity() {
    const int NV = 248320;
    int bad = 0;
    std::mt19937 rng(4242);
    std::normal_distribution<float> g(0.0f, 3.0f);
    struct Case { const char* name; int top_k; float top_p, min_p, temp; };
    const Case cases[] = {{"top_k 20, top_p .95, temp 0.6", 20, 0.95f, 0.0f, 0.6f},
                          {"top_k 20, top_p .95, temp 1.0", 20, 0.95f, 0.0f, 1.0f},
                          {"top_k 64, min_p .05, temp 1.5", 64, 1.0f, 0.05f, 1.5f},
                          {"top_k 0 (all), top_p .95, temp 0.6", 0, 0.95f, 0.0f, 0.6f},
                          {"top_k 1000, min_p .05, temp 1.5", 1000, 1.0f, 0.05f, 1.5f},
                          {"top_k 0 (all), top_p 1, temp 1.0", 0, 1.0f, 0.0f, 1.0f}};
    for (int T : {7, 70}) {   // 70 rows: the one-block kernel
        std::vector<float> l((size_t) NV * T);
        for (auto& v : l) v = g(rng);
        for (int t = 0; t < T; t += 2) l[(size_t) t * NV + (size_t) (t * 977) % NV] += 14.0f + (float) t;   // peaked rows
        float* d_l = nullptr;
        int *d_o = nullptr, *d_r = nullptr, *d_q = nullptr;
        float* d_p = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "probe logits");
        check(cudaMalloc(&d_o, (size_t) T * sizeof(int)), "probe out");
        check(cudaMalloc(&d_r, (size_t) T * sizeof(int)), "probe ref out");
        check(cudaMalloc(&d_q, (size_t) T * sizeof(int)), "probe query");
        check(cudaMalloc(&d_p, (size_t) T * sizeof(float)), "probe probs");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "probe copy");
        for (const Case& c : cases) {
            basalt::kernels::SamplerParams p;
            p.top_k = c.top_k; p.top_p = c.top_p; p.min_p = c.min_p; p.temperature = c.temp; p.seed = 77; p.counter = 1000;
            const int k = sampled_k(p.top_k, NV);
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t) lists.push_back(mirror_sorted(l.data() + (size_t) t * NV, NV, {}, p));
            // per row: the top token, the second, the last of the list, and a token past it (the whole row: the
            // 900th), in turn
            std::vector<int> q((size_t) T);
            for (int t = 0; t < T; ++t) {
                const int m = t % 4;
                const SelList& sl = lists[(size_t) t];
                q[(size_t) t] = m == 0 ? sl.ids[0] : m == 1 ? sl.ids[1] : m == 2 ? sl.ids[(size_t) k - 1]
                              : sl.ids[(size_t) (k < NV ? k : 900)];
            }
            const int nq = T - 1;   // as the verifier asks: the last row has no draft
            check(cudaMemcpy(d_q, q.data(), (size_t) T * sizeof(int), cudaMemcpyHostToDevice), "probe query copy");
            check(cudaMemset(d_p, 0xFF, (size_t) T * sizeof(float)), "probe fill");
            basalt::kernels::sample_tokens(d_l, T, NV, nullptr, 0, p, d_r, nullptr);
            basalt::kernels::sample_tokens_probe(d_l, T, NV, nullptr, 0, p, d_o, d_q, nq, d_p, nullptr);
            check(cudaDeviceSynchronize(), "probe sync");
            std::vector<int> ref((size_t) T), got((size_t) T);
            std::vector<float> pr((size_t) T);
            check(cudaMemcpy(ref.data(), d_r, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "probe back");
            check(cudaMemcpy(got.data(), d_o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "probe back");
            check(cudaMemcpy(pr.data(), d_p, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost), "probe back");
            int pick_diff = 0, untouched = 0;
            double max_abs = 0.0, max_rel = 0.0;
            for (int t = 0; t < T; ++t) {
                if (got[(size_t) t] != ref[(size_t) t]) ++pick_diff;
                if (t >= nq) {
                    uint32_t bits;
                    std::memcpy(&bits, &pr[(size_t) t], 4);
                    if (bits != 0xFFFFFFFFu) ++untouched;   // a row past n_query is not written
                    continue;
                }
                const double want = mirror_prob_any(lists[(size_t) t], k, p, q[(size_t) t]);
                const double e = std::fabs((double) pr[(size_t) t] - want);
                max_abs = std::max(max_abs, e);
                if (want > 0.0) max_rel = std::max(max_rel, e / want);
                if ((want == 0.0) != (pr[(size_t) t] == 0.0f)) ++pick_diff;
            }
            // width: each row alone gives the same probability, bit for bit
            int width_diff = 0;
            for (int t = 0; t < std::min(nq, 8); ++t) {
                basalt::kernels::SamplerParams p1 = p;
                p1.counter = p.counter + (uint64_t) t;
                basalt::kernels::sample_tokens_probe(d_l + (size_t) t * NV, 1, NV, nullptr, 0, p1, d_o, d_q + t, 1, d_p, nullptr);
                float one = 0.0f;
                int pick1 = 0;
                check(cudaMemcpy(&one, d_p, 4, cudaMemcpyDeviceToHost), "probe width back");
                check(cudaMemcpy(&pick1, d_o, 4, cudaMemcpyDeviceToHost), "probe width back");
                if (std::memcmp(&one, &pr[(size_t) t], 4) != 0 || pick1 != ref[(size_t) t]) ++width_diff;
            }
            const bool fail = pick_diff > 0 || untouched > 0 || width_diff > 0 || max_abs > 1e-6;
            std::printf("  probe %2d rows, %-30s picks %s, prob max abs %.2e rel %.2e vs double, width %s%s\n", T, c.name,
                        pick_diff ? "DIFFER" : "identical", max_abs, max_rel, width_diff ? "DIFFERS" : "identical",
                        fail ? "  *** WRONG ***" : "");
            bad += fail ? 1 : 0;
        }
        cudaFree(d_l); cudaFree(d_o); cudaFree(d_r); cudaFree(d_q); cudaFree(d_p);
    }
    return bad;
}

// Rows uploaded once and sampled under many parameter sets: `sample` returns the picks of one launch on `stream`
// (nullptr: the legacy stream), -1 prefilled as in `run`.
struct DeviceRows {
    float* l = nullptr;
    int* h = nullptr;
    int* o = nullptr;
    int n_tokens = 0, nv = 0, hist_len = 0;
    DeviceRows(const std::vector<float>& logits, int n_tokens_, const std::vector<int>& hist, int hist_len_)
        : n_tokens(n_tokens_), nv((int) (logits.size() / (size_t) n_tokens_)), hist_len(hist_len_) {
        check(cudaMalloc(&l, logits.size() * sizeof(float)), "malloc logits");
        check(cudaMalloc(&o, (size_t) n_tokens * sizeof(int)), "malloc out");
        check(cudaMemcpy(l, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
        if (hist_len > 0) {
            check(cudaMalloc(&h, hist.size() * sizeof(int)), "malloc hist");
            check(cudaMemcpy(h, hist.data(), hist.size() * sizeof(int), cudaMemcpyHostToDevice), "copy hist");
        }
    }
    DeviceRows(const DeviceRows&) = delete;
    DeviceRows& operator=(const DeviceRows&) = delete;
    ~DeviceRows() {
        cudaFree(l);
        cudaFree(o);
        if (h) cudaFree(h);
    }
    std::vector<int> sample(const basalt::kernels::SamplerParams& p, cudaStream_t stream) {
        check(cudaMemset(o, 0xFF, (size_t) n_tokens * sizeof(int)), "fill out");
        basalt::kernels::sample_tokens(l, n_tokens, nv, h, hist_len, p, o, stream);
        if (stream != nullptr) check(cudaStreamSynchronize(stream), "stream sync");
        std::vector<int> got((size_t) n_tokens);
        check(cudaMemcpy(got.data(), o, got.size() * sizeof(int), cudaMemcpyDeviceToHost), "back");
        return got;
    }
};

// The counted window of row t: the last min(penalty_last_n, hist_len) entries (none without penalties).
std::vector<int> window_of(const std::vector<int>& hist, int hist_len, int t, int last_n) {
    if (hist_len <= 0 || last_n <= 0) return {};
    const int h = std::min(last_n, hist_len);
    const int* row = hist.data() + (size_t) t * hist_len;
    return std::vector<int>(row + (hist_len - h), row + hist_len);
}

// `--bench`: the sampled path alone at the engine's vocabulary, per call, on the path the environment selects.
void bench_sampled() {
    const int NV = 248320;
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(20);
    std::normal_distribution<float> g(0.0f, 3.0f);
    for (int T : {1, 4, 8}) {
        std::vector<float> l((size_t) NV * T);
        for (auto& v : l) v = g(rng);
        float* d_l = nullptr;
        int* d_o = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "bench logits");
        check(cudaMalloc(&d_o, (size_t) T * sizeof(int)), "bench out");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "bench copy");
        for (int k : {20, 64, 1000, 0}) {   // 1000 and 0 (the whole vocabulary): the wide path
            basalt::kernels::SamplerParams p;
            p.top_k = k; p.top_p = 0.95f; p.temperature = 0.7f; p.seed = 1;
            for (int w = 0; w < 3; ++w) basalt::kernels::sample_tokens(d_l, T, NV, nullptr, 0, p, d_o, s);
            check(cudaStreamSynchronize(s), "bench warmup");
            cudaEvent_t e0, e1;
            check(cudaEventCreate(&e0), "event");
            check(cudaEventCreate(&e1), "event");
            const int iters = 50;
            check(cudaEventRecord(e0, s), "record");
            for (int it = 0; it < iters; ++it) {
                p.counter = (uint64_t) it;
                basalt::kernels::sample_tokens(d_l, T, NV, nullptr, 0, p, d_o, s);
            }
            check(cudaEventRecord(e1, s), "record");
            check(cudaEventSynchronize(e1), "bench sync");
            float ms = 0.0f;
            check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  bench: n_vocab %d, rows %d, top_k %4d, top_p 0.95: %8.1f us per call\n", NV, T, k,
                        1000.0 * (double) ms / iters);
            int* d_q = nullptr;
            float* d_p = nullptr;
            check(cudaMalloc(&d_q, (size_t) T * sizeof(int)), "bench query");
            check(cudaMalloc(&d_p, (size_t) T * sizeof(float)), "bench probs");
            check(cudaMemset(d_q, 0, (size_t) T * sizeof(int)), "bench query fill");
            check(cudaEventRecord(e0, s), "record");
            for (int it = 0; it < iters; ++it) {
                p.counter = (uint64_t) it;
                basalt::kernels::sample_tokens_probe(d_l, T, NV, nullptr, 0, p, d_o, d_q, T, d_p, s);
            }
            check(cudaEventRecord(e1, s), "record");
            check(cudaEventSynchronize(e1), "bench sync");
            check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            std::printf("  bench: the same with the query probe:              %8.1f us per call\n",
                        1000.0 * (double) ms / iters);
            cudaFree(d_q);
            cudaFree(d_p);
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
        }
        cudaFree(d_l);
        cudaFree(d_o);
    }
    cudaStreamDestroy(s);
}

// `--split`: the one-launch splits (sample_tokens_split 1, 2) and the wide path (3, at every length) against the
// two-launch split (0) on random rows at real and edge geometry: the same picks and the same probe probabilities, bit
// for bit.  A list longer than 64 takes the wide path in every split.  On narrow lists the splits 0..2 also hand out
// the same kept lists (top_ids), which hold the pick and match the host chain on rows without a bias or -inf.
// `bench`: then the per-call time of each at the engine's vocabulary and the default chain (top_k 20, top_p 0.95,
// temperature 0.6), rows 1..8, and the engine's split with its kept lists out.
int split_parity(bool bench) {
    using namespace basalt::kernels;
    int bad = 0;
    std::mt19937 rng(91);
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    const int max_t = 8, H = 80;
    constexpr int kSplits = 4;
    int* d_o[kSplits] = {};
    float* d_p[kSplits] = {};
    int* d_top[kSplits] = {};
    const int NTOP = 8;
    int* d_q = nullptr;
    int* d_h = nullptr;
    float* d_b = nullptr;
    float* d_l = nullptr;
    for (int v = 0; v < kSplits; ++v) {
        check(cudaMalloc(&d_o[v], max_t * sizeof(int)), "out");
        check(cudaMalloc(&d_p[v], max_t * sizeof(float)), "probs");
        check(cudaMalloc(&d_top[v], (size_t) max_t * NTOP * sizeof(int)), "kept lists");
    }
    const int vocabs[] = {248320, 262144, 106299, 4097, 4096, 300, 20, 7};
    const int max_nv = 262144;
    check(cudaMalloc(&d_q, max_t * sizeof(int)), "query");
    check(cudaMalloc(&d_h, (size_t) max_t * H * sizeof(int)), "history");
    check(cudaMalloc(&d_b, (size_t) max_nv * sizeof(float)), "bias");
    check(cudaMalloc(&d_l, (size_t) max_t * max_nv * sizeof(float)), "logits");
    int ncase = 0, nfail = 0, nref = 0, nref_fail = 0;
    for (int nv : vocabs) {
        for (int c = 0; c < 40; ++c) {
            const int T = 1 + c % max_t;
            std::normal_distribution<float> g(0.0f, c % 3 == 0 ? 1.0f : 4.0f);
            std::vector<float> l((size_t) T * nv);
            for (auto& v : l) v = g(rng);
            if (c % 4 == 1) for (auto& v : l) v = std::round(v * 4.0f) / 4.0f;            // many exact ties
            if (c % 7 == 2) for (size_t i = 0; i < l.size(); i += 3) l[i] = l[0];        // a wide tie
            if (c % 9 == 4) for (size_t i = 0; i < l.size(); i += 5) l[i] = -std::numeric_limits<float>::infinity();
            SamplerParams p;
            const int tk[] = {20, 0, 1, 64, 5, 20, 100, 40};
            p.top_k = tk[c % 8];
            p.top_p = (c % 5 == 0) ? 1.0f : (c % 5 == 3 ? 0.5f : 0.95f);
            p.min_p = (c % 6 == 3) ? 0.05f : 0.0f;
            p.temperature = (c % 4 == 2) ? 1.3f : 0.6f;
            p.seed = 5000 + (uint64_t) c;
            p.counter = (uint64_t) (rng() % 100000);
            const bool pen = c % 3 == 1;
            std::vector<int> hist((size_t) T * H, -1);
            if (pen) {
                p.penalty_last_n = 64; p.penalty_repeat = 1.1f; p.penalty_freq = 0.05f; p.penalty_present = 0.3f;
                for (auto& v : hist) v = (int) (rng() % (unsigned) std::min(nv, 6000)) - 3;   // some ids out of range
            }
            const bool bias = c % 10 == 7;
            if (bias) {
                std::vector<float> b((size_t) nv, 0.0f);
                for (int i = 0; i < nv; i += 13) b[(size_t) i] = (i % 2) ? 2.5f : -std::numeric_limits<float>::infinity();
                check(cudaMemcpy(d_b, b.data(), (size_t) nv * 4, cudaMemcpyHostToDevice), "bias");
                p.logit_bias = d_b;
            }
            std::vector<int> q((size_t) T);
            for (int t = 0; t < T; ++t) q[(size_t) t] = (int) (rng() % (unsigned) nv);
            check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
            check(cudaMemcpy(d_h, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice), "history");
            check(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "query");
            std::vector<int> o[kSplits], top[kSplits];
            std::vector<uint32_t> pb[kSplits];
            const bool narrow = sampled_k(p.top_k, nv) <= 64;   // the wide path keeps no list
            for (int v = 0; v < kSplits; ++v) {
                check(cudaMemset(d_p[v], 0xff, max_t * sizeof(float)), "probs fill");
                check(cudaMemset(d_top[v], 0x7f, (size_t) max_t * NTOP * sizeof(int)), "kept lists fill");
                SamplerParams pv = p;
                if (narrow && v < 3) { pv.top_ids = d_top[v]; pv.n_top = NTOP; }
                sample_tokens_split(v, d_l, T, nv, pen ? d_h : nullptr, pen ? H : 0, pv, d_o[v], d_q, T, d_p[v], s);
                check(cudaStreamSynchronize(s), "sync");
                o[v].resize((size_t) T);
                pb[v].resize((size_t) T);
                top[v].resize((size_t) T * NTOP);
                check(cudaMemcpy(o[v].data(), d_o[v], (size_t) T * 4, cudaMemcpyDeviceToHost), "out");
                check(cudaMemcpy(pb[v].data(), d_p[v], (size_t) T * 4, cudaMemcpyDeviceToHost), "probs");
                check(cudaMemcpy(top[v].data(), d_top[v], top[v].size() * 4, cudaMemcpyDeviceToHost), "kept lists");
            }
            ++ncase;
            for (int v = 1; v < kSplits; ++v) {
                bool same = o[v] == o[0];
                for (int t = 0; t < T && same; ++t) {
                    if (v < 3 || !narrow) { same = pb[v][(size_t) t] == pb[0][(size_t) t]; continue; }
                    float a, b;   // the wide path's chunked sums: the same probability to a float's last bit or two
                    std::memcpy(&a, &pb[v][(size_t) t], 4);
                    std::memcpy(&b, &pb[0][(size_t) t], 4);
                    same = (std::isnan(a) && std::isnan(b)) || std::fabs((double) a - (double) b) <= 4e-7 * std::fabs((double) b) + 1e-30;
                }
                if (!same) {
                    ++nfail;
                    std::printf("  FAIL split %d nv %d case %d T %d top_k %d: picks or probe values differ from the "
                                "two-launch split\n", v, nv, c, T, p.top_k);
                }
            }
            if (narrow) {
                for (int v = 1; v < 3; ++v)
                    if (top[v] != top[0]) {
                        ++nfail;
                        std::printf("  FAIL split %d nv %d case %d T %d: kept lists differ from the two-launch split\n",
                                    v, nv, c, T);
                    }
                // each row's pick is in its kept list, -1 only after the list
                for (int t = 0; t < T; ++t) {
                    const int* row_top = top[0].data() + (size_t) t * NTOP;
                    bool in = false, shape = true;
                    for (int i = 0; i < NTOP; ++i) {
                        if (row_top[i] == o[0][(size_t) t]) in = true;
                        if (i > 0 && row_top[i - 1] < 0 && row_top[i] >= 0) shape = false;
                        if (row_top[i] < -1 || row_top[i] >= nv) shape = false;
                    }
                    if (!shape || (!in && row_top[NTOP - 1] < 0)) {
                        ++nfail;
                        std::printf("  FAIL nv %d case %d row %d: the kept list is malformed or misses the pick\n", nv,
                                    c, t);
                    }
                }
                // and is the host chain's, on rows without a bias or -inf
                if (!bias && c % 9 != 4 && nv <= 106299)
                    for (int t = 0; t < T; ++t) {
                        const std::vector<float> row(l.begin() + (size_t) t * nv, l.begin() + (size_t) (t + 1) * nv);
                        const std::vector<int> h(hist.begin() + (size_t) t * H, hist.begin() + (size_t) (t + 1) * H);
                        std::vector<int> want = kept_reference(row, h, p);
                        want.resize((size_t) NTOP, -1);
                        ++nref;
                        if (!std::equal(want.begin(), want.end(), top[0].begin() + (size_t) t * NTOP)) {
                            ++nref_fail;
                            std::printf("  FAIL nv %d case %d row %d: the kept list differs from the host chain's\n", nv,
                                        c, t);
                        }
                    }
            }
        }
    }
    std::printf("split parity: %d cases x 2 one-launch splits and the wide path, %d mismatches; kept lists vs the host "
                "chain: %d rows, %d mismatches\n", ncase, nfail, nref, nref_fail);
    bad += nfail + nref_fail;
    if (bench) {
        const int NV = 248320;
        std::normal_distribution<float> g(0.0f, 3.0f);
        std::vector<float> l((size_t) max_t * NV);
        for (auto& v : l) v = g(rng);
        check(cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "logits");
        std::vector<int> q((size_t) max_t, 0);
        check(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "query");
        cudaEvent_t e0, e1;
        check(cudaEventCreate(&e0), "event");
        check(cudaEventCreate(&e1), "event");
        const char* names[] = {"two launches", "one launch rounds", "one launch sorted"};
        for (int T : {1, 2, 3, 4, 7}) {
            for (int v = 0; v < 3; ++v) {
                SamplerParams p;
                p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 3;
                const int iters = 400;
                for (int w = 0; w < 10; ++w) sample_tokens_split(v, d_l, T, NV, nullptr, 0, p, d_o[v], d_q, T - 1, d_p[v], s);
                check(cudaStreamSynchronize(s), "warmup");
                check(cudaEventRecord(e0, s), "record");
                for (int it = 0; it < iters; ++it) {
                    p.counter = (uint64_t) it;
                    sample_tokens_split(v, d_l, T, NV, nullptr, 0, p, d_o[v], d_q, T - 1, d_p[v], s);
                }
                check(cudaEventRecord(e1, s), "record");
                check(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                std::printf("  bench: split n_vocab %d rows %d top_k 20 top_p 0.95 probe %-16s %7.2f us per call\n", NV, T,
                            names[v], 1000.0 * (double) ms / iters);
            }
            {   // the engine's split with the kept lists out
                SamplerParams p;
                p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.6f; p.seed = 3;
                p.top_ids = d_top[2]; p.n_top = NTOP;
                const int iters = 400;
                for (int w = 0; w < 10; ++w)
                    sample_tokens_split(2, d_l, T, NV, nullptr, 0, p, d_o[2], d_q, T - 1, d_p[2], s);
                check(cudaStreamSynchronize(s), "warmup");
                check(cudaEventRecord(e0, s), "record");
                for (int it = 0; it < iters; ++it) {
                    p.counter = (uint64_t) it;
                    sample_tokens_split(2, d_l, T, NV, nullptr, 0, p, d_o[2], d_q, T - 1, d_p[2], s);
                }
                check(cudaEventRecord(e1, s), "record");
                check(cudaEventSynchronize(e1), "sync");
                float ms = 0.0f;
                check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                std::printf("  bench: split n_vocab %d rows %d top_k 20 top_p 0.95 probe %-16s %7.2f us per call\n", NV,
                            T, "sorted + kept", 1000.0 * (double) ms / iters);
            }
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    for (int v = 0; v < kSplits; ++v) { cudaFree(d_o[v]); cudaFree(d_p[v]); cudaFree(d_top[v]); }
    cudaFree(d_q); cudaFree(d_h); cudaFree(d_b); cudaFree(d_l);
    cudaStreamDestroy(s);
    return bad;
}

// ---- `--dist`: the engine's final distribution of one logit row, for a reference outside this file.
// tools/koboldcpp_sampler_reference.py writes a case as two lines - the parameters, then the logits - and reads
// back the probability of every token under the chain's last step (0 outside the survivors).  The row is repeated
// once per token so that `sample_tokens_split` can be asked for each token's probability in turn.
int dist_loop() {
    for (long case_no = 1;; ++case_no) {
        int nv = 0, top_k = 0, split = 0;
        basalt::kernels::SamplerParams p;
        int read = std::scanf("%d %d %f %f %f %f %f %f %f %f %f %f %f %f %f %d", &nv, &top_k, &p.top_p, &p.min_p,
                              &p.temperature, &p.tfs_z, &p.typical_p, &p.top_a, &p.xtc_prob, &p.xtc_thresh,
                              &p.dyna_low, &p.dyna_high, &p.dyna_exp, &p.smooth_factor, &p.smooth_curve, &split);
        if (read == EOF) break;
        if (read != 16 || nv < 2 || nv > 4096) {
            std::fprintf(stderr, "--dist: case %ld malformed (%d fields, n_vocab %d)\n", case_no, read, nv);
            return 2;
        }
        std::vector<float> one((size_t) nv);
        for (int v = 0; v < nv; ++v) {
            if (std::scanf("%f", &one[(size_t) v]) != 1) {
                std::fprintf(stderr, "--dist: case %ld: %d logits expected, fewer read\n", case_no, nv);
                return 2;
            }
        }
        p.top_k = top_k;
        p.min_keep = 1;
        if (split < 0) split = (top_k <= 0 || top_k > basalt::kernels::kSamplerNarrowMax) ? 3 : 2;
        // one row per token, every row the same logits, so qprob[t] is the probability of token t
        std::vector<float> rows((size_t) nv * nv);
        std::vector<int> query((size_t) nv), out((size_t) nv);
        for (int t = 0; t < nv; ++t) {
            std::copy(one.begin(), one.end(), rows.begin() + (size_t) t * nv);
            query[(size_t) t] = t;
        }
        float *dl = nullptr, *dp = nullptr;
        int *dq = nullptr, *do_ = nullptr;
        check(cudaMalloc(&dl, rows.size() * sizeof(float)), "dist logits");
        check(cudaMalloc(&dp, out.size() * sizeof(float)), "dist probs");
        check(cudaMalloc(&dq, query.size() * sizeof(int)), "dist query");
        check(cudaMalloc(&do_, out.size() * sizeof(int)), "dist out");
        check(cudaMemcpy(dl, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice), "dist upload logits");
        check(cudaMemcpy(dq, query.data(), query.size() * sizeof(int), cudaMemcpyHostToDevice), "dist upload query");
        check(cudaMemset(dp, 0xFF, out.size() * sizeof(float)), "dist fill probs");
        basalt::kernels::sample_tokens_split(split, dl, nv, nv, nullptr, 0, p, do_, dq, nv, dp, nullptr);
        check(cudaDeviceSynchronize(), "dist run");
        std::vector<float> prob((size_t) nv);
        check(cudaMemcpy(prob.data(), dp, prob.size() * sizeof(float), cudaMemcpyDeviceToHost), "dist back");
        for (int v = 0; v < nv; ++v) std::printf(v ? " %.9g" : "%.9g", prob[(size_t) v]);
        std::printf("\n");
        std::fflush(stdout);
        cudaFree(dl);
        cudaFree(dp);
        cudaFree(dq);
        cudaFree(do_);
    }
    return 0;
}

}  // namespace

// ---- drawn drafts (speculative sampling): rows that carry a draft drawn from a proposal q keep it by min(1, p / q), else
// draw the residual.  Over many draws each row's token must follow the row's own distribution p (what plain sampling
// gives, read back through qprob), and the draft must be the token as often as sum min(p, q).  q is unlike p on purpose:
// flatter over the top, and with mass on ids p does not keep (outside top_k) and a zero on one p keeps.
int drawn_parity() {
    int bad = 0;
    const int vocab = 248320, rows = 15, Q = 16;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> one((size_t) vocab);
    for (int v = 0; v < vocab; ++v) one[(size_t) v] = 0.5f * nd(rng);
    const int top[6] = {101, 2002, 30003, 77, 123456, 248000};
    const float boost[6] = {6.0f, 5.6f, 5.2f, 4.9f, 4.4f, 4.0f};
    for (int i = 0; i < 6; ++i) one[(size_t) top[i]] = boost[i];
    std::vector<float> l((size_t) rows * vocab);
    for (int t = 0; t < rows; ++t) std::copy(one.begin(), one.end(), l.begin() + (size_t) t * vocab);
    float* dl = nullptr;
    check(cudaMalloc(&dl, l.size() * sizeof(float)), "drawn logits");
    check(cudaMemcpy(dl, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "drawn logits upload");
    // q: the six boosted ids flattened, a zero on top[3], and mass on ids outside the kept list
    std::vector<int> qid = {101, 2002, 30003, 77, 123456, 248000, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    std::vector<float> qp = {0.22f, 0.2f, 0.16f, 0.0f, 0.14f, 0.12f, 0.03f, 0.02f, 0.02f, 0.02f, 0.02f, 0.01f, 0.01f, 0.01f, 0.01f, 0.01f};
    double qs = 0;
    for (float x : qp) qs += x;
    for (float& x : qp) x = (float) (x / qs);
    std::vector<int> hq((size_t) rows * Q);
    std::vector<float> hp((size_t) rows * Q);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < Q; ++j) { hq[(size_t) t * Q + j] = qid[(size_t) j]; hp[(size_t) t * Q + j] = qp[(size_t) j]; }
    int *dq = nullptr, *dd = nullptr, *dout = nullptr, *dquery = nullptr;
    float *dqp = nullptr, *dprob = nullptr;
    check(cudaMalloc(&dq, hq.size() * sizeof(int)), "q ids");
    check(cudaMalloc(&dqp, hp.size() * sizeof(float)), "q p");
    check(cudaMalloc(&dd, rows * sizeof(int)), "drafts");
    check(cudaMalloc(&dout, rows * sizeof(int)), "out");
    check(cudaMalloc(&dquery, rows * sizeof(int)), "query");
    check(cudaMalloc(&dprob, rows * sizeof(float)), "prob");
    check(cudaMemcpy(dq, hq.data(), hq.size() * sizeof(int), cudaMemcpyHostToDevice), "q ids upload");
    check(cudaMemcpy(dqp, hp.data(), hp.size() * sizeof(float), cudaMemcpyHostToDevice), "q p upload");
    std::discrete_distribution<int> qdraw(qp.begin(), qp.end());
    int* dtop = nullptr;
    check(cudaMalloc(&dtop, (size_t) rows * 32 * sizeof(int)), "kept lists");
    for (const int top_k : {20, 32}) for (const int split : {0, 1, 2}) {
        basalt::kernels::SamplerParams p;
        p.top_k = top_k; p.top_p = 0.95f; p.temperature = 0.9f; p.seed = 99;
        // the ids that can come out: the kept list (top_ids) and q's; p of each queried through qprob (rows ask for
        // different ids)
        p.top_ids = dtop; p.n_top = 32;
        basalt::kernels::sample_tokens_split(split, dl, rows, vocab, nullptr, 0, p, dout, nullptr, 0, nullptr, nullptr);
        std::vector<int> kept_list(32);
        check(cudaMemcpy(kept_list.data(), dtop, 32 * sizeof(int), cudaMemcpyDeviceToHost), "kept list read");
        p.top_ids = nullptr; p.n_top = 0;
        std::vector<int> ids = qid;
        for (int v : kept_list)
            if (v >= 0 && std::find(ids.begin(), ids.end(), v) == ids.end()) ids.push_back(v);
        std::vector<double> pw(ids.size(), 0.0);
        for (size_t i0 = 0; i0 < ids.size(); i0 += rows) {
            std::vector<int> qq((size_t) rows, ids[0]);
            for (int t = 0; t < rows && i0 + t < ids.size(); ++t) qq[(size_t) t] = ids[i0 + t];
            std::vector<float> pr((size_t) rows);
            check(cudaMemcpy(dquery, qq.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "query upload");
            basalt::kernels::sample_tokens_split(split, dl, rows, vocab, nullptr, 0, p, dout, dquery, rows, dprob, nullptr);
            check(cudaMemcpy(pr.data(), dprob, rows * sizeof(float), cudaMemcpyDeviceToHost), "prob read");
            for (int t = 0; t < rows && i0 + t < ids.size(); ++t) pw[i0 + t] = pr[(size_t) t];
        }
        double pin = 0, keep_want = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            pin += pw[i];
            if (i < qp.size()) keep_want += std::min(pw[i], (double) qp[i]);
        }
        if (pin < 0.999) { std::printf("drawn: the test's ids hold only %.4f of p\n", pin); ++bad; continue; }
        // many windows: drafts drawn from q on the host, the rows drawn with the window's counter
        p.q_ids = dq; p.q_p = dqp; p.q_n = Q; p.drafts = dd; p.n_drawn = rows;
        const int calls = 12000;
        std::vector<double> hist(ids.size(), 0.0);
        double kept = 0, other = 0, n = 0;
        std::vector<int> dr((size_t) rows), out((size_t) rows);
        for (int c = 0; c < calls; ++c) {
            for (int t = 0; t < rows; ++t) dr[(size_t) t] = qid[(size_t) qdraw(rng)];
            check(cudaMemcpy(dd, dr.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "drafts upload");
            p.counter = (uint64_t) c * rows;
            basalt::kernels::sample_tokens_split(split, dl, rows, vocab, nullptr, 0, p, dout, nullptr, 0, nullptr, nullptr);
            check(cudaMemcpy(out.data(), dout, rows * sizeof(int), cudaMemcpyDeviceToHost), "out read");
            for (int t = 0; t < rows; ++t) {
                n += 1;
                kept += out[(size_t) t] == dr[(size_t) t];
                const auto it = std::find(ids.begin(), ids.end(), out[(size_t) t]);
                if (it == ids.end()) other += 1;
                else hist[(size_t) (it - ids.begin())] += 1;
            }
        }
        double tv = other / n;
        for (size_t i = 0; i < ids.size(); ++i) tv += std::fabs(hist[i] / n - pw[i]);
        tv *= 0.5;
        const double keep = kept / n;
        // 180,000 draws: the TV of an exact sampler over these few ids is about 0.003
        const bool ok = tv < 0.008 && std::fabs(keep - keep_want) < 0.006 && other == 0;
        std::printf("drawn: top_k %d split %d  TV %.4f  kept %.4f (sum min(p,q) %.4f)%s\n", top_k, split, tv, keep,
                    keep_want, ok ? "" : "  FAIL");
        bad += ok ? 0 : 1;
    }
    // Wide drawn drafts (top_k > 64 and top_k = 0 across 248,320 logits): verified against sample_wide's qprob over
    // multi-pass windows (rows = 15 > kWideRows = 8), plus per-call timing on 8 rows vs plain sample_wide.
    {
        std::vector<float> wone = one;
        const int wtop[10] = {101, 2002, 30003, 77, 123456, 248000, 5, 6, 7, 8};
        const float wboost[10] = {16.2f, 15.8f, 15.4f, 15.0f, 14.5f, 14.1f, 13.5f, 13.0f, 12.4f, 11.8f};
        for (int i = 0; i < 10; ++i) wone[(size_t) wtop[i]] = wboost[i];
        std::vector<float> wl((size_t) rows * vocab);
        for (int t = 0; t < rows; ++t) std::copy(wone.begin(), wone.end(), wl.begin() + (size_t) t * vocab);
        check(cudaMemcpy(dl, wl.data(), wl.size() * sizeof(float), cudaMemcpyHostToDevice), "wide drawn logits upload");
        for (const int top_k : {256, 0}) {
            basalt::kernels::SamplerParams p;
            p.top_k = top_k; p.top_p = 0.90f; p.temperature = 0.9f; p.seed = 137;
            std::vector<int> ids = qid;
            std::vector<double> pw(ids.size(), 0.0);
            for (size_t i0 = 0; i0 < ids.size(); i0 += rows) {
                std::vector<int> qq((size_t) rows, ids[0]);
                for (int t = 0; t < rows && i0 + t < ids.size(); ++t) qq[(size_t) t] = ids[i0 + t];
                std::vector<float> pr((size_t) rows);
                check(cudaMemcpy(dquery, qq.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "wide query upload");
                basalt::kernels::sample_tokens_split(3, dl, rows, vocab, nullptr, 0, p, dout, dquery, rows, dprob, nullptr);
                check(cudaMemcpy(pr.data(), dprob, rows * sizeof(float), cudaMemcpyDeviceToHost), "wide prob read");
                for (int t = 0; t < rows && i0 + t < ids.size(); ++t) pw[i0 + t] = pr[(size_t) t];
            }
            double pin = 0, keep_want = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                pin += pw[i];
                if (i < qp.size()) keep_want += std::min(pw[i], (double) qp[i]);
            }
            if (pin < 0.999) { std::printf("drawn wide: ids hold only %.4f of p\n", pin); ++bad; continue; }
            p.q_ids = dq; p.q_p = dqp; p.q_n = Q; p.drafts = dd; p.n_drawn = rows;
            const int calls = 12000;
            std::vector<double> hist(ids.size(), 0.0);
            double kept = 0, other = 0, n = 0;
            std::vector<int> dr((size_t) rows), out((size_t) rows);
            for (int c = 0; c < calls; ++c) {
                for (int t = 0; t < rows; ++t) dr[(size_t) t] = qid[(size_t) qdraw(rng)];
                check(cudaMemcpy(dd, dr.data(), rows * sizeof(int), cudaMemcpyHostToDevice), "wide drafts upload");
                p.counter = (uint64_t) c * rows;
                basalt::kernels::sample_tokens_split(3, dl, rows, vocab, nullptr, 0, p, dout, nullptr, 0, nullptr, nullptr);
                check(cudaMemcpy(out.data(), dout, rows * sizeof(int), cudaMemcpyDeviceToHost), "wide out read");
                for (int t = 0; t < rows; ++t) {
                    n += 1;
                    kept += out[(size_t) t] == dr[(size_t) t];
                    const auto it = std::find(ids.begin(), ids.end(), out[(size_t) t]);
                    if (it == ids.end()) other += 1;
                    else hist[(size_t) (it - ids.begin())] += 1;
                }
            }
            double tv = other / n;
            for (size_t i = 0; i < ids.size(); ++i) tv += std::fabs(hist[i] / n - pw[i]);
            tv *= 0.5;
            const double keep = kept / n;
            cudaStream_t gs = nullptr;
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            check(cudaStreamCreate(&gs), "wide bench stream");
            check(cudaEventCreate(&e0), "e0");
            check(cudaEventCreate(&e1), "e1");
            const int b_rows = 8, iters = 400;
            basalt::kernels::sampler_wide_reserve(vocab, gs);
            basalt::kernels::SamplerParams pb = p;
            pb.n_drawn = b_rows - 1;
            for (int w = 0; w < 20; ++w) basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            check(cudaStreamSynchronize(gs), "warm couple");
            check(cudaEventRecord(e0, gs), "rec0");
            for (int it = 0; it < iters; ++it) {
                pb.counter = (uint64_t) it * b_rows;
                basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            }
            check(cudaEventRecord(e1, gs), "rec1");
            check(cudaEventSynchronize(e1), "sync1");
            float ms_couple = 0.0f, ms_plain = 0.0f;
            check(cudaEventElapsedTime(&ms_couple, e0, e1), "el couple");
            pb.n_drawn = 0;
            for (int w = 0; w < 20; ++w) basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            check(cudaStreamSynchronize(gs), "warm plain");
            check(cudaEventRecord(e0, gs), "rec2");
            for (int it = 0; it < iters; ++it) {
                pb.counter = (uint64_t) it * b_rows;
                basalt::kernels::sample_tokens(dl, b_rows, vocab, nullptr, 0, pb, dout, gs);
            }
            check(cudaEventRecord(e1, gs), "rec3");
            check(cudaEventSynchronize(e1), "sync3");
            check(cudaEventElapsedTime(&ms_plain, e0, e1), "el plain");
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaStreamDestroy(gs);
            const double us_couple = (double) ms_couple * 1000.0 / iters;
            const double us_plain = (double) ms_plain * 1000.0 / iters;
            const double gbps = ((double) b_rows * vocab * sizeof(float)) / (us_couple * 1e3);
            const bool ok = tv < 0.008 && std::fabs(keep - keep_want) < 0.006 && other == 0;
            std::printf("drawn: top_k %d split 3  TV %.4f  kept %.4f (sum min(p,q) %.4f)  %.1f us/call (%.1f GB/s, plain %.1f us)%s\n",
                        top_k, tv, keep, keep_want, us_couple, gbps, us_plain, ok ? "" : "  FAIL");
            bad += ok ? 0 : 1;
        }
    }
    cudaFree(dl); cudaFree(dq); cudaFree(dqp); cudaFree(dd); cudaFree(dout); cudaFree(dquery); cudaFree(dprob); cudaFree(dtop);
    return bad;
}

int main(int argc, char** argv) {
    bool selftest = false, bench = false, split = false, drawn = false, dist = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--dist") dist = true;
        else if (std::string(argv[i]) == "--selftest") selftest = true;
        else if (std::string(argv[i]) == "--bench") bench = true;
        else if (std::string(argv[i]) == "--split") split = true;
        else if (std::string(argv[i]) == "--drawn") drawn = true;
        else { std::fprintf(stderr, "usage: sampler_parity [--selftest] [--bench] [--split [--bench]] [--drawn] [--dist]\n"); return 2; }
    }
    if (dist) return dist_loop();
    if (drawn) {
        const int bad = drawn_parity();
        std::printf(bad ? "DRAWN PARITY FAIL (%d)\n" : "DRAWN PARITY OK\n", bad);
        return bad ? 1 : 0;
    }
    if (split) {
        const int bad = split_parity(bench);
        std::printf(bad ? "SPLIT PARITY FAIL (%d)\n" : "SPLIT PARITY OK\n", bad);
        return bad ? 1 : 0;
    }
    if (bench) {
        bench_sampled();
        return 0;
    }
    int bad = 0;
    const int NV = 512, NT = 4;

    // ---- logit_bias: added to every row before penalties and filters, on the greedy and the sampled path.  Each
    // case compares against the same sampler over logits the host biased itself, and against a plain host argmax;
    // a banned token is never picked and a boosted one always is.
    {
        const float inf = std::numeric_limits<float>::infinity();
        std::vector<float> l((size_t) NV * NT), bias((size_t) NV, 0.0f);
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < NV; ++v) l[(size_t) t * NV + v] = float((v * 7 + t * 3) % 17) / 4;
        l[0] = 50;
        bias[0] = -inf;
        bias[7] = 20;
        bias[16] = -9;
        std::vector<float> adjusted = l;
        for (int t = 0; t < NT; ++t)
            for (int v = 0; v < NV; ++v) adjusted[(size_t) t * NV + v] += bias[(size_t) v];
        float* db = nullptr;
        check(cudaMalloc(&db, (size_t) NV * sizeof(float)), "bias malloc");
        check(cudaMemcpy(db, bias.data(), (size_t) NV * sizeof(float), cudaMemcpyHostToDevice), "bias upload");
        std::vector<int> hist((size_t) NT * 4, 7);
        DeviceRows raw(l, NT, hist, 4), expected(adjusted, NT, hist, 4);
        for (bool greedy : {true, false}) for (bool penalty : {false, true}) {
            basalt::kernels::SamplerParams p;
            p.greedy = greedy; p.temperature = greedy ? 0.0f : 0.8f; p.seed = 71; p.top_k = 16;
            if (penalty) { p.penalty_last_n = 4; p.penalty_freq = 3; p.penalty_repeat = 1.1f; }
            const auto want = expected.sample(p, nullptr);
            p.logit_bias = db;
            const auto got = raw.sample(p, nullptr);
            if (got != want || std::find(got.begin(), got.end(), 0) != got.end()) {
                std::printf("logit_bias: greedy=%d penalty=%d differs from the pre-biased input\n", (int) greedy, (int) penalty);
                ++bad;
            }
            p.logit_bias = nullptr;
            DeviceRows plain(l, NT, hist, 4);
            if (raw.sample(p, nullptr) != plain.sample(p, nullptr)) { std::printf("logit_bias: absent bias changed the pick\n"); ++bad; }
        }
        {   // the host argmax of the biased rows (lowest index on a tie)
            basalt::kernels::SamplerParams p; p.greedy = true; p.temperature = 0.0f; p.logit_bias = db;
            DeviceRows no_hist(l, NT, {}, 0);
            const auto got = no_hist.sample(p, nullptr);
            for (int t = 0; t < NT; ++t) {
                int best = 0;
                for (int v = 1; v < NV; ++v) if (adjusted[(size_t) t * NV + v] > adjusted[(size_t) t * NV + best]) best = v;
                if (got[(size_t) t] != best) { std::printf("logit_bias: greedy row %d is %d, host argmax %d\n", t, got[(size_t) t], best); ++bad; }
            }
        }
        std::vector<float> unchanged(l.size());
        check(cudaMemcpy(unchanged.data(), raw.l, l.size() * sizeof(float), cudaMemcpyDeviceToHost), "raw logits");
        if (unchanged != l) { std::printf("logit_bias: the logits were modified\n"); ++bad; }
        cudaFree(db);
        // the engine's vocabulary with one permitted token that has the lowest logit: every setting must pick it;
        // and one boosted token among zeros
        const int vocab = 248320, only = 109266;
        std::vector<float> large((size_t) vocab, 100.0f), bans((size_t) vocab, -inf), boost((size_t) vocab, 0.0f);
        bans[(size_t) only] = 0;
        large[(size_t) only] = -50;
        boost[(size_t) only] = 100;
        float *dbans = nullptr, *dboost = nullptr;
        check(cudaMalloc(&dbans, (size_t) vocab * sizeof(float)), "bans malloc");
        check(cudaMalloc(&dboost, (size_t) vocab * sizeof(float)), "boost malloc");
        check(cudaMemcpy(dbans, bans.data(), bans.size() * sizeof(float), cudaMemcpyHostToDevice), "bans upload");
        check(cudaMemcpy(dboost, boost.data(), boost.size() * sizeof(float), cudaMemcpyHostToDevice), "boost upload");
        std::vector<float> zeros((size_t) vocab);
        std::mt19937 zr(5); std::normal_distribution<float> zg(0.0f, 1.0f);
        for (auto& x : zeros) x = zg(zr);
        DeviceRows many(large, 1, {}, 0), spread(zeros, 1, {}, 0);
        for (int k : {0, 1, 20, 64}) for (bool greedy : {true, false}) for (float top_p : {1.0f, 0.5f}) for (float min_p : {0.0f, 0.3f}) {
            basalt::kernels::SamplerParams p;
            p.greedy = greedy; p.temperature = greedy ? 0.0f : 1.0f; p.top_k = k; p.top_p = top_p; p.min_p = min_p;
            for (uint64_t seed = 1; seed <= 3; ++seed) {
                p.seed = seed;
                p.logit_bias = dbans;
                if (many.sample(p, nullptr) != std::vector<int>{only}) { std::printf("logit_bias: the only permitted token lost (k=%d greedy=%d)\n", k, (int) greedy); ++bad; }
                p.logit_bias = dboost;
                if (spread.sample(p, nullptr) != std::vector<int>{only}) { std::printf("logit_bias: the boosted token lost (k=%d greedy=%d)\n", k, (int) greedy); ++bad; }
            }
        }
        cudaFree(dbans);
        cudaFree(dboost);
    }

    // ---- fixture 1: plain greedy.  top_k = 0 (disabled), top_p = 1 (disabled), T = 1 -> argmax.
    {
        basalt::kernels::SamplerParams p; p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f; p.greedy = true;
        std::mt19937 rng(3); std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> want((size_t) NT);
        for (int t = 0; t < NT; ++t) want[(size_t) t] = reference_pick({l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV}, p, false);
        bad += run("greedy argmax", l, NT, p, want);
    }

    // ---- fixture 2: THE ORDER FIXTURE.  T = 0.5 sharpens the distribution enough that top_p = 0.5 cuts
    // differently before and after the scaling, and the two orders then pick DIFFERENT tokens.
    {
        basalt::kernels::SamplerParams p; p.top_k = 0; p.top_p = 0.5f; p.temperature = 0.5f;
        p.min_keep = 1; p.greedy = true;
        std::vector<float> l((size_t) NV * NT, -1000.0f);
        for (int t = 0; t < NT; ++t) {
            // a flat-ish head so the cumulative mass crosses 0.5 inside it, and one clear leader
            l[(size_t) t * NV + 0] = 3.0f;
            for (int v = 1; v < 8; ++v) l[(size_t) t * NV + v] = 2.6f - 0.05f * (float) v;
        }
        std::vector<int> want((size_t) NT), other((size_t) NT);
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> row(l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV);
            want[(size_t) t] = reference_pick(row, p, false);      // the SPECIFIED order
            other[(size_t) t] = reference_pick(row, p, true);      // temperature first
        }
        // If the two orders agree on this fixture the test cannot see the order, and saying "the kernel
        // matches the spec" would be vacuous.
        // GREEDY CANNOT SEE THE ORDER, and saying otherwise would be a vacuous check: no filter removes the
        // global argmax, and temperature is monotonic, so the greedy pick is order-independent by
        // construction.  What the order changes is the top_p CUT, so the fixture is asserted to be
        // order-SENSITIVE at the cut, which is a property of the fixture rather than of the kernel.
        int cut_spec = 0, cut_alt = 0;
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> row(l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV);
            cut_spec += reference_cut(row, p, false);
            cut_alt += reference_cut(row, p, true);
        }
        const bool distinguishable = (cut_spec != cut_alt);
        std::printf("  %-34s %s (survivors: spec %d, temp-first %d)\n", "order is observable on this fixture",
                    distinguishable ? "yes" : "*** NO - THE FIXTURE CANNOT SEE THE ORDER ***", cut_spec,
                    cut_alt);
        if (!distinguishable) ++bad;
        // greedy is still checked here, but as an ARGMAX check, not an order check
        bad += run("greedy over this fixture", l, NT, p, want);
    }

    // ---- fixture 3: greedy consumes NO random number.  Two runs with different seeds must agree, or the
    // seeded streams diverge between greedy and sampled runs - which the sampling contract calls out.
    {
        basalt::kernels::SamplerParams a; a.top_k = 20; a.top_p = 0.95f; a.temperature = 1.0f; a.greedy = true; a.seed = 1;
        basalt::kernels::SamplerParams b = a; b.seed = 999999;
        std::mt19937 rng(5); std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> wa((size_t) NT);
        for (int t = 0; t < NT; ++t) wa[(size_t) t] = reference_pick({l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV}, a, false);
        float* d_l = nullptr; int *d_a = nullptr, *d_b = nullptr;
        check(cudaMalloc(&d_l, l.size() * sizeof(float)), "m1");
        check(cudaMalloc(&d_a, (size_t) NT * sizeof(int)), "m2");
        check(cudaMalloc(&d_b, (size_t) NT * sizeof(int)), "m3");
        check(cudaMemcpy(d_l, l.data(), l.size() * sizeof(float), cudaMemcpyHostToDevice), "c1");
        basalt::kernels::sample_tokens(d_l, NT, NV, nullptr, 0, a, d_a, nullptr);
        basalt::kernels::sample_tokens(d_l, NT, NV, nullptr, 0, b, d_b, nullptr);
        std::vector<int> ga((size_t) NT), gb((size_t) NT);
        check(cudaMemcpy(ga.data(), d_a, ga.size() * sizeof(int), cudaMemcpyDeviceToHost), "g1");
        check(cudaMemcpy(gb.data(), d_b, gb.size() * sizeof(int), cudaMemcpyDeviceToHost), "g2");
        int mismatch = 0, wrong = 0;
        for (int t = 0; t < NT; ++t) {
            if (ga[(size_t) t] != gb[(size_t) t]) ++mismatch;
            if (ga[(size_t) t] != wa[(size_t) t]) ++wrong;
        }
        std::printf("  %-34s %s (seed-independent: %d differ; vs reference: %d wrong)\n",
                    "greedy ignores the seed", (!mismatch && !wrong) ? "matches" : "*** WRONG ***", mismatch,
                    wrong);
        bad += mismatch + wrong;
        cudaFree(d_l); cudaFree(d_a); cudaFree(d_b);
    }


    // ---- fixture 4: PENALTIES.  Two sub-cases, each built so the rule it tests decides the answer.
    {
        // host reference for the penalty stage, transcribed from llama_sampler_penalties_apply
        auto penal = [](float logit, int count, const basalt::kernels::SamplerParams& p) {
            if (count <= 0) return logit;
            if (logit <= 0.0f) logit *= p.penalty_repeat; else logit /= p.penalty_repeat;
            logit -= (float) count * p.penalty_freq + (count > 0 ? 1.0f : 0.0f) * p.penalty_present;
            return logit;
        };
        auto pick = [&](const std::vector<float>& l, const std::vector<int>& hist,
                        const basalt::kernels::SamplerParams& p, bool divide_unconditionally) {
            int best = 0; float bv = 0; bool first = true;
            for (int v = 0; v < (int) l.size(); ++v) {
                int c = 0; for (int h : hist) if (h == v) ++c;
                float s;
                if (divide_unconditionally && c > 0) {
                    s = l[(size_t) v] / p.penalty_repeat
                        - (float) c * p.penalty_freq - (c > 0 ? 1.0f : 0.0f) * p.penalty_present;
                } else {
                    s = penal(l[(size_t) v], c, p);
                }
                if (first || s > bv) { bv = s; best = v; first = false; }
            }
            return best;
        };

        const int NV2 = 8, NT2 = 2;
        basalt::kernels::SamplerParams p; p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f;
        p.greedy = true; p.penalty_last_n = 4; p.penalty_repeat = 2.0f;

        // A: ALL logits negative, so the multiply-or-divide rule decides the argmax
        std::vector<float> la((size_t) NV2 * NT2, -8.0f);
        for (int t = 0; t < NT2; ++t) {
            la[(size_t) t * NV2 + 0] = -1.0f;      // in the history -> penalised
            la[(size_t) t * NV2 + 1] = -1.2f;      // not penalised -> should win
        }
        std::vector<int> hist_a((size_t) NT2 * 4, -1);
        for (int t = 0; t < NT2; ++t) hist_a[(size_t) t * 4 + 0] = 0;
        std::vector<int> want_a((size_t) NT2), alt_a((size_t) NT2);
        for (int t = 0; t < NT2; ++t) {
            const std::vector<float> row(la.begin() + (size_t) t * NV2, la.begin() + (size_t) (t + 1) * NV2);
            const std::vector<int> h(hist_a.begin() + (size_t) t * 4, hist_a.begin() + (size_t) (t + 1) * 4);
            want_a[(size_t) t] = pick(row, h, p, false);
            alt_a[(size_t) t] = pick(row, h, p, true);      // divide unconditionally
        }
        const bool A_visible = want_a[0] != alt_a[0];
        std::printf("  %-34s %s (multiply-rule %d, divide-always %d)\n",
                    "multiply-or-divide is observable", A_visible ? "yes" : "*** NO ***", want_a[0],
                    alt_a[0]);
        if (!A_visible) ++bad;
        else bad += run("penalties: repeat on negatives", la, NT2, p, want_a, hist_a, 4);

        // B: the PRESENCE penalty is a boolean, so two occurrences cost the same as one.  The runner's margin
        // is inside the difference between one and two applications.
        std::vector<float> lb((size_t) NV2 * NT2, -8.0f);
        for (int t = 0; t < NT2; ++t) {
            lb[(size_t) t * NV2 + 0] = 5.0f;       // seen twice -> penalised ONCE (presence) + freq*2
            lb[(size_t) t * NV2 + 1] = 3.4f;       // unseen
        }
        std::vector<int> hist_b((size_t) NT2 * 4, -1);
        for (int t = 0; t < NT2; ++t) {
            hist_b[(size_t) t * 4 + 0] = 0;
            hist_b[(size_t) t * 4 + 1] = 0;        // twice
        }
        basalt::kernels::SamplerParams q = p; q.penalty_present = 1.5f; q.penalty_freq = 0.0f;
        std::vector<int> want_b((size_t) NT2);
        for (int t = 0; t < NT2; ++t) {
            const std::vector<float> row(lb.begin() + (size_t) t * NV2, lb.begin() + (size_t) (t + 1) * NV2);
            const std::vector<int> h(hist_b.begin() + (size_t) t * 4, hist_b.begin() + (size_t) (t + 1) * 4);
            want_b[(size_t) t] = pick(row, h, q, false);
        }
        std::printf("  %-34s want token %d (with present=1.5, token 0 goes 5.0/2 - 1.5 = 1.0 vs token 1 at "
                    "3.4)\n", "presence penalty is a boolean", want_b[0]);
        bad += run("penalties: presence is boolean", lb, NT2, q, want_b, hist_b, 4);
    }

    // ---- fixture 5: TEMPERATURE 0 MUST STILL RETURN THE ARGMAX.
    //
    // At temperature <= 0, `inv_t` is 0.0f, so a greedy branch that scaled the logits by it would turn EVERY logit into
    // 0.0f and the argmax would return index 0 - the sampler would emit token 0 forever, whatever the model predicted.
    // Clients send `temperature: 0` for greedy decoding, so this is reachable from any ordinary client.
    //
    // Every other greedy fixture here sets temperature = 1.0f, where inv_t = 1.0 and the extra multiply is harmless;
    // this one makes token 0 the WORST token in every row, so returning 0 is unambiguously wrong.
    {
        const int NV3 = 512, NT3 = 4;
        std::vector<float> l((size_t) NV3 * NT3, -5.0f);
        std::vector<int> want((size_t) NT3);
        for (int t = 0; t < NT3; ++t) {
            const int best = 100 + t;                    // the argmax is never token 0
            l[(size_t) t * NV3 + best] = 3.0f;
            l[(size_t) t * NV3 + 0] = -9.0f;             // token 0 is the worst in the row
            want[(size_t) t] = best;
        }
        basalt::kernels::SamplerParams p0;
        p0.top_k = 0; p0.top_p = 1.0f; p0.temperature = 0.0f; p0.greedy = false;
        bad += run("T=0 greedy=false is the argmax", l, NT3, p0, want);

        basalt::kernels::SamplerParams p1 = p0; p1.greedy = true;
        bad += run("T=0 greedy=true  is the argmax", l, NT3, p1, want);

        basalt::kernels::SamplerParams p2 = p0; p2.greedy = true; p2.temperature = 1.0f;
        bad += run("T=1 greedy=true  is the argmax", l, NT3, p2, want);
    }

    // ---- fixture 6: PENALTIES IN THE SAMPLED CHAIN.  Fixture 4 pins the greedy (argmax) path; the sampled
    // chain gets its own reference (the full chain with the host Philox) and its own observability check: with
    // the penalties on, the history row's favourite must LOSE a pick it would win penalty-free.
    {
        const int NV2 = 8, NT2 = 2;
        basalt::kernels::SamplerParams p;
        p.top_k = 5; p.top_p = 0.9f; p.temperature = 0.8f; p.seed = 9; p.counter = 0;
        p.penalty_last_n = 4; p.penalty_repeat = 3.0f; p.penalty_freq = 0.2f; p.penalty_present = 0.6f;

        std::vector<float> l((size_t) NV2 * NT2, -8.0f);
        std::vector<int> hist((size_t) NT2 * 4, -1);
        for (int t = 0; t < NT2; ++t) {
            float* row = l.data() + (size_t) t * NV2;
            row[0] = 9.0f; row[1] = 4.5f; row[2] = 4.4f; row[3] = 4.3f;   // token 0 leads clean (9 vs 4.5)
            hist[(size_t) t * 4 + 0] = 0;                                  // and falls to 2.2/2.0 penalised
            hist[(size_t) t * 4 + 1] = t == 1 ? 0 : -1;                    // (repeat 3, freq, presence)
        }
        std::vector<int> want((size_t) NT2), clean((size_t) NT2);
        basalt::kernels::SamplerParams clean_p = p;
        clean_p.penalty_last_n = 0; clean_p.penalty_repeat = 1.0f;
        clean_p.penalty_freq = 0.0f; clean_p.penalty_present = 0.0f;
        for (int t = 0; t < NT2; ++t) {
            const std::vector<float> row(l.begin() + (size_t) t * NV2, l.begin() + (size_t) (t + 1) * NV2);
            const std::vector<int> h(hist.begin() + (size_t) t * 4, hist.begin() + (size_t) (t + 1) * 4);
            want[(size_t) t] = sampled_reference(row, h, p, t);
            clean[(size_t) t] = sampled_reference(row, h, clean_p, t);
        }
        const bool visible = want[0] != clean[0] || want[1] != clean[1];
        std::printf("  %-34s %s (penalised picks %d/%d, clean %d/%d)\n",
                    "sampled penalties are observable", visible ? "yes" : "*** NO ***", want[0], want[1],
                    clean[0], clean[1]);
        if (!visible) ++bad;
        else bad += run("sampled chain: penalties + top_k/p", l, NT2, p, want, hist, 4);
    }

    // ---- fixture 7: MIN_P.  The cut is a PREFIX of the descending top_k list (logit >= max + log(min_p)),
    // so the fixture asserts the survivor count moves with the threshold (the observability half) and that
    // the kernel's pick equals the reference's through the full sampled chain (the correctness half).
    {
        const int NV3 = 8, NT3 = 2;
        std::vector<float> l((size_t) NV3 * NT3, -8.0f);
        for (int t = 0; t < NT3; ++t) {
            float* row = l.data() + (size_t) t * NV3;
            row[0] = 4.0f; row[1] = 3.5f; row[2] = 3.2f; row[3] = 3.1f;   // gaps keep the cut off the
            row[4] = 2.0f;                                                // logf/rounding knife edge
        }
        basalt::kernels::SamplerParams base;
        base.top_k = 6; base.top_p = 1.0f; base.temperature = 0.9f; base.seed = 77;

        int c0 = 0, c05 = 0, c09 = 0;
        for (int t = 0; t < NT3; ++t) {
            const std::vector<float> row(l.begin() + (size_t) t * NV3, l.begin() + (size_t) (t + 1) * NV3);
            basalt::kernels::SamplerParams q = base; q.min_p = 0.0f;
            c0 += sampled_cut(row, {}, q);
            q.min_p = 0.5f; c05 += sampled_cut(row, {}, q);
            q.min_p = 0.9f; c09 += sampled_cut(row, {}, q);
        }
        const bool visible = c0 > c05 && c05 > c09 && c09 >= NT3;
        std::printf("  %-34s %s (survivors: min_p 0 -> %d, 0.5 -> %d, 0.9 -> %d)\n",
                    "min_p cut is observable", visible ? "yes" : "*** NO ***", c0, c05, c09);
        if (!visible) ++bad;

        for (float mp : {0.0f, 0.5f, 0.9f}) {
            basalt::kernels::SamplerParams q = base; q.min_p = mp;
            std::vector<int> want((size_t) NT3);
            for (int t = 0; t < NT3; ++t) {
                const std::vector<float> row(l.begin() + (size_t) t * NV3, l.begin() + (size_t) (t + 1) * NV3);
                want[(size_t) t] = sampled_reference(row, {}, q, t);
            }
            char name[64];
            std::snprintf(name, sizeof name, "sampled chain: min_p=%.1f", (double) mp);
            bad += run(name, l, NT3, q, want);
        }
    }

    // ---- fixture 8: THE PENALTY WINDOW IS THE TAIL.  With an 8-entry history and penalty_last_n = 4, only
    // the LAST four entries count: a token punished in the old half must come back to full strength, and one
    // punished in the tail half stays down.  The reference counts the same tail; the observability check runs
    // the reference once more WITHOUT the clamp (counting all 8) and requires the picks to differ.
    {
        const int NV4 = 8;
        basalt::kernels::SamplerParams p;
        p.top_k = 0; p.top_p = 1.0f; p.temperature = 1.0f; p.greedy = true;
        p.penalty_last_n = 4; p.penalty_repeat = 3.0f; p.penalty_freq = 0.3f; p.penalty_present = 0.5f;

        std::vector<float> l((size_t) NV4, -8.0f);
        l[0] = 6.0f; l[3] = 6.5f;                       // token 0 leads clean; token 3 is the tail offender
        std::vector<int> hist = {0, 0, 0, 0, 3, 3, 3, 3};   // token 0 old (out), token 3 in the tail

        auto pick_clamped = [&](bool clamp) {
            int best = 0; float bv = 0; bool first = true;
            for (int v = 0; v < NV4; ++v) {
                int c = 0;
                for (int i = 0; i < (clamp ? 4 : 8); ++i) if (hist[(size_t) (8 - (clamp ? 4 : 8) + i)] == v) ++c;
                float logit = l[(size_t) v];
                if (c > 0) { logit = logit <= 0.0f ? logit * p.penalty_repeat : logit / p.penalty_repeat;
                             logit -= (float) c * p.penalty_freq + p.penalty_present; }
                if (first || logit > bv) { bv = logit; best = v; first = false; }
            }
            return best;
        };
        const int want = pick_clamped(true), unclamped = pick_clamped(false);
        const bool visible = want != unclamped;
        std::printf("  %-34s %s (clamped pick %d, full-history pick %d)\n",
                    "penalty window clamp is observable", visible ? "yes" : "*** NO ***", want, unclamped);
        if (!visible) ++bad;
        else bad += run("penalty window: tail only", {l.begin(), l.end()}, 1, p, {want}, hist, 8);
    }

    // ---- fixture 9: ONE PENALTIES STAGE, against an independently computed distribution, not the reference above.
    // Two tokens with equal logits, token 0 in the history, presence penalty 1.5, temperature 0.7: llama.cpp's chain
    // gives token 0 the logit (0 - 1.5) / 0.7, P = 1 / (1 + exp(1.5 / 0.7)) = 0.1050; a second penalty after the
    // temperature would make it 0.0255.  Over 8,000 draws the kernel's share of token 0 must be near 0.105 (4 sigma =
    // 0.014), and its picks must equal the reference's draw for draw.
    {
        const int NT9 = 8000;
        basalt::kernels::SamplerParams p;
        p.top_k = 2; p.top_p = 1.0f; p.min_p = 0.0f; p.temperature = 0.7f; p.seed = 53; p.counter = 0;
        p.penalty_last_n = 1; p.penalty_repeat = 1.0f; p.penalty_freq = 0.0f; p.penalty_present = 1.5f;
        std::vector<float> l((size_t) 2 * NT9, 0.0f);
        std::vector<int> hist((size_t) NT9, 0);
        std::vector<int> want((size_t) NT9);
        int zeros = 0;
        for (int t = 0; t < NT9; ++t) {
            want[(size_t) t] = sampled_reference({0.0f, 0.0f}, {0}, p, t);
            zeros += want[(size_t) t] == 0;
        }
        const double expect = 1.0 / (1.0 + std::exp(1.5 / 0.7)), share = (double) zeros / NT9;
        const bool near = std::fabs(share - expect) < 0.014;
        std::printf("  %-34s %s (token 0 drawn %.4f of %d, expected %.4f; twice-penalised would be 0.0255)\n",
                    "one penalties stage", near ? "yes" : "*** NO ***", share, NT9, expect);
        if (!near) ++bad;
        bad += run("sampled chain: one penalties stage", l, NT9, p, want, hist, 1);
    }

    // ---- fixture 10: TOP_P BEFORE MIN_P (llama.cpp's order).  Probabilities 0.4 / 0.3 / 0.2 / 0.1, top_p 0.75,
    // min_p 0.3 (keeps p >= 0.12): top_p over all four keeps three (0.4 + 0.3 < 0.75 <= 0.9) and min_p keeps them;
    // min_p first would drop 0.1, renormalise, and top_p would then stop at two (0.444 + 0.333 >= 0.75).  So token
    // 2 must be drawn sometimes - never in the old order - and every pick must equal the reference's.
    {
        const int NT10 = 256;
        basalt::kernels::SamplerParams p;
        p.top_k = 4; p.top_p = 0.75f; p.min_p = 0.3f; p.temperature = 1.0f; p.seed = 10; p.counter = 0;
        const float lp[4] = {std::log(0.4f), std::log(0.3f), std::log(0.2f), std::log(0.1f)};
        std::vector<float> row = {lp[0], lp[1], lp[2], lp[3], -30.0f, -30.0f, -30.0f, -30.0f};
        std::vector<float> l;
        for (int t = 0; t < NT10; ++t) l.insert(l.end(), row.begin(), row.end());
        std::vector<int> want((size_t) NT10);
        int twos = 0;
        for (int t = 0; t < NT10; ++t) {
            want[(size_t) t] = sampled_reference(row, {}, p, t);
            twos += want[(size_t) t] == 2;
        }
        std::printf("  %-34s %s (token 2 drawn %d of %d times)\n", "top_p before min_p is observable",
                    twos > 0 ? "yes" : "*** NO ***", twos, NT10);
        if (twos == 0) ++bad;
        bad += run("sampled chain: top_p then min_p", l, NT10, p, want);
    }

    // ---- fixture 11: A STALE HISTORY WITH last_n = 0 IS INERT.  A caller can hand over a history buffer from a
    // previous penalised request while this request disables the penalties - the run must equal the no-history run in
    // both kernels, and the bitmap the launch did not size must stay untouched.
    {
        std::mt19937 rng(11); std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> hist((size_t) NT * 8, -1);
        for (int t = 0; t < NT; ++t) hist[(size_t) t * 8] = 3;

        basalt::kernels::SamplerParams p;
        p.top_k = 20; p.top_p = 0.95f; p.temperature = 0.8f; p.seed = 5;
        std::vector<int> want((size_t) NT);
        for (int t = 0; t < NT; ++t)
            want[(size_t) t] = sampled_reference({l.begin() + (size_t) t * NV,
                                                  l.begin() + (size_t) (t + 1) * NV}, {}, p, t);
        bad += run("stale history, last_n=0 (sampled)", l, NT, p, want, hist, 8);

        basalt::kernels::SamplerParams gp = p; gp.greedy = true; gp.top_k = 0; gp.top_p = 1.0f;
        std::vector<int> gwant((size_t) NT);
        for (int t = 0; t < NT; ++t)
            gwant[(size_t) t] = reference_pick({l.begin() + (size_t) t * NV,
                                                l.begin() + (size_t) (t + 1) * NV}, gp, false);
        bad += run("stale history, last_n=0 (greedy)", l, NT, gp, gwant, hist, 8);
    }

    // ---- fixture 12: ONE HISTORY PER ROW.  A verify window samples T rows, and row t's pick follows the drafts 1..t: its
    // penalties must count them.  Here every row gets `penalty_rows`' history and is pinned against a per-row scalar
    // reference; the fixture first asserts it can SEE the difference - with row 0's history copied to every row some
    // row must pick differently.  Row t's own newest token (window[t]) is its favourite by a margin the presence
    // penalty overturns.
    {
        auto greedy_pen = [](const std::vector<float>& l, const std::vector<int>& hist,
                             const basalt::kernels::SamplerParams& p) {
            int best = 0; float bv = 0; bool first = true;
            for (int v = 0; v < (int) l.size(); ++v) {
                int c = 0; for (int h : hist) if (h == v) ++c;
                float s = l[(size_t) v];
                if (c > 0) {
                    if (s <= 0.0f) s *= p.penalty_repeat; else s /= p.penalty_repeat;
                    s -= (float) c * p.penalty_freq + p.penalty_present;
                }
                if (first || s > bv) { bv = s; best = v; first = false; }
            }
            return best;
        };
        std::mt19937 rng(12); std::normal_distribution<float> g(0.0f, 1.0f);
        const int TAIL = 5000;                           // longer than the widest window below
        std::vector<int32_t> tail((size_t) TAIL);
        for (auto& v : tail) v = (int32_t) (rng() % NV);
        int observable = 0, rows_checked = 0;
        for (int T : {1, 2, 4, 8}) {
            for (int H : {1, 64, 1024, 4096}) {
                std::vector<int32_t> window((size_t) T);
                for (int t = 0; t < T; ++t) window[(size_t) t] = (int32_t) (100 + 37 * t);   // distinct, in range
                std::vector<int32_t> rows((size_t) T * H);
                basalt::kernels::penalty_rows(tail.data(), TAIL, window.data(), T, H, rows.data());
                std::vector<float> l((size_t) T * NV);
                for (auto& v : l) v = g(rng);
                for (int t = 0; t < T; ++t) l[(size_t) t * NV + window[(size_t) t]] = 5.0f;
                basalt::kernels::SamplerParams gp;
                gp.greedy = true; gp.temperature = 0.0f; gp.top_k = 0; gp.top_p = 1.0f;
                gp.penalty_last_n = H; gp.penalty_present = 4.0f;
                basalt::kernels::SamplerParams sp2;
                sp2.top_k = 20; sp2.top_p = 0.9f; sp2.temperature = 0.7f; sp2.seed = 1000 + (uint64_t) H;
                sp2.counter = 77; sp2.penalty_last_n = H; sp2.penalty_present = 4.0f; sp2.penalty_repeat = 1.1f;
                std::vector<int> gwant((size_t) T), swant((size_t) T), rows_int(rows.begin(), rows.end());
                for (int t = 0; t < T; ++t) {
                    const std::vector<float> lr(l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV);
                    const std::vector<int> own(rows.begin() + (size_t) t * H, rows.begin() + (size_t) (t + 1) * H);
                    const std::vector<int> row0(rows.begin(), rows.begin() + H);
                    gwant[(size_t) t] = greedy_pen(lr, own, gp);
                    swant[(size_t) t] = sampled_reference(lr, own, sp2, t);
                    if (t > 0 && greedy_pen(lr, row0, gp) != gwant[(size_t) t]) ++observable;
                    ++rows_checked;
                }
                char name[64];
                std::snprintf(name, sizeof name, "per-row history T=%d H=%d greedy", T, H);
                bad += run(name, l, T, gp, gwant, rows_int, H);
                std::snprintf(name, sizeof name, "per-row history T=%d H=%d sampled", T, H);
                bad += run(name, l, T, sp2, swant, rows_int, H);
            }
        }
        std::printf("  %-34s %s (%d drafted rows pick differently with row 0's history, of %d rows)\n",
                    "per-row histories are observable", observable > 0 ? "yes" : "*** NO ***", observable,
                    rows_checked);
        if (observable == 0) ++bad;
    }

    // ---- fixture 13: HISTORY IDS OUTSIDE THE VOCABULARY ARE IGNORED.  The bitmap is sized for n_vocab bits; an id >=
    // n_vocab would set a bit past its end (a shared-memory write out of bounds - compute-sanitizer memcheck reports
    // it).  They can never be a candidate, so the result equals the reference without them.
    {
        std::mt19937 rng(13); std::normal_distribution<float> g(0.0f, 1.0f);
        const int H = 16;
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng);
        std::vector<int> hist((size_t) NT * H, -1), valid_only((size_t) NT * H, -1);
        const int junk[] = {NV, NV + 1000, 0x7fffffff, -5, 1 << 20};
        for (int t = 0; t < NT; ++t) {
            for (int j = 0; j < H; ++j) {
                const bool bogus = j % 3 == 0;
                const int v = bogus ? junk[(size_t) (j / 3) % 5] : (int) (rng() % NV);
                hist[(size_t) t * H + j] = v;
                if (!bogus) valid_only[(size_t) t * H + j] = v;
            }
            l[(size_t) t * NV + hist[(size_t) t * H + 1]] = 4.0f;     // a penalised favourite, so penalties matter
        }
        basalt::kernels::SamplerParams gp;
        gp.greedy = true; gp.temperature = 0.0f; gp.top_k = 0; gp.top_p = 1.0f;
        gp.penalty_last_n = H; gp.penalty_present = 3.0f;
        basalt::kernels::SamplerParams sp2 = gp;
        sp2.greedy = false; sp2.temperature = 0.8f; sp2.top_k = 20; sp2.top_p = 0.95f; sp2.seed = 13;
        std::vector<int> gwant((size_t) NT), swant((size_t) NT);
        for (int t = 0; t < NT; ++t) {
            const std::vector<float> lr(l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV);
            const std::vector<int> ok(valid_only.begin() + (size_t) t * H, valid_only.begin() + (size_t) (t + 1) * H);
            {   // the greedy reference with the penalty (reference_pick has none)
                int best = 0; float bv = 0; bool first = true;
                for (int v = 0; v < NV; ++v) {
                    int c = 0; for (int h : ok) if (h == v) ++c;
                    float s = lr[(size_t) v];
                    if (c > 0) { if (s <= 0.0f) s *= gp.penalty_repeat; else s /= gp.penalty_repeat; s -= gp.penalty_present; }
                    if (first || s > bv) { bv = s; best = v; first = false; }
                }
                gwant[(size_t) t] = best;
            }
            swant[(size_t) t] = sampled_reference(lr, ok, sp2, t);
        }
        bad += run("out-of-vocab history ids (greedy)", l, NT, gp, gwant, hist, H);
        bad += run("out-of-vocab history ids (sampled)", l, NT, sp2, swant, hist, H);
    }

    // ---- fixture 14: THE top_k CONTRACT.  As given: 64, 65 and 100 keep that many; 0 ("off"), a negative value and
    // anything wider than the row keep the whole row - and every row is written (an unwritten row would be read by a
    // verify window as a token; `run` pre-fills -1 so that fails here).  The rows are flat, so the list's length
    // decides the draw: the fixture must see 64, 100 and the whole row pick differently.
    {
        std::mt19937 rng(14); std::normal_distribution<float> g(0.0f, 1.0f);
        std::vector<float> l((size_t) NV * NT);
        for (auto& v : l) v = g(rng) * 0.3f;
        basalt::kernels::SamplerParams base;
        base.top_p = 1.0f; base.temperature = 1.5f; base.seed = 14;
        auto want_of = [&](int top_k) {
            basalt::kernels::SamplerParams p = base; p.top_k = top_k;
            std::vector<int> want((size_t) NT);
            for (int t = 0; t < NT; ++t)
                want[(size_t) t] = sampled_reference({l.begin() + (size_t) t * NV, l.begin() + (size_t) (t + 1) * NV},
                                                     {}, p, t);
            return want;
        };
        const std::vector<int> w64 = want_of(64), w100 = want_of(100), wall = want_of(0);
        const bool seen = w64 != w100 && w100 != wall && w64 != wall;
        std::printf("  %-34s %s\n", "top_k lengths change the draw", seen ? "yes" : "*** NO: the fixture cannot see it ***");
        bad += seen ? 0 : 1;
        struct K { const char* name; int top_k; const std::vector<int>* want; };
        const K ks[] = {{"sampled top_k=64", 64, &w64}, {"sampled top_k=65", 65, nullptr},
                        {"sampled top_k=100", 100, &w100}, {"sampled top_k=0 is the whole row", 0, &wall},
                        {"sampled top_k=-3 is the whole row", -3, &wall},
                        {"sampled top_k > n_vocab is the whole row", NV + 5, &wall}};
        for (const K& k : ks) {
            basalt::kernels::SamplerParams p = base; p.top_k = k.top_k;
            bad += run(k.name, l, NT, p, k.want ? *k.want : want_of(k.top_k));
        }
    }

    // ---- fixture 15: `penalty_rows`, host only, against the plain definition: row t = the last h tokens of tail +
    // window[0..t], -1 padded in front.  Covers a tail shorter than, equal to and longer than h.
    {
        int wrong = 0, cases = 0;
        for (int n_tail : {0, 1, 5, 63, 64, 65, 300}) {
            for (int T : {1, 3, 8}) {
                for (int h : {1, 4, 64, 100}) {
                    std::vector<int32_t> tail((size_t) n_tail), window((size_t) T);
                    for (int i = 0; i < n_tail; ++i) tail[(size_t) i] = 1000 + i;
                    for (int i = 0; i < T; ++i) window[(size_t) i] = 5000 + i;
                    std::vector<int32_t> rows((size_t) T * h, 12345);
                    basalt::kernels::penalty_rows(tail.data(), n_tail, window.data(), T, h, rows.data());
                    for (int t = 0; t < T; ++t) {
                        std::vector<int32_t> seq(tail);
                        seq.insert(seq.end(), window.begin(), window.begin() + t + 1);
                        std::vector<int32_t> expect((size_t) h, -1);
                        const int take = (int) std::min<size_t>((size_t) h, seq.size());
                        for (int j = 0; j < take; ++j) expect[(size_t) (h - take + j)] = seq[seq.size() - take + j];
                        if (!std::equal(expect.begin(), expect.end(), rows.begin() + (size_t) t * h)) ++wrong;
                        ++cases;
                    }
                    // row 0 = the old single-row staging: consumed tail, then the fed-back head last
                    std::vector<int32_t> old((size_t) h, -1);
                    const int take0 = (int) std::min<int64_t>(h, (int64_t) n_tail + 1);
                    for (int j = 0; j < take0 - 1; ++j) old[(size_t) (h - take0 + j)] = tail[(size_t) (n_tail - (take0 - 1) + j)];
                    old[(size_t) (h - 1)] = window[0];
                    if (!std::equal(old.begin(), old.end(), rows.begin())) ++wrong;
                    ++cases;
                }
            }
        }
        std::printf("  %-34s %s (%d of %d rows differ)\n", "penalty_rows layout", wrong ? "*** WRONG ***" : "matches",
                    wrong, cases);
        bad += wrong;
    }

    // A continuous stream and individual decode calls consume the same draw counters.
    {
        constexpr int count = 32, vocab = 16;
        std::vector<float> uniform(count * vocab, 0.0f);
        float* input = nullptr;
        int* output = nullptr;
        check(cudaMalloc(&input, uniform.size() * sizeof(float)), "counter logits");
        check(cudaMalloc(&output, count * sizeof(int)), "counter output");
        check(cudaMemcpy(input, uniform.data(), uniform.size() * sizeof(float), cudaMemcpyHostToDevice), "counter upload");
        basalt::kernels::SamplerParams p;
        p.top_k = vocab; p.top_p = 1.0f; p.seed = 123; p.counter = (uint64_t(1) << 32) + 7;
        basalt::kernels::sample_tokens(input, count, vocab, nullptr, 0, p, output, nullptr);
        std::vector<int> batch(count), singles(count), repeated(count);
        check(cudaMemcpy(batch.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost), "counter batch");
        for (int i = 0; i < count; ++i) {
            auto one = p; one.counter += i;
            basalt::kernels::sample_tokens(input, 1, vocab, nullptr, 0, one, output + i, nullptr);
        }
        check(cudaMemcpy(singles.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost), "counter singles");
        basalt::kernels::sample_tokens(input, count, vocab, nullptr, 0, p, output, nullptr);
        check(cudaMemcpy(repeated.data(), output, count * sizeof(int), cudaMemcpyDeviceToHost), "counter repeated");
        bool varies = false;
        for (int i = 1; i < count; ++i) varies |= batch[i] != batch[0];
        const bool valid = batch == singles && batch == repeated && varies;
        std::printf("  sampler draw counter segmentation/repeat: %s\n", valid ? "PASS" : "FAIL");
        bad += !valid;
        cudaFree(input); cudaFree(output);
    }

    // ---- fixture 16: THE WHOLE top_k LIST, POSITION BY POSITION, UNDER TIES.  A pick shows the list
    // through one draw; this reads the list itself.  Every row holds a +inf logit, so the tail's arithmetic is NaN
    // (inf - inf), no cut fires and no draw lands: the chain returns its LAST kept entry, sel_ids[k - 1].  Launching
    // top_k = 1..64 then reads the list one position at a time - its set and its order - and 65, 100, 1,000 and the
    // whole row (0, -3) read the wide path's sorted list the same way.  The rows make the order
    // rest on the tie rule: hundreds of logits share the top finite values, spread over every split block, warp and
    // lane; -0 and +0 tie; -inf and NaN are mixed in; a row has fewer finite logits than 64 (the sentinel id 0 must
    // come out); a penalised row lands its penalised tokens exactly on other tokens' values.  Vocabularies: the
    // engine's 248,320 (a partial last split block), 100,003, 262,144 (the widest split), 262,145 (one more: the
    // one-block fallback) and 1,000.
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        int wrong = 0, probes = 0, sentinels = 0;
        for (int nv : {248320, 100003, 262144, 262145, 1000}) {
            const int T = 4, H = 64;
            std::mt19937 rng((unsigned) (1600 + nv));
            std::normal_distribution<float> g(0.0f, 1.0f);
            std::vector<float> l((size_t) nv * T);
            for (auto& v : l) v = std::floor(g(rng) * 4.0f) / 4.0f;          // quarter steps: ties everywhere
            auto spread = [&](int j) { return (int) (((int64_t) j * 7919 + 13) % nv); };
            // row 0: 20 logits at 6.25 and 300 at 6.0 over the whole row, two +inf
            float* r0 = l.data();
            for (int j = 0; j < 320; ++j) r0[spread(j)] = j < 20 ? 6.25f : 6.0f;
            r0[nv / 2] = inf;
            r0[nv - 1] = inf;
            // row 1: nothing above 0, every zero signed by its id's parity (-0 at even ids), one +inf
            float* r1 = l.data() + (size_t) nv;
            for (int v = 0; v < nv; ++v) {
                r1[v] = -std::fabs(r1[v]);
                if (r1[v] == 0.0f) r1[v] = (v & 1) ? 0.0f : -0.0f;
            }
            r1[3] = inf;
            // row 2: -inf everywhere but ten finite logits (two values), two NaN and a +inf: 11 candidates in all
            float* r2 = l.data() + (size_t) 2 * nv;
            for (int v = 0; v < nv; ++v) r2[v] = -inf;
            for (int j = 0; j < 10; ++j) r2[spread(j + 400)] = j < 5 ? 1.0f : 0.5f;
            r2[spread(500)] = qnan;
            r2[spread(501)] = qnan;
            r2[spread(502)] = inf;
            // row 3: penalties.  Window ids on block and warp edges, repeats, and ids outside the vocabulary; the
            // penalised tokens sit at 9.0, which repeat 2 / freq 0.25 / present 0.5 turns into 4.0 - 0.25 x count
            // (3.75, 3.5, ...), values the quarter-step logits share.
            float* r3 = l.data() + (size_t) 3 * nv;
            std::vector<int> hist((size_t) T * H, -1);
            int* h3 = hist.data() + (size_t) 3 * H;
            const int edges[] = {0, 1023, 1024, 4095, 4096, 8191, 8192, 12345, nv / 2 + 1, nv - 2};
            int hn = 0;
            for (int e : edges)
                if (e < nv && e != nv / 2) {
                    h3[hn++] = e;
                    if (hn % 3 == 0) h3[hn++] = e;                              // counted twice
                    r3[e] = 9.0f;
                }
            h3[hn++] = nv;                                                      // ignored: outside
            h3[hn++] = nv + 77;
            h3[hn++] = -5;
            for (int j = 0; j < 30; ++j) r3[spread(j + 600)] = j < 15 ? 3.75f : 3.5f;
            r3[nv / 2] = inf;                                                   // not in the window

            basalt::kernels::SamplerParams base;
            base.top_p = 1.0f; base.min_p = 0.0f; base.temperature = 0.8f; base.seed = 16;
            base.penalty_last_n = H; base.penalty_repeat = 2.0f; base.penalty_freq = 0.25f;
            base.penalty_present = 0.5f;
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t)
                lists.push_back(mirror_sorted(l.data() + (size_t) t * nv, nv, window_of(hist, H, t, H), base));
            DeviceRows rows(l, T, hist, H);
            std::vector<int> top_ks;
            for (int k = 1; k <= 64; ++k) top_ks.push_back(k);
            for (int k : {65, 100, 1000, 0, -3}) top_ks.push_back(k);
            for (int top_k : top_ks) {
                basalt::kernels::SamplerParams p = base;
                p.top_k = top_k;
                p.top_p = (top_k & 1) ? 0.5f : 1.0f;                            // both tail branches (NaN: no cut)
                p.counter = (uint64_t) (top_k + 3);
                const int k = sampled_k(p.top_k, nv);
                const std::vector<int> got = rows.sample(p, nullptr);
                for (int t = 0; t < T; ++t) {
                    const int want = lists[(size_t) t].ids[(size_t) (k - 1)];
                    sentinels += (t == 2 && k > 11);
                    ++probes;
                    if (got[(size_t) t] != want) {
                        if (wrong < 8)
                            std::printf("    n_vocab %d row %d top_k %d: position %d want id %d got %d\n", nv, t,
                                        p.top_k, k - 1, want, got[(size_t) t]);
                        ++wrong;
                    }
                }
            }
        }
        // the fixture must reach the sentinel (row 2 has 11 candidates) or it cannot see the "nothing left" rule
        std::printf("  %-34s %s (%d of %d positions differ; %d sentinel positions)\n", "top_k list under ties",
                    wrong || !sentinels ? "*** WRONG ***" : "matches", wrong, probes, sentinels);
        bad += wrong + (sentinels == 0);
    }

    // ---- fixture 17: SAMPLED DRAWS UNDER TIES.  The realistic chain - finite logits on half steps,
    // so dozens of tokens share each value near the top - through every stage: top_k 1 / 20 / 64 / 100 / 0 (the whole
    // row, the wide path), top_p 0.9 / 1,
    // min_p 0 / 0.05, a hot temperature that spreads the draws over the whole list, penalties off and on (half of
    // each window on the row's head, so they reorder it).  17 rows (the split's scratch is first sized for 16: this
    // regrows it), on the legacy stream and on a created one.  Observability: some picks must be tokens that tie
    // with another kept token, or the tie rule would go untested.
    {
        const int T = 17, H = 64;
        cudaStream_t cs = nullptr;
        check(cudaStreamCreate(&cs), "fixture 17 stream");
        int wrong = 0, draws = 0, tied = 0;
        for (int nv : {248320, 512}) {
            std::mt19937 rng((unsigned) (1700 + nv));
            std::normal_distribution<float> g(0.0f, 1.5f);
            std::vector<float> l((size_t) nv * T);
            for (auto& v : l) v = std::floor(g(rng) * 2.0f) / 2.0f;
            if (nv == 512)
                for (auto& v : l) v = std::floor(v / 2.0f);                    // whole steps: a few big tie groups
            std::vector<int> hist((size_t) T * H);
            for (int t = 0; t < T; ++t) {
                const float* row = l.data() + (size_t) t * nv;
                const float mx = *std::max_element(row, row + nv);
                std::vector<int> head;
                for (int v = 0; v < nv; ++v)
                    if (row[v] >= mx - 1.0f) head.push_back(v);
                for (int j = 0; j < H; ++j)
                    hist[(size_t) t * H + j] = (j & 1) ? (int) (rng() % (unsigned) nv)
                                                       : head[(size_t) (rng() % (unsigned) head.size())];
            }
            DeviceRows rows(l, T, hist, H);
            int config = 0;
            for (int pen = 0; pen < 2; ++pen) {
                basalt::kernels::SamplerParams base;
                base.temperature = 2.5f; base.seed = 17;
                base.penalty_last_n = pen ? H : 0;
                base.penalty_repeat = 1.25f; base.penalty_freq = 0.25f; base.penalty_present = 0.5f;
                std::vector<SelList> lists;
                for (int t = 0; t < T; ++t)
                    lists.push_back(mirror_sorted(l.data() + (size_t) t * nv, nv,
                                                  window_of(hist, H, t, base.penalty_last_n), base));
                for (int top_k : {1, 20, 64, 100, 0})
                    for (float top_p : {0.9f, 1.0f})
                        for (float min_p : {0.0f, 0.05f})
                            for (cudaStream_t st : {(cudaStream_t) nullptr, cs}) {
                                basalt::kernels::SamplerParams p = base;
                                p.top_k = top_k; p.top_p = top_p; p.min_p = min_p;
                                p.counter = (uint64_t) (1000 * ++config);
                                const int k = sampled_k(top_k, nv);
                                const std::vector<int> got = rows.sample(p, st);
                                for (int t = 0; t < T; ++t) {
                                    const SelList& sl = lists[(size_t) t];
                                    const int want = mirror_pick_any(sl, k, p, t);
                                    ++draws;
                                    int same = 0;
                                    for (int i = 0; i < k; ++i) {
                                        if (sl.ids[(size_t) i] != want) continue;
                                        for (int j = 0; j < k; ++j) same += sl.logit[(size_t) j] == sl.logit[(size_t) i];
                                        break;
                                    }
                                    tied += same > 1;
                                    if (got[(size_t) t] != want) {
                                        if (wrong < 8)
                                            std::printf("    n_vocab %d row %d top_k %d top_p %.2f min_p %.2f pen %d: "
                                                        "want %d got %d\n", nv, t, top_k, (double) top_p,
                                                        (double) min_p, pen, want, got[(size_t) t]);
                                        ++wrong;
                                    }
                                }
                            }
            }
        }
        cudaStreamDestroy(cs);
        std::printf("  %-34s %s (%d of %d draws differ; %d picks tie with another kept token)\n",
                    "sampled draws under ties", wrong || !tied ? "*** WRONG ***" : "matches", wrong, draws, tied);
        bad += wrong + (tied == 0);
    }

    // ---- fixture 18: THE DEFAULT PATH'S AUTOMATIC FALLBACKS.  (a) A stream under graph capture
    // (ThreadLocal mode) gets the one-block kernel, penalty bitmap in dynamic shared memory, inside the graph: the
    // capture must succeed and the replayed graph (twice) must pick the mirror's tokens; the same stream uncaptured
    // then takes the split path (its scratch is first allocated after the capture) and picks the same.  (b) More
    // rows than a split launch takes (64) fall back to one block; exactly 64 stay split.
    {
        int wrong = 0, draws = 0;
        const int H = 64;
        auto compare = [&](const char* what, const std::vector<int>& got, const std::vector<SelList>& lists, int k,
                           const basalt::kernels::SamplerParams& p) {
            for (size_t t = 0; t < got.size(); ++t) {
                const int want = mirror_pick(lists[t], k, p, (int) t);
                ++draws;
                if (got[t] != want) {
                    if (wrong < 8) std::printf("    %s row %zu: want %d got %d\n", what, t, want, got[t]);
                    ++wrong;
                }
            }
        };
        auto make = [&](int nv, int T, unsigned seed, std::vector<float>& l, std::vector<int>& hist) {
            std::mt19937 rng(seed);
            std::normal_distribution<float> g(0.0f, 1.5f);
            l.assign((size_t) nv * T, 0.0f);
            for (auto& v : l) v = std::floor(g(rng) * 2.0f) / 2.0f;
            hist.assign((size_t) T * H, 0);
            for (auto& h : hist) h = (int) (rng() % (unsigned) nv);
        };
        {
            const int nv = 248320, T = 3;
            std::vector<float> l;
            std::vector<int> hist;
            make(nv, T, 1800u, l, hist);
            basalt::kernels::SamplerParams p;
            p.top_k = 20; p.top_p = 0.9f; p.temperature = 2.5f; p.seed = 18; p.counter = 77;
            p.penalty_last_n = H; p.penalty_repeat = 1.25f; p.penalty_freq = 0.25f; p.penalty_present = 0.5f;
            const int k = sampled_k(p.top_k, nv);
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t)
                lists.push_back(mirror_select(l.data() + (size_t) t * nv, nv, window_of(hist, H, t, H), p, k));
            DeviceRows rows(l, T, hist, H);
            cudaStream_t cs = nullptr;
            check(cudaStreamCreate(&cs), "fixture 18 stream");
            check(cudaMemset(rows.o, 0xFF, (size_t) T * sizeof(int)), "fixture 18 fill");
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
            basalt::kernels::sample_tokens(rows.l, T, nv, rows.h, H, p, rows.o, cs);
            check(cudaStreamEndCapture(cs, &graph), "end capture");
            check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
            for (int replay = 0; replay < 2; ++replay) {
                check(cudaMemset(rows.o, 0xFF, (size_t) T * sizeof(int)), "fixture 18 refill");
                check(cudaGraphLaunch(exec, cs), "graph launch");
                check(cudaStreamSynchronize(cs), "graph sync");
                std::vector<int> got((size_t) T);
                check(cudaMemcpy(got.data(), rows.o, got.size() * sizeof(int), cudaMemcpyDeviceToHost), "back");
                compare("captured graph", got, lists, k, p);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            compare("same stream, uncaptured", rows.sample(p, cs), lists, k, p);
            cudaStreamDestroy(cs);
        }
        for (int T : {64, 70}) {
            const int nv = 512;
            std::vector<float> l;
            std::vector<int> hist;
            make(nv, T, 1810u + (unsigned) T, l, hist);
            basalt::kernels::SamplerParams p;
            p.top_k = 64; p.top_p = 1.0f; p.temperature = 2.5f; p.seed = 18; p.counter = (uint64_t) T;
            const int k = sampled_k(p.top_k, nv);
            std::vector<SelList> lists;
            for (int t = 0; t < T; ++t) lists.push_back(mirror_select(l.data() + (size_t) t * nv, nv, {}, p, k));
            DeviceRows rows(l, T, hist, 0);
            compare(T > 64 ? "70 rows (one block)" : "64 rows (split)", rows.sample(p, nullptr), lists, k, p);
        }
        std::printf("  %-34s %s (%d of %d draws differ)\n", "fallbacks: graph capture, row cap",
                    wrong ? "*** WRONG ***" : "matches", wrong, draws);
        bad += wrong;
    }

    // 19. Packed uint32_t allow_mask: bitwise identical to equivalent -inf entries in logit_bias across greedy,
    //     one-block (captured graph), two-launch split, fused, bitonic sort, wide sort, penalties, -inf user_bias on
    //     allowed tokens, and an all-zero mask.
    {
        int wrong = 0, draws = 0;
        cudaStream_t cap_stream = nullptr;
        check(cudaStreamCreate(&cap_stream), "fixture 19 stream");
        for (int nv : {248320, 4099}) {
            const int T = 4, H = 32;
            const size_t n_words = ((size_t) nv + 31u) / 32u;
            std::mt19937 rng(1919u + (unsigned) nv);
            std::normal_distribution<float> g(0.0f, 1.5f);
            std::uniform_real_distribution<float> ub(-2.0f, 2.0f);
            std::vector<float> l((size_t) nv * T, 0.0f);
            for (auto& v : l) v = std::floor(g(rng) * 2.0f) / 2.0f;
            std::vector<int> hist((size_t) T * H, 0);
            for (auto& h : hist) h = (int) (rng() % (unsigned) nv);
            std::vector<uint32_t> h_mask(n_words, 0u);
            std::vector<uint32_t> h_zero(n_words, 0u);
            std::vector<float> h_user((size_t) nv, 0.0f);
            std::vector<float> h_comb_only((size_t) nv, -std::numeric_limits<float>::infinity());
            std::vector<float> h_comb_user((size_t) nv, -std::numeric_limits<float>::infinity());
            std::vector<float> h_all_inf((size_t) nv, -std::numeric_limits<float>::infinity());
            for (int v = 0; v < nv; ++v) {
                if (v == 3) h_user[(size_t) v] = -std::numeric_limits<float>::infinity();
                else h_user[(size_t) v] = (v % 11 == 0) ? ub(rng) : 0.0f;
                if ((v % 19) == 3 || v == nv - 1) {
                    h_mask[(size_t) v >> 5] |= 1u << ((unsigned) v & 31u);
                    h_comb_only[(size_t) v] = 0.0f;
                    h_comb_user[(size_t) v] = h_user[(size_t) v];
                }
            }
            uint32_t* d_mask = nullptr;
            uint32_t* d_zero = nullptr;
            float* d_user = nullptr;
            float* d_comb_only = nullptr;
            float* d_comb_user = nullptr;
            float* d_all_inf = nullptr;
            check(cudaMalloc(&d_mask, n_words * sizeof(uint32_t)), "fixture 19 d_mask");
            check(cudaMalloc(&d_zero, n_words * sizeof(uint32_t)), "fixture 19 d_zero");
            check(cudaMalloc(&d_user, (size_t) nv * sizeof(float)), "fixture 19 d_user");
            check(cudaMalloc(&d_comb_only, (size_t) nv * sizeof(float)), "fixture 19 d_comb_only");
            check(cudaMalloc(&d_comb_user, (size_t) nv * sizeof(float)), "fixture 19 d_comb_user");
            check(cudaMalloc(&d_all_inf, (size_t) nv * sizeof(float)), "fixture 19 d_all_inf");
            check(cudaMemcpy(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice), "fixture 19 mask h2d");
            check(cudaMemcpy(d_zero, h_zero.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice), "fixture 19 zero h2d");
            check(cudaMemcpy(d_user, h_user.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 user h2d");
            check(cudaMemcpy(d_comb_only, h_comb_only.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 comb0 h2d");
            check(cudaMemcpy(d_comb_user, h_comb_user.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 combu h2d");
            check(cudaMemcpy(d_all_inf, h_all_inf.data(), (size_t) nv * sizeof(float), cudaMemcpyHostToDevice), "fixture 19 allinf h2d");
            DeviceRows rows(l, T, hist, H);
            check(basalt::kernels::sampler_wide_reserve(nv, nullptr) ? cudaSuccess : cudaErrorMemoryAllocation, "fixture 19 wide reserve");
            auto run_one_block = [&](const basalt::kernels::SamplerParams& p, int use_pen) {
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ex = nullptr;
                check(cudaMemset(rows.o, 0xFF, (size_t) T * sizeof(int)), "fixture 19 ob fill");
                check(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal), "fixture 19 ob begin");
                basalt::kernels::sample_tokens(rows.l, T, nv, use_pen ? rows.h : nullptr, use_pen ? H : 0, p, rows.o, cap_stream);
                check(cudaStreamEndCapture(cap_stream, &gr), "fixture 19 ob end");
                check(cudaGraphInstantiate(&ex, gr, 0), "fixture 19 ob inst");
                check(cudaGraphLaunch(ex, cap_stream), "fixture 19 ob launch");
                check(cudaStreamSynchronize(cap_stream), "fixture 19 ob sync");
                std::vector<int> out((size_t) T);
                check(cudaMemcpy(out.data(), rows.o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "fixture 19 ob d2h");
                cudaGraphExecDestroy(ex);
                cudaGraphDestroy(gr);
                return out;
            };
            for (int use_user : {0, 1}) {
                for (int use_pen : {0, 1}) {
                    auto run_pair = [&](basalt::kernels::SamplerParams base, int split_mode, bool all_zero = false) {
                        if (use_pen) {
                            base.penalty_last_n = H;
                            base.penalty_repeat = 1.25f;
                            base.penalty_freq = 0.25f;
                            base.penalty_present = 0.5f;
                        }
                        basalt::kernels::SamplerParams p_ref = base;
                        p_ref.logit_bias = all_zero ? d_all_inf : (use_user ? d_comb_user : d_comb_only);
                        p_ref.allow_mask = nullptr;
                        basalt::kernels::SamplerParams p_bit = base;
                        p_bit.logit_bias = use_user ? d_user : nullptr;
                        p_bit.allow_mask = all_zero ? d_zero : d_mask;
                        std::vector<int> ref((size_t) T), got((size_t) T);
                        if (split_mode == -2) {
                            ref = run_one_block(p_ref, use_pen);
                            got = run_one_block(p_bit, use_pen);
                        } else if (split_mode < 0) {
                            ref = rows.sample(p_ref, nullptr);
                            got = rows.sample(p_bit, nullptr);
                        } else {
                            basalt::kernels::sample_tokens_split(split_mode, rows.l, T, nv, use_pen ? rows.h : nullptr,
                                                                 use_pen ? H : 0, p_ref, rows.o, nullptr, 0, nullptr, nullptr);
                            check(cudaDeviceSynchronize(), "fixture 19 ref sync");
                            check(cudaMemcpy(ref.data(), rows.o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "fixture 19 ref d2h");
                            basalt::kernels::sample_tokens_split(split_mode, rows.l, T, nv, use_pen ? rows.h : nullptr,
                                                                 use_pen ? H : 0, p_bit, rows.o, nullptr, 0, nullptr, nullptr);
                            check(cudaDeviceSynchronize(), "fixture 19 bit sync");
                            check(cudaMemcpy(got.data(), rows.o, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost), "fixture 19 bit d2h");
                        }
                        for (int t = 0; t < T; ++t) {
                            ++draws;
                            if (got[(size_t) t] != ref[(size_t) t]) ++wrong;
                        }
                    };
                    basalt::kernels::SamplerParams gp;
                    gp.greedy = true;
                    gp.temperature = 0.0f;
                    run_pair(gp, -1);
                    run_pair(gp, -1, true);

                    basalt::kernels::SamplerParams sp;
                    sp.top_k = 20; sp.top_p = 0.95f; sp.temperature = 0.8f; sp.seed = 19; sp.counter = 42;
                    run_pair(sp, -2);
                    run_pair(sp, 0);
                    run_pair(sp, 1);
                    run_pair(sp, 2);
                    run_pair(sp, 2, true);
                    sp.top_k = 0;
                    run_pair(sp, 3);
                }
            }
            cudaFree(d_mask);
            cudaFree(d_zero);
            cudaFree(d_user);
            cudaFree(d_comb_only);
            cudaFree(d_comb_user);
            cudaFree(d_all_inf);
        }
        cudaStreamDestroy(cap_stream);
        std::printf("  %-34s %s (%d of %d draws differ)\n", "allow_mask bitmask parity",
                    wrong ? "*** WRONG ***" : "matches", wrong, draws);
        bad += wrong;
    }

    bad += probe_parity();
    bad += split_parity(false);

    std::printf("\nsampler: %d failures\n", bad);
    if (bad) return 1;
    if (selftest) std::printf("sampler_parity OK\n");
    return 0;
}
