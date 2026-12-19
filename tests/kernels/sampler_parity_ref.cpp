#include "sampler_parity.hpp"

namespace sampler_parity_test {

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

}  // namespace sampler_parity_test
