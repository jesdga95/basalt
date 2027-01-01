// Sparse proposals for Mistral 5's unseeded solo verifier.
#pragma once

#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::models::mistral5::proposal {

constexpr int kDepth = 3;
constexpr int kChoices = 4;
constexpr unsigned kBins = 1u << 24;

struct Table {
    int32_t draft[kDepth];
    int32_t ids[kDepth][kChoices];
    float prob[kDepth][kChoices];
};

// Keep the scope narrow. The request's sampler still computes every target term.
inline bool eligible(const kernels::SamplerParams& p) {
    const bool filtered = (p.top_k >= 8 && p.top_k <= 64) ||
                          (p.top_k == 0 && (p.top_p < 1.f || p.min_p > 0.f));
    return p.draw_drafts && !p.greedy && p.temperature >= .5f && p.temperature <= 1.f &&
           p.think_temperature < 0.f && filtered && p.top_p >= .85f && p.top_p <= 1.f &&
           p.min_p >= 0.f && p.min_p <= .02f && p.min_keep == 1 &&
           p.penalty_last_n == 0 && p.penalty_repeat == 1.f && !p.penalty_freq && !p.penalty_present &&
           !p.xtc_prob && !p.tfs_z && !p.typical_p && !p.top_a && !p.smooth_factor && p.dyna_low == p.dyna_high &&
           !p.logit_bias && !p.allow_mask && !p.top_ids && !p.n_top && !p.row_offsets && !p.row_seeds &&
           !p.row_counters && !p.drafts && !p.q_ids && !p.q_p && !p.n_drawn && !p.q_n &&
           p.counter <= (UINT64_MAX - kDepth) / kDepth;
}

// Host equivalent of philox_uniform(seed, counter, kPhiloxDraft), in integer bins.
// Index by the start of the window and the depth. Rejected suffixes cannot
// reuse a draw that influenced the size of a previous window.
inline unsigned ticket(uint64_t seed, uint64_t counter) {
    uint32_t a = uint32_t(counter), b = uint32_t(counter >> 32);
    uint32_t c = uint32_t(seed), d = uint32_t(seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint64_t x = uint64_t(0x9E3779B9u) * a, y = uint64_t(0xBB67AE85u) * c;
        a = uint32_t(y >> 32) ^ b ^ i;
        c = uint32_t(x >> 32) ^ d ^ 1u;
        b = uint32_t(y);
        d = uint32_t(x);
    }
    return a >> 8;
}

// Order ties by primary, then token ID. Atomic list insertion has no fixed order.
// Missing entries have zero mass and ID -1. Decline the entire chain before
// drawing if a live list is malformed, deterministic or contains Nano's EOS.
inline bool prepare(const kernels::MxScreenRows& x, int primary, Table& q, int j, float temperature) {
    if (x.n < 2 || x.n > x.capacity) return false;
    auto& ids = q.ids[j];
    auto& probs = q.prob[j];
    int n = 0;
    float val[kChoices]{};
    for (int k = 0; k < x.n; ++k) {
        const int id = x.id[k];
        const float v = x.logit[k];
        if (unsigned(id) >= 262144u || !std::isfinite(v)) return false;
        int at = 0;
        for (; at < n; ++at) {
            if (ids[at] == id) return false;
            if (val[at] < v || (val[at] == v && (id == primary || (ids[at] != primary && id < ids[at])))) break;
        }
        if (at == kChoices) continue;
        n = std::min(kChoices, n + 1);
        for (int i = n - 1; i > at; --i) {
            val[i] = val[i - 1];
            ids[i] = ids[i - 1];
        }
        ids[at] = id;
        val[at] = v;
    }
    if (n < 2 || ids[0] != primary) return false;
    // Temperature adjusts the proposal only. The verifier still computes
    // the target distribution with all requested filters, in their usual order.
    const double inv = 1. / double(temperature);
    double z = 0., w[kChoices]{};
    for (int i = 0; i < n; ++i) {
        if (ids[i] == 2) return false;
        for (int l = 0; l < i; ++l) if (ids[i] == ids[l]) return false;
        z += (w[i] = std::exp((double(val[i]) - double(val[0])) * inv));
    }
    // Match the sampler's 24-bit uniform exactly. CDF differences sum to
    // one in both float and double, including very small or tied weights.
    unsigned left = 0;
    double sum = 0.;
    for (int i = 0; i < kChoices; ++i) {
        sum += w[i];
        const unsigned end = i + 1 >= n ? kBins : unsigned(sum / z * kBins + .5);
        if (i >= n) ids[i] = -1;
        probs[i] = float(end - left) / kBins;
        left = end;
    }
    return probs[0] < 1.f;
}

inline int plan(const kernels::MxScreenRows* x, const int32_t* primary, int depth,
                const kernels::SamplerParams& p, Table& q) {
    if (!x || !primary || depth < 1 || depth > kDepth || !eligible(p)) return 0;
    for (int j = 0; j < depth; ++j)
        if (!prepare(x[j], primary[j], q, j, p.temperature)) return 0;
    for (int j = 0; j < depth; ++j) {
        const unsigned u = ticket(p.seed, kDepth * p.counter + j);
        unsigned end = 0;
        for (int i = 0; i < kChoices; ++i) {
            end += unsigned(q.prob[j][i] * kBins);
            if (u < end) {
                q.draft[j] = q.ids[j][i];
                break;
            }
        }
        // Later draft logits assumed the primary token. Stop at a change.
        if (q.draft[j] != primary[j]) return j + 1;
    }
    return depth;
}

}  // namespace basalt::models::mistral5::proposal
