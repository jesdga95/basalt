#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace qsa_parity_test {

using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

/// A device buffer with the boilerplate folded in.  A test that allocates twenty buffers by hand spends its
/// attention on memcpy arguments instead of on the kernel.
template <typename T>
struct Dev {
    T* p = nullptr;
    Dev() = default;
    explicit Dev(size_t n) { alloc(n); }
    ~Dev() { if (p) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void alloc(size_t n) {
        if (p) { cudaFree(p); p = nullptr; }
        if (n) check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
    }
    void put(const std::vector<T>& v) {
        if (!p) alloc(v.size());
        check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> get(size_t n) const {
        std::vector<T> v(n);
        check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return v;
    }
};

inline std::vector<double> as_d(const std::vector<float>& v) { return std::vector<double>(v.begin(), v.end()); }
inline std::vector<float> as_f(const std::vector<double>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = (float) v[i];
    return o;
}

/// Relative error against the magnitude of the TERMS.  See the header comment.
inline double rel_terms(double want, double got, double terms) {
    return std::fabs(want - got) / (terms > 1e-30 ? terms : 1e-30);
}

inline double rel_l1(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs(a[i] - b[i]);
        m += std::fabs(a[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

inline int g_bad = 0;
inline std::string pct(double rel) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f%% apart", rel * 100.0);
    return b;
}
inline void verdict(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %-48s %-6s %s\n", name.c_str(), ok ? "yes" : "*** NO ***", detail.c_str());
    if (!ok) ++g_bad;
}
inline void report(const std::string& name, double v, const char* unit) {
    std::printf("  %-48s %s %.3e\n", name.c_str(), unit, v);
}
inline void require(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("  %-48s %-6s %s\n", name.c_str(), ok ? "ok" : "*** BAD ***", detail.c_str());
    if (!ok) ++g_bad;
}

// ================= the reference: the Python reference, in double =================

/// Which of the rival readings to compute.  The defaults are the SOURCE's reading.
struct Alt {
    bool rotate_at_block_start = true;  ///< false: rotate at the block's LAST cell         (WRONG)
    bool pool_then_norm = true;         ///< false: mean of the per-cell norms              (WRONG)
    bool dead_from_first = true;        ///< false: the spare key from the LAST raw key     (WRONG)
    bool rope_raw = false;              ///< true:  rotate the raw keys before pooling      (WRONG)
    bool relu_per_head = true;          ///< false: relu(sum of the head dots)              (WRONG)
    bool use_relu = true;               ///< false: no relu at all                          (WRONG)
    bool use_bias = true;               ///< false: drop the per-block bias                 (WRONG)
    bool kv_divide = true;              ///< false: q % n_head_kv instead of q / 12          (WRONG)
    bool apply_scale = true;            ///< false: no 1/sqrt(head_dim)                      (WRONG)
    bool gate_second_half = true;       ///< false: the gate from the FIRST half             (WRONG)
    bool gate_sigmoid = true;           ///< false: silu instead of sigmoid                  (WRONG)
};

/// `x*y + z` with the product ROUNDED first, i.e. no FMA contraction.
///
/// A host compiler may contract `ss += v*v` into an FMA, which makes the reference MORE accurate than
/// the kernel's explicit `__fadd_rn(__fmul_rn(v, v))` and the spare key come out one bit different in some
/// components.  The kernel's arithmetic is what is under test, so the reference REPRODUCES it instead of
/// beating it; `volatile` is what stops the compiler re-fusing the two operations.
inline double mul_add_plain(double x, double y, double z) {
    const volatile double p = x * y;
    return z + p;
}

/// the Python reference in double, in place.  `w` may be empty (w = None).
inline void ref_rms_norm(std::vector<double>& x, const std::vector<float>& w, float eps) {
    double ss = 0;
    for (double v : x) ss = mul_add_plain(v, v, ss);
    const double inv = 1.0 / std::sqrt(ss / (double) x.size() + (double) eps);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * (w.empty() ? 1.0 : (double) w[i]);
}

/// the Python reference in double: NEOX pairs (i, i + n_rot/2), partial over the first n_rot dims.
///
/// `terms`, when given, receives the magnitude of each component's TERMS - `|a c| + |b s|` where the
/// rotation subtracts - so a comparison can divide by that instead of by the result, which cancels.
inline void ref_rope_neox(std::vector<double>& x, double pos, int n_rot, double theta,
                   std::vector<double>* terms = nullptr) {
    const int half = n_rot / 2;
    std::vector<double> a(x.begin(), x.begin() + half), b(x.begin() + half, x.begin() + n_rot);
    if (terms) {
        terms->assign(x.size(), 0.0);
        for (size_t i = (size_t) n_rot; i < x.size(); ++i) (*terms)[i] = std::fabs(x[i]);
    }
    for (int i = 0; i < half; ++i) {
        const double inv = std::pow(theta, -2.0 * (double) i / (double) n_rot);
        const double ang = pos * inv, c = std::cos(ang), s = std::sin(ang);
        x[i] = a[i] * c - b[i] * s;
        x[half + i] = a[i] * s + b[i] * c;
        if (terms) {
            (*terms)[i] = std::fabs(a[i] * c) + std::fabs(b[i] * s);
            (*terms)[half + i] = std::fabs(a[i] * s) + std::fabs(b[i] * c);
        }
    }
}

inline const int64_t REF_R = 4;    ///< IDX_BLOCK, checked against the shapes at the top of main

/// `QsaCache`, holding f64 rows - the reference never sees an fp16 key.
struct RefCache {
    std::vector<std::vector<double>> k, v, raw;
    std::vector<double> pos;
    int64_t size() const { return (int64_t) pos.size(); }
    void append(std::vector<double> kk, std::vector<double> vv, std::vector<double> rr, double p) {
        k.push_back(std::move(kk));
        v.push_back(std::move(vv));
        raw.push_back(std::move(rr));
        pos.push_back(p);
    }
};

/// `QsaCache.pooled_raw(r)` - BEFORE the norm, which is the only place the 1/r divisor is observable.
inline std::vector<double> ref_pooled_raw(const RefCache& c) {
    const int64_t n_bid = c.size() / REF_R, dim = (int64_t) c.raw[0].size();
    std::vector<double> out((size_t) n_bid * dim, 0.0);
    for (int64_t b = 0; b < n_bid; ++b)
        for (int64_t i = 0; i < REF_R; ++i)
            for (int64_t d = 0; d < dim; ++d) out[(size_t) b * dim + d] += c.raw[(size_t) (b * REF_R + i)][(size_t) d];
    for (auto& x : out) x /= (double) REF_R;
    return out;
}

/// `pooled_keys` + `dead_pooled_key`, in the readback order `indexer_scores` uses: (n_bid + 1, idx_dim).
inline std::vector<double> ref_pooled(const RefCache& c, const std::vector<float>& w_kn, float eps, int n_rot,
                               double theta, const Alt& o,
                               std::vector<double>* terms_out = nullptr) {
    const int64_t n_bid = c.size() / REF_R, dim = (int64_t) c.raw[0].size();
    std::vector<double> pooled((size_t) (n_bid + 1) * dim, 0.0);
    std::vector<std::vector<double>> rows(c.raw);
    if (o.rope_raw)
        for (size_t j = 0; j < rows.size(); ++j) ref_rope_neox(rows[j], c.pos[j], n_rot, theta);

    for (int64_t b = 0; b < n_bid; ++b) {
        std::vector<double> m((size_t) dim, 0.0);
        if (o.pool_then_norm) {
            for (int64_t i = 0; i < REF_R; ++i)
                for (int64_t d = 0; d < dim; ++d)
                    m[(size_t) d] += rows[(size_t) (b * REF_R + i)][(size_t) d] / (double) REF_R;
            ref_rms_norm(m, w_kn, eps);
        } else {
            for (int64_t i = 0; i < REF_R; ++i) {
                std::vector<double> one = rows[(size_t) (b * REF_R + i)];
                ref_rms_norm(one, w_kn, eps);
                for (int64_t d = 0; d < dim; ++d) m[(size_t) d] += one[(size_t) d] / (double) REF_R;
            }
        }
        std::vector<double> terms;
        ref_rope_neox(m, o.rotate_at_block_start ? c.pos[(size_t) (b * REF_R)]
                                                 : c.pos[(size_t) (b * REF_R + REF_R - 1)],
                      n_rot, theta, terms_out ? &terms : nullptr);
        for (int64_t d = 0; d < dim; ++d) pooled[(size_t) b * dim + d] = m[(size_t) d];
        if (terms_out) {
            if (b == 0) terms_out->assign((size_t) (n_bid + 1) * dim, 0.0);
            for (int64_t d = 0; d < dim; ++d) (*terms_out)[(size_t) b * dim + d] = terms[(size_t) d];
        }
    }
    std::vector<double> dead = rows[o.dead_from_first ? 0 : rows.size() - 1];
    ref_rms_norm(dead, w_kn, eps);
    ref_rope_neox(dead, 0.0, n_rot, theta);      // the identity, but computed the reference's way
    for (int64_t d = 0; d < dim; ++d) pooled[(size_t) n_bid * dim + d] = dead[(size_t) d];
    return pooled;
}

/// the Python reference - per CELL, after the `cell_block` mapping.
inline std::vector<double> ref_indexer_scores(const std::vector<double>& pooled, int64_t n_bid,
                                       const std::vector<double>& q_idx, int64_t idx_n_head, int64_t idx_dim,
                                       const std::vector<float>& bias, int64_t n_kv, const Alt& o) {
    std::vector<double> per_block((size_t) n_bid + 1, 0.0);
    for (int64_t b = 0; b <= n_bid; ++b) {
        double s = 0;
        for (int64_t h = 0; h < idx_n_head; ++h) {
            double dot = 0;
            for (int64_t d = 0; d < idx_dim; ++d)
                dot += pooled[(size_t) b * idx_dim + d] * q_idx[(size_t) h * idx_dim + d];
            if (!o.use_relu) s += dot;
            else if (o.relu_per_head) s += dot > 0 ? dot : 0.0;
            else s += dot;
        }
        if (o.use_relu && !o.relu_per_head) s = s > 0 ? s : 0.0;
        if (o.use_bias && !bias.empty()) s += (double) bias[(size_t) b];
        if (b == n_bid && n_kv % REF_R != 0) s = (float) s + 1e9f;
        per_block[(size_t) b] = s;
    }
    std::vector<double> cell((size_t) n_kv, 0.0);
    for (int64_t j = 0; j < n_kv; ++j) cell[(size_t) j] = per_block[(size_t) (j / REF_R < n_bid ? j / REF_R : n_bid)];
    return cell;
}

/// the Python reference, spelled with a stable sort rather than the kernel's threshold search, so the
/// two are independent implementations of one rule: score DESCENDING, ties by ASCENDING index.
inline std::vector<int32_t> ref_select(const std::vector<double>& scores, int64_t n_kv, int64_t top_k, bool dense) {
    std::vector<int32_t> idx((size_t) n_kv);
    for (int64_t j = 0; j < n_kv; ++j) idx[(size_t) j] = (int32_t) j;
    if (dense) return idx;
    const int64_t width = std::min(n_kv / REF_R, top_k / REF_R) * REF_R + n_kv % REF_R;
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) {
        const double sa = scores[(size_t) a], sb = scores[(size_t) b];
        if (sa != sb) return sa > sb;
        return a < b;
    });
    idx.resize((size_t) width);
    std::sort(idx.begin(), idx.end());
    return idx;
}

/// the Python reference over an EXPLICIT selected set, reading K/V from whichever table the caller passes
/// so that one piece of code runs on the f64 keys and on the fp16 cache's exact f32 values.
inline std::vector<double> ref_attend(const std::vector<double>& q, int64_t n_head, int64_t n_head_kv, int64_t head_dim,
                               const std::vector<int32_t>& ids, const std::vector<std::vector<double>>& k,
                               const std::vector<std::vector<double>>& v, const Alt& o,
                               std::vector<double>* weights_out) {
    const double scale = o.apply_scale ? 1.0 / std::sqrt((double) head_dim) : 1.0;
    std::vector<double> out((size_t) n_head * head_dim, 0.0);
    if (weights_out) weights_out->assign((size_t) n_head * ids.size(), 0.0);
    for (int64_t h = 0; h < n_head; ++h) {
        const int64_t kv = o.kv_divide ? h / (n_head / n_head_kv) : h % n_head_kv;
        std::vector<double> sc(ids.size());
        for (size_t j = 0; j < ids.size(); ++j) {
            double dot = 0;
            for (int64_t d = 0; d < head_dim; ++d)
                dot += k[(size_t) ids[j]][(size_t) (kv * head_dim + d)] * q[(size_t) (h * head_dim + d)];
            sc[j] = dot * scale;
        }
        const double mx = *std::max_element(sc.begin(), sc.end());
        double sum = 0;
        for (auto& s : sc) { s = std::exp(s - mx); sum += s; }
        for (auto& s : sc) s /= sum;
        if (weights_out)
            for (size_t j = 0; j < ids.size(); ++j) (*weights_out)[(size_t) h * ids.size() + j] = sc[j];
        for (int64_t d = 0; d < head_dim; ++d) {
            double acc = 0;
            for (size_t j = 0; j < ids.size(); ++j) acc += sc[j] * v[(size_t) ids[j]][(size_t) (kv * head_dim + d)];
            out[(size_t) (h * head_dim + d)] = acc;
        }
    }
    return out;
}

/// the Python reference's last two lines.
inline std::vector<double> ref_gate(const std::vector<double>& attn, const std::vector<double>& q_full, int64_t n_head,
                             int64_t head_dim, const Alt& o) {
    std::vector<double> out((size_t) n_head * head_dim, 0.0);
    for (int64_t h = 0; h < n_head; ++h)
        for (int64_t d = 0; d < head_dim; ++d) {
            const int64_t gi = o.gate_second_half ? h * 2 * head_dim + head_dim + d : h * 2 * head_dim + d;
            const double g = q_full[(size_t) gi];
            const double s = o.gate_sigmoid ? 1.0 / (1.0 + std::exp(-g)) : g / (1.0 + std::exp(-g));
            out[(size_t) (h * head_dim + d)] = attn[(size_t) (h * head_dim + d)] * s;
        }
    return out;
}

struct QsaCtx {
    const bool& dense;
    const bool& bench;
    const basalt::kernels::QsaShapes& S;
    const int64_t& NH;
    const int64_t& NKV;
    const int64_t& HD;
    const int64_t& IDXN;
    const int64_t& IDXD;
    const int64_t& R;
    const int64_t& TOPK;
    const int64_t& MAXC;
    const float& EPS;
    std::mt19937& rng;
    std::normal_distribution<double>& gauss;
    const int64_t& SEL_T;
    const int32_t& POS_BASE;
    Dev<float>& dw_kn;
    Dev<float>& dcos;
    Dev<float>& dsin;
    std::vector<float>& q_idx;
};

void qsa_select_checks(QsaCtx& c);
void qsa_decode_checks(QsaCtx& c);

}  // namespace qsa_parity_test
