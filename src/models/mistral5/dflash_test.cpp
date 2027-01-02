// src/models/mistral5/dflash_test.cpp - the block drafter's runtime (dflash.cpp) on one card (exit 77 without one), over
// small made-up weights: a commit in one call against the same rows in several and past the rings' turn, a gap and a
// step back, a block's drafts against the drafter worked out on the CPU here (fc, the norms, the convolutions, the causal
// attention over the sliding window, the MLP, the head and the selector's walk; rounded where the runtime stores bf16
// rows, fp16 cells and q8_1 rows, summed in double), a block cut short, the window's lower edge, a subset head, the
// projections in NVFP4, and work_bytes against the device memory init and open take at the pack's shape. Then several
// sessions' commits and blocks in one call against each session's own calls on a drafter of one slot: the same bits, as
// every kernel of the drafter gives a row the bits its session alone gives it.
#include "models/mistral5/dflash.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "models/mistral5/kernels/kernel_test.hpp"
#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {
struct DflashTestAccess {   // the drafter's test friend
    static DflashGeometry& geo(Dflash& d) { return d.d_; }
    static DflashWeights& weights(Dflash& d) { return d.w_; }
    static int64_t& width(Dflash& d) { return d.E_; }
};
}  // namespace basalt::models::mistral5

namespace {

using namespace basalt::models::mistral5;
namespace kt = basalt::models::mistral5::kernel_test;
namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;

constexpr int kSkipCode = 77;
// The card against the CPU's sums in double, largest absolute difference. The card adds in fp32 in its own order and its
// attention multiplies in half precision; a sum that lands across a bf16 rounding of a layer's input moves the rows after
// it by that step.
// A ring cell a commit wrote (keys of unit RMS a head times k_norm, values of the same order): one product past the taps.
constexpr double kCellTol = 2e-2;
// A block's keys in its last layer (unit RMS, up to 5) and its drafts' chances (shares in 0 .. 1), a layer's roundings
// behind them: up to 2e-2 and 1.2e-2 as measured, where a window a row wider, a row that misses itself or a convolution
// without its second tap moves the keys by 0.2 or more and the chances by 0.25 or more.
constexpr double kKeyTol = 5e-2, kConfTol = 5e-2;

int g_pass = 0, g_fail = 0;

void expect(bool ok, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", buf);
    (ok ? g_pass : g_fail)++;
}

using Rows = std::vector<float>;

float uni(kt::Rng& g, float lo, float hi) { return lo + (hi - lo) * g.unit(); }
Rows vec(kt::Rng& g, size_t n, float lo, float hi) {
    Rows v(n);
    for (float& x : v) x = uni(g, lo, hi);
    return v;
}
uint16_t bf_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) (u >> 16);
}
Rows bf_rows(Rows x) {
    for (float& v : x) v = kt::bf16_round(v);
    return x;
}
std::vector<uint16_t> bf_bits(const Rows& x) {
    std::vector<uint16_t> b(x.size());
    for (size_t i = 0; i < x.size(); ++i) b[i] = bf_bits(x[i]);
    return b;
}
float h16(float x) { return bk::f32_from_f16(bk::f16_from_f32(x)); }

// A projection: its values as the card multiplies by them, [rows][K], and its matrix on the card.
struct Mat {
    int rows = 0, K = 0;
    Rows v;
    DflashMat dev;
};

Mat bf16_mat(kt::Rng& g, int rows, int K, float amp) {
    Mat m{rows, K, bf_rows(vec(g, (size_t) rows * K, -amp, amp)), {}};
    m.dev = {(const uint8_t*) kt::dev(bf_bits(m.v)), nullptr, rows, K, wg::Format::Bf16};
    return m;
}

// Any codes and scales are a matrix: its values are read back through the planes' own decoder.
Mat nvfp4_mat(kt::Rng& g, int rows, int K, float amp) {
    std::vector<uint8_t> p(bk::nvfp4p::bytes(rows, K));
    const size_t codes = bk::nvfp4p::scale_offset(rows, K);
    for (size_t i = 0; i < p.size(); ++i) p[i] = (uint8_t) (i < codes ? g.next() >> 24 : 0x38 + ((g.next() >> 24) & 7));   // scales 1 .. 1.875
    const uint8_t* planes = kt::dev(p);
    uint16_t* raw = kt::zeros<uint16_t>((size_t) rows * K);
    bk::nvfp4p::to_bf16(planes, rows, K, raw, nullptr);
    cudaDeviceSynchronize();
    const std::vector<uint16_t> b = kt::host(raw, (size_t) rows * K);
    cudaFree(raw);
    const float scale = amp / 11.25f;   // the largest code times the largest scale
    Mat m{rows, K, Rows(b.size()), {}};
    for (size_t i = 0; i < b.size(); ++i) m.v[i] = kt::bf16(b[i]) * scale;
    m.dev = {planes, kt::dev(Rows{scale}), rows, K, wg::Format::Nvfp4};
    return m;
}

struct Layer {
    Mat q, k, v, o, gate, up, down, conv_a, conv_f;
    Rows attn_norm, ffn_norm, q_norm, k_norm, base_a, base_f;
};

// A drafter and what it reads of a model, on the host and on the card.
struct Net {
    DflashGeometry d;
    int E = 0, V = 0;
    Mat fc, sel_h, head;                  ///< head: the MXFP8 head's values, [its rows][E]
    Rows hidden_norm, norm, embed, pred, succ;
    std::vector<int32_t> map;             ///< a subset head's rows' tokens; empty: row r is token r
    std::vector<Layer> layers;
    DflashWeights w;
    Mx8 mx;
    DflashTarget t;
    int tap_ld() const { return (int) d.readouts.size() * E; }
};

// The MXFP8 head: per 128 values four UE8M0 scales, then the E4M3 codes.
Mat mx8_head(kt::Rng& g, int rows, int K, Mx8& mx) {
    constexpr int kBlk = 132;
    std::vector<uint8_t> h((size_t) rows * (K / 128) * kBlk);
    Mat m{rows, K, Rows((size_t) rows * K), {}};
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < K / 128; ++b) {
            uint8_t* blk = h.data() + ((size_t) r * (K / 128) + b) * kBlk;
            for (int j = 0; j < 4; ++j) blk[j] = (uint8_t) (121 + (g.next() >> 24) % 3);
            for (int i = 0; i < 128; ++i) {
                uint8_t c;
                do c = (uint8_t) (g.next() >> 24); while (((c >> 3) & 15) > 9);
                blk[4 + i] = c;
                m.v[(size_t) r * K + b * 128 + i] = std::ldexp(1.0f, blk[i / 32] - 127) * kt::e4m3(c);
            }
        }
    mx = {kt::dev(h), rows, K, false};
    return m;
}

Net make_net(bool nvfp4, bool subset) {
    Net n;
    DflashGeometry& d = n.d;
    d.layers = 2, d.block = 16, d.mask_id = 63, d.window = 24, d.n_head = 4, d.n_kv = 2, d.hd = 128, d.ff = 512;
    d.conv_group = 16, d.rank = 32, d.top_k = 8, d.theta = 10000.f, d.eps = 1e-6f;
    d.readouts = {3, 7};
    n.E = 256, n.V = 64;
    const int E = n.E, qd = d.n_head * d.hd, kd = d.n_kv * d.hd;
    kt::Rng g(nvfp4 ? 0x51ull : 0x17ull);
    const auto proj = [&](int rows, int K) { return nvfp4 ? nvfp4_mat(g, rows, K, 2.f / std::sqrt((float) K)) : bf16_mat(g, rows, K, 2.f / std::sqrt((float) K)); };
    const auto dvec = [&](const Rows& v) { return (const float*) kt::dev(v); };
    n.fc = proj(E, n.tap_ld());
    n.sel_h = bf16_mat(g, d.rank, E, 2.f / std::sqrt((float) E));
    n.hidden_norm = vec(g, E, 0.5f, 1.5f), n.norm = vec(g, E, 0.5f, 1.5f);
    n.embed = bf_rows(vec(g, (size_t) n.V * E, -1.f, 1.f));
    n.pred = bf_rows(vec(g, (size_t) n.V * d.rank, -1.f, 1.f)), n.succ = bf_rows(vec(g, (size_t) n.V * d.rank, -1.f, 1.f));
    n.w.fc = n.fc.dev, n.w.sel_h = n.sel_h.dev;
    n.w.hidden_norm = dvec(n.hidden_norm), n.w.norm = dvec(n.norm);
    n.w.pred = kt::dev(bf_bits(n.pred)), n.w.succ = kt::dev(bf_bits(n.succ));
    for (int l = 0; l < d.layers; ++l) {
        Layer L;
        L.q = proj(qd, E), L.k = proj(kd, E), L.v = proj(kd, E), L.o = proj(E, qd);
        L.gate = proj(d.ff, E), L.up = proj(d.ff, E), L.down = proj(E, d.ff);
        L.conv_a = bf16_mat(g, 4 * E / d.conv_group, E, 0.5f / std::sqrt((float) E));
        L.conv_f = bf16_mat(g, 4 * E / d.conv_group, E, 0.5f / std::sqrt((float) E));
        L.attn_norm = vec(g, E, 0.5f, 1.5f), L.ffn_norm = vec(g, E, 0.5f, 1.5f);
        L.q_norm = vec(g, d.hd, 0.5f, 1.5f), L.k_norm = vec(g, d.hd, 0.5f, 1.5f);
        L.base_a = vec(g, (size_t) 4 * E, -1.f, 1.f), L.base_f = vec(g, (size_t) 4 * E, -1.f, 1.f);
        DflashLayer D;
        D.q = L.q.dev, D.k = L.k.dev, D.v = L.v.dev, D.o = L.o.dev, D.gate = L.gate.dev, D.up = L.up.dev, D.down = L.down.dev;
        D.conv_a = L.conv_a.dev, D.conv_f = L.conv_f.dev;
        D.vecs = {dvec(L.attn_norm), dvec(L.ffn_norm), dvec(L.q_norm), dvec(L.k_norm), dvec(L.base_a), dvec(L.base_f)};
        n.w.layers.push_back(D);
        n.layers.push_back(std::move(L));
    }
    n.head = mx8_head(g, subset ? 48 : n.V, E, n.mx);
    if (subset)
        for (int r = 0; r < n.head.rows; ++r) n.map.push_back((r * 5 + 3) % n.V);   // 48 of the 64 tokens, out of order
    n.t.embedding = kt::dev(bf_bits(n.embed));
    n.t.head_map = subset ? kt::dev(n.map) : nullptr;
    n.t.n_vocab = n.V;
    return n;
}

// ---- the drafter on the CPU ---------------------------------------------------------------------------------------------

// y[t][r] = W[r] . a[t]
Rows mul(const Mat& W, const Rows& a, int T) {
    Rows y((size_t) T * W.rows);
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < W.rows; ++r) {
            double s = 0;
            for (int k = 0; k < W.K; ++k) s += (double) W.v[(size_t) r * W.K + k] * a[(size_t) t * W.K + k];
            y[(size_t) t * W.rows + r] = (float) s;
        }
    return y;
}

// each of x's vectors of n values normed by w
Rows rms(Rows x, const Rows& w, int n, float eps) {
    for (size_t v0 = 0; v0 < x.size(); v0 += (size_t) n) {
        double ss = 0;
        for (int c = 0; c < n; ++c) ss += (double) x[v0 + c] * x[v0 + c];
        const double inv = 1.0 / std::sqrt(ss / n + eps);
        for (int c = 0; c < n; ++c) x[v0 + c] = (float) (x[v0 + c] * inv * w[(size_t) c]);
    }
    return x;
}

// the heads of T rows ([T][heads][hd]) normed by w and turned to their rows' positions pos, pos + 1, ..
Rows heads(const DflashGeometry& d, const Rows& x, int T, const Rows& w, int64_t pos) {
    const int hd = d.hd, half = hd / 2, nh = (int) (x.size() / ((size_t) T * hd));
    Rows y = rms(x, w, hd, d.eps);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < nh; ++h) {
            float* p = &y[((size_t) t * nh + h) * hd];
            for (int i = 0; i < half; ++i) {
                const float ang = (float) (pos + t) * (float) std::pow((double) d.theta, -2.0 * i / hd);
                const double c = std::cos((double) ang), s = std::sin((double) ang), a = p[i], b = p[i + half];
                p[i] = (float) (a * c - b * s);
                p[i + half] = (float) (b * c + a * s);
            }
        }
    return y;
}

// What the rings hold: each layer's keys and values of a position, as fp16 cells.
struct Ctx {
    std::vector<std::map<int64_t, Rows>> k, v;
    explicit Ctx(int layers) : k((size_t) layers), v((size_t) layers) {}
};

void put_rows(std::map<int64_t, Rows>& at, const Rows& x, int T, int64_t pos) {
    const size_t n = x.size() / (size_t) T;
    for (int t = 0; t < T; ++t) {
        Rows r(x.begin() + (ptrdiff_t) (t * n), x.begin() + (ptrdiff_t) ((t + 1) * n));
        for (float& f : r) f = h16(f);
        at[pos + t] = std::move(r);
    }
}

void ref_commit(const Net& n, Ctx& ctx, const Rows& taps, int rows, int64_t pos) {
    const Rows a = bf_rows(rms(mul(n.fc, taps, rows), n.hidden_norm, n.E, n.d.eps));
    for (int l = 0; l < n.d.layers; ++l) {
        const Layer& L = n.layers[(size_t) l];
        put_rows(ctx.k[(size_t) l], heads(n.d, mul(L.k, a, rows), rows, L.k_norm, pos), rows, pos);
        put_rows(ctx.v[(size_t) l], mul(L.v, a, rows), rows, pos);
    }
}

// side 0: the convolution before a sublayer, 1: after it
Rows conv(const Net& n, const Rows& x, const Rows& dyn, int side, const Rows& base, int B) {
    const int E = n.E, grp = n.d.conv_group, G = E / grp;
    Rows y((size_t) B * E);
    for (int t = 0; t < B; ++t)
        for (int c = 0; c < E; ++c) {
            const float* dr = &dyn[(size_t) t * 4 * G + (size_t) side * 2 * G];
            const float* b = &base[(size_t) side * 2 * E];
            double acc = ((double) b[c] + dr[c / grp]) * x[(size_t) t * E + c];
            if (t > 0) acc += ((double) b[E + c] + dr[G + c / grp]) * x[(size_t) (t - 1) * E + c];
            y[(size_t) t * E + c] = (float) acc;
        }
    return y;
}

// Row t at pos + t reads the positions [max(from, pos + t - window + 1), pos + t].
Rows attend(const Net& n, const std::map<int64_t, Rows>& layer_keys, const std::map<int64_t, Rows>& layer_values,
            const Rows& q, int B, int64_t pos, int64_t from) {
    const DflashGeometry& d = n.d;
    const int hd = d.hd, nh = d.n_head, per = nh / d.n_kv;
    Rows out((size_t) B * nh * hd);
    for (int t = 0; t < B; ++t) {
        const int64_t p = pos + t, lo = std::max(from, p - d.window + 1);
        for (int h = 0; h < nh; ++h) {
            const float* qh = &q[((size_t) t * nh + h) * hd];
            const size_t kv = (size_t) (h / per) * hd;
            std::vector<double> s;
            for (int64_t j = lo; j <= p; ++j) {
                double dot = 0;
                for (int i = 0; i < hd; ++i) dot += (double) qh[i] * layer_keys.at(j)[kv + i];
                s.push_back(dot / std::sqrt((double) hd));
            }
            const double mx = *std::max_element(s.begin(), s.end());
            double z = 0;
            for (double& e : s) z += (e = std::exp(e - mx));
            for (int i = 0; i < hd; ++i) {
                double acc = 0;
                for (int64_t j = lo; j <= p; ++j) acc += s[(size_t) (j - lo)] / z * layer_values.at(j)[kv + i];
                out[((size_t) t * nh + h) * hd + i] = (float) acc;
            }
        }
    }
    return out;
}

// the head's input as it reads it: q8_1, a scale per 32 values
Rows q8_1(Rows x) {
    for (size_t b = 0; b < x.size(); b += 32) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b + i]));
        const float dq = amax / 127.0f;
        for (int i = 0; i < 32; ++i)
            x[b + i] = amax == 0 ? 0.f : h16(dq) * std::clamp(std::round(x[b + i] / dq), -127.f, 127.f);
    }
    return x;
}

struct Drafts {
    std::vector<int32_t> ids;
    Rows conf;
    Rows keys;   ///< the block's keys in the last layer, [rows][n_kv hd]: the layers before it, whole
};

// The selector's walk over each row's `top_k` likeliest head rows.
void ref_walk(const Net& n, const Rows& logits, const Rows& sel, int32_t anchor, int D, Drafts& out) {
    const DflashGeometry& d = n.d;
    const int R = n.head.rows;
    int32_t prev = anchor;
    for (int i = 0; i < D; ++i) {
        const float* row = &logits[(size_t) i * R];
        std::vector<int> order((size_t) R);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return row[a] > row[b]; });
        const double mx = row[order[0]];
        double z = 0;
        for (int r = 0; r < R; ++r) z += std::exp((double) row[r] - mx);
        const double lse = mx + std::log(z);
        std::vector<double> score;
        std::vector<int32_t> tok;
        for (int j = 0; j < d.top_k; ++j) {
            const int32_t cand = n.map.empty() ? order[(size_t) j] : n.map[(size_t) order[(size_t) j]];
            double dot = 0;
            for (int r = 0; r < d.rank; ++r)
                dot += (double) n.pred[(size_t) prev * d.rank + r] * sel[(size_t) i * d.rank + r] * n.succ[(size_t) cand * d.rank + r];
            score.push_back(row[order[(size_t) j]] - lse + dot);
            tok.push_back(cand);
        }
        const size_t best = (size_t) (std::max_element(score.begin(), score.end()) - score.begin());
        double share = 0;
        for (double sc : score) share += std::exp(sc - score[best]);
        out.ids.push_back(prev = tok[best]);
        out.conf.push_back((float) (1.0 / share));
    }
}

// The block of D drafts after `anchor` at pos, over rings that hold `ctx` from `from` on.
Drafts ref_draft(const Net& n, const Ctx& ctx, int64_t from, int32_t anchor, int64_t pos, int D) {
    const DflashGeometry& d = n.d;
    const int E = n.E, B = D + 1;
    Drafts out;
    Rows x((size_t) B * E);
    for (int t = 0; t < B; ++t)
        std::copy_n(&n.embed[(size_t) (t ? d.mask_id : anchor) * E], E, &x[(size_t) t * E]);
    const auto add = [&](const Rows& y) {
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    };
    for (int l = 0; l < d.layers; ++l) {
        const Layer& L = n.layers[(size_t) l];
        Rows xn = rms(x, L.attn_norm, E, d.eps), dyn = mul(L.conv_a, bf_rows(xn), B);
        Rows c = bf_rows(conv(n, xn, dyn, 0, L.base_a, B));
        std::map<int64_t, Rows> layer_keys = ctx.k[(size_t) l], layer_values = ctx.v[(size_t) l];
        put_rows(layer_keys, heads(d, mul(L.k, c, B), B, L.k_norm, pos), B, pos);
        put_rows(layer_values, mul(L.v, c, B), B, pos);
        if (l + 1 == d.layers)
            for (int t = 0; t < B; ++t) out.keys.insert(out.keys.end(), layer_keys[pos + t].begin(), layer_keys[pos + t].end());
        const Rows att = attend(n, layer_keys, layer_values, heads(d, mul(L.q, c, B), B, L.q_norm, pos), B, pos, from);
        add(conv(n, mul(L.o, bf_rows(att), B), dyn, 1, L.base_a, B));
        xn = rms(x, L.ffn_norm, E, d.eps), dyn = mul(L.conv_f, bf_rows(xn), B);
        c = bf_rows(conv(n, xn, dyn, 0, L.base_f, B));
        const Rows gt = mul(L.gate, c, B), up = mul(L.up, c, B);
        Rows h(gt.size());
        for (size_t i = 0; i < h.size(); ++i) h[i] = kt::bf16_round((float) (gt[i] / (1.0 + std::exp(-(double) gt[i])) * up[i]));
        add(conv(n, mul(L.down, h, B), dyn, 1, L.base_f, B));
    }
    const Rows hn = rms(Rows(x.begin() + E, x.end()), n.norm, E, d.eps);
    ref_walk(n, mul(n.head, q8_1(hn), D), mul(n.sel_h, bf_rows(hn), D), anchor, D, out);
    return out;
}

// ---- the drafter on the card --------------------------------------------------------------------------------------------

struct Rig {
    Net net;
    Dflash df;
    cudaStream_t s = nullptr;
    std::string err;

    Rig(bool nvfp4, bool subset, int slots = 1, int window_rows = 16) : net(make_net(nvfp4, subset)) {
        net.t.head = &net.mx;
        DflashTestAccess::geo(df) = net.d;
        DflashTestAccess::weights(df) = net.w;
        DflashTestAccess::width(df) = net.E;
        Geometry g;
        g.n_embd = net.E, g.n_vocab = net.V;
        cudaStreamCreate(&s);
        expect(df.init(net.t, g, window_rows, slots, err), "init (%s)", err.c_str());
    }
    DflashState open() {
        DflashState st;
        expect(df.open(st, err), "open (%s)", err.c_str());
        return st;
    }
    int64_t cells() const { return net.d.ring_cells(); }
};

struct Taps {
    Rows v;
    uint16_t* dev = nullptr;
};
Taps make_taps(const Net& n, int rows, uint64_t seed) {
    kt::Rng g(seed);
    Taps t{bf_rows(vec(g, (size_t) rows * n.tap_ld(), -1.f, 1.f)), nullptr};
    t.dev = kt::dev(bf_bits(t.v));
    return t;
}

// a ring's cells as floats
Rows ring(const Rig& r, const uint16_t* cells) {
    const std::vector<uint16_t> h = kt::host(cells, (size_t) r.cells() * r.net.d.n_kv * r.net.d.hd);
    Rows f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = bk::f32_from_f16(h[i]);
    return f;
}

double max_diff(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) m = std::max(m, (double) std::fabs(a[i] - b[i]));
    return m;
}

// the largest difference between the rings' cells of positions lo .. hi - 1 and the reference's
double ctx_diff(const Rig& r, const DflashState& st, const Ctx& ctx, int64_t lo, int64_t hi) {
    const size_t kd = (size_t) r.net.d.n_kv * r.net.d.hd;
    double m = 0;
    for (int l = 0; l < r.net.d.layers; ++l) {
        const Rows k = ring(r, st.k[(size_t) l]), v = ring(r, st.v[(size_t) l]);
        for (int64_t p = lo; p < hi; ++p) {
            const size_t cell = (size_t) (p % r.cells()) * kd;
            m = std::max({m, max_diff(&k[cell], ctx.k[(size_t) l].at(p).data(), kd), max_diff(&v[cell], ctx.v[(size_t) l].at(p).data(), kd)});
        }
    }
    return m;
}

struct Got {
    std::vector<int32_t> ids;
    Rows conf;
    int pending = 0;
};
// a block of up to n drafts, taken once the stream has finished
Got run_draft(Rig& r, DflashState& st, int32_t anchor, int64_t pos, int n) {
    Got g;
    if (!r.df.draft(st, anchor, pos, n, r.s, r.err)) expect(false, "draft (%s)", r.err.c_str());
    g.pending = st.pending;
    cudaStreamSynchronize(r.s);
    g.ids.resize(16), g.conf.resize(16);
    int took = 0;
    r.df.take(st, g.ids.data(), g.conf.data(), 16, took);
    g.ids.resize((size_t) took), g.conf.resize((size_t) took);
    return g;
}

void commit(Rig& r, DflashState& st, const Taps& t, int row0, int rows, int64_t pos) {
    if (!r.df.commit(st, t.dev + (size_t) row0 * r.net.tap_ld(), rows, pos, r.s, r.err)) expect(false, "commit (%s)", r.err.c_str());
}

// the card's block against the reference's: the same drafts, their chances and the last layer's keys within the tolerances
void expect_block(const char* what, Rig& r, const DflashState& st, const Got& got, const Drafts& ref, int64_t pos) {
    const size_t kd = (size_t) r.net.d.n_kv * r.net.d.hd;
    const Rows k = ring(r, st.k.back());
    double dk = 0;
    for (size_t t = 0; t < ref.keys.size() / kd; ++t)
        dk = std::max(dk, max_diff(&k[(size_t) ((pos + (int64_t) t) % r.cells()) * kd], &ref.keys[t * kd], kd));
    const bool n_ok = got.ids.size() == ref.ids.size();
    const double dc = n_ok ? max_diff(got.conf.data(), ref.conf.data(), ref.conf.size()) : 1.0;
    expect(n_ok && got.ids == ref.ids && dc < kConfTol && dk < kKeyTol,
           "%s: %zu drafts, ids %s, chances within %.2e (allowed %.0e), the last layer's keys within %.2e (allowed %.0e)", what,
           got.ids.size(), got.ids == ref.ids ? "the reference's" : "DIFFER", dc, kConfTol, dk, kKeyTol);
}

// 150 rows in one call (three pieces inside, the rings turned once) against the same rows in four calls.
void test_commit_pieces() {
    Rig r(false, false);
    const Taps t = make_taps(r.net, 150, 1);
    DflashState one = r.open(), several = r.open();
    commit(r, one, t, 0, 150, 0);
    int row = 0;
    for (const int n : {7, 64, 1, 78}) {
        commit(r, several, t, row, n, row);
        row += n;
    }
    cudaStreamSynchronize(r.s);
    bool same = true;
    for (int l = 0; l < r.net.d.layers; ++l) {
        const size_t n = (size_t) r.cells() * r.net.d.n_kv * r.net.d.hd;
        same = same && kt::host(one.k[(size_t) l], n) == kt::host(several.k[(size_t) l], n) &&
               kt::host(one.v[(size_t) l], n) == kt::host(several.v[(size_t) l], n);
    }
    const int64_t from = 150 - r.cells();
    expect(same && one.from == from && one.end == 150 && several.from == from && several.end == 150,
           "commit of 150 rows in one call and in four: the same cells %d, the rings hold %lld .. %lld and %lld .. %lld (want %lld .. 150)",
           (int) same, (long long) one.from, (long long) one.end, (long long) several.from, (long long) several.end, (long long) from);
    Ctx ctx(r.net.d.layers);
    ref_commit(r.net, ctx, t.v, 150, 0);
    const double dc = ctx_diff(r, one, ctx, from, 150);
    expect(dc < kCellTol, "the rings past their turn (%lld cells): positions %lld .. 149 within %.2e of the reference (allowed %.0e)",
           (long long) r.cells(), (long long) from, dc, kCellTol);
}

// A gap leaves the rows before it out of the block's reach though they sit inside its window; a step back keeps them.
void test_gap_and_step_back() {
    Rig r(false, false);
    const Net& n = r.net;
    const Taps a = make_taps(n, 150, 2), b = make_taps(n, 5, 3);
    {
        DflashState st = r.open();
        commit(r, st, a, 0, 10, 0);
        commit(r, st, b, 0, 5, 20);
        const bool held = st.from == 20 && st.end == 25;
        Ctx ctx(n.d.layers);
        ref_commit(n, ctx, a.v, 10, 0);
        ref_commit(n, ctx, b.v, 5, 20);
        const Got got = run_draft(r, st, 5, 25, 15);
        expect(held, "a gap (rows 0 .. 9, then 20 .. 24): the rings hold from 20 to 25");
        expect_block("a block after a gap", r, st, got, ref_draft(n, ctx, 20, 5, 25, 15), 25);
        // its window reaches back to 2, where rows 2 .. 9 still sit in their cells: rings that never held them give the same block
        DflashState clean = r.open();
        clean.reset(20);
        commit(r, clean, b, 0, 5, 20);
        const Got alone = run_draft(r, clean, 5, 25, 15);
        expect(alone.ids == got.ids && std::memcmp(alone.conf.data(), got.conf.data(), 15 * sizeof(float)) == 0,
               "a block after a gap reads no row before it: the block of rings that never held one, bit for bit");
    }
    {
        DflashState st = r.open();
        commit(r, st, a, 0, 40, 0);
        commit(r, st, b, 0, 4, 30);
        const bool held = st.from == 0 && st.end == 34;
        Ctx ctx(n.d.layers);
        ref_commit(n, ctx, a.v, 40, 0);
        ref_commit(n, ctx, b.v, 4, 30);
        const Got got = run_draft(r, st, 9, 34, 15);
        expect(held, "a step back (rows 0 .. 39, then 30 .. 33): the rings hold from 0 to 34");
        expect_block("a block after a step back", r, st, got, ref_draft(n, ctx, 0, 9, 34, 15), 34);
    }
    {
        DflashState st = r.open();
        commit(r, st, a, 0, 150, 0);
        const int64_t turned = st.from;
        commit(r, st, b, 0, 3, 50);
        Ctx ctx(n.d.layers);
        ref_commit(n, ctx, b.v, 3, 50);
        const Got got = run_draft(r, st, 9, 53, 15);
        expect(turned == 150 - r.cells() && got.pending == 15,
               "a step back below the rings' rows (they held from %lld, rows 50 .. 52 come): a block starts", (long long) turned);
        expect_block("a block after a step back below the rings' rows", r, st, got, ref_draft(n, ctx, 50, 9, 53, 15), 53);
    }
}

// A block over rings that turned: the reference's drafts; the block's own keys take cells a turn below them, none of its window.
void test_draft() {
    Rig r(false, false);
    const Net& n = r.net;
    const Taps t = make_taps(n, 150, 4);
    Ctx ctx(n.d.layers);
    ref_commit(n, ctx, t.v, 150, 0);
    DflashState st = r.open();
    commit(r, st, t, 0, 150, 0);
    const Got full = run_draft(r, st, 11, 150, 15);
    const int64_t from = 150 + n.d.block - r.cells();   // the block's cells were those of 62 .. 77
    expect(full.pending == 15 && st.pending == 0 && st.from == from && st.end == 150 && from <= 150 + n.d.block - n.d.window,
           "a block at 150: 15 drafts started, taken once; the rings hold from %lld (want %lld), below its last row's window (from %d)",
           (long long) st.from, (long long) from, 150 + n.d.block - n.d.window);
    expect_block("a block over rings past their turn", r, st, full, ref_draft(n, ctx, 150 - r.cells(), 11, 150, 15), 150);

    DflashState cut = r.open();
    commit(r, cut, t, 0, 150, 0);
    const Got few = run_draft(r, cut, 11, 150, 4);
    const bool prefix = few.ids.size() == 4 && std::equal(few.ids.begin(), few.ids.end(), full.ids.begin()) &&
                        std::memcmp(few.conf.data(), full.conf.data(), 4 * sizeof(float)) == 0;
    expect(few.pending == 4 && prefix && cut.from == 150 + 5 - r.cells(),
           "a block cut to 4 drafts: the whole block's first 4, bit for bit (%d), over 5 rows' cells (the rings hold from %lld)",
           (int) prefix, (long long) cut.from);

    // what take hands over, and the blocks that do not start
    if (!r.df.draft(cut, 11, 150, 15, r.s, r.err)) expect(false, "draft (%s)", r.err.c_str());
    cudaStreamSynchronize(r.s);
    int32_t ids[2];
    float conf[2];
    int took = -1;
    r.df.take(cut, ids, conf, 2, took);
    expect(took == 2 && cut.pending == 0 && ids[0] == full.ids[0] && ids[1] == full.ids[1], "take of 2 of 15 drafts: the first 2, none left");
    const Got none = run_draft(r, cut, 11, 150, 0), late = run_draft(r, cut, 11, 149, 15);
    DflashState empty = r.open();
    empty.reset(150);
    const Got bare = run_draft(r, empty, 11, 150, 15);
    expect(none.pending == 0 && late.pending == 0 && bare.pending == 0 && none.ids.empty() && late.ids.empty() && bare.ids.empty(),
           "no block for 0 drafts, away from the rings' end, or over rings that hold no row");
}

// The anchor's row at pos reads back to pos - window + 1: a row one below that changes nothing, the row there does.
void test_window_edge() {
    Rig r(false, false);
    const Net& n = r.net;
    const int pos = 60, edge = pos - n.d.window + 1;
    const Taps t = make_taps(n, pos, 5), other = make_taps(n, 1, 6);
    const auto block = [&](int changed) {
        DflashState st = r.open();
        commit(r, st, t, 0, pos, 0);
        if (changed >= 0) {   // a step back to the row and on again: that row alone differs
            commit(r, st, other, 0, 1, changed);
            commit(r, st, t, changed + 1, pos - changed - 1, changed + 1);
        }
        return run_draft(r, st, 7, pos, 15);
    };
    const Got base = block(-1), below = block(edge - 1), at = block(edge);
    const auto same = [&](const Got& g) {
        return g.ids == base.ids && std::memcmp(g.conf.data(), base.conf.data(), 15 * sizeof(float)) == 0;
    };
    expect(base.ids.size() == 15 && same(below) && !same(at),
           "the window's edge (block at %d, window %d): another row at %d changes nothing (%d), another row at %d changes the drafts' chances (%d)",
           pos, n.d.window, edge - 1, (int) same(below), edge, (int) !same(at));
}

// A subset head: the candidates are its rows, the drafts their tokens.
void test_subset_head() {
    Rig r(false, true);
    const Net& n = r.net;
    const Taps t = make_taps(n, 30, 7);
    Ctx ctx(n.d.layers);
    ref_commit(n, ctx, t.v, 30, 0);
    DflashState st = r.open();
    commit(r, st, t, 0, 30, 0);
    const Got got = run_draft(r, st, 21, 30, 15);
    expect_block("a block scored by a subset head (48 rows of 64 tokens)", r, st, got, ref_draft(n, ctx, 0, 21, 30, 15), 30);
}

// The projections as the pack has them: NVFP4 planes, the MLP's pair fused.
void test_nvfp4() {
    Rig r(true, false);
    const Net& n = r.net;
    const Taps t = make_taps(n, 100, 8);
    Ctx ctx(n.d.layers);
    ref_commit(n, ctx, t.v, 100, 0);
    DflashState st = r.open();
    commit(r, st, t, 0, 100, 0);
    cudaStreamSynchronize(r.s);
    const int64_t from = 100 - r.cells();
    const double dc = ctx_diff(r, st, ctx, from, 100);
    expect(dc < kCellTol, "NVFP4 projections: the context's cells within %.2e of the reference (allowed %.0e)", dc, kCellTol);
    const Got got = run_draft(r, st, 33, 100, 15);
    expect_block("a block through NVFP4 projections", r, st, got, ref_draft(n, ctx, from, 33, 100, 15), 100);
}

// ---- several sessions in one call ---------------------------------------------------------------------------------------

// A session of a batch: `history` rows committed on their own, then a window of which `kept` rows are committed and a block
// of `n` drafts asked for, `off` positions away from where the rings end (0: it can start).
struct Member {
    int history, kept, n, off = 0;
};
constexpr int kWindow = 16;   // the tap rows of a member's window: those past `kept` lie between the segments

int32_t anchor_of(int i) { return (int32_t) ((7 * i + 5) % 63); }

Got take(Rig& r, DflashState& st) {
    Got g;
    g.pending = st.pending;
    g.ids.resize(16), g.conf.resize(16);
    int took = 0;
    r.df.take(st, g.ids.data(), g.conf.data(), 16, took);
    g.ids.resize((size_t) took), g.conf.resize((size_t) took);
    return g;
}

bool same_rings(const Rig& r, const DflashState& x, const DflashState& y) {
    const size_t n = (size_t) r.cells() * r.net.d.n_kv * r.net.d.hd;
    for (int l = 0; l < r.net.d.layers; ++l)
        if (kt::host(x.k[(size_t) l], n) != kt::host(y.k[(size_t) l], n) || kt::host(x.v[(size_t) l], n) != kt::host(y.v[(size_t) l], n))
            return false;
    return x.from == y.from && x.end == y.end;
}
bool same_drafts(const Got& a, const Got& b) {
    return a.pending == b.pending && a.ids == b.ids && std::memcmp(a.conf.data(), b.conf.data(), a.conf.size() * sizeof(float)) == 0;
}

// The members' windows and blocks in one call each on a drafter of their slots, against each member's own calls on a drafter
// of one slot (the lone path's scratch): the rings, what they hold, the drafts and their chances, bit for bit.
void expect_batch(const char* what, const std::vector<Member>& m, bool nvfp4, bool subset) {
    const int S = (int) m.size();
    Rig many(nvfp4, subset, S, S * kWindow), lone(nvfp4, subset);
    const Taps history = make_taps(many.net, 200, 21), windows = make_taps(many.net, S * kWindow, 22);
    std::vector<DflashState> a, b;
    std::vector<DflashCommit> c;
    std::vector<DflashDraft> d;
    for (int i = 0; i < S; ++i) a.push_back(many.open()), b.push_back(lone.open());
    for (int i = 0; i < S; ++i) {
        const Member& x = m[(size_t) i];
        commit(many, a[(size_t) i], history, i, x.history, 0);
        commit(lone, b[(size_t) i], history, i, x.history, 0);
        c.push_back({&a[(size_t) i], i * kWindow, x.kept, x.history});
        d.push_back({&a[(size_t) i], anchor_of(i), x.history + x.kept + x.off, x.n});
    }
    const bool ran = many.df.commit_batch(c.data(), S, windows.dev, many.s, many.err) && many.df.draft_batch(d.data(), S, many.s, many.err);
    cudaStreamSynchronize(many.s);
    int rings = 0, drafts = 0, started = 0;
    for (int i = S - 1; i >= 0; --i) {   // taken in another order than drafted
        const Member& x = m[(size_t) i];
        DflashState &one = b[(size_t) i], &of = a[(size_t) i];
        commit(lone, one, windows, i * kWindow, x.kept, x.history);
        const Got want = run_draft(lone, one, anchor_of(i), x.history + x.kept + x.off, x.n), got = take(many, of);
        started += got.pending > 0;
        drafts += same_drafts(got, want);
        rings += same_rings(many, of, one);
    }
    int startable = 0;
    for (const Member& x : m) startable += x.off == 0 && x.n > 0 && x.history + x.kept > 0;
    expect(ran && rings == S && drafts == S && started == startable,
           "%s: %d sessions in one commit and one draft, the rings of %d and the drafts of %d are their own calls', bit for bit; %d blocks started "
           "(want %d) %s", what, S, rings, drafts, started, startable, many.err.c_str());
}

void test_batches() {
    expect_batch("two sessions", {{30, 3, 15}, {100, 16, 4}}, false, false);   // the second's rings past their turn
    expect_batch("two sessions through NVFP4 projections", {{30, 3, 15}, {100, 16, 4}}, true, false);
    expect_batch("three sessions, one away from its rings' end", {{12, 1, 7}, {150, 9, 15, 1}, {40, 5, 7}}, false, false);
    expect_batch("three sessions, a subset head", {{12, 1, 15}, {87, 2, 9}, {40, 5, 1}}, false, true);
    expect_batch("a session that asks for no drafts and one that keeps no row", {{12, 4, 0}, {33, 0, 15}, {0, 6, 15}}, false, false);
    const std::vector<Member> eight = {{5, 1, 15}, {88, 16, 15}, {87, 2, 3}, {190, 7, 15}, {64, 11, 1}, {20, 4, 15, -1}, {71, 1, 8}, {33, 13, 15}};
    expect_batch("eight sessions", eight, false, false);
    expect_batch("eight sessions through NVFP4 projections", eight, true, false);
    // 16 whole blocks are two passes of 128 rows, their 256 window rows two pieces, their drafts four of the head's
    expect_batch("sixteen whole blocks", std::vector<Member>(16, Member{50, 16, 15}), false, false);
    std::vector<Member> uneven;
    for (int i = 0; i < 20; ++i) uneven.push_back({9 * i + 1, i % 16 + 1, (5 * i) % 15 + 1});
    expect_batch("twenty uneven blocks", uneven, true, true);
    expect_batch("seventy blocks of one draft", std::vector<Member>(70, Member{10, 1, 1}), false, false);   // more than a pass's segments
}

// A long read beside short ones: its rows go in pieces of their own, past the rings' turn.
void test_long_segment() {
    Rig many(false, false, 3), lone(false, false);
    const Taps t = make_taps(many.net, 200, 23);
    DflashState a[3], b[3];
    const int row0[3] = {0, 10, 170}, rows[3] = {4, 150, 30};
    DflashCommit c[3];
    for (int i = 0; i < 3; ++i) {
        a[i] = many.open(), b[i] = lone.open();
        c[i] = {&a[i], row0[i], rows[i], 0};
        commit(lone, b[i], t, row0[i], rows[i], 0);
    }
    const bool ran = many.df.commit_batch(c, 3, t.dev, many.s, many.err);
    cudaStreamSynchronize(many.s);
    cudaStreamSynchronize(lone.s);
    int same = 0;
    for (int i = 0; i < 3; ++i) same += same_rings(many, a[i], b[i]);
    expect(ran && same == 3 && a[1].from == 150 - many.cells(), "150 rows beside 4 and 30 in one commit: the rings of %d of 3 are their own calls'", same);
}

// A session's drafts wait for it while another's block runs; a batch's block against the CPU's.
void test_places() {
    Rig r(false, false, 3);
    const Net& n = r.net;
    const Taps t = make_taps(n, 150, 24);
    DflashState a = r.open(), b = r.open(), c = r.open();
    commit(r, a, t, 0, 100, 0), commit(r, b, t, 100, 30, 0), commit(r, c, t, 130, 20, 0);
    const DflashDraft two[] = {{&a, 3, 100, 9}, {&b, 4, 30, 15}};
    const bool ran = r.df.draft_batch(two, 2, r.s, r.err);
    const Got later = run_draft(r, c, 5, 20, 15), first = take(r, a), second = take(r, b);
    Ctx ctx_a(n.d.layers), ctx_b(n.d.layers);
    ref_commit(n, ctx_a, t.v, 100, 0);
    ref_commit(n, ctx_b, Rows(t.v.begin() + (ptrdiff_t) 100 * n.tap_ld(), t.v.end()), 30, 0);
    expect(ran && a.slot != b.slot && b.slot != c.slot && a.slot != c.slot, "three sessions' drafts have places of their own");
    expect_block("a batch's block of 9 drafts, taken after another session's block", r, a, first, ref_draft(n, ctx_a, 100 - r.cells(), 3, 100, 9), 100);
    expect_block("a batch's whole block, taken after another session's block", r, b, second, ref_draft(n, ctx_b, 0, 4, 30, 15), 30);
    Rig lone(false, false);
    DflashState one = lone.open();
    commit(lone, one, t, 130, 20, 0);
    expect(same_drafts(later, run_draft(lone, one, 5, 20, 15)), "that block: a drafter of one slot's, bit for bit");
}

// work_bytes at the pack's shape against what init and the slots' opens take from the card.
void test_work_bytes(int slots, int window_rows) {
    DflashGeometry d;
    d.layers = 5, d.block = 16, d.mask_id = 999, d.window = 2048, d.n_head = 16, d.n_kv = 2, d.hd = 128, d.ff = 6144;
    d.conv_group = 16, d.rank = 256, d.top_k = 32, d.theta = 10000.f;
    d.readouts = {5, 21, 39, 57, 72};
    Geometry g;
    g.n_embd = 3072, g.n_vocab = 131072;
    const Mx8 head{nullptr, g.n_vocab, g.n_embd, false};
    DflashTarget t;
    t.head = &head, t.n_vocab = g.n_vocab;
    const uint64_t want = Dflash::work_bytes(d, g, (int) head.rows, window_rows, slots);
    size_t before = 0, after = 0, total = 0;
    Dflash df;
    DflashTestAccess::geo(df) = d;
    DflashTestAccess::width(df) = g.n_embd;
    std::vector<DflashState> st((size_t) slots);
    std::string err;
    cudaMemGetInfo(&before, &total);
    bool ok = df.init(t, g, window_rows, slots, err);
    for (DflashState& x : st) ok = ok && df.open(x, err);
    cudaMemGetInfo(&after, &total);
    expect(ok && before - after == want, "work_bytes at the pack's shape, %d slots: %.1f MiB, init and the opens took %.1f MiB (%s)", slots,
           (double) want / (1 << 20), (double) (before - after) / (1 << 20), err.c_str());
    expect(df.prompt_taps() == df.window_taps() + window_rows * df.tap_ld() && df.prompt_rows() == d.ring_cells() && df.drafts() == 15,
           "the taps: a window's %d rows, then %d rows of a read", window_rows, df.prompt_rows());
    if (slots > 1) return;
    const auto mib = [&](int rows, int s) { return (double) Dflash::work_bytes(d, g, 33280, rows, s) / (1 << 20); };
    std::printf("     a head of 33280 rows: 1 slot %.0f MiB, 2 slots %.0f, 8 slots %.0f, 64 slots %.0f (rings %.0f)\n", mib(16, 1), mib(32, 2),
                mib(128, 8), mib(128, 64), 64.0 * (double) d.ring_bytes() / (1 << 20));
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("mistral5_dflash_test: SKIP (no CUDA GPU)\n");
        return kSkipCode;
    }
    test_work_bytes(1, 16);
    test_work_bytes(8, 128);
    test_commit_pieces();
    test_gap_and_step_back();
    test_draft();
    test_window_edge();
    test_subset_head();
    test_nvfp4();
    test_batches();
    test_long_segment();
    test_places();
    std::printf("mistral5_dflash_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
