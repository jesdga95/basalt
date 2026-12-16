// tests/models/glm5next/vision_parity.cpp - the glm5next CUDA vision encoder against a double-precision CPU
// reference, on random weights (no model file).
//
//   glm5next_vision_parity [--bench]
//   glm5next_vision_parity <model.basalt | mmproj.gguf> [--dump DIR] [--reps N] [--cells N] <image>...
// --bench times whole encodes at 48 x 24 and reports GB/s over the weight bytes one encode reads.
// With a model/projector and image(s): encodes real pictures on the shipped projector, reports plan and
// encode time, and optionally dumps DIR/<stem>.f32 (embeddings [tokens][proj]) for an outside reference.
// Writes a projector GGUF of the glm5next layout (two layers, E = 1024, F = 4096, 16 heads of 64, patch 14,
// merge 2, projection = context = 1024: the encoder's hard-wired geometry) and compares the embeddings it
// returns against the same computation in double on the CPU, at three patch grids:
//   24 x 16  (384 rows: rectangular, one partial attention chunk)
//   32 x 16  (512 rows: exactly the 512-row attention chunk boundary)
//   48 x 24  (1152 rows: three chunks, 512 + 512 + 128)
// The reference rounds to bf16 exactly where the encoder's kernels do, so what is left is accumulation order
// and the approximate math functions; the gate is the relative L2 of the whole output.
#include "basalt/core/model_file.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/glm5next/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>
namespace {

using basalt::models::glm5next::VisionEncoder;
using basalt::models::glm5next::VisionPlan;

// PROJ differs from E on purpose: the merger's projection and context widths are separate strides, and equal widths
// would let a swapped proj/ctx indexing pass numerical parity.
constexpr int E = 1024, F = 4096, H = 16, D = 64, QKV = 3 * E, PV = 588, PROJ = 768, LAYERS = 2;
constexpr float EPS = 1e-6f, THETA = 10000.f;

int g_fail = 0;
std::mt19937 rng(17);

void verdict(const std::string& what, double got, double gate) {
    const bool ok = got <= gate;
    std::printf("%-52s %10.3e (<= %.1e) %s\n", what.c_str(), got, gate, ok ? "ok" : "FAIL");
    g_fail += !ok;
}

// ---- a GGUF writer (same layout the other vision parity fixtures use) -------------------------------------
struct Gguf {
    std::string kv, infos;
    std::vector<uint8_t> data;
    int n_kv = 0, n_t = 0;
    template <class T> static void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
    static void str(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }
    void kv_str(const char* k, const char* v) { str(kv, k); put<uint32_t>(kv, 8); str(kv, v); ++n_kv; }
    void kv_u32(const char* k, uint32_t v) { str(kv, k); put<uint32_t>(kv, 4); put(kv, v); ++n_kv; }
    void kv_f32(const char* k, float v) { str(kv, k); put<uint32_t>(kv, 6); put(kv, v); ++n_kv; }
    void kv_f32s(const char* k, std::vector<float> v) {
        str(kv, k); put<uint32_t>(kv, 9); put<uint32_t>(kv, 6); put<uint64_t>(kv, v.size());
        for (float x : v) put(kv, x);
        ++n_kv;
    }
    void tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type, const void* p, size_t bytes) {
        str(infos, name); put<uint32_t>(infos, (uint32_t) ne.size());
        for (uint64_t d : ne) put(infos, d);
        put(infos, type); put<uint64_t>(infos, data.size());
        data.insert(data.end(), (const uint8_t*) p, (const uint8_t*) p + bytes);
        data.resize((data.size() + 31) / 32 * 32);
        ++n_t;
    }
    std::string bytes() const {
        std::string h = "GGUF";
        put<uint32_t>(h, 3); put<uint64_t>(h, (uint64_t) n_t); put<uint64_t>(h, (uint64_t) n_kv);
        h += kv; h += infos;
        h.resize((h.size() + 31) / 32 * 32);
        return h + std::string((const char*) data.data(), data.size());
    }
};

uint16_t bf16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
float unbf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float v;
    std::memcpy(&v, &u, 4);
    return v;
}
// bf16 round-to-nearest, as the encoder's __float2bfloat16 stores do
double bfr(double v) { return (double) unbf16(bf16((float) v)); }

std::vector<float> randn(size_t n, float sd, float mean = 0.f) {
    std::normal_distribution<float> nd(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

// the weights as the file keeps them (host copies for the reference too)
std::map<std::string, std::vector<float>> W;

void add_f32(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    g.tensor(name, ne, 0, v.data(), v.size() * 4);
    W[name] = std::move(v);
}
void add_bf16(Gguf& g, const std::string& name, std::vector<uint64_t> ne, std::vector<float> v) {
    std::vector<uint16_t> b(v.size());
    for (size_t i = 0; i < v.size(); ++i) { b[i] = bf16(v[i]); v[i] = unbf16(b[i]); }
    g.tensor(name, ne, 30, b.data(), b.size() * 2);
    W[name] = std::move(v);
}

std::string write_gguf(const char* path) {
    Gguf g;
    g.kv_str("general.architecture", "clip");
    g.kv_str("clip.projector_type", "glm5next");
    g.kv_u32("clip.vision.image_size", 2048);
    g.kv_u32("clip.vision.patch_size", 14);
    g.kv_u32("clip.vision.embedding_length", E);
    g.kv_u32("clip.vision.feed_forward_length", F);
    g.kv_u32("clip.vision.block_count", LAYERS);
    g.kv_u32("clip.vision.attention.head_count", H);
    g.kv_u32("clip.vision.projection_dim", PROJ);
    g.kv_u32("clip.vision.spatial_merge_size", 2);
    g.kv_f32("clip.vision.attention.layer_norm_epsilon", EPS);
    g.kv_f32("clip.vision.rope.freq_base", THETA);
    g.kv_f32s("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    g.kv_f32s("clip.vision.image_std", {0.5f, 0.5f, 0.5f});
    add_f32(g, "v.patch_embd.weight", {PV, E}, randn((size_t) E * PV, 0.03f));
    add_f32(g, "v.patch_embd.weight.1", {PV, E}, randn((size_t) E * PV, 0.03f));
    add_f32(g, "v.patch_embd.bias", {E}, randn(E, 0.02f));
    add_f32(g, "v.post_ln.weight", {E}, randn(E, 0.1f, 1.f));
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        add_f32(g, p + "ln1.weight", {E}, randn(E, 0.1f, 1.f));
        add_f32(g, p + "ln2.weight", {E}, randn(E, 0.1f, 1.f));
        add_bf16(g, p + "attn_qkv.weight", {E, QKV}, randn((size_t) QKV * E, 0.02f));
        add_f32(g, p + "attn_qkv.bias", {QKV}, randn(QKV, 0.02f));
        add_f32(g, p + "attn_q_norm.weight", {D}, randn(D, 0.1f, 1.f));
        add_f32(g, p + "attn_k_norm.weight", {D}, randn(D, 0.1f, 1.f));
        add_bf16(g, p + "attn_out.weight", {E, E}, randn((size_t) E * E, 0.02f));
        add_f32(g, p + "attn_out.bias", {E}, randn(E, 0.02f));
        add_bf16(g, p + "ffn_gate.weight", {E, F}, randn((size_t) F * E, 0.02f));
        add_f32(g, p + "ffn_gate.bias", {F}, randn(F, 0.02f));
        add_bf16(g, p + "ffn_up.weight", {E, F}, randn((size_t) F * E, 0.02f));
        add_f32(g, p + "ffn_up.bias", {F}, randn(F, 0.02f));
        add_bf16(g, p + "ffn_down.weight", {F, E}, randn((size_t) E * F, 0.02f));
        add_f32(g, p + "ffn_down.bias", {E}, randn(E, 0.02f));
    }
    add_f32(g, "mm.patch_merger.weight", {2, 2, E, PROJ}, randn((size_t) PROJ * 4 * E, 0.02f));
    add_f32(g, "mm.patch_merger.bias", {PROJ}, randn(PROJ, 0.02f));
    add_bf16(g, "mm.model.fc.weight", {PROJ, PROJ}, randn((size_t) PROJ * PROJ, 0.02f));
    add_f32(g, "mm.post_norm.weight", {PROJ}, randn(PROJ, 0.1f, 1.f));
    add_f32(g, "mm.post_norm.bias", {PROJ}, randn(PROJ, 0.05f));
    add_bf16(g, "mm.gate.weight", {PROJ, E}, randn((size_t) E * PROJ, 0.02f));
    add_bf16(g, "mm.up.weight", {PROJ, E}, randn((size_t) E * PROJ, 0.02f));
    add_bf16(g, "mm.down.weight", {E, PROJ}, randn((size_t) PROJ * E, 0.02f));
    const std::string b = g.bytes();
    std::FILE* f = std::fopen(path, "wbx");   // exclusive: a stale PID-suffixed file is refused, not truncated
    if (!f) { std::printf("cannot create %s\n", path); std::exit(2); }
    const bool wrote = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    std::fclose(f);
    if (!wrote) { std::printf("cannot write %s\n", path); std::remove(path); std::exit(2); }
    return path;
}

// ---- the double-precision reference -----------------------------------------------------------------------
using Vec = std::vector<double>;

void gemm(const double* x, const std::vector<float>& w, double* y, int m, int n, int k, bool round_x) {
    // y[m][n] = x[m][k] @ w[n][k]^T, the encoder's row layout
    for (int t = 0; t < m; ++t) {
        const double* xr = x + (size_t) t * k;
        for (int o = 0; o < n; ++o) {
            const float* wr = w.data() + (size_t) o * k;
            double s = 0;
            for (int i = 0; i < k; ++i) {
                const double xv = round_x ? bfr(xr[i]) : xr[i];
                s += xv * (double) wr[i];
            }
            y[(size_t) t * n + o] = s;
        }
    }
}

void rmsnorm(const double* x, const std::vector<float>& w, double* y, int n, int cols, bool to_bf16) {
    for (int t = 0; t < n; ++t) {
        const double* r = x + (size_t) t * cols;
        double s = 0;
        for (int i = 0; i < cols; ++i) s += r[i] * r[i];
        const double inv = 1.0 / std::sqrt(s / cols + EPS);
        for (int i = 0; i < cols; ++i) {
            const double v = r[i] * inv * (double) w[i];
            y[(size_t) t * cols + i] = to_bf16 ? bfr(v) : v;
        }
    }
}

void swiglu(const double* gate, const std::vector<float>& bg, const double* up, const std::vector<float>& bu,
            double* y, size_t n, int cols, bool biases) {
    for (size_t i = 0; i < n; ++i) {
        const int c = (int) (i % cols);
        double a = gate[i] + (biases ? (double) bg[c] : 0.0);
        double u = up[i] + (biases ? (double) bu[c] : 0.0);
        a = std::min(a, 10.0);
        u = std::max(-10.0, std::min(u, 10.0));
        y[i] = bfr(a / (1.0 + std::exp(-a)) * u);
    }
}

// rows: n x 588 patch values; out: ng x PROJ embeddings
Vec reference(const std::vector<float>& rows_f, int gx, int gy) {
    const int n = gx * gy, ng = n / 4, lw = gx / 2;
    Vec rows(rows_f.begin(), rows_f.end());
    Vec x((size_t) n * E);
    {
        // patch embedding: the file's two frame weights summed, as the loader sums them
        std::vector<float> wp((size_t) E * PV);
        for (size_t i = 0; i < wp.size(); ++i) wp[i] = W["v.patch_embd.weight"][i] + W["v.patch_embd.weight.1"][i];
        gemm(rows.data(), wp, x.data(), n, E, PV, false);
        for (int t = 0; t < n; ++t)
            for (int e = 0; e < E; ++e) x[(size_t) t * E + e] += W["v.patch_embd.bias"][e];
    }
    Vec z((size_t) n * E), g((size_t) n * std::max(QKV, F)), g2((size_t) n * F), ao((size_t) n * E);
    Vec act((size_t) n * F);
    for (int l = 0; l < LAYERS; ++l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        rmsnorm(x.data(), W[p + "ln1.weight"], z.data(), n, E, true);
        gemm(z.data(), W[p + "attn_qkv.weight"], g.data(), n, QKV, E, false);
        // per-head Q/K RMSNorm and the axial 2D RoPE, in (oy, ox, ky, kx) block order
        Vec q((size_t) n * E), k((size_t) n * E), v((size_t) n * E);
        for (int t = 0; t < n; ++t) {
            const int blk = t >> 2, sub = t & 3;
            const int py = (blk / lw) * 2 + (sub >> 1), px = (blk % lw) * 2 + (sub & 1);
            for (int h = 0; h < H; ++h) {
                const size_t base = (size_t) t * QKV + h * D;
                double sq = 0, sk = 0;
                for (int j = 0; j < D; ++j) {
                    const double qv = g[base + j] + W[p + "attn_qkv.bias"][h * D + j];
                    const double kv = g[base + E + j] + W[p + "attn_qkv.bias"][E + h * D + j];
                    q[(size_t) t * E + h * D + j] = qv;
                    k[(size_t) t * E + h * D + j] = kv;
                    v[(size_t) t * E + h * D + j] = g[base + 2 * E + j] + W[p + "attn_qkv.bias"][2 * E + h * D + j];
                    sq += qv * qv;
                    sk += kv * kv;
                }
                const double iq = 1.0 / std::sqrt(sq / D + EPS), ik = 1.0 / std::sqrt(sk / D + EPS);
                double qr[D], kr[D];
                for (int j = 0; j < D; ++j) {
                    qr[j] = q[(size_t) t * E + h * D + j] * iq * W[p + "attn_q_norm.weight"][j];
                    kr[j] = k[(size_t) t * E + h * D + j] * ik * W[p + "attn_k_norm.weight"][j];
                }
                for (int j = 0; j < 32; ++j) {
                    const double pos = j < 16 ? py : px;
                    const double ang = pos * std::pow((double) THETA, -2.0 * (j & 15) / 32.0);
                    const double sn = std::sin(ang), cs = std::cos(ang);
                    q[(size_t) t * E + h * D + j] = qr[j] * cs - qr[j + 32] * sn;
                    q[(size_t) t * E + h * D + j + 32] = qr[j] * sn + qr[j + 32] * cs;
                    k[(size_t) t * E + h * D + j] = kr[j] * cs - kr[j + 32] * sn;
                    k[(size_t) t * E + h * D + j + 32] = kr[j] * sn + kr[j + 32] * cs;
                }
            }
        }
        // full attention per head, in the encoder's 512-row query chunks
        std::vector<double> sc(n);
        for (int q0 = 0; q0 < n; q0 += 512) {
            const int qb = std::min(512, n - q0);
            for (int h = 0; h < H; ++h) {
                for (int t = q0; t < q0 + qb; ++t) {
                    const double* qr = q.data() + (size_t) t * E + h * D;
                    double mx = -1e300;
                    for (int s = 0; s < n; ++s) {
                        const double* kr = k.data() + (size_t) s * E + h * D;
                        double d = 0;
                        for (int j = 0; j < D; ++j) d += qr[j] * kr[j];
                        sc[s] = d * 0.125;
                        mx = std::max(mx, sc[s]);
                    }
                    double sum = 0;
                    for (int s = 0; s < n; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
                    for (int j = 0; j < D; ++j) {
                        double a = 0;
                        for (int s = 0; s < n; ++s) a += sc[s] / sum * v[(size_t) s * E + h * D + j];
                        ao[(size_t) t * E + h * D + j] = a;
                    }
                }
            }
        }
        for (auto& a : ao) a = bfr(a);
        gemm(ao.data(), W[p + "attn_out.weight"], g.data(), n, E, E, false);
        for (size_t i = 0; i < x.size(); ++i) x[i] += g[i] + W[p + "attn_out.bias"][i % E];
        rmsnorm(x.data(), W[p + "ln2.weight"], z.data(), n, E, true);
        gemm(z.data(), W[p + "ffn_gate.weight"], g.data(), n, F, E, false);
        gemm(z.data(), W[p + "ffn_up.weight"], g2.data(), n, F, E, false);
        swiglu(g.data(), W[p + "ffn_gate.bias"], g2.data(), W[p + "ffn_up.bias"], act.data(), (size_t) n * F, F, true);
        gemm(act.data(), W[p + "ffn_down.weight"], g.data(), n, E, F, false);
        for (size_t i = 0; i < x.size(); ++i) x[i] += g[i] + W[p + "ffn_down.bias"][i % E];
    }
    // post norm (kept in f32), then the merge-order rows are already the downsample's [ng][4E] input
    Vec y((size_t) n * E);
    rmsnorm(x.data(), W["v.post_ln.weight"], y.data(), n, E, false);
    Vec m1((size_t) ng * PROJ), m2((size_t) ng * E);
    {
        const std::vector<float>& raw = W["mm.patch_merger.weight"];
        for (int t = 0; t < ng; ++t)
            for (int o = 0; o < PROJ; ++o) {
                double s = 0;
                for (int c = 0; c < E; ++c)
                    for (int ky = 0; ky < 2; ++ky)
                        for (int kx = 0; kx < 2; ++kx)
                            s += y[(size_t) t * 4 * E + (ky * 2 + kx) * E + c] *
                                 (double) raw[(((size_t) o * E + c) * 2 + ky) * 2 + kx];
                m1[(size_t) t * PROJ + o] = s;
            }
    }
    for (int t = 0; t < ng; ++t)
        for (int o = 0; o < PROJ; ++o)
            m1[(size_t) t * PROJ + o] = bfr(m1[(size_t) t * PROJ + o] + W["mm.patch_merger.bias"][o]);
    Vec fc((size_t) ng * PROJ);
    gemm(m1.data(), W["mm.model.fc.weight"], fc.data(), ng, PROJ, PROJ, false);
    for (int t = 0; t < ng; ++t) {
        double* r = fc.data() + (size_t) t * PROJ;
        double mean = 0;
        for (int i = 0; i < PROJ; ++i) mean += r[i];
        mean /= PROJ;
        double sq = 0;
        for (int i = 0; i < PROJ; ++i) sq += (r[i] - mean) * (r[i] - mean);
        const double inv = 1.0 / std::sqrt(sq / PROJ + 1e-5);
        for (int i = 0; i < PROJ; ++i) {
            const double vv = (r[i] - mean) * inv * W["mm.post_norm.weight"][i] + W["mm.post_norm.bias"][i];
            r[i] = bfr(0.5 * vv * (1.0 + std::erf(vv * 0.70710678118654752)));
        }
    }
    Vec mg((size_t) ng * E), mu((size_t) ng * E);
    gemm(fc.data(), W["mm.gate.weight"], mg.data(), ng, E, PROJ, false);
    gemm(fc.data(), W["mm.up.weight"], mu.data(), ng, E, PROJ, false);
    static const std::vector<float> nobias;
    swiglu(mg.data(), nobias, mu.data(), nobias, m2.data(), (size_t) ng * E, E, false);
    Vec out((size_t) ng * PROJ);
    gemm(m2.data(), W["mm.down.weight"], out.data(), ng, PROJ, E, false);
    return out;
}

double rel_l2(const float* a, const Vec& ref) {
    double d = 0, r = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        d += ((double) a[i] - ref[i]) * ((double) a[i] - ref[i]);
        r += ref[i] * ref[i];
    }
    return std::sqrt(d / std::max(r, 1e-300));
}

void check_grid(VisionEncoder& enc, int gx, int gy) {
    VisionPlan pl;
    pl.width = gx * 14;
    pl.height = gy * 14;
    pl.gx = gx;
    pl.gy = gy;
    pl.lw = gx / 2;
    pl.lh = gy / 2;
    const int n = pl.n_patches(), ng = pl.n_tokens();
    const std::vector<float> rows = randn((size_t) n * PV, 0.7f);
    std::string err;
    std::vector<float> got;
    if (!enc.encode(rows, pl, got, err)) {
        std::printf("encode %d x %d failed: %s\n", gx, gy, err.c_str());
        ++g_fail;
        return;
    }
    const Vec ref = reference(rows, gx, gy);
    const std::string tag = " (" + std::to_string(n) + " rows, " + std::to_string(ng) + " tokens)";
    verdict("encoder vs double reference" + tag, rel_l2(got.data(), ref), 1e-2);
    // CONTRIBUTING: report the worst coordinate beside the gate. The relative error floors |ref| at 1e-3: below that
    // magnitude the ratio measures cancellation noise rather than encoder drift, and max-abs is the worst-case number.
    // Both maxima are reported; only the L2 is gated.
    double max_abs = 0, max_rel = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(std::fabs(ref[i]), 1e-3));
    }
    std::printf("%-52s max abs %.3e, max rel %.3e\n", ("  worst coordinate" + tag).c_str(), max_abs, max_rel);
}


// Weight bytes one encode reads (bf16 matrices 2 B/elem, f32 patches/norms/biases 4 B/elem).
size_t weight_bytes() {
    const size_t f32 = 4, bf16 = 2;
    size_t w = (size_t) E * PV * f32;   // the fused patch matrix: init sums the two frame weights once, an encode reads the sum
    const size_t layer = 2 * (size_t) E * f32 + (size_t) QKV * E * bf16 + (size_t) QKV * f32 + 2 * (size_t) D * f32 +
                         (size_t) E * E * bf16 + (size_t) E * f32 +
                         2 * ((size_t) F * E * bf16 + (size_t) F * f32) + (size_t) E * F * bf16 + (size_t) E * f32;
    w += LAYERS * layer + 2 * (size_t) E * f32;   // patch bias + post_ln.weight
    w += 4 * (size_t) E * PROJ * f32 + (size_t) PROJ * f32;   // patch merger + bias
    w += (size_t) PROJ * PROJ * bf16 + 2 * (size_t) PROJ * f32;   // mm fc + post_norm
    w += 2 * (size_t) PROJ * E * bf16 + (size_t) E * PROJ * bf16;   // mm gate/up/down
    return w;
}

// Whole-encode timing at the largest parity grid: warm-ups, then the mean of timed encodes.
bool bench_grid(VisionEncoder& enc, int gx, int gy) {
    VisionPlan pl;
    pl.width = gx * 14;
    pl.height = gy * 14;
    pl.gx = gx;
    pl.gy = gy;
    pl.lw = gx / 2;
    pl.lh = gy / 2;
    const int n = pl.n_patches(), ng = pl.n_tokens();
    const std::vector<float> rows = randn((size_t) n * PV, 0.7f);
    std::string err;
    std::vector<float> out;
    for (int i = 0; i < 3; ++i)
        if (!enc.encode(rows, pl, out, err)) {
            std::printf("bench encode failed: %s\n", err.c_str());
            return false;
        }
    constexpr int REPS = 20;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < REPS; ++i)
        if (!enc.encode(rows, pl, out, err)) {
            std::printf("bench encode failed: %s\n", err.c_str());
            return false;
        }
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    const double per = ms / REPS;
    const double wb = (double) weight_bytes();
    std::printf("encode %d x %d (%d rows -> %d tokens): %.2f ms/encode, %.1f encodes/s, %.1f ms per 1000 tokens, "
                "%.1f GB/s over %.1f MiB weight bytes\n",
                gx, gy, n, ng, per, 1000.0 / per, 1000.0 * per / ng, wb / per / 1e6, wb / 1048576.0);
    return true;
}
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::string stem(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    const size_t start = slash == std::string::npos ? 0 : slash + 1;
    const size_t dot = path.find_last_of('.');
    const size_t end = (dot == std::string::npos || dot < start) ? path.size() : dot;
    return path.substr(start, end - start);
}

bool write_bytes(const std::string& path, const void* p, size_t n) {
    std::ofstream f(path, std::ios::binary);
    return f && f.write(static_cast<const char*>(p), (std::streamsize) n).good();
}

int run_real(int argc, char** argv) {
    std::string model, dump;
    int reps = 3, cells = basalt::models::glm5next::kVisionMaxTokens, fail = 0;
    std::vector<std::string> images;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--cells" && i + 1 < argc) cells = std::max(1, std::atoi(argv[++i]));
        else if (!a.empty() && a[0] == '-') { model.clear(); break; }
        else if (model.empty()) model = a;
        else images.push_back(a);
    }
    if (model.empty() || images.empty()) {
        std::fprintf(stderr, "usage: glm5next_vision_parity [--bench]\n"
                             "       glm5next_vision_parity <model.basalt | mmproj.gguf> [--dump DIR] [--reps N] [--cells N] <image>...\n");
        return 2;
    }
    std::string err;
    basalt::core::ModelFile file;
    basalt::core::FileRange range(model);
    if (model.size() > 7 && model.compare(model.size() - 7, 7, ".basalt") == 0) {
        if (!file.open(model, err) || file.range("vision/mmproj").empty()) {
            std::printf("no vision/mmproj in %s %s\n", model.c_str(), err.c_str());
            return 2;
        }
        range = file.range("vision/mmproj");
    }
    basalt::vision::Mmproj mp;
    if (!mp.open(range, err, "glm5v")) {
        std::string err2;
        if (!mp.open(range, err2, "glm5next")) {
            std::printf("projector: %s (also tried glm5next: %s)\n", err.c_str(), err2.c_str());
            return 2;
        }
        err.clear();
    }
    basalt::models::glm5next::VisionBlas blas;
    VisionEncoder enc;
    if (!enc.init(mp, blas, err)) { std::printf("init: %s\n", err.c_str()); return 2; }
    std::printf("encoder: %d layers, %d wide, proj %d, merge %d\n",
                mp.hp().layers, mp.hp().embd, mp.hp().proj, mp.hp().merge);
    std::vector<std::string> dumps;   // dump destinations written so far: two images with the same stem would collide
    for (const std::string& path : images) {
        std::ifstream f(path, std::ios::binary);
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        basalt::vision::Image img;
        const auto t0 = Clock::now();
        if (bytes.empty() || !basalt::vision::decode_image(bytes.data(), bytes.size(), img, err)) {
            std::printf("%s: %s\n", path.c_str(), bytes.empty() ? "cannot read" : err.c_str());
            ++fail;
            continue;
        }
        const VisionPlan plan = basalt::models::glm5next::plan_image(img.w, img.h, mp.hp().merge, mp.hp().min_pixels, cells);
        std::vector<float> rows, out;
        basalt::models::glm5next::image_patches(img, plan, mp.hp().mean, mp.hp().std, rows);
        const double t_prep = ms_since(t0);
        if (!enc.encode(rows, plan, out, err)) { std::printf("%s: %s\n", path.c_str(), err.c_str()); ++fail; continue; }
        const auto t1 = Clock::now();
        bool ok = true;
        for (int r = 0; r < reps; ++r) {
            if (!enc.encode(rows, plan, out, err)) { std::printf("%s: %s\n", path.c_str(), err.c_str()); ++fail; ok = false; break; }
        }
        if (!ok) continue;
        const double t_enc = ms_since(t1) / reps;
        std::printf("%s: %dx%d -> %dx%d (%d patches -> %d tokens); prep %.1f ms, encode %.2f ms\n",
                    stem(path).c_str(), img.w, img.h, plan.width, plan.height, plan.n_patches(), plan.n_tokens(), t_prep, t_enc);
        if (out.size() != (size_t) plan.n_tokens() * mp.hp().proj) {
            std::printf("  %zu values, expected %zu\n", out.size(), (size_t) plan.n_tokens() * mp.hp().proj);
            ++fail;
        } else if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); })) {
            std::printf("  non-finite value in encoder output\n");
            ++fail;
        }
        if (!dump.empty()) {
            const std::string dp = dump + "/" + stem(path) + ".f32";
            if (std::find(dumps.begin(), dumps.end(), dp) != dumps.end()) {
                std::printf("  %s: duplicate dump destination (same stem as an earlier image)\n", dp.c_str());
                ++fail;
            } else if (!write_bytes(dp, out.data(), out.size() * sizeof(float))) {
                std::printf("  cannot write %s\n", dp.c_str());
                ++fail;
            } else {
                std::printf("  dump %s\n", dp.c_str());
                dumps.push_back(dp);
            }
        }
    }
    std::printf("%s\n", fail ? "FAILED" : "all ok");
    return fail ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (cudaFree(nullptr) != cudaSuccess) { std::printf("no CUDA device\n"); return 77; }
    if (argc > 1 && std::strcmp(argv[1], "--bench") != 0) return run_real(argc, argv);
    // A path no other run holds: two invocations in one directory must not truncate or remove each other's fixture.
    const std::string path = "glm5next_vision_parity_" + std::to_string((long long) basalt::platform::process_id()) + ".gguf";
    write_gguf(path.c_str());
    basalt::core::FileRange fr;
    fr.path = path;
    basalt::vision::Mmproj mp;
    std::string err;
    if (!mp.open(fr, err, "glm5next")) { std::printf("projector: %s\n", err.c_str()); std::remove(path.c_str()); return 1; }
    basalt::models::glm5next::VisionBlas blas;
    VisionEncoder enc;
    if (!enc.init(mp, blas, err)) { std::printf("init: %s\n", err.c_str()); std::remove(path.c_str()); return 1; }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const bool ok = bench_grid(enc, 48, 24);
        std::remove(path.c_str());
        std::printf("%s\n", ok ? "GLM5NEXT VISION BENCH: ok" : "GLM5NEXT VISION BENCH: FAILED");
        return ok ? 0 : 1;
    }
    check_grid(enc, 24, 16);   // rectangular, one partial chunk
    check_grid(enc, 32, 16);   // exactly the 512-row chunk boundary
    check_grid(enc, 48, 24);   // three chunks: 512 + 512 + 128
    std::remove(path.c_str());
    std::printf("%s\n", g_fail ? "FAILED" : "GLM5NEXT VISION PARITY: ok");
    return g_fail ? 1 : 0;
}
