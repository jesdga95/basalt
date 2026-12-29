#pragma once

#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace dec_gdn_parity_test {

using namespace basalt::kernels;

constexpr int N = 2560, HK = 16, HV = 48, S = 128, C = 2 * HK * S + HV * S, ZV = HV * S;
constexpr float EPS = 1e-6f;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct Fmt {
    int type;
    const char* name;
    int block_bytes;
    int scale_at[2];
};
inline const Fmt FMTS[] = {
    {12, "Q4_K", 144, {0, 2}}, {13, "Q5_K", 176, {0, 2}}, {14, "Q6_K", 210, {208, -1}},
    {21, "IQ3_S", 110, {0, -1}}, {23, "IQ4_XS", 136, {0, -1}},
};
inline const Fmt& fmt(int t) {
    for (const Fmt& f : FMTS)
        if (f.type == t) return f;
    std::printf("no format %d\n", t);
    std::exit(1);
}

inline uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

inline size_t mat_bytes(int t, int n_in, int n_out) { return (size_t) n_out * (n_in / 256) * fmt(t).block_bytes; }

inline void* rand_mat(int t, int n_in, int n_out, std::mt19937& rng) {
    const Fmt& f = fmt(t);
    const size_t nb = (size_t) n_out * (n_in / 256), bytes = nb * f.block_bytes;
    std::vector<uint8_t> w(bytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    for (size_t k = 0; k < nb; ++k)
        for (int at : f.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * f.block_bytes + at], &h, 2);
            }
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes + 64));
    CK(cudaMemcpy(d, w.data(), bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());   // a pageable copy may return before its DMA lands; the test streams do not wait for it
    return d;
}

template<typename V>
V* upload(const std::vector<V>& h) {
    V* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(V) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    return d;
}
inline std::vector<float> randn(size_t n, float sd, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
inline uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One GDN layer's weights and constants.
struct Layer {
    int tq, tz, to;
    void *wqkv, *wz, *wo;
    float *conv_w, *dt, *ssm_a, *gamma, *state;
    uint16_t *wa, *wb;
    size_t bytes = 0;   // the bytes a window must read: weights + state
};
inline Layer make_layer(int tq, int tz, int to, std::mt19937& rng) {
    Layer L{};
    L.tq = tq; L.tz = tz; L.to = to;
    L.wqkv = rand_mat(tq, N, C, rng);
    L.wz = rand_mat(tz, N, ZV, rng);
    L.wo = rand_mat(to, ZV, N, rng);
    L.conv_w = upload(randn((size_t) C * 4, 0.5f, rng));
    std::vector<float> dt = randn(HV, 1.f, rng), sa(HV), gm(S);
    for (auto& v : sa) v = -std::exp(randn(1, 1.f, rng)[0]);
    for (auto& v : gm) v = 1.f + randn(1, 0.1f, rng)[0];
    L.dt = upload(dt); L.ssm_a = upload(sa); L.gamma = upload(gm);
    std::vector<float> st = randn((size_t) S * HV * S + (size_t) C * 3, 0.1f, rng);
    L.state = upload(st);
    std::vector<uint16_t> a((size_t) HV * N), b((size_t) HV * N);
    std::normal_distribution<float> nd(0.f, 0.03f);
    for (auto& v : a) v = bf16(nd(rng));
    for (auto& v : b) v = bf16(nd(rng));
    L.wa = upload(a); L.wb = upload(b);
    L.bytes = mat_bytes(tq, N, C) + mat_bytes(tz, N, ZV) + mat_bytes(to, ZV, N) + 2 * a.size() * 2 + (size_t) C * 16 +
              st.size() * 4;
    return L;
}

// The window's activations / outputs (one set per path).
struct Bufs {
    float *qkv, *z, *h, *gate, *beta, *y, *bo;
    void* xq;
    void* yq;
};
inline Bufs make_bufs() {
    Bufs b{};
    CK(cudaMalloc(&b.qkv, sizeof(float) * kVerifyMaxT * C));
    CK(cudaMalloc(&b.z, sizeof(float) * kVerifyMaxT * ZV));
    CK(cudaMalloc(&b.h, sizeof(float) * kVerifyMaxT * C));
    CK(cudaMalloc(&b.gate, sizeof(float) * kVerifyMaxT * HV));
    CK(cudaMalloc(&b.beta, sizeof(float) * kVerifyMaxT * HV));
    CK(cudaMalloc(&b.y, sizeof(float) * kVerifyMaxT * ZV));
    CK(cudaMalloc(&b.bo, sizeof(float) * kVerifyMaxT * N));
    CK(cudaMalloc(&b.xq, native_q8_1_bytes(ZV, kVerifyMaxT)));
    CK(cudaMalloc(&b.yq, native_q8_1_bytes(ZV, kVerifyMaxT)));
    return b;
}
inline void clear(Bufs& b, cudaStream_t s) {
    CK(cudaMemsetAsync(b.qkv, 0xff, sizeof(float) * kVerifyMaxT * C, s));
    CK(cudaMemsetAsync(b.z, 0xff, sizeof(float) * kVerifyMaxT * ZV, s));
    CK(cudaMemsetAsync(b.h, 0xff, sizeof(float) * kVerifyMaxT * C, s));
    CK(cudaMemsetAsync(b.gate, 0xff, sizeof(float) * kVerifyMaxT * HV, s));
    CK(cudaMemsetAsync(b.beta, 0xff, sizeof(float) * kVerifyMaxT * HV, s));
    CK(cudaMemsetAsync(b.bo, 0xff, sizeof(float) * kVerifyMaxT * N, s));
    CK(cudaMemsetAsync(b.yq, 0xff, native_q8_1_bytes(ZV, kVerifyMaxT), s));
}

// stage masks for the bench: 1 in-projections, 2 conv/ab/recurrence, 4 out projection
inline void run_ref(const Layer& L, const float* x, Bufs& b, int T, cudaStream_t s, int stages = 7, unsigned long long* = nullptr) {
    const float* conv = L.state + (size_t) S * HV * S;
    if (stages & 1) {
        native_quantize_q8_1(x, b.xq, N, T, s);
        native_mmvq(L.tq, L.wqkv, b.xq, b.qkv, N, C, T, s);
    }
    if (stages & 2) {
        gdn_conv_l2_multi(conv, b.qkv, L.conv_w, b.h, C, 2 * HK, EPS, T, s, 0);
        gdn_ab_multi(x, L.wa, L.wb, L.dt, L.ssm_a, b.gate, b.beta, N, HV, T, s);
    }
    if (stages & 1) native_mmvq(L.tz, L.wz, b.xq, b.z, N, ZV, T, s);
    if (stages & 2) gdn_step_norm_multi(L.state, b.h, C, b.gate, b.beta, b.z, L.gamma, EPS, b.y, HK, HV, T, nullptr, s, 0);
    if (stages & 4) {
        native_quantize_q8_1(b.y, b.yq, ZV, T, s);
        native_mmvq(L.to, L.wo, b.yq, b.bo, ZV, N, T, s);
    }
}

// native in-projections, dec_gdn_rec (1) or dec_gdn_rec_split + dec_gdn_rec_norm with z on a
// side stream forked after qkv (2) or after the q8_1 (3), native out projection on the q8_1 (stage masks as
// run_ref's; a partial mask runs modes 2/3 on one stream)
inline cudaStream_t g_side = nullptr;
inline cudaEvent_t g_fork = nullptr, g_join = nullptr;
inline int g_gdnf = 1;
inline void run_gdnf(const Layer& L, const float* x, Bufs& b, int T, cudaStream_t s, int stages = 7,
              unsigned long long* = nullptr) {
    const bool fork = g_gdnf >= 2 && stages == 7;
    auto z_side = [&] {
        CK(cudaEventRecord(g_fork, s));
        CK(cudaStreamWaitEvent(g_side, g_fork, 0));
        PdlScope pz(true, true);
        native_mmvq(L.tz, L.wz, b.xq, b.z, N, ZV, T, g_side);
        CK(cudaEventRecord(g_join, g_side));
    };
    DecRecArgs a;
    a.state = L.state; a.qkv = b.qkv; a.conv_w = L.conv_w; a.x = x; a.w_alpha = L.wa; a.w_beta = L.wb;
    a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = b.z; a.gamma = L.gamma; a.h = b.h; a.gate = b.gate; a.beta = b.beta;
    a.y = nullptr; a.yq = b.yq; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
    a.early_trigger = true;
    a.o = b.y;
    if (stages & 1) {
        native_quantize_q8_1(x, b.xq, N, T, s);
        if (fork && g_gdnf == 3) z_side();
        native_mmvq(L.tq, L.wqkv, b.xq, b.qkv, N, C, T, s);
        if (!fork) native_mmvq(L.tz, L.wz, b.xq, b.z, N, ZV, T, s);
    }
    if (stages & 2) {
        if (g_gdnf == 1) {
            dec_gdn_rec(a, T, s);
        } else {
            if (fork && g_gdnf == 2) z_side();
            dec_gdn_rec_split(a, T, s);
            if (fork) CK(cudaStreamWaitEvent(s, g_join, 0));
            PdlScope pn(true, fork);
            dec_gdn_rec_norm(a, T, s);
        }
    }
    if (stages & 4) native_mmvq(L.to, L.wo, b.yq, b.bo, ZV, N, T, s);
}

template<typename V>
std::vector<V> down(const V* d, size_t n) {
    std::vector<V> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(V), cudaMemcpyDeviceToHost));
    return h;
}

// bit differences between two float arrays; prints the first
inline long long cmp_f(const char* what, const float* a, const float* b, size_t n, double& max_abs) {
    std::vector<float> ha = down(a, n), hb = down(b, n);
    long long d = 0;
    for (size_t i = 0; i < n; ++i) {
        if (std::memcmp(&ha[i], &hb[i], 4) != 0) {
            if (d == 0) std::printf("    %s[%zu]: ref %.9g new %.9g\n", what, i, ha[i], hb[i]);
            ++d;
            const double e = std::fabs((double) ha[i] - hb[i]);
            if (e > max_abs) max_abs = e;
        }
        if (!std::isfinite(ha[i]) || !std::isfinite(hb[i])) { std::printf("    %s[%zu] not finite\n", what, i); ++d; }
    }
    return d;
}
inline long long cmp_b(const char* what, const void* a, const void* b, size_t n) {
    std::vector<uint8_t> ha = down((const uint8_t*) a, n), hb = down((const uint8_t*) b, n);
    long long d = 0;
    for (size_t i = 0; i < n; ++i) d += ha[i] != hb[i];
    if (d) std::printf("    %s: %lld bytes differ\n", what, d);
    return d;
}
// ---- segmented windows
// CPU reference of one segment: conv + L2 (h) and the recurrence from `st0` over n tokens (y)
struct CpuSeg {
    std::vector<float> h, y;
};
inline CpuSeg cpu_seg(const std::vector<float>& st0, const std::vector<float>& qkv, const std::vector<float>& z,
               const std::vector<float>& cw, const std::vector<float>& gamma, const std::vector<float>& gate,
               const std::vector<float>& beta, int n) {
    CpuSeg r;
    r.h.assign((size_t) n * C, 0.f);
    r.y.assign((size_t) n * ZV, 0.f);
    const float* hist = st0.data() + (size_t) S * HV * S;
    for (int t = 0; t < n; ++t) {
        for (int c = 0; c < C; ++c) {
            double win[4];
            for (int j = 0; j < 4; ++j) {
                const int src = t + j;
                win[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
            }
            double sum = 0;
            for (int j = 0; j < 4; ++j) sum += win[j] * cw[(size_t) c * 4 + j];
            r.h[(size_t) t * C + c] = (float) (sum / (1.0 + std::exp(-sum)));
        }
        for (int hd = 0; hd < 2 * HK; ++hd) {
            double ss = 0;
            for (int i = 0; i < S; ++i) ss += (double) r.h[(size_t) t * C + hd * S + i] * r.h[(size_t) t * C + hd * S + i];
            const double sc = 1.0 / std::sqrt(ss + EPS);
            for (int i = 0; i < S; ++i) r.h[(size_t) t * C + hd * S + i] = (float) (r.h[(size_t) t * C + hd * S + i] * sc);
        }
    }
    std::vector<double> sd(st0.begin(), st0.begin() + (size_t) S * HV * S);
    const int qk = S * HK;
    for (int t = 0; t < n; ++t)
        for (int hd = 0; hd < HV; ++hd) {
            const int qh = hd % HK;
            const float* ht = &r.h[(size_t) t * C];
            const double g = std::exp((double) gate[(size_t) t * HV + hd]), b = beta[(size_t) t * HV + hd];
            std::vector<double> oc(S);
            for (int j = 0; j < S; ++j) {
                double kv = 0;
                for (int i = 0; i < S; ++i) kv += sd[((size_t) i * HV + hd) * S + j] * ht[qk + qh * S + i];
                const double delta = (ht[2 * qk + hd * S + j] - g * kv) * b;
                double o = 0;
                for (int i = 0; i < S; ++i) {
                    double& v = sd[((size_t) i * HV + hd) * S + j];
                    v = g * v + ht[qk + qh * S + i] * delta;
                    o += v * ht[qh * S + i];
                }
                oc[j] = o / std::sqrt((double) S);
            }
            double ss = 0;
            for (int j = 0; j < S; ++j) ss += oc[j] * oc[j];
            const double scale = 1.0 / std::sqrt(ss / S + EPS);
            for (int j = 0; j < S; ++j) {
                const double zz = z[(size_t) t * ZV + hd * S + j];
                r.y[(size_t) t * ZV + hd * S + j] = (float) (oc[j] * scale * gamma[j] * (1.0 / (1.0 + std::exp(-zz))));
            }
        }
    return r;
}

// the state after n_keep tokens of recorded inputs (h rows, gate, beta) and the conv history after n_keep rows of qkv
inline std::vector<float> cpu_commit(const std::vector<float>& st0, const float* h, const float* qkv, const float* gate,
                              const float* beta, int n_keep) {
    std::vector<float> r = st0;
    std::vector<double> sd(st0.begin(), st0.begin() + (size_t) S * HV * S);
    const int qk = S * HK;
    for (int t = 0; t < n_keep; ++t)
        for (int hd = 0; hd < HV; ++hd) {
            const int qh = hd % HK;
            const float* ht = h + (size_t) t * C;
            const double g = std::exp((double) gate[(size_t) t * HV + hd]), b = beta[(size_t) t * HV + hd];
            for (int j = 0; j < S; ++j) {
                double kv = 0;
                for (int i = 0; i < S; ++i) kv += sd[((size_t) i * HV + hd) * S + j] * ht[qk + qh * S + i];
                const double delta = (ht[2 * qk + hd * S + j] - g * kv) * b;
                for (int i = 0; i < S; ++i) {
                    double& v = sd[((size_t) i * HV + hd) * S + j];
                    v = g * v + ht[qk + qh * S + i] * delta;
                }
            }
        }
    if (n_keep > 0) {
        for (size_t i = 0; i < sd.size(); ++i) r[i] = (float) sd[i];
        const float* hist = st0.data() + (size_t) S * HV * S;
        for (int c = 0; c < C; ++c)
            for (int j = 0; j < 3; ++j) {
                const int src = n_keep + j;
                r[(size_t) S * HV * S + c * 3 + j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
            }
    }
    return r;
}

/// The largest relative error; infinite when an element of either side is not finite.
inline double max_err(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return HUGE_VAL;
        m = std::max(m, std::fabs((double) a[i] - b[i]) / (1.0 + std::fabs((double) b[i])));
    }
    return m;
}

bool parity_wide(cudaStream_t s, bool timing);
/// dec_gdn_rec_split at every row count up to kRecBlockRows and every block width; needs no thread-block clusters.
bool parity_split(cudaStream_t s, bool timing);
void bench(cudaStream_t s);
void bench_seg(cudaStream_t s);

}  // namespace dec_gdn_parity_test
