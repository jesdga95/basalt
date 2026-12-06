// tests/kernels/dense_kv_k8v5_parity.cpp - the dense stack's K8V5 cache path (GPU, synthetic, no model).
//
// attn_qk_prepare writes rotated Q8_0 K and Q5_1 V blocks and rotated queries; gqa_decode_attn and
// gqa_prompt_attn read them back; kv8_rotate_rows un-rotates the output. This checks each link against a host
// reference over the SAME dequantized blocks, so a layout or rotation mismatch fails here rather than in a KLD run.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_k8v5.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
void fwht(float* x) {
    for (int s = 1; s < 256; s *= 2)
        for (int i = 0; i < 256; i += 2 * s)
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j], v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
    for (int i = 0; i < 256; ++i) x[i] *= 0.0625f;
}
float deq_k(const k::block_q8_0_kv& b, int e) { return (float) b.qs[e] * k::f32_from_f16(b.d); }
float deq_v(const k::block_q5_1_kv& b, int e) {
    uint32_t qh = 0;
    for (int i = 0; i < 4; ++i) qh |= (uint32_t) b.qh[i] << (8 * i);
    const int code = ((b.qs[e & 15] >> (e < 16 ? 0 : 4)) & 15) | (int) ((qh >> e) & 1u) << 4;
    return k::f32_from_f16(b.d) * (float) code + k::f32_from_f16(b.m);
}
}  // namespace

int main(int argc, char** argv) {
    std::printf("=== Running dense_kv_k8v5_parity test ===\n");
    const int HD = 256;
    const int NH = argc > 2 ? std::atoi(argv[1]) : 24, NKV = argc > 2 ? std::atoi(argv[2]) : 4;
    const int T = argc > 3 ? std::atoi(argv[3]) : 8, CELLS = T;
    const int G = NH / NKV;
    const int64_t key_row = (int64_t) k::kv8_key_bytes(HD), val_row = (int64_t) k::kv8_value_bytes(HD);
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> qf((size_t) T * NH * 2 * HD), K((size_t) T * NKV * HD), V((size_t) T * NKV * HD);
    for (auto& x : qf) x = nd(rng);
    for (auto& x : K) x = nd(rng);
    for (auto& x : V) x = nd(rng);
    std::vector<float> qn(HD, 1.0f), kn(HD, 1.0f);

    // host: the normed, rope-identity (positions 0), Hadamard-turned K and the turned V; the turned q
    std::vector<float> Kh(K), Vh(V), qh((size_t) T * NH * HD);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NH; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) { const float x = qf[((size_t) t * NH + h) * 2 * HD + d]; ss += x * x; }
            const float inv = 1.0f / std::sqrt(ss / HD + 1e-6f);
            for (int d = 0; d < HD; ++d) qh[((size_t) t * NH + h) * HD + d] = qf[((size_t) t * NH + h) * 2 * HD + d] * inv;
            fwht(&qh[((size_t) t * NH + h) * HD]);
        }
        for (int h = 0; h < NKV; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) { const float x = K[((size_t) t * NKV + h) * HD + d]; ss += x * x; }
            const float inv = 1.0f / std::sqrt(ss / HD + 1e-6f);
            for (int d = 0; d < HD; ++d) Kh[((size_t) t * NKV + h) * HD + d] = K[((size_t) t * NKV + h) * HD + d] * inv;
            fwht(&Kh[((size_t) t * NKV + h) * HD]);
            for (int d = 0; d < HD; ++d) Vh[((size_t) t * NKV + h) * HD + d] = V[((size_t) t * NKV + h) * HD + d];
            fwht(&Vh[((size_t) t * NKV + h) * HD]);
        }
    }

    k::KvInt8 q8;
    q8.k8v5 = true;
    q8.k = dalloc<int8_t>((size_t) CELLS * NKV * key_row);
    q8.v = dalloc<int8_t>((size_t) CELLS * NKV * val_row);
    float* d_qf = dalloc<float>(qf.size());
    float* d_K = dalloc<float>(K.size());
    float* d_V = dalloc<float>(V.size());
    float* d_qo = dalloc<float>((size_t) T * NH * HD);
    ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "qf");
    ck(cudaMemcpy(d_K, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "K");
    ck(cudaMemcpy(d_V, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "V");
    int32_t* d_pos = dalloc<int32_t>((size_t) T * 3);
    k::RopeSpec rope;
    rope.rot = 2;
    rope.theta = 1e7f;
    std::vector<int32_t> pos((size_t) T * 3, 0);
    ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "pos");
    // the kernel reads both norm vectors, so they go up like every other input it takes: a host pointer is an
    // illegal access inside it, and the sync below would blame "prepare" for it
    float* d_qn = dalloc<float>(qn.size());
    float* d_kn = dalloc<float>(kn.size());
    ck(cudaMemcpy(d_qn, qn.data(), qn.size() * 4, cudaMemcpyHostToDevice), "qn");
    ck(cudaMemcpy(d_kn, kn.data(), kn.size() * 4, cudaMemcpyHostToDevice), "kn");
    k::attn_qk_prepare(d_qf, d_K, d_V, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, nullptr, nullptr, 0,
                       nullptr, 256, true, 0, nullptr, q8);
    ck(cudaDeviceSynchronize(), "prepare");

    // 1. the rotated queries
    std::vector<float> qo((size_t) T * NH * HD);
    ck(cudaMemcpy(qo.data(), d_qo, qo.size() * 4, cudaMemcpyDeviceToHost), "qo");
    double qerr = 0.0;
    for (size_t i = 0; i < qo.size(); ++i) qerr = std::max(qerr, (double) std::fabs(qo[i] - qh[i]));
    std::printf("[1/5] prepared queries: %s (max |d| %.2e)\n", qerr < 1e-4 ? "PASS" : "FAIL", qerr);
    if (!(qerr < 1e-4)) g_fail = 1;

    // 2. the cache's dequantized K and V against the host's turned rows
    std::vector<int8_t> hk((size_t) CELLS * NKV * key_row), hv((size_t) CELLS * NKV * val_row);
    ck(cudaMemcpy(hk.data(), q8.k, hk.size(), cudaMemcpyDeviceToHost), "hk");
    ck(cudaMemcpy(hv.data(), q8.v, hv.size(), cudaMemcpyDeviceToHost), "hv");
    double kerr = 0.0, verr = 0.0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NKV; ++h) {
            const auto* kb = reinterpret_cast<const k::block_q8_0_kv*>(hk.data() + ((size_t) t * NKV + h) * key_row);
            const auto* vb = reinterpret_cast<const k::block_q5_1_kv*>(hv.data() + ((size_t) t * NKV + h) * val_row);
            for (int d = 0; d < HD; ++d) {
                kerr = std::max(kerr, (double) std::fabs(deq_k(kb[d / 32], d % 32) - Kh[((size_t) t * NKV + h) * HD + d]));
                verr = std::max(verr, (double) std::fabs(deq_v(vb[d / 32], d % 32) - Vh[((size_t) t * NKV + h) * HD + d]));
            }
        }
    const bool cok = kerr < 0.08 && verr < 0.12;   // Q8_0/Q5_1 rounding of O(1) values
    std::printf("[2/5] cache blocks: %s (K %.3f, V %.3f vs turned rows)\n", cok ? "PASS" : "FAIL", kerr, verr);
    if (!cok) g_fail = 1;

    // A host attention over the SAME dequantized blocks, pairing the turned q with turned K and un-turning the output
    std::vector<float> Kd((size_t) CELLS * NKV * HD), Vd((size_t) CELLS * NKV * HD);
    for (int t = 0; t < CELLS; ++t)
        for (int h = 0; h < NKV; ++h) {
            const auto* kb = reinterpret_cast<const k::block_q8_0_kv*>(hk.data() + ((size_t) t * NKV + h) * key_row);
            const auto* vb = reinterpret_cast<const k::block_q5_1_kv*>(hv.data() + ((size_t) t * NKV + h) * val_row);
            for (int d = 0; d < HD; ++d) {
                Kd[((size_t) t * NKV + h) * HD + d] = deq_k(kb[d / 32], d % 32);
                Vd[((size_t) t * NKV + h) * HD + d] = deq_v(vb[d / 32], d % 32);
            }
        }
    std::vector<float> Vun(Vd);
    for (int t = 0; t < CELLS * NKV; ++t) fwht(Vun.data() + (size_t) t * HD);
    auto ref = [&](int n, std::vector<float>& out) {
        out.assign((size_t) n * NH * HD, 0.0f);
        for (int t = 0; t < n; ++t)
            for (int h = 0; h < NH; ++h) {
                const int kvh = h / G;
                std::vector<float> sc(t + 1);
                float mx = -1e30f;
                for (int c = 0; c <= t; ++c) {
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += qh[((size_t) t * NH + h) * HD + d] * Kd[((size_t) c * NKV + kvh) * HD + d];
                    sc[c] = dot / std::sqrt((float) HD);
                    mx = std::max(mx, sc[c]);
                }
                float l = 0.0f;
                for (int c = 0; c <= t; ++c) { sc[c] = std::exp(sc[c] - mx); l += sc[c]; }
                for (int c = 0; c <= t; ++c)
                    for (int d = 0; d < HD; ++d)
                        out[((size_t) t * NH + h) * HD + d] += sc[c] / l * Vun[((size_t) c * NKV + kvh) * HD + d];
            }
    };
    std::vector<float> want;
    ref(T, want);

    // 3. decode attention (a window of at most kGqaMaxWindow rows) + the output's un-rotation
    std::vector<float> got((size_t) T * NH * HD);
    if (T <= k::kGqaMaxWindow) {
        float* d_scr = dalloc<float>(k::gqa_decode_scratch_floats(CELLS, T, NH) + 64);
        float* d_out = dalloc<float>((size_t) T * NH * HD);
        k::gqa_decode_attn(d_qo, nullptr, nullptr, NH, NKV, 0, T, d_scr, CELLS, d_out, nullptr, nullptr, q8);
        k::kv8_rotate_rows(d_out, (int64_t) T * NH, nullptr);
        ck(cudaDeviceSynchronize(), "decode");
        ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "decode out");
        double derr = 0.0;
        for (size_t i = 0; i < got.size(); ++i) derr = std::max(derr, (double) std::fabs(got[i] - want[i]));
        std::printf("[3/5] decode attention + un-rotation: %s (max |d| %.2e)\n", derr < 5e-3 ? "PASS" : "FAIL", derr);
        if (!(derr < 5e-3)) g_fail = 1;
    } else {
        std::printf("[3/5] decode attention: skipped (T > %d rows)\n", k::kGqaMaxWindow);
    }

    // 4. prompt attention (all T rows) + the output's un-rotation
    float* d_out2 = dalloc<float>((size_t) T * NH * HD);
    k::gqa_prompt_attn(d_qo, nullptr, nullptr, NH, NKV, 0, T, d_out2, nullptr, q8);
    k::kv8_rotate_rows(d_out2, (int64_t) T * NH, nullptr);
    ck(cudaDeviceSynchronize(), "prompt");
    ck(cudaMemcpy(got.data(), d_out2, got.size() * 4, cudaMemcpyDeviceToHost), "prompt out");
    double perr = 0.0, scale = 1.0;
    for (size_t i = 0; i < got.size(); ++i) {
        perr = std::max(perr, (double) std::fabs(got[i] - want[i]));
        scale = std::max(scale, (double) std::fabs(want[i]));
    }
    const bool pok = perr / scale < 5e-3;
    std::printf("[4/5] prompt attention + un-rotation: %s (max |d| %.2e, relative %.2e)\n", pok ? "PASS" : "FAIL", perr, perr / scale);
    if (!pok) g_fail = 1;

    // 5. the un-rotation alone: H(H(x)) = x and H of a known vector
    {
        std::vector<float> x((size_t) 4 * HD);
        for (auto& y : x) y = nd(rng);
        std::vector<float> h(x);
        for (int r = 0; r < 4; ++r) fwht(h.data() + (size_t) r * HD);
        float* d = dalloc<float>(x.size());
        ck(cudaMemcpy(d, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "rot x");
        k::kv8_rotate_rows(d, 4, nullptr);
        ck(cudaDeviceSynchronize(), "rot");
        std::vector<float> out(x.size());
        ck(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost), "rot out");
        double rerr = 0.0;
        for (size_t i = 0; i < out.size(); ++i) rerr = std::max(rerr, (double) std::fabs(out[i] - h[i]));
        std::printf("[5/5] kv8_rotate_rows: %s (max |d| %.2e)\n", rerr < 1e-5 ? "PASS" : "FAIL", rerr);
        if (!(rerr < 1e-5)) g_fail = 1;
    }

    std::printf(g_fail ? "dense_kv_k8v5_parity: FAIL\n" : "dense_kv_k8v5_parity: PASS\n");
    return g_fail;
}
