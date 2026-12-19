// tests/models/qwen4exp/kernels/kv_k8v5_parity.cpp - K8V5 KV against host references (GPU, no model).
//
// Exercises the exact composed calls the engine's K8V5 path makes (layer_run.cpp, prefill/qsa.cpp, record_qsa.cpp):
// the fwht256 rotation of K and V, the Q8_0 K / Q5_1 V block packers, the prompt batch packer, the gather, and
// decode attention's KV_MODE 7 followed by the output's inverse Hadamard.
//   1. K and V blocks: byte for byte vs the host packers (kv_k8v5.hpp's rules, ggml's block layouts);
//   2. the prompt batch packer: byte for byte vs the same references;
//   3. the gather: bitwise vs the host dequantization of those blocks;
//   4. step and batched attention: vs a host attention over the SAME dequantized K/V (fp32 math), and bounded
//      against the fp32-true attention from the unquantized K/V.
// Cells 0..4 cover zeros, a constant, subnormals, a large value and an asymmetric range; the rest are random.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// kv_q4_parity.cpp's exact CPU reference.
void fwht256_host_reference(float* x) {
    constexpr int n = 256;
    for (int s = 1; s < n; s *= 2)
        for (int i = 0; i < n; i += 2 * s)
            for (int j = 0; j < s; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + s];
                x[i + j] = u + v;
                x[i + j + s] = u - v;
            }
    const float scale = 1.0f / 16.0f;
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

// The packers of kv_k8v5.cu, quantizing against the STORED fp16 scale as it does.
void quantize_q8_0_host(const float* x, k::block_q8_0_kv& blk) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const uint16_t db = k::f16_from_f32(amax / 127.0f);
    const float df = k::f32_from_f16(db);
    blk.d = db;
    for (int i = 0; i < 32; ++i) {
        int q = 0;
        if (df > 0.0f) {
            q = (int) std::nearbyint(x[i] / df);
            q = std::max(-127, std::min(127, q));
        }
        blk.qs[i] = (int8_t) q;
    }
}
void quantize_q5_1_host(const float* x, k::block_q5_1_kv& blk) {
    float mn = x[0], mx = x[0];
    for (int i = 1; i < 32; ++i) { mn = std::min(mn, x[i]); mx = std::max(mx, x[i]); }
    const uint16_t db = k::f16_from_f32((mx - mn) / 31.0f), mb = k::f16_from_f32(mn);
    const float df = k::f32_from_f16(db), mf = k::f32_from_f16(mb);
    blk.d = db;
    blk.m = mb;
    std::memset(blk.qh, 0, sizeof(blk.qh));
    std::memset(blk.qs, 0, sizeof(blk.qs));
    for (int i = 0; i < 32; ++i) {
        int q = 0;
        if (df > 0.0f) {
            q = (int) std::nearbyint((x[i] - mf) / df);
            q = std::max(0, std::min(31, q));
        }
        blk.qs[i % 16] |= (uint8_t) ((i < 16) ? (q & 15) : ((q & 15) << 4));
        if (q & 16) blk.qh[i / 8] |= (uint8_t) (1u << (i % 8));
    }
}
}  // namespace

int main() {
    std::printf("=== Running kv_k8v5_parity test ===\n");
    k::QsaShapes s = k::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, P = (int) s.page_size;
    const int QH = (int) s.n_head, PER = QH / H;   // query heads per KV head
    const int pages = 24, cells = pages * P;
    const int KB = D / k::K8V5_BLOCK;
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<int32_t> table(pages);
    for (int i = 0; i < pages; ++i) table[i] = (i * 7 + 5) % pages;
    int32_t* d_table = dalloc<int32_t>(pages);
    ck(cudaMemcpy(d_table, table.data(), pages * 4, cudaMemcpyHostToDevice), "table");

    std::vector<float> K((size_t) cells * H * D), V((size_t) cells * H * D);
    for (auto& x : K) x = nd(rng) * 0.5f;
    for (auto& x : V) x = nd(rng) * 0.5f;
    // the edge rows, on every head: zeros, a constant, subnormals, a large value, an asymmetric range
    for (int h = 0; h < H; ++h) {
        for (int d = 0; d < D; ++d) {
            const size_t i0 = ((size_t) 0 * H + h) * D + d, i1 = ((size_t) 1 * H + h) * D + d;
            const size_t i2 = ((size_t) 2 * H + h) * D + d, i3 = ((size_t) 3 * H + h) * D + d;
            const size_t i4 = ((size_t) 4 * H + h) * D + d;
            K[i0] = 0.0f; V[i0] = 0.0f;
            K[i1] = 0.5f; V[i1] = -0.25f;
            K[i2] = (d & 1) ? 1e-8f : -1e-8f; V[i2] = (d % 3 == 0) ? 1e-8f : -2e-8f;
            K[i3] = (d & 1) ? 2e3f : -1.5e3f; V[i3] = (d % 5 == 0) ? 1.8e3f : -2e3f;   // large, within fp16 after H
            K[i4] = (float) (d - 128) * 0.75f; V[i4] = (float) d * 2.0f - 300.0f;
        }
    }

    // ---- host references: rotate both sides, then pack
    std::vector<float> Krot(K), Vrot(V);
    for (int c = 0; c < cells * H; ++c) {
        fwht256_host_reference(Krot.data() + (size_t) c * D);
        fwht256_host_reference(Vrot.data() + (size_t) c * D);
    }
    std::vector<k::block_q8_0_kv> rk((size_t) cells * H * KB);
    std::vector<k::block_q5_1_kv> rv((size_t) cells * H * KB);
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h)
            for (int b = 0; b < KB; ++b) {
                quantize_q8_0_host(&Krot[((size_t) c * H + h) * D + b * 32], rk[((size_t) c * H + h) * KB + b]);
                quantize_q5_1_host(&Vrot[((size_t) c * H + h) * D + b * 32], rv[((size_t) c * H + h) * KB + b]);
            }

    const int64_t k_row = (int64_t) k::kv_k8v5_key_bytes_per_head(D);
    const int64_t v_row = (int64_t) k::kv_k8v5_value_bytes_per_head(D);
    uint8_t* d_k = dalloc<uint8_t>((size_t) cells * H * k_row);
    uint8_t* d_v = dalloc<uint8_t>((size_t) cells * H * v_row);
    float *d_kcur = dalloc<float>((size_t) H * D), *d_vcur = dalloc<float>((size_t) H * D);
    int32_t* d_step = dalloc<int32_t>(k::kStepCount);

    int append_bad = 0;
    for (int c = 0; c < cells; ++c) {
        ck(cudaMemcpy(d_kcur, &Krot[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "kcur");
        ck(cudaMemcpy(d_vcur, &Vrot[(size_t) c * H * D], (size_t) H * D * 4, cudaMemcpyHostToDevice), "vcur");
        int32_t step[k::kStepCount];
        k::qsa_step_fill(step, c, s);
        ck(cudaMemcpy(d_step, step, sizeof step, cudaMemcpyHostToDevice), "step");
        k::kv_append_k8v5_step(d_k, d_v, d_table, d_step, d_kcur, d_vcur, s, nullptr);
    }
    ck(cudaDeviceSynchronize(), "append sync");

    std::vector<uint8_t> hk((size_t) cells * H * k_row), hv((size_t) cells * H * v_row);
    ck(cudaMemcpy(hk.data(), d_k, hk.size(), cudaMemcpyDeviceToHost), "k");
    ck(cudaMemcpy(hv.data(), d_v, hv.size(), cudaMemcpyDeviceToHost), "v");
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h) {
            const long long row = ((long long) table[c / P] * H + h) * P + c % P;
            const auto* kb = reinterpret_cast<const k::block_q8_0_kv*>(hk.data() + (size_t) row * k_row);
            const auto* vb = reinterpret_cast<const k::block_q5_1_kv*>(hv.data() + (size_t) row * v_row);
            for (int b = 0; b < KB; ++b) {
                const k::block_q8_0_kv& r = rk[((size_t) c * H + h) * KB + b];
                if (kb[b].d != r.d || std::memcmp(kb[b].qs, r.qs, 32) != 0) ++append_bad;
                const k::block_q5_1_kv& g = rv[((size_t) c * H + h) * KB + b];
                if (vb[b].d != g.d || vb[b].m != g.m || std::memcmp(vb[b].qh, g.qh, 4) != 0 ||
                    std::memcmp(vb[b].qs, g.qs, 16) != 0) ++append_bad;
            }
        }
    std::printf("[1/4] step packers (rotated K/V): %s (%d bad of %d blocks x2)\n", append_bad == 0 ? "PASS" : "FAIL",
                append_bad, cells * H * KB);
    if (append_bad) g_fail = 1;

    // ---- the prompt batch packer over the same 64 cells at pos 0 (identity table)
    const int T = 64;
    uint8_t* d_kb = dalloc<uint8_t>((size_t) cells * H * k_row);
    uint8_t* d_vb = dalloc<uint8_t>((size_t) cells * H * v_row);
    int32_t* d_ident = dalloc<int32_t>((size_t) cells / P);
    {
        std::vector<int32_t> ident((size_t) cells / P);
        for (int i = 0; i < cells / P; ++i) ident[(size_t) i] = i;
        ck(cudaMemcpy(d_ident, ident.data(), ident.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    float* d_K = dalloc<float>((size_t) T * H * D);
    float* d_V = dalloc<float>((size_t) T * H * D);
    ck(cudaMemcpy(d_K, Krot.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice), "K prompt");
    ck(cudaMemcpy(d_V, Vrot.data(), (size_t) T * H * D * 4, cudaMemcpyHostToDevice), "V prompt");
    k::kv_append_k8v5(d_kb, d_vb, d_ident, 0, T, d_K, d_V, s, nullptr);
    ck(cudaDeviceSynchronize(), "prompt sync");
    int prompt_bad = 0;
    {
        std::vector<uint8_t> bk((size_t) cells * H * k_row), bv((size_t) cells * H * v_row);
        ck(cudaMemcpy(bk.data(), d_kb, bk.size(), cudaMemcpyDeviceToHost), "batch k");
        ck(cudaMemcpy(bv.data(), d_vb, bv.size(), cudaMemcpyDeviceToHost), "batch v");
        for (int c = 0; c < T; ++c)
            for (int h = 0; h < H; ++h) {
                const long long row = ((long long) (c / P) * H + h) * P + c % P;   // identity table
                const auto* kb = reinterpret_cast<const k::block_q8_0_kv*>(bk.data() + (size_t) row * k_row);
                const auto* vb = reinterpret_cast<const k::block_q5_1_kv*>(bv.data() + (size_t) row * v_row);
                for (int b = 0; b < KB; ++b) {
                    const k::block_q8_0_kv& r = rk[((size_t) c * H + h) * KB + b];
                    if (kb[b].d != r.d || std::memcmp(kb[b].qs, r.qs, 32) != 0) ++prompt_bad;
                    const k::block_q5_1_kv& g = rv[((size_t) c * H + h) * KB + b];
                    if (vb[b].d != g.d || vb[b].m != g.m || std::memcmp(vb[b].qh, g.qh, 4) != 0 ||
                        std::memcmp(vb[b].qs, g.qs, 16) != 0) ++prompt_bad;
                }
            }
    }
    std::printf("[2/4] prompt batch packer: %s (%d bad)\n", prompt_bad == 0 ? "PASS" : "FAIL", prompt_bad);
    if (prompt_bad) g_fail = 1;

    // ---- gather every cell (identity selection) and compare with the host dequantization
    std::vector<int32_t> ids(cells);
    for (int i = 0; i < cells; ++i) ids[i] = i;
    int32_t* d_ids = dalloc<int32_t>(cells);
    ck(cudaMemcpy(d_ids, ids.data(), cells * 4, cudaMemcpyHostToDevice), "ids");
    int32_t step[k::kStepCount];
    k::qsa_step_fill(step, cells - 1, s);
    step[k::kStepWidth] = cells;
    ck(cudaMemcpy(d_step, step, sizeof step, cudaMemcpyHostToDevice), "step2");
    uint16_t *d_ksc = dalloc<uint16_t>((size_t) cells * H * D), *d_vsc = dalloc<uint16_t>((size_t) cells * H * D);
    k::kv_gather_k8v5_step(d_k, d_v, d_table, d_ids, d_step, cells, s, d_ksc, d_vsc, nullptr);
    ck(cudaDeviceSynchronize(), "gather sync");
    std::vector<uint16_t> h_ksc((size_t) cells * H * D), h_vsc((size_t) cells * H * D);
    ck(cudaMemcpy(h_ksc.data(), d_ksc, h_ksc.size() * 2, cudaMemcpyDeviceToHost), "ksc");
    ck(cudaMemcpy(h_vsc.data(), d_vsc, h_vsc.size() * 2, cudaMemcpyDeviceToHost), "vsc");
    int gather_bad = 0;
    std::vector<float> Kdq((size_t) cells * H * D), Vdq((size_t) cells * H * D);
    for (int c = 0; c < cells; ++c)
        for (int h = 0; h < H; ++h)
            for (int d = 0; d < D; ++d) {
                const k::block_q8_0_kv& kb = rk[((size_t) c * H + h) * KB + d / 32];
                Kdq[((size_t) c * H + h) * D + d] = (float) kb.qs[d % 32] * k::f32_from_f16(kb.d);
                const k::block_q5_1_kv& vb = rv[((size_t) c * H + h) * KB + d / 32];
                const int e = d % 32;
                const int code = ((vb.qs[e % 16] >> (e < 16 ? 0 : 4)) & 15) | (int) ((vb.qh[e / 8] >> (e % 8)) & 1u) << 4;
                Vdq[((size_t) c * H + h) * D + d] = k::f32_from_f16(vb.d) * (float) code + k::f32_from_f16(vb.m);
                const float kref = k::f32_from_f16(k::f16_from_f32(Kdq[((size_t) c * H + h) * D + d]));
                if (k::f32_from_f16(h_ksc[((size_t) c * H + h) * D + d]) != kref) ++gather_bad;
                const float vref = k::f32_from_f16(k::f16_from_f32(Vdq[((size_t) c * H + h) * D + d]));
                if (k::f32_from_f16(h_vsc[((size_t) c * H + h) * D + d]) != vref) ++gather_bad;
            }
    std::printf("[3/4] gather: %s (%d bad of %zu)\n", gather_bad == 0 ? "PASS" : "FAIL", gather_bad, h_ksc.size());
    if (gather_bad) g_fail = 1;

    // ---- attention: mode 7 with the query rotated and the output rotated back
    std::vector<float> q((size_t) QH * D);
    for (auto& x : q) x = nd(rng);
    std::vector<float> qrot(q);
    for (int h = 0; h < QH; ++h) fwht256_host_reference(qrot.data() + (size_t) h * D);
    float* d_q = dalloc<float>(qrot.size());
    ck(cudaMemcpy(d_q, qrot.data(), qrot.size() * 4, cudaMemcpyHostToDevice), "q");
    k::QsaAttnPools pools;
    pools.k_q80 = d_k; pools.v_q51 = d_v; pools.page_table = d_table;
    float* d_scr = dalloc<float>(k::qsa_decode_attn_scratch_floats(cells, s) + 16);
    float* d_attn = dalloc<float>((size_t) QH * D);
    k::qsa_decode_attn_step(d_q, pools, d_ids, d_step, cells, s, d_scr, d_attn, nullptr);
    k::fwht256_inplace_cuda(d_attn, QH, nullptr);   // the engine's inverse rotation of the output
    ck(cudaDeviceSynchronize(), "attn sync");
    std::vector<float> h_attn((size_t) QH * D);
    ck(cudaMemcpy(h_attn.data(), d_attn, h_attn.size() * 4, cudaMemcpyDeviceToHost), "attn");

    // Vdq is in the rotated domain; un-rotate it for the host reference's output
    std::vector<float> Vdq_un(Vdq);
    for (int c = 0; c < cells * H; ++c) fwht256_host_reference(Vdq_un.data() + (size_t) c * D);
    auto host_attn = [&](const std::vector<float>& qa, const std::vector<float>& Keq,
                         const std::vector<float>& Veq, std::vector<float>& out) {
        out.assign((size_t) QH * D, 0.0f);
        for (int h = 0; h < QH; ++h) {
            const int kvh = h / PER;
            std::vector<float> sc(cells);
            float m = -1e30f;
            for (int c = 0; c < cells; ++c) {
                float dot = 0.0f;
                for (int t = 0; t < D; ++t) dot += qa[(size_t) h * D + t] * Keq[((size_t) c * H + kvh) * D + t];
                sc[c] = dot / std::sqrt((float) D);
                m = std::max(m, sc[c]);
            }
            float l = 0.0f;
            for (int c = 0; c < cells; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
            for (int c = 0; c < cells; ++c)
                for (int t = 0; t < D; ++t)
                    out[(size_t) h * D + t] += sc[c] / l * Veq[((size_t) c * H + kvh) * D + t];
        }
    };
    std::vector<float> ref_deq, ref_true;
    // the kernel's K is rotated: the reference pairs the rotated q with the rotated (dequantized) K
    host_attn(qrot, Kdq, Vdq_un, ref_deq);
    host_attn(q, K, V, ref_true);
    double max_deq = 0.0, max_true = 0.0;
    for (size_t i = 0; i < h_attn.size(); ++i) {
        max_deq = std::max(max_deq, (double) std::fabs(h_attn[i] - ref_deq[i]));
        max_true = std::max(max_true, (double) std::fabs(h_attn[i] - ref_true[i]));
    }
    const bool aok = max_deq < 5e-3;
    std::printf("[4a/4] mode-7 decode attention: %s (vs dequant ref %.2e; vs true fp32 %.2e)\n",
                aok ? "PASS" : "FAIL", max_deq, max_true);
    if (!aok) g_fail = 1;

    // ---- batched form with two queries and per-query widths (the verify window's exact call, record_qsa.cpp)
    {
        const int nq = 2;
        std::vector<float> q2((size_t) nq * QH * D);
        for (auto& x : q2) x = nd(rng);
        for (int i = 0; i < nq; ++i)
            for (int h = 0; h < QH; ++h) fwht256_host_reference(q2.data() + ((size_t) i * QH + h) * D);
        float* d_q2 = dalloc<float>(q2.size());
        ck(cudaMemcpy(d_q2, q2.data(), q2.size() * 4, cudaMemcpyHostToDevice), "q2");
        std::vector<int32_t> ids2((size_t) nq * cells);
        for (int i = 0; i < nq; ++i) for (int c = 0; c < cells; ++c) ids2[(size_t) i * cells + c] = c;
        int32_t* d_ids2 = dalloc<int32_t>((size_t) nq * cells);
        ck(cudaMemcpy(d_ids2, ids2.data(), ids2.size() * 4, cudaMemcpyHostToDevice), "ids2");
        int32_t* d_steps2 = dalloc<int32_t>(nq * k::kStepCount);
        for (int i = 0; i < nq; ++i) {
            int32_t st2[k::kStepCount];
            k::qsa_step_fill(st2, cells - 1 - i, s);
            st2[k::kStepWidth] = cells - i;
            ck(cudaMemcpy(d_steps2 + i * k::kStepCount, st2, sizeof st2, cudaMemcpyHostToDevice), "steps2");
        }
        float* d_scr2 = dalloc<float>(k::qsa_decode_attn_scratch_floats(cells, s) * nq + 64);
        float* d_at2 = dalloc<float>((size_t) nq * QH * D);
        k::qsa_decode_attn_batch(d_q2, pools, d_ids2, d_steps2, cells, s, d_scr2, d_at2, nq, nullptr);
        k::fwht256_inplace_cuda(d_at2, (int64_t) nq * QH, nullptr);
        ck(cudaDeviceSynchronize(), "attn2 sync");
        std::vector<float> h_at2((size_t) nq * QH * D);
        ck(cudaMemcpy(h_at2.data(), d_at2, h_at2.size() * 4, cudaMemcpyDeviceToHost), "at2");
        double max_b = 0.0;
        for (int i = 0; i < nq; ++i)
            for (int h = 0; h < QH; ++h) {
                const int w = cells - i;
                std::vector<float> sc(w);
                float m = -1e30f;
                for (int c = 0; c < w; ++c) {
                    float dot = 0.0f;
                    for (int t = 0; t < D; ++t)
                        dot += q2[((size_t) i * QH + h) * D + t] * Kdq[((size_t) c * H + h / PER) * D + t];
                    sc[c] = dot / std::sqrt((float) D);
                    m = std::max(m, sc[c]);
                }
                float l = 0.0f;
                for (int c = 0; c < w; ++c) { sc[c] = std::exp(sc[c] - m); l += sc[c]; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int c = 0; c < w; ++c) acc += sc[c] / l * Vdq_un[((size_t) c * H + h / PER) * D + d];
                    max_b = std::max(max_b, (double) std::fabs(h_at2[((size_t) i * QH + h) * D + d] - acc));
                }
            }
        const bool bok = max_b < 5e-3;
        std::printf("[4b/4] mode-7 BATCHED attention (verify's form): %s (vs dequant ref %.2e)\n",
                    bok ? "PASS" : "FAIL", max_b);
        if (!bok) g_fail = 1;
    }

    // ---- the tensor-core prompt path (KV_MODE 7), same reference
    {
        float* d_at3 = dalloc<float>((size_t) QH * D);
        if (!k::qsa_prompt_attn_batch(d_q, pools, d_ids, d_step, cells, s, d_at3, 1, nullptr)) {
            std::printf("[5/5] prompt tensor-core attention: FAIL (not launched)\n");
            g_fail = 1;
        } else {
            k::fwht256_inplace_cuda(d_at3, QH, nullptr);
            ck(cudaDeviceSynchronize(), "prompt attn sync");
            std::vector<float> h_at3((size_t) QH * D);
            ck(cudaMemcpy(h_at3.data(), d_at3, h_at3.size() * 4, cudaMemcpyDeviceToHost), "at3");
            // the prompt kernel stages V in fp16 tiles: compare with the same rounding applied to the reference
            std::vector<float> V16(Vdq_un);
            for (auto& x : V16) x = k::f32_from_f16(k::f16_from_f32(x));
            std::vector<float> ref16;
            host_attn(qrot, Kdq, V16, ref16);
            double mx = 0.0, scale = 1.0;
            for (size_t i = 0; i < h_at3.size(); ++i) {
                mx = std::max(mx, (double) std::fabs(h_at3[i] - ref16[i]));
                scale = std::max(scale, (double) std::fabs(ref16[i]));
            }
            // fp16 tiles bound the error relative to the output's scale, not absolutely (this test's large cells are 2e3)
            const bool pok = mx / scale < 5e-3;
            std::printf("[5/5] prompt tensor-core attention (mode 7): %s (vs dequant ref %.2e, relative %.2e)\n",
                        pok ? "PASS" : "FAIL", mx, mx / scale);
            if (!pok) g_fail = 1;
        }
    }

    std::printf(g_fail ? "kv_k8v5_parity: FAIL\n" : "kv_k8v5_parity: PASS\n");
    return g_fail;
}
