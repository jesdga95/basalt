// tests/kernels/kv_decode_join_parity.cpp - the int8 K/V cache's JOINED path: the prompt writes its cells
// (attn_qk_prepare) and the decode reads them (gqa_decode_attn), and the decode's output must match a
// double reference computed from the very K and V the prompt was given.
//
// WHY this is separate from the other two tests:
//   - head_nvfp4_parity covers the LM head (exact).
//   - kv_int8_parity covers the int8 cache's CONTENTS (the write against the fp16 cache's) - exact.
//   - Neither covers the DECODE reading those cells.  The decode's read is the only place the prompt's
//     cells are consumed, and it is the one step with its own indexing (row = ce * n_kv + kvh, the scale
//     at row * (HD/64)) and its own kernel.
//
// The prompt's forward pass is proven causal and bit-exact, and the head is exact, so if the 122B's
// logits are pathological then the one unproven link is what the decode reads.  This test proves it.
//
// The shape is the 122B's: 32 query heads over 2 KV heads (a group of 16), head_dim 256, and the row
// counts that cross the 16-row boundary (16 prefill rows = 17 tokens, 17 rows = 18 tokens).
//
// The reference: the decode attends over the cells the prompt wrote.  The prompt's K is RMS-normed and
// rotated, so the reference reads the K and V back out of the CACHE (the codes and their scales) - the
// same values the decode sees - and computes the attention in double precision.  That isolates the
// decode's reading and its softmax from the prompt's writing, which kv_int8_parity already proves.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"

namespace kq = basalt::kernels;

namespace {

int fails = 0;

float halff(uint16_t h) {  // a REAL fp16 (IEEE binary16) -> float
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (h >> 10) & 0x1f;
    const uint32_t m = h & 0x3ff;
    uint32_t u;
    if (e == 0) {                       // subnormal or zero
        if (m == 0) u = s;
        else {
            float f = (float) m * 5.9604645e-8f;   // m * 2^-24
            uint32_t bits;
            std::memcpy(&bits, &f, 4);
            u = s | (bits & 0x7fffffffu);
        }
    } else if (e == 31) {               // inf or nan
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void joined(int NH, int NKV, int HD, int T, const char* tag) {
    const int64_t cells = 1024;
    const int n_kv = NKV;
    // the prompt's K and V: [T][n_kv][hd]
    std::vector<float> k((size_t) T * n_kv * HD), v((size_t) T * n_kv * HD);
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& x : k) x = nd(rng);
    for (float& x : v) x = nd(rng);
    // the decode's query: one row, [n_head][hd].  The decode expects the query already RMS-normalized
    // (the model passes attn_qk_prepare's qo, which is normalized and rotated), so the harness
    // normalizes it the same way: q / rms(q) over the head's dims.
    std::vector<float> q((size_t) NH * HD);
    for (float& x : q) x = nd(rng);
    for (int h = 0; h < NH; ++h) {
        double ss = 0;
        for (int d = 0; d < HD; ++d) ss += (double) q[(size_t) h * HD + d] * (double) q[(size_t) h * HD + d];
        const float inv = 1.0f / std::sqrt((float) (ss / (double) HD) + 1e-5f);
        for (int d = 0; d < HD; ++d) q[(size_t) h * HD + d] *= inv;
    }

    float* d_k = up(k);
    float* d_v = up(v);
    float* d_q = up(q);
    std::vector<int32_t> pos((size_t) T * 3);
    for (int t = 0; t < T; ++t) {
        pos[(size_t) t * 3 + 0] = t;
        pos[(size_t) t * 3 + 1] = t;
        pos[(size_t) t * 3 + 2] = t;
    }
    int32_t* d_pos = up(pos);
    std::vector<float> knorm(HD, 1.0f);
    float* d_knorm = up(knorm);

    kq::RopeSpec rope{};
    rope.theta = 10000.0f;
    rope.rot = 64;  // the model's rotary width (the tables hold 64 entries)
    for (int i = 0; i < rope.rot / 2; ++i) rope.axis[i] = 0;
    rope.scaling.type = kq::RopeScalingType::None;
    rope.scaling.freq_base = 10000.0;
    rope.scaling.factor = 1.0;
    rope.scaling.attn_factor = 1.0;

    // the int8 cache: codes [cell][n_kv][hd], scales [cell][n_kv][hd/64]
    kq::KvInt8 q8{};
    const size_t code_bytes = (size_t) cells * n_kv * HD;
    const size_t scale_bytes = (size_t) cells * n_kv * (HD / 64);
    cudaMalloc(&q8.k, code_bytes);
    cudaMalloc(&q8.v, code_bytes);
    cudaMalloc(&q8.ks, scale_bytes * sizeof(uint16_t));
    cudaMalloc(&q8.vs, scale_bytes * sizeof(uint16_t));
    cudaMemset(q8.k, 0, code_bytes);
    cudaMemset(q8.v, 0, code_bytes);
    cudaMemset(q8.ks, 0, scale_bytes * sizeof(uint16_t));
    cudaMemset(q8.vs, 0, scale_bytes * sizeof(uint16_t));

    // the prompt writes its rows into the cells 0..T-1
    kq::attn_qk_prepare(nullptr, d_k, d_v, nullptr, d_knorm, 1e-5f, rope, d_pos, T, 0, n_kv, nullptr, nullptr,
                        nullptr, 0, nullptr, HD, false, 0, nullptr, q8);

    // the decode: one row at position T-1... the decode's row sits AFTER the prompt's rows, so it reads
    // the cells 0..T-1 (the prompt's) and its own cell is not written here (the test is the read).
    const int64_t pos0 = T - 1;
    float* d_out = nullptr;
    cudaMalloc(&d_out, (size_t) NH * HD * sizeof(float));
    float* d_scr = nullptr;
    const size_t scr = kq::gqa_decode_scratch_floats(T, 1, NH, HD);
    cudaMalloc(&d_scr, scr * sizeof(float));
    kq::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, pos0, 1, d_scr, T, d_out, nullptr, nullptr, q8);

    const auto out = down(d_out, (size_t) NH * HD);
    const auto codes = down((const int8_t*) q8.k, code_bytes);
    const auto vcodes = down((const int8_t*) q8.v, code_bytes);
    const auto scales = down((const uint16_t*) q8.ks, scale_bytes);
    const auto vscales = down((const uint16_t*) q8.vs, scale_bytes);

    // The reference: the decode's row attends over the cells the prompt wrote.  The K and V come out of
    // the CACHE (the codes and their scales), so the reference shares the decode's inputs exactly.
    double worst = 0;
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / (NH / NKV);
        std::vector<double> sc(T);
        double best = -1e30;
        for (int c = 0; c < T; ++c) {
            double dot = 0;
            for (int d = 0; d < HD; ++d) {
                const size_t ci = ((size_t) c * n_kv + kvh) * HD + d;
                const double sc_v = (double) halff(scales[((size_t) c * n_kv + kvh) * (HD / 64) + d / 64]);
                dot += (double) q[(size_t) h * HD + d] * (double) codes[ci] * sc_v;
            }
            sc[(size_t) c] = dot / std::sqrt((double) HD);
            best = std::max(best, sc[(size_t) c]);
        }
        double sum = 0;
        for (double s : sc) sum += std::exp(s - best);
        for (int d = 0; d < HD; ++d) {
            double acc = 0;
            for (int c = 0; c < T; ++c) {
                const size_t vi = ((size_t) c * n_kv + kvh) * HD + d;
                const double vs = (double) halff(vscales[((size_t) c * n_kv + kvh) * (HD / 64) + d / 64]);
                acc += std::exp(sc[(size_t) c] - best) / sum * (double) vcodes[vi] * vs;
            }
            worst = std::max(worst, std::fabs(acc - (double) out[(size_t) h * HD + d]));
        }
    }
    // the values are int8-quantized, so the reference's own precision is the int8 step: the output is a
    // weighted mean of the V codes, so compare against the mean's own scale.
    // the output is a weighted mean of the V codes, so its precision is the mean V step
    double vstep = 0;
    for (int c = 0; c < T; ++c)
        for (int h = 0; h < n_kv; ++h)
            for (int d = 0; d < HD; ++d) {
                const double vs = (double) halff(vscales[((size_t) c * n_kv + h) * (HD / 64) + d / 64]);
                vstep = std::max(vstep, vs);
            }
    if (T == 17 && NH == 32) {
        std::printf("    the raw probe: the V scale's bits 0x%04x, the K scale's bits 0x%04x\n",
                    (unsigned) vscales[0], (unsigned) scales[0]);
        for (int d = 0; d < 4; ++d) {
            const size_t ci = (size_t) 0 * 2 * 256 + d;
            std::printf("      d=%d  the V code %4d  the V value %12.6f\n", d, (int) vcodes[ci],
                        (double) vcodes[ci] * (double) halff(vscales[0]));
        }
        std::printf("      the decode's output[0..3]: %.6f %.6f %.6f %.6f\n", (double) out[0], (double) out[1],
                    (double) out[2], (double) out[3]);
    }
    const double in_steps = vstep > 0 ? worst / vstep : 0;
    const bool ok = in_steps < 2.0;
    std::printf("  %-32s T=%2d cells: the decode's max |err| %.4g  (the V step %.4g -> %.2f steps)  %s\n", tag, T,
                worst, vstep, in_steps, ok ? "ok" : "FAIL");
    if (!ok) ++fails;

    cudaFree(d_k);
    cudaFree(d_v);
    cudaFree(d_q);
    cudaFree(d_pos);
    cudaFree(d_knorm);
    cudaFree(d_out);
    cudaFree(d_scr);
    cudaFree(q8.k);
    cudaFree(q8.v);
    cudaFree(q8.ks);
    cudaFree(q8.vs);
}

}  // namespace

int main() {
    std::printf("=== the int8 K/V cache, joined: the prompt writes it, the decode reads it ===\n");
    for (int T : {8, 15, 16, 17, 18, 24, 32}) joined(32, 2, 256, T, "122B: 32 q heads / 2 kv, hd 256");
    for (int T : {16, 17, 18}) joined(16, 2, 256, T, "35B: 16 q heads / 2 kv, hd 256");
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
