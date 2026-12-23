// src/models/mistral5/kernels/sdsa_shadow_parity.cpp - GPU parity tests for Mistral 5 BF16 shadow KV cache
// (--kv-sink + --kv-tail) across FP8 and INT8: short-context bit-exactness vs KvFmt::Bf16, mixed shadow+quantized
// CPU FP64 parity, multi-chunk prefill + kv_shadow_commit, 4-slot batched heterogeneous row_shadow/row_tail_valid,
// and tail_valid_from rewind stale-guard.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA ERROR (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16)), "cudaMalloc");
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return p;
}

template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    const size_t bytes = std::max<size_t>(n * sizeof(T), 16);
    ck(cudaMalloc(&p, bytes), "cudaMalloc zeros");
    ck(cudaMemset(p, 0, bytes), "cudaMemset");
    return p;
}

template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    if (n > 0) ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return h;
}

float host_e4m3(uint8_t c) {
    const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
    return (float) (s ? -v : v);
}

float host_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.f;
    std::memcpy(&f, &u, 4);
    return f;
}

float round_bf16_f32(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u = ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16;
    float out = 0.f;
    std::memcpy(&out, &u, 4);
    return out;
}

const char* fmt_name(KvFmt f) {
    return f == KvFmt::Fp8 ? "fp8" : f == KvFmt::Int8 ? "int8" : "bf16";
}

double kv_row_host(const uint8_t* qr, int part, int d, KvFmt fmt) {
    float scales[4];
    std::memcpy(scales, qr + 2 * kSdsaHeadDim, sizeof(scales));
    const double s = scales[part * 2 + (d >> 7)];
    const uint8_t code = qr[part * kSdsaHeadDim + d];
    return fmt == KvFmt::Fp8 ? (double) host_e4m3(code) * s : (double) (int8_t) code * s;
}

// Host FP64 reference matching attend_tiles_body<F, *, *, true> for mixed shadow + quantized keys.
std::vector<double> cpu_mixed_shadow_ref(const std::vector<float>& q, const std::vector<uint8_t>& quant_rows, int64_t cs,
                                         const std::vector<uint8_t>& sh_buf, int32_t sink_n, int32_t tail_n,
                                         int32_t tail_mask, int32_t tail_valid, const std::vector<int32_t>& qpos,
                                         const std::vector<int32_t>& sel, int R, int heads, int top_k, float scale,
                                         KvFmt fmt) {
    constexpr int D = kSdsaHeadDim;
    std::vector<double> oref((size_t) R * heads * D);
    for (int r = 0; r < R; ++r) {
        const int32_t qp = qpos[(size_t) r];
        std::vector<int32_t> keys;
        if (qp + 1 > top_k) keys.assign(sel.begin() + (size_t) r * top_k, sel.begin() + (size_t) (r + 1) * top_k);
        else {
            keys.resize((size_t) (qp + 1));
            std::iota(keys.begin(), keys.end(), 0);
        }
        auto is_shadow = [&](int32_t k) -> const uint8_t* {
            if (k < sink_n) return sh_buf.data() + (size_t) k * kShadowRowBytes;
            if (tail_n > 0 && k > qp - tail_n && k >= tail_valid)
                return sh_buf.data() + (size_t) (sink_n + (k & tail_mask)) * kShadowRowBytes;
            return nullptr;
        };
        auto read_val = [&](int32_t k, int part, int d) -> double {
            if (const uint8_t* sp = is_shadow(k)) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(sp) + part * D;
                return (double) host_bf16(bp[d]);
            }
            const uint8_t* qr = quant_rows.data() + (size_t) k * (size_t) cs;
            return kv_row_host(qr, part, d, fmt);
        };
        for (int h = 0; h < heads; ++h) {
            double qv[D];
            for (int d = 0; d < D; ++d) qv[d] = round_bf16_f32(q[((size_t) r * heads + h) * D + d]);
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                double dot = 0.0;
                for (int d = 0; d < D; ++d) dot += qv[d] * read_val(keys[j], 0, d);
                mx = std::max(mx, sc[j] = dot * scale);
            }
            double sum = 0.0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            double ov[D];
            for (int d = 0; d < D; ++d) {
                double a = 0.0;
                for (size_t j = 0; j < keys.size(); ++j) a += sc[j] * read_val(keys[j], 1, d);
                ov[d] = a / sum;
            }
            for (int d = 0; d < D; ++d) oref[((size_t) r * heads + h) * D + d] = ov[d];
        }
    }
    return oref;
}

std::vector<int32_t> make_mixed_sel(const std::vector<int32_t>& qpos, int top_k, int sink_n, int tail_n, unsigned seed) {
    std::mt19937 rng(seed);
    const int R = (int) qpos.size();
    std::vector<int32_t> sel((size_t) R * top_k, 0);
    for (int r = 0; r < R; ++r) {
        const int32_t n = qpos[(size_t) r] + 1;
        if (n <= top_k) continue;
        std::vector<int32_t> chosen;
        chosen.reserve((size_t) top_k);
        // Include sink keys, recent tail keys, and quantized middle keys in every row.
        const int take_sink = std::min(sink_n, std::min(64, top_k / 4));
        for (int i = 0; i < take_sink; ++i) chosen.push_back(i);
        const int32_t tail_lo = std::max<int32_t>(take_sink, qpos[(size_t) r] - std::max(tail_n, 1) + 1);
        const int take_tail = std::min<int>((int) (n - tail_lo), std::min(256, top_k / 4));
        for (int i = 0; i < take_tail; ++i) chosen.push_back(n - 1 - i);
        std::vector<int32_t> pool;
        for (int32_t k = take_sink; k < n - take_tail; ++k) pool.push_back(k);
        std::shuffle(pool.begin(), pool.end(), rng);
        const int need = top_k - (int) chosen.size();
        for (int i = 0; i < need && i < (int) pool.size(); ++i) chosen.push_back(pool[(size_t) i]);
        std::sort(chosen.begin(), chosen.end());
        std::copy(chosen.begin(), chosen.end(), sel.begin() + (size_t) r * top_k);
    }
    return sel;
}

// Scenario 1: Short context (n <= M + N) — FP8/INT8 + shadow bit-exact vs KvFmt::Bf16.
void test_short_ctx_exact(cudaStream_t st) {
    constexpr int kN = 512, kR = 8, kTop = 2048, kSink = 64, kTail = 512, kCap = 1024;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const auto h_kv = rnd((size_t) kN * 2 * kSdsaHeadDim, -2.5f, 2.5f, 2001);
    std::vector<int32_t> h_kpos(kN);
    std::iota(h_kpos.begin(), h_kpos.end(), 0);
    const std::vector<int32_t> h_qpos = {0, 31, 63, 64, 127, 255, 384, 511};

    float* d_kv = dev(h_kv);
    int32_t* d_kpos = dev(h_kpos);
    int32_t* d_qpos = dev(h_qpos);
    int32_t* d_tv = zeros<int32_t>(1);

    SdsaCache bf16{};
    bf16.fmt = KvFmt::Bf16;
    bf16.kv = zeros<uint8_t>((size_t) kN * kv_row_bytes(KvFmt::Bf16));
    kv_store(d_kv, d_kv + kSdsaHeadDim, 2 * kSdsaHeadDim, d_kpos, kN, bf16, st);

    for (int heads : {8, 16}) {
        const auto h_q = rnd((size_t) kR * heads * kSdsaHeadDim, -1.5f, 1.5f, 2100 + (unsigned) heads);
        float* d_q = dev(h_q);
        const size_t out_n = (size_t) kR * heads * kSdsaHeadDim;
        const size_t q8_bytes = (size_t) kR * heads * (kSdsaHeadDim / 32) * 36;
        void* d_scr = zeros<uint8_t>(attn_scratch_bytes(kR, heads, kTop, kN));
        float* d_bf_dec = zeros<float>(out_n);
        float* d_bf_row = zeros<float>(out_n);
        uint8_t* d_bf_q8 = zeros<uint8_t>(q8_bytes);
        sdsa_attend(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, nullptr, kR, heads, kTop, scale, bf16, kN, d_scr, d_bf_dec, st);
        sdsa_attend_q8_1(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, nullptr, kR, heads, kTop, scale, bf16, kN, d_scr, d_bf_q8, st);
        sdsa_attend_rows(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, nullptr, kR, heads, kTop, scale, bf16, d_bf_row, st);
        ck(cudaStreamSynchronize(st), "bf16 ref");
        const auto h_bf_dec = host(d_bf_dec, out_n);
        const auto h_bf_row = host(d_bf_row, out_n);
        const auto h_bf_q8 = host(d_bf_q8, q8_bytes);

        for (KvFmt f : {KvFmt::Fp8, KvFmt::Int8}) {
            SdsaCache c{};
            c.fmt = f;
            c.kv = zeros<uint8_t>((size_t) kN * kv_row_bytes(f));
            c.shadow.buf = zeros<uint8_t>((size_t) (kSink + kCap) * kShadowRowBytes);
            c.shadow.sink_n = kSink;
            c.shadow.tail_n = kTail;
            c.shadow.tail_mask = kCap - 1;
            c.shadow.tail_valid_dev = d_tv;
            kv_store(d_kv, d_kv + kSdsaHeadDim, 2 * kSdsaHeadDim, d_kpos, kN, c, st);

            float* d_dec = zeros<float>(out_n);
            float* d_row = zeros<float>(out_n);
            uint8_t* d_q8 = zeros<uint8_t>(q8_bytes);
            sdsa_attend(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, nullptr, kR, heads, kTop, scale, c, kN, d_scr, d_dec, st);
            sdsa_attend_q8_1(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, nullptr, kR, heads, kTop, scale, c, kN, d_scr, d_q8, st);
            sdsa_attend_rows(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, nullptr, kR, heads, kTop, scale, c, d_row, st);
            ck(cudaStreamSynchronize(st), "short ctx shadow");

            const auto h_dec = host(d_dec, out_n);
            const auto h_row = host(d_row, out_n);
            const auto h_q8 = host(d_q8, q8_bytes);

            char msg[160];
            const bool eq_dec = std::memcmp(h_dec.data(), h_bf_dec.data(), out_n * sizeof(float)) == 0;
            const bool eq_row = std::memcmp(h_row.data(), h_bf_row.data(), out_n * sizeof(float)) == 0;
            const bool eq_q8 = std::memcmp(h_q8.data(), h_bf_q8.data(), q8_bytes) == 0;
            std::snprintf(msg, sizeof(msg), "S1 short-ctx %s h=%d bit-exact vs Bf16 (dec=%d row=%d q8=%d)",
                          fmt_name(f), heads, (int) eq_dec, (int) eq_row, (int) eq_q8);
            expect(eq_dec && eq_row && eq_q8, msg);
            for (void* p : {(void*) c.kv, (void*) c.shadow.buf, (void*) d_dec, (void*) d_row, (void*) d_q8})
                cudaFree(p);
        }
        for (void* p : {(void*) d_q, (void*) d_scr, (void*) d_bf_dec, (void*) d_bf_row, (void*) d_bf_q8}) cudaFree(p);
    }
    for (void* p : {(void*) bf16.kv, (void*) d_kv, (void*) d_kpos, (void*) d_qpos, (void*) d_tv}) cudaFree(p);
}

// Scenario 2: Mixed shadow + quantized (n = 4096 > top_k = 2048), sink+tail, sink-only, tail-only, packed & strided.
void test_mixed_shadow_quant(cudaStream_t st) {
    constexpr int kN = 4096, kR = 6, kTop = 2048, kCap = 1024;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const auto h_kv = rnd((size_t) kN * 2 * kSdsaHeadDim, -3.0f, 3.0f, 3001);
    std::vector<int32_t> h_kpos(kN);
    std::iota(h_kpos.begin(), h_kpos.end(), 0);
    const std::vector<int32_t> h_qpos = {2200, 2600, 3100, 3500, 3900, 4095};
    const auto h_sel = make_mixed_sel(h_qpos, kTop, 64, 512, 3002);

    float* d_kv = dev(h_kv);
    int32_t* d_kpos = dev(h_kpos);
    int32_t* d_qpos = dev(h_qpos);
    int32_t* d_sel = dev(h_sel);

    struct Mode {
        int sink, tail;
        const char* tag;
    };
    const Mode modes[] = {{64, 512, "sink+tail"}, {64, 0, "sink-only"}, {0, 512, "tail-only"}};

    for (const Mode& md : modes) {
        const int cap = md.tail > 0 ? kCap : 0;
        const int32_t tv = md.tail > 0 ? kN - cap : 0;
        int32_t* d_tv = dev(std::vector<int32_t>{tv});
        for (KvFmt f : {KvFmt::Fp8, KvFmt::Int8}) {
            const int64_t cs = (md.sink > 0 && md.tail > 0 && f == KvFmt::Fp8) ? 720 : (int64_t) kv_row_bytes(f);
            SdsaCache c{};
            c.fmt = f;
            c.cs = cs == (int64_t) kv_row_bytes(f) ? 0 : cs;
            c.kv = zeros<uint8_t>((size_t) kN * (size_t) cs);
            c.shadow.buf = zeros<uint8_t>((size_t) (md.sink + cap) * kShadowRowBytes);
            c.shadow.sink_n = md.sink;
            c.shadow.tail_n = md.tail;
            c.shadow.tail_mask = cap > 0 ? cap - 1 : 0;
            c.shadow.tail_valid_dev = d_tv;
            // Populate sequentially in 1024-row blocks to mirror realistic ring wrap (tail holds [3072..4095]).
            for (int off = 0; off < kN; off += kCap) {
                kv_store(d_kv + (size_t) off * 2 * kSdsaHeadDim, d_kv + (size_t) off * 2 * kSdsaHeadDim + kSdsaHeadDim,
                         2 * kSdsaHeadDim, d_kpos + off, kCap, c, st);
            }
            ck(cudaStreamSynchronize(st), "mixed kv_store");
            const auto h_quant = host(c.kv, (size_t) kN * (size_t) cs);
            const auto h_sh = host(c.shadow.buf, (size_t) (md.sink + cap) * kShadowRowBytes);

            for (int heads : {8, 16}) {
                const auto h_q = rnd((size_t) kR * heads * kSdsaHeadDim, -1.5f, 1.5f, 3100 + (unsigned) heads + (unsigned) f * 17);
                float* d_q = dev(h_q);
                const size_t out_n = (size_t) kR * heads * kSdsaHeadDim;
                const size_t q8_bytes = (size_t) kR * heads * (kSdsaHeadDim / 32) * 36;
                void* d_scr = zeros<uint8_t>(attn_scratch_bytes(kR, heads, kTop, kN));
                float* d_dec = zeros<float>(out_n);
                float* d_row = zeros<float>(out_n);
                uint8_t* d_q8 = zeros<uint8_t>(q8_bytes);
                uint8_t* d_q8_ref = zeros<uint8_t>(q8_bytes);

                sdsa_attend(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, d_sel, kR, heads, kTop, scale, c, kN, d_scr, d_dec, st);
                sdsa_attend_q8_1(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, d_sel, kR, heads, kTop, scale, c, kN, d_scr, d_q8, st);
                sdsa_attend_rows(d_q, (int64_t) heads * kSdsaHeadDim, d_qpos, d_sel, kR, heads, kTop, scale, c, d_row, st);
                basalt::kernels::native_quantize_q8_1(d_dec, d_q8_ref, heads * kSdsaHeadDim, kR, st);
                ck(cudaStreamSynchronize(st), "mixed attend");

                const auto h_dec = host(d_dec, out_n);
                const auto h_row = host(d_row, out_n);
                const auto h_q8 = host(d_q8, q8_bytes);
                const auto h_q8_ref = host(d_q8_ref, q8_bytes);
                const auto ref = cpu_mixed_shadow_ref(h_q, h_quant, cs, h_sh, md.sink, md.tail, c.shadow.tail_mask, tv,
                                                      h_qpos, h_sel, kR, heads, kTop, scale, f);
                double max_dec = 0.0, max_row = 0.0;
                for (size_t i = 0; i < out_n; ++i) {
                    max_dec = std::max(max_dec, std::fabs((double) h_dec[i] - ref[i]));
                    max_row = std::max(max_row, std::fabs((double) h_row[i] - ref[i]));
                }
                const bool eq_q8 = std::memcmp(h_q8.data(), h_q8_ref.data(), q8_bytes) == 0;
                std::printf("S2 mixed %s %s h=%d cs=%lld: max_dec=%.3e max_row=%.3e q8_eq=%d\n", md.tag, fmt_name(f),
                            heads, (long long) cs, max_dec, max_row, (int) eq_q8);
                char msg[160];
                std::snprintf(msg, sizeof(msg), "S2 mixed %s %s h=%d parity", md.tag, fmt_name(f), heads);
                expect(max_dec < 6e-3 && max_row < 6e-3 && eq_q8, msg);
                for (void* p : {(void*) d_q, (void*) d_scr, (void*) d_dec, (void*) d_row, (void*) d_q8, (void*) d_q8_ref})
                    cudaFree(p);
            }
            cudaFree(c.kv);
            cudaFree(c.shadow.buf);
        }
        cudaFree(d_tv);
    }
    for (void* p : {(void*) d_kv, (void*) d_kpos, (void*) d_qpos, (void*) d_sel}) cudaFree(p);
}

// Scenario 3: Multi-chunk prefill (rows = 2048 > tail_cap = 1024) + chunk_bf16 + kv_shadow_commit bit-exact vs step-by-step.
void test_multichunk_commit(cudaStream_t st) {
    constexpr int kChunk = 2048, kTotal = 4096, kDec = 4, kAll = kTotal + kDec;
    constexpr int kHeads = 16, kTop = 2048, kSink = 64, kTail = 512, kCap = 1024;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const auto h_kv = rnd((size_t) kAll * 2 * kSdsaHeadDim, -2.0f, 2.0f, 4001);
    const auto h_q = rnd((size_t) kAll * kHeads * kSdsaHeadDim, -1.5f, 1.5f, 4002);
    std::vector<int32_t> h_pos(kAll);
    std::iota(h_pos.begin(), h_pos.end(), 0);
    const auto h_sel = make_mixed_sel(h_pos, kTop, kSink, kTail, 4003);

    // Representative probe positions covering sink edge, tail edge, ring wrap, cross-chunk boundary, and post-commit decode.
    const std::vector<int32_t> probes = {0,    63,   64,   511,  512,  1023, 1024, 1500, 2047,
                                         2048, 2049, 2100, 2558, 2559, 2560, 3071, 3072, 4095,
                                         4096, 4097, 4098, 4099};

    float* d_kv = dev(h_kv);
    float* d_q = dev(h_q);
    int32_t* d_pos = dev(h_pos);
    int32_t* d_sel = dev(h_sel);
    uint8_t* d_chunk = zeros<uint8_t>((size_t) kChunk * kShadowRowBytes);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(kDec, kHeads, kTop, kAll));

    for (KvFmt f : {KvFmt::Fp8, KvFmt::Int8}) {
        // Chunked path: Chunk 0 [0..2047], Chunk 1 [2048..4095], then decode [4096..4099].
        SdsaCache cc{};
        cc.fmt = f;
        cc.kv = zeros<uint8_t>((size_t) kAll * kv_row_bytes(f));
        cc.shadow.buf = zeros<uint8_t>((size_t) (kSink + kCap) * kShadowRowBytes);
        cc.shadow.sink_n = kSink;
        cc.shadow.tail_n = kTail;
        cc.shadow.tail_mask = kCap - 1;
        float* d_out_pf = zeros<float>((size_t) kTotal * kHeads * kSdsaHeadDim);
        float* d_out_dec = zeros<float>((size_t) kDec * kHeads * kSdsaHeadDim);

        for (int ch = 0; ch < 2; ++ch) {
            const int pos0 = ch * kChunk;
            SdsaCache sc = cc;
            sc.shadow.chunk = d_chunk;
            sc.shadow.chunk_pos0 = pos0;
            sc.shadow.tail_valid_dev = nullptr;
            sc.shadow.tail_valid = std::max(0, pos0 - kCap);
            kv_store(d_kv + (size_t) pos0 * 2 * kSdsaHeadDim, d_kv + (size_t) pos0 * 2 * kSdsaHeadDim + kSdsaHeadDim,
                     2 * kSdsaHeadDim, d_pos + pos0, kChunk, sc, st);
            sdsa_attend_rows(d_q + (size_t) pos0 * kHeads * kSdsaHeadDim, (int64_t) kHeads * kSdsaHeadDim, d_pos + pos0,
                             d_sel + (size_t) pos0 * kTop, kChunk, kHeads, kTop, scale, sc,
                             d_out_pf + (size_t) pos0 * kHeads * kSdsaHeadDim, st);
            kv_shadow_commit(sc, pos0, kChunk, st);
        }
        int32_t* d_tv_dec = dev(std::vector<int32_t>{kTotal - kCap});
        cc.shadow.tail_valid_dev = d_tv_dec;
        kv_store(d_kv + (size_t) kTotal * 2 * kSdsaHeadDim, d_kv + (size_t) kTotal * 2 * kSdsaHeadDim + kSdsaHeadDim,
                 2 * kSdsaHeadDim, d_pos + kTotal, kDec, cc, st);
        sdsa_attend(d_q + (size_t) kTotal * kHeads * kSdsaHeadDim, (int64_t) kHeads * kSdsaHeadDim, d_pos + kTotal,
                    d_sel + (size_t) kTotal * kTop, kDec, kHeads, kTop, scale, cc, kAll, d_scr, d_out_dec, st);
        ck(cudaStreamSynchronize(st), "S3 chunked");
        const auto h_pf = host(d_out_pf, (size_t) kTotal * kHeads * kSdsaHeadDim);
        const auto h_dec = host(d_out_dec, (size_t) kDec * kHeads * kSdsaHeadDim);

        // Reference path: incremental 1-row-at-a-time stores (no chunk_bf16!), probing exact same positions.
        SdsaCache rc{};
        rc.fmt = f;
        rc.kv = zeros<uint8_t>((size_t) kAll * kv_row_bytes(f));
        rc.shadow.buf = zeros<uint8_t>((size_t) (kSink + kCap) * kShadowRowBytes);
        rc.shadow.sink_n = kSink;
        rc.shadow.tail_n = kTail;
        rc.shadow.tail_mask = kCap - 1;
        float* d_probe_out = zeros<float>((size_t) kHeads * kSdsaHeadDim);
        size_t pi = 0;
        bool all_bit_eq = true;
        int prev = 0;
        while (pi < probes.size()) {
            const int target = probes[pi];
            // Store up to target in small batches <= 64 (never overflowing ring before probe).
            while (prev <= target) {
                const int step = std::min(64, target - prev + 1);
                kv_store(d_kv + (size_t) prev * 2 * kSdsaHeadDim, d_kv + (size_t) prev * 2 * kSdsaHeadDim + kSdsaHeadDim,
                         2 * kSdsaHeadDim, d_pos + prev, step, rc, st);
                prev += step;
            }
            rc.shadow.tail_valid_dev = nullptr;
            rc.shadow.tail_valid = std::max(0, prev - kCap);
            if (target < kTotal) {
                sdsa_attend_rows(d_q + (size_t) target * kHeads * kSdsaHeadDim, (int64_t) kHeads * kSdsaHeadDim,
                                 d_pos + target, d_sel + (size_t) target * kTop, 1, kHeads, kTop, scale, rc,
                                 d_probe_out, st);
                ck(cudaStreamSynchronize(st), "S3 probe pf");
                const auto h_p = host(d_probe_out, (size_t) kHeads * kSdsaHeadDim);
                const float* got = h_pf.data() + (size_t) target * kHeads * kSdsaHeadDim;
                if (std::memcmp(h_p.data(), got, (size_t) kHeads * kSdsaHeadDim * sizeof(float)) != 0) all_bit_eq = false;
            } else {
                sdsa_attend(d_q + (size_t) target * kHeads * kSdsaHeadDim, (int64_t) kHeads * kSdsaHeadDim,
                            d_pos + target, d_sel + (size_t) target * kTop, 1, kHeads, kTop, scale, rc, kAll, d_scr,
                            d_probe_out, st);
                ck(cudaStreamSynchronize(st), "S3 probe dec");
                const auto h_p = host(d_probe_out, (size_t) kHeads * kSdsaHeadDim);
                const float* got = h_dec.data() + (size_t) (target - kTotal) * kHeads * kSdsaHeadDim;
                if (std::memcmp(h_p.data(), got, (size_t) kHeads * kSdsaHeadDim * sizeof(float)) != 0) all_bit_eq = false;
            }
            ++pi;
        }
        char msg[128];
        std::snprintf(msg, sizeof(msg), "S3 multi-chunk + commit %s bit-exact vs step-by-step", fmt_name(f));
        expect(all_bit_eq, msg);

        for (void* p : {(void*) cc.kv, (void*) cc.shadow.buf, (void*) d_out_pf, (void*) d_out_dec, (void*) d_tv_dec,
                        (void*) rc.kv, (void*) rc.shadow.buf, (void*) d_probe_out})
            cudaFree(p);
    }
    for (void* p : {(void*) d_kv, (void*) d_q, (void*) d_pos, (void*) d_sel, (void*) d_chunk, (void*) d_scr}) cudaFree(p);
}

// Scenario 4: 4-slot batched heterogeneous row_shadow + row_tail_valid bit-exact vs solo per slot.
void test_batched_heterogeneous(cudaStream_t st) {
    constexpr int kSlots = 4, kHeads = 16, kTop = 2048, kSink = 64, kTail = 512, kCap = 1024;
    const int slot_n[kSlots] = {128, 1536, 2600, 3800};
    const int slot_tv[kSlots] = {0, 1000, 2400, 3500};
    const int slot_rows[kSlots] = {1, 2, 3, 4};
    const int total_rows = 1 + 2 + 3 + 4;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);

    for (KvFmt f : {KvFmt::Fp8, KvFmt::Int8}) {
        std::vector<SdsaCache> caches(kSlots);
        std::vector<int32_t*> d_tvs(kSlots, nullptr);
        std::vector<float> h_q_all;
        std::vector<int32_t> h_qpos_all, h_sel_all, h_rtv(total_rows, 0);
        std::vector<const uint8_t*> h_rkv(total_rows, nullptr), h_rsh(total_rows, nullptr);
        std::vector<float> h_solo_out((size_t) total_rows * kHeads * kSdsaHeadDim);
        const size_t q8_row_bytes = (size_t) kHeads * (kSdsaHeadDim / 32) * 36;
        std::vector<uint8_t> h_solo_q8((size_t) total_rows * q8_row_bytes);

        void* d_scr = zeros<uint8_t>(attn_scratch_bytes(total_rows, kHeads, kTop, 4096));
        int row0 = 0;
        for (int s = 0; s < kSlots; ++s) {
            const int n = slot_n[s];
            const auto h_kv = rnd((size_t) n * 2 * kSdsaHeadDim, -2.5f, 2.5f, 5000 + (unsigned) s * 31 + (unsigned) f);
            std::vector<int32_t> h_kpos((size_t) n);
            std::iota(h_kpos.begin(), h_kpos.end(), 0);
            float* d_kv = dev(h_kv);
            int32_t* d_kpos = dev(h_kpos);
            d_tvs[s] = dev(std::vector<int32_t>{slot_tv[s]});

            SdsaCache c{};
            c.fmt = f;
            c.kv = zeros<uint8_t>((size_t) n * kv_row_bytes(f));
            c.shadow.buf = zeros<uint8_t>((size_t) (kSink + kCap) * kShadowRowBytes);
            c.shadow.sink_n = kSink;
            c.shadow.tail_n = kTail;
            c.shadow.tail_mask = kCap - 1;
            c.shadow.tail_valid_dev = d_tvs[s];
            for (int off = 0; off < n; off += kCap) {
                const int m = std::min(kCap, n - off);
                kv_store(d_kv + (size_t) off * 2 * kSdsaHeadDim, d_kv + (size_t) off * 2 * kSdsaHeadDim + kSdsaHeadDim,
                         2 * kSdsaHeadDim, d_kpos + off, m, c, st);
            }
            caches[s] = c;

            const int nr = slot_rows[s];
            const auto h_q = rnd((size_t) nr * kHeads * kSdsaHeadDim, -1.5f, 1.5f, 5100 + (unsigned) s * 17);
            std::vector<int32_t> h_qp((size_t) nr);
            for (int r = 0; r < nr; ++r) h_qp[(size_t) r] = n - nr + r;
            const auto h_sl = make_mixed_sel(h_qp, kTop, kSink, kTail, 5200 + (unsigned) s);

            float* d_q = dev(h_q);
            int32_t* d_qp = dev(h_qp);
            int32_t* d_sl = dev(h_sl);
            float* d_so = zeros<float>((size_t) nr * kHeads * kSdsaHeadDim);
            uint8_t* d_sq = zeros<uint8_t>((size_t) nr * q8_row_bytes);
            sdsa_attend(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qp, d_sl, nr, kHeads, kTop, scale, c, n, d_scr, d_so, st);
            sdsa_attend_q8_1(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qp, d_sl, nr, kHeads, kTop, scale, c, n, d_scr, d_sq, st);
            ck(cudaStreamSynchronize(st), "S4 solo");
            const auto h_so = host(d_so, (size_t) nr * kHeads * kSdsaHeadDim);
            const auto h_sq = host(d_sq, (size_t) nr * q8_row_bytes);
            std::copy(h_so.begin(), h_so.end(), h_solo_out.begin() + (size_t) row0 * kHeads * kSdsaHeadDim);
            std::copy(h_sq.begin(), h_sq.end(), h_solo_q8.begin() + (size_t) row0 * q8_row_bytes);

            h_q_all.insert(h_q_all.end(), h_q.begin(), h_q.end());
            h_qpos_all.insert(h_qpos_all.end(), h_qp.begin(), h_qp.end());
            h_sel_all.insert(h_sel_all.end(), h_sl.begin(), h_sl.end());
            for (int r = 0; r < nr; ++r) {
                h_rkv[row0 + r] = c.kv;
                h_rsh[row0 + r] = c.shadow.buf;
                h_rtv[row0 + r] = slot_tv[s];
            }
            row0 += nr;
            for (void* p : {(void*) d_kv, (void*) d_kpos, (void*) d_q, (void*) d_qp, (void*) d_sl, (void*) d_so, (void*) d_sq})
                cudaFree(p);
        }

        // Batched launch with template cache (even with null kv/shadow.buf to test row table dispatch!).
        SdsaCache tmpl{};
        tmpl.fmt = f;
        tmpl.shadow.sink_n = kSink;
        tmpl.shadow.tail_n = kTail;
        tmpl.shadow.tail_mask = kCap - 1;
        float* d_q = dev(h_q_all);
        int32_t* d_qp = dev(h_qpos_all);
        int32_t* d_sl = dev(h_sel_all);
        const uint8_t** d_rkv = dev(h_rkv);
        const uint8_t** d_rsh = dev(h_rsh);
        int32_t* d_rtv = dev(h_rtv);
        float* d_bo = zeros<float>((size_t) total_rows * kHeads * kSdsaHeadDim);
        uint8_t* d_bq = zeros<uint8_t>((size_t) total_rows * q8_row_bytes);

        sdsa_attend(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qp, d_sl, total_rows, kHeads, kTop, scale, tmpl, 3800, d_scr,
                    d_bo, st, d_rkv, d_rsh, d_rtv);
        sdsa_attend_q8_1(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qp, d_sl, total_rows, kHeads, kTop, scale, tmpl, 3800,
                         d_scr, d_bq, st, d_rkv, d_rsh, d_rtv);
        ck(cudaStreamSynchronize(st), "S4 batched");
        const auto h_bo = host(d_bo, (size_t) total_rows * kHeads * kSdsaHeadDim);
        const auto h_bq = host(d_bq, (size_t) total_rows * q8_row_bytes);
        const bool eq_fp = std::memcmp(h_bo.data(), h_solo_out.data(), h_bo.size() * sizeof(float)) == 0;
        const bool eq_q8 = std::memcmp(h_bq.data(), h_solo_q8.data(), h_bq.size()) == 0;
        char msg[160];
        std::snprintf(msg, sizeof(msg), "S4 4-slot batched %s bit-exact vs solo (fp32=%d q8=%d)", fmt_name(f),
                      (int) eq_fp, (int) eq_q8);
        expect(eq_fp && eq_q8, msg);

        for (int s = 0; s < kSlots; ++s) {
            cudaFree(caches[s].kv);
            cudaFree(caches[s].shadow.buf);
            cudaFree(d_tvs[s]);
        }
        for (void* p : {(void*) d_scr, (void*) d_q, (void*) d_qp, (void*) d_sl, (void*) d_rkv, (void*) d_rsh,
                        (void*) d_rtv, (void*) d_bo, (void*) d_bq})
            cudaFree(p);
    }
}

// Scenario 5: tail_valid_from rewind stale-guard — ensures overwritten ring slots fall back to quantized cache.
void test_rewind_stale_guard(cudaStream_t st) {
    constexpr int kN = 2048, kHeads = 16, kTop = 2048, kSink = 32, kTail = 512, kCap = 1024, kRewind = 800;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    // Make positions [1024..2047] wildly distinct in magnitude from [0..1023] so any stale read is unmistakable!
    auto h_kv = rnd((size_t) kN * 2 * kSdsaHeadDim, -1.0f, 1.0f, 6001);
    for (int p = 1024; p < kN; ++p)
        for (int d = 0; d < 2 * kSdsaHeadDim; ++d) h_kv[(size_t) p * 2 * kSdsaHeadDim + d] = 15.0f;
    // Fresh token rewritten at kRewind = 800 after rewind.
    const auto h_fresh = rnd(2 * kSdsaHeadDim, -2.0f, 2.0f, 6002);
    const auto h_q = rnd((size_t) kHeads * kSdsaHeadDim, -1.5f, 1.5f, 6003);
    std::vector<int32_t> h_kpos(kN);
    std::iota(h_kpos.begin(), h_kpos.end(), 0);

    float* d_kv = dev(h_kv);
    float* d_fresh = dev(h_fresh);
    float* d_q = dev(h_q);
    int32_t* d_kpos = dev(h_kpos);
    int32_t* d_qpos = dev(std::vector<int32_t>{kRewind});
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(1, kHeads, kTop, kRewind + 1));

    for (KvFmt f : {KvFmt::Fp8, KvFmt::Int8}) {
        int32_t* d_tv = dev(std::vector<int32_t>{kRewind});
        int32_t* d_tv_zero = zeros<int32_t>(1);
        SdsaCache c{};
        c.fmt = f;
        c.kv = zeros<uint8_t>((size_t) kN * kv_row_bytes(f));
        c.shadow.buf = zeros<uint8_t>((size_t) (kSink + kCap) * kShadowRowBytes);
        c.shadow.sink_n = kSink;
        c.shadow.tail_n = kTail;
        c.shadow.tail_mask = kCap - 1;
        c.shadow.tail_valid_dev = d_tv;

        // Write [0..1023] then [1024..2047] (tail ring now holds 15.0f from [1024..2047]).
        kv_store(d_kv, d_kv + kSdsaHeadDim, 2 * kSdsaHeadDim, d_kpos, kCap, c, st);
        kv_store(d_kv + (size_t) kCap * 2 * kSdsaHeadDim, d_kv + (size_t) kCap * 2 * kSdsaHeadDim + kSdsaHeadDim,
                 2 * kSdsaHeadDim, d_kpos + kCap, kCap, c, st);
        // Deep rewind to pos = kRewind = 800: write fresh token at 800, set d_tail_valid = 800.
        kv_store(d_fresh, d_fresh + kSdsaHeadDim, 2 * kSdsaHeadDim, d_qpos, 1, c, st);
        ck(cudaStreamSynchronize(st), "S5 store");

        const auto h_quant = host(c.kv, (size_t) (kRewind + 1) * kv_row_bytes(f));
        const auto h_sh = host(c.shadow.buf, (size_t) (kSink + kCap) * kShadowRowBytes);
        const auto ref = cpu_mixed_shadow_ref(h_q, h_quant, (int64_t) kv_row_bytes(f), h_sh, kSink, kTail, kCap - 1,
                                              kRewind, {kRewind}, {}, 1, kHeads, kTop, scale, f);

        float* d_out = zeros<float>((size_t) kHeads * kSdsaHeadDim);
        float* d_out_row = zeros<float>((size_t) kHeads * kSdsaHeadDim);
        float* d_out_bad = zeros<float>((size_t) kHeads * kSdsaHeadDim);
        sdsa_attend(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qpos, nullptr, 1, kHeads, kTop, scale, c, kRewind + 1, d_scr,
                    d_out, st);
        sdsa_attend_rows(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qpos, nullptr, 1, kHeads, kTop, scale, c, d_out_row, st);
        // Control: verify ignoring tail_valid (d_tv_zero = 0) would read stale 15.0f and fail!
        SdsaCache c_bad = c;
        c_bad.shadow.tail_valid_dev = d_tv_zero;
        sdsa_attend(d_q, (int64_t) kHeads * kSdsaHeadDim, d_qpos, nullptr, 1, kHeads, kTop, scale, c_bad, kRewind + 1,
                    d_scr, d_out_bad, st);
        ck(cudaStreamSynchronize(st), "S5 attend");

        const auto h_out = host(d_out, (size_t) kHeads * kSdsaHeadDim);
        const auto h_row = host(d_out_row, (size_t) kHeads * kSdsaHeadDim);
        const auto h_bad = host(d_out_bad, (size_t) kHeads * kSdsaHeadDim);
        double max_dec = 0.0, max_row = 0.0, max_bad = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_dec = std::max(max_dec, std::fabs((double) h_out[i] - ref[i]));
            max_row = std::max(max_row, std::fabs((double) h_row[i] - ref[i]));
            max_bad = std::max(max_bad, std::fabs((double) h_bad[i] - ref[i]));
        }
        std::printf("S5 rewind stale-guard %s: max_dec=%.3e max_row=%.3e (unguarded=%.3e)\n", fmt_name(f), max_dec,
                    max_row, max_bad);
        char msg[128];
        std::snprintf(msg, sizeof(msg), "S5 rewind stale-guard %s", fmt_name(f));
        expect(max_dec < 5e-3 && max_row < 5e-3 && max_bad > 1.0, msg);

        for (void* p : {(void*) c.kv, (void*) c.shadow.buf, (void*) d_tv, (void*) d_tv_zero, (void*) d_out,
                        (void*) d_out_row, (void*) d_out_bad})
            cudaFree(p);
    }
    for (void* p : {(void*) d_kv, (void*) d_fresh, (void*) d_q, (void*) d_kpos, (void*) d_qpos, (void*) d_scr})
        cudaFree(p);
}

}  // namespace

int main() {
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    test_short_ctx_exact(st);
    test_mixed_shadow_quant(st);
    test_multichunk_commit(st);
    test_batched_heterogeneous(st);
    test_rewind_stale_guard(st);
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    if (g_fail > 0) {
        std::printf("mistral5_sdsa_shadow_parity: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("mistral5_sdsa_shadow_parity: all passed\n");
    return 0;
}
