// src/models/inkling2/kernels/prompt_parity_attention.cpp - the prompt parity test's attention checks: the prompt
// attention over a window ring with a staged chunk and over the full cache in each KV format, and the chunk's
// staging into the ring.
#include "prompt_parity_common.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/inkling2/prompt_kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>


using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;

namespace {

double h2d(uint16_t h) {
    __half_raw r;
    r.x = h;
    return (double) __half2float(__half(r));
}
uint16_t f2h(float f) { return __half_raw(__float2half(f)).x; }
uint8_t f2e4(float f) {
    const __nv_fp8_e4m3 q(f);
    return *reinterpret_cast<const uint8_t*>(&q);
}
double e42d(uint8_t c) {
    __nv_fp8_e4m3 q;
    *reinterpret_cast<uint8_t*>(&q) = c;
    return (double) (float) q;
}

// ---- attention -----------------------------------------------------------------------------------------------------------

// The cache formats: fp16, E4M3 codes (fp8), INT8 codes with an fp16 scale per 64 channels (int8), NVFP4 E2M1 codes with
// an E4M3 scale per 16 channels (nvfp4).
enum Kv { kF16, kE4M3, kI8, kNvfp4 };
size_t kv_bytes(Kv kv) { return (size_t) kv_cache_row_bytes(kv == kE4M3, kv == kI8, kv == kNvfp4); }
const char* kv_name(Kv kv) { return kv == kE4M3 ? "e4m3" : kv == kI8 ? "int8" : kv == kNvfp4 ? "nvfp4" : "fp16"; }
uint32_t e2m1_code(double v) {
    const double a = std::fabs(v);
    uint32_t m;
    if (a <= 0.25) m = 0;
    else if (a < 0.75) m = 1;
    else if (a <= 1.25) m = 2;
    else if (a < 1.75) m = 3;
    else if (a <= 2.5) m = 4;
    else if (a < 3.5) m = 5;
    else if (a <= 5.0) m = 6;
    else m = 7;
    return m | (std::signbit(v) ? 8u : 0u);
}
double e2m1_value(uint32_t c) {
    static const double mag[8] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
    return (c & 8u) ? -mag[c & 7u] : mag[c & 7u];
}
// One head row of kHeadDim values `x` written in format kv to `row` (kv_bytes(kv) bytes); `got` takes the values the row
// holds. INT8: each 64 channels' scale the fp16 rounding of their max |x| / 127, codes x / scale rounded to nearest even.
void put_row(Kv kv, const float* x, uint8_t* row, double* got) {
    if (kv == kNvfp4) {
        for (int grp = 0; grp < 8; ++grp) {
            float m = 0.f;
            for (int d = grp * 16; d < grp * 16 + 16; ++d) m = std::max(m, std::fabs(x[d]));
            const uint32_t sb = (uint32_t) __nv_cvt_float_to_fp8(std::max(m, 6.0f * 0.001953125f) / 6.0f, __NV_SATFINITE, __NV_E4M3);
            row[kHeadDim / 2 + grp] = (uint8_t) sb;
            const double s = e42d((uint8_t) sb);
            for (int d = grp * 16; d < grp * 16 + 16; ++d) {
                const double scaled = std::min(std::max((double) x[d] / s, -6.0), 6.0);
                const uint32_t q = e2m1_code(scaled);
                if (d % 2 == 0) row[d / 2] = (uint8_t) ((row[d / 2] & 0xf0) | q);
                else row[d / 2] = (uint8_t) ((q << 4) | (row[d / 2] & 0x0f));
                got[d] = e2m1_value(q) * s;
            }
        }
        return;
    }
    if (kv == kI8) {
        for (int grp = 0; grp < 2; ++grp) {
            float m = 0.f;
            for (int d = grp * 64; d < grp * 64 + 64; ++d) m = std::max(m, std::fabs(x[d]));
            const uint16_t sh = f2h(m / 127.f);
            const float sc = (float) h2d(sh);
            std::memcpy(row + kHeadDim + 2 * grp, &sh, 2);
            for (int d = grp * 64; d < grp * 64 + 64; ++d) {
                const int q = sc > 0.f ? std::clamp((int) std::nearbyint(x[d] / sc), -127, 127) : 0;
                row[d] = (uint8_t) (int8_t) q;
                got[d] = (double) q * sc;
            }
        }
    } else {
        for (int d = 0; d < kHeadDim; ++d) {
            if (kv == kE4M3) {
                row[d] = f2e4(x[d]);
                got[d] = e42d(row[d]);
            } else {
                const uint16_t h = f2h(x[d]);
                std::memcpy(row + 2 * d, &h, 2);
                got[d] = h2d(h);
            }
        }
    }
}

// A cache of `cap` cells ([cell][kKvHeads] rows) holding positions [lo, hi) in cell p % cap: a row per (head, position),
// the same at every place a position is stored, in format kv.
struct KeyBank {
    Kv kv = kF16;
    std::vector<uint8_t> k, v;   // [kKvHeads][positions] rows for positions [0, hi)
    std::vector<double> kd, vd;  // the values they hold, [kKvHeads][positions][kHeadDim]
    int64_t hi = 0;
    void make(Kv f, int64_t n) {
        kv = f;
        hi = n;
        const size_t rows = (size_t) kKvHeads * n;
        k.assign(rows * kv_bytes(kv), 0);
        v.assign(rows * kv_bytes(kv), 0);
        kd.resize(rows * kHeadDim);
        vd.resize(rows * kHeadDim);
        for (size_t i = 0; i < rows; ++i) {
            const std::vector<float> kf = randn(kHeadDim, 0.6f), vf = randn(kHeadDim, 1.0f);
            put_row(kv, kf.data(), &k[i * kv_bytes(kv)], &kd[i * kHeadDim]);
            put_row(kv, vf.data(), &v[i * kv_bytes(kv)], &vd[i * kHeadDim]);
        }
    }
    double key(int h, int64_t p, int d) const { return kd[((size_t) h * hi + p) * kHeadDim + d]; }
    double val(int h, int64_t p, int d) const { return vd[((size_t) h * hi + p) * kHeadDim + d]; }
    // the cache bytes of positions [lo, hi2) at p % cap
    std::vector<uint8_t> cache(bool keys, int64_t cap, int64_t lo, int64_t hi2) const {
        const size_t rb = kv_bytes(kv);
        std::vector<uint8_t> out((size_t) kKvHeads * cap * rb, 0);
        const std::vector<uint8_t>& src = keys ? k : v;
        for (int h = 0; h < kKvHeads; ++h)
            for (int64_t p = lo; p < hi2; ++p)
                std::memcpy(&out[((size_t) (p % cap) * kKvHeads + h) * rb], &src[((size_t) h * hi + p) * rb], rb);
        return out;
    }
};

}  // namespace

namespace inkling2_prompt_parity_detail {

void test_attention_prompt() {
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4})
        for (const bool window : {true, false}) {
            const int R = 300;
            const int64_t pos0 = window ? 2500 : 3000;
            KeyBank kb;
            kb.make(kv, pos0 + R);
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            // the window layer: a ring of the window and 64 cells holding the keys before the chunk (and the chunk's first 37,
            // for the second call below), the chunk's own staged at p % 512; the full layer: one cache of every position
            const int64_t ring_cap = kExtent + 64, stage_cap = 512, full_cap = 4096;
            std::vector<uint8_t> kc, vc, ks, vs;
            if (window) {
                kc = kb.cache(true, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                vc = kb.cache(false, ring_cap, std::max<int64_t>(0, pos0 + 37 - ring_cap), pos0 + 37);
                ks = kb.cache(true, stage_cap, pos0, pos0 + R);
                vs = kb.cache(false, stage_cap, pos0, pos0 + R);
            } else {
                kc = kb.cache(true, full_cap, 0, pos0 + R);
                vc = kb.cache(false, full_cap, 0, pos0 + R);
            }
            uint8_t *dkc = dev(kc), *dvc = dev(vc), *dks = window ? dev(ks) : dkc, *dvs = window ? dev(vs) : dvc;
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = dkc;
            a.v_cache = dvc;
            a.cap = window ? ring_cap : full_cap;
            a.k_chunk = dks;
            a.v_chunk = dvs;
            a.chunk_cap = window ? stage_cap : full_cap;
            a.fp8 = kv == kE4M3;
            a.int8 = kv == kI8;
            a.nvfp4 = kv == kNvfp4;
            a.window = window ? kExtent : 0;
            attention_prompt(a, R, out, S);
            const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
            // the CPU reference on every 7th row
            std::vector<float> gsub;
            std::vector<double> ref;
            for (int r = 0; r < R; r += 7)
                for (int h = 0; h < kHeads; ++h) {
                    const int g = h / 3;
                    const int64_t p = pos0 + r, lo = window ? std::max<int64_t>(0, p - kExtent + 1) : 0;
                    std::vector<double> sc;
                    double m = sink[(size_t) r * kHeads + h];
                    for (int64_t key = lo; key <= p; ++key) {
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kb.key(g, key, i);
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        m = std::max(m, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                    for (double& s : sc) den += (s = std::exp(s - m));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = lo; key <= p; ++key) acc += sc[(size_t) (key - lo)] * kb.val(g, key, i);
                        ref.push_back(acc / den);
                        gsub.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
            char name[96];
            std::snprintf(name, sizeof name, "attention_prompt %s %s vs CPU", window ? "window" : "full", kv_name(kv));
            report(name, gsub, ref, 4e-3);
            {   // the output's hash: a change meant to keep the bits keeps it
                uint64_t h = 1469598103934665603ull;
                const uint8_t* b = reinterpret_cast<const uint8_t*>(got.data());
                for (size_t i = 0; i < got.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
                std::printf("  output hash %016llx\n", (unsigned long long) h);
            }
            // the decode kernel on the same rows, over one cache that holds every position
            {
                const int64_t cap = window ? kExtent + R + 8 : full_cap;
                std::vector<uint8_t> dk = kb.cache(true, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                std::vector<uint8_t> dv = kb.cache(false, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                uint8_t *ddk = dev(dk), *ddv = dev(dv);
                std::vector<int32_t> pos(R);
                for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
                int32_t* dpos = dev(pos);
                AttnArgs d;
                d.q = dq;
                d.r = drs;
                d.sink = dsink;
                d.rel_table = dt;
                d.pos = dpos;
                d.k_cache = ddk;
                d.v_cache = ddv;
                d.cap = cap;
                d.fp8 = a.fp8;
                d.int8 = a.int8;
                d.nvfp4 = a.nvfp4;
                d.window = a.window;
                const int64_t max_keys = window ? kExtent : pos0 + R;
                void* scr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
                float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
                for (int r0 = 0; r0 < R; r0 += 8) {
                    AttnArgs w = d;
                    w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                    w.r = drs + (size_t) r0 * kHeads * kRel;
                    w.sink = dsink + (size_t) r0 * kHeads;
                    w.pos = dpos + r0;
                    attention_decode(w, std::min(8, R - r0), max_keys, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
                }
                const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
                std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
                report(name, got, dec, 4e-3);
                {
                    uint64_t h = 1469598103934665603ull;
                    const uint8_t* b = reinterpret_cast<const uint8_t*>(dec.data());
                    for (size_t i = 0; i < dec.size() * 4; ++i) h = (h ^ b[i]) * 1099511628211ull;
                    std::printf("  attention_decode output hash %016llx\n", (unsigned long long) h);
                }
                cudaFree(ddk);
                cudaFree(ddv);
                cudaFree(dpos);
                cudaFree(scr);
                cudaFree(dout);
            }
            // rows 37.. as their own chunk: other blocks, other key sources for positions pos0 .. pos0 + 36
            {
                AttnPromptArgs b = a;
                b.pos0 = pos0 + 37;
                b.q = dq + (size_t) 37 * kHeads * kHeadDim;
                b.r = drs + (size_t) 37 * kHeads * kRel;
                b.sink = dsink + (size_t) 37 * kHeads;
                float* out2 = zeros<float>((size_t) (R - 37) * kHeads * kHeadDim);
                attention_prompt(b, R - 37, out2, S);
                const std::vector<float> g2 = host(out2, (size_t) (R - 37) * kHeads * kHeadDim);
                same_bits("  rows 37.. as a chunk of their own", g2.data(), &got[(size_t) 37 * kHeads * kHeadDim], g2.size() * 4);
                cudaFree(out2);
            }
            if (window) {
                cudaFree(dks);
                cudaFree(dvs);
            }
            cudaFree(dkc);
            cudaFree(dvc);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
    // long-context correctness: a 2,048-row chunk across the 4-stage far-tile pipeline and LPT tile order, in each format,
    // with non-wrapping cache capacities against CPU FP64, attention_decode (all 2,048 rows), and sub-chunk invariance
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4})
        for (const bool window : {true, false}) {
            const int R = 2048;
            const int sub = 137;
            const int64_t pos0 = window ? 8192 : 16384;
            KeyBank kb;
            kb.make(kv, pos0 + R);
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            const int64_t ring_cap = kExtent + 256, stage_cap = 2048, full_cap = 32768;
            std::vector<uint8_t> kc, vc, ks, vs;
            if (window) {
                kc = kb.cache(true, ring_cap, std::max<int64_t>(0, pos0 + sub - ring_cap), pos0 + sub);
                vc = kb.cache(false, ring_cap, std::max<int64_t>(0, pos0 + sub - ring_cap), pos0 + sub);
                ks = kb.cache(true, stage_cap, pos0, pos0 + R);
                vs = kb.cache(false, stage_cap, pos0, pos0 + R);
            } else {
                kc = kb.cache(true, full_cap, 0, pos0 + R);
                vc = kb.cache(false, full_cap, 0, pos0 + R);
            }
            uint8_t *dkc = dev(kc), *dvc = dev(vc), *dks = window ? dev(ks) : dkc, *dvs = window ? dev(vs) : dvc;
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table);
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = dkc;
            a.v_cache = dvc;
            a.cap = window ? ring_cap : full_cap;
            a.k_chunk = dks;
            a.v_chunk = dvs;
            a.chunk_cap = window ? stage_cap : full_cap;
            a.fp8 = kv == kE4M3;
            a.int8 = kv == kI8;
            a.nvfp4 = kv == kNvfp4;
            a.window = window ? kExtent : 0;
            attention_prompt(a, R, out, S);
            const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
            // CPU FP64 reference across boundary, interior, and tail rows of the 2,048-row chunk
            std::vector<float> gsub;
            std::vector<double> ref;
            for (const int r : {0, sub, 511, 1023, 1535, R - 1})
                for (int h = 0; h < kHeads; ++h) {
                    const int g = h / 3;
                    const int64_t p = pos0 + r, lo = window ? std::max<int64_t>(0, p - kExtent + 1) : 0;
                    std::vector<double> sc;
                    sc.reserve((size_t) (p - lo + 1));
                    double m = sink[(size_t) r * kHeads + h];
                    for (int64_t key = lo; key <= p; ++key) {
                        double d = 0;
                        for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kb.key(g, key, i);
                        d *= a.scale;
                        const int64_t dist = p - key;
                        if (dist < kExtent)
                            for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                        sc.push_back(d);
                        m = std::max(m, d);
                    }
                    double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                    for (double& s : sc) den += (s = std::exp(s - m));
                    for (int i = 0; i < kHeadDim; ++i) {
                        double acc = 0;
                        for (int64_t key = lo; key <= p; ++key) acc += sc[(size_t) (key - lo)] * kb.val(g, key, i);
                        ref.push_back(acc / den);
                        gsub.push_back(got[((size_t) r * kHeads + h) * kHeadDim + i]);
                    }
                }
            char name[112];
            std::snprintf(name, sizeof name, "attention_prompt 2048-row %s %s (pos0=%lld) vs CPU",
                          window ? "window" : "full", kv_name(kv), (long long) pos0);
            report(name, gsub, ref, 4e-3);
            {
                const int64_t cap = window ? kExtent + R + 64 : full_cap;
                std::vector<uint8_t> dk = kb.cache(true, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                std::vector<uint8_t> dv = kb.cache(false, cap, window ? std::max<int64_t>(0, pos0 - kExtent) : 0, pos0 + R);
                uint8_t *ddk = dev(dk), *ddv = dev(dv);
                std::vector<int32_t> pos(R);
                for (int r = 0; r < R; ++r) pos[r] = (int32_t) (pos0 + r);
                int32_t* dpos = dev(pos);
                AttnArgs d;
                d.q = dq;
                d.r = drs;
                d.sink = dsink;
                d.rel_table = dt;
                d.pos = dpos;
                d.k_cache = ddk;
                d.v_cache = ddv;
                d.cap = cap;
                d.fp8 = a.fp8;
                d.int8 = a.int8;
                d.nvfp4 = a.nvfp4;
                d.window = a.window;
                const int64_t max_keys = window ? kExtent : pos0 + R;
                void* scr = zeros<uint8_t>(attention_decode_scratch(8, max_keys));
                float* dout = zeros<float>((size_t) R * kHeads * kHeadDim);
                for (int r0 = 0; r0 < R; r0 += 8) {
                    AttnArgs w = d;
                    w.q = dq + (size_t) r0 * kHeads * kHeadDim;
                    w.r = drs + (size_t) r0 * kHeads * kRel;
                    w.sink = dsink + (size_t) r0 * kHeads;
                    w.pos = dpos + r0;
                    attention_decode(w, std::min(8, R - r0), max_keys, scr, dout + (size_t) r0 * kHeads * kHeadDim, S);
                }
                const std::vector<float> dec = host(dout, (size_t) R * kHeads * kHeadDim);
                std::snprintf(name, sizeof name, "  vs attention_decode (all %d rows)", R);
                report(name, got, dec, 4e-3);
                cudaFree(ddk);
                cudaFree(ddv);
                cudaFree(dpos);
                cudaFree(scr);
                cudaFree(dout);
            }
            {
                AttnPromptArgs b = a;
                b.pos0 = pos0 + sub;
                b.q = dq + (size_t) sub * kHeads * kHeadDim;
                b.r = drs + (size_t) sub * kHeads * kRel;
                b.sink = dsink + (size_t) sub * kHeads;
                float* out2 = zeros<float>((size_t) (R - sub) * kHeads * kHeadDim);
                attention_prompt(b, R - sub, out2, S);
                const std::vector<float> g2 = host(out2, (size_t) (R - sub) * kHeads * kHeadDim);
                same_bits("  rows 137.. as a chunk of their own", g2.data(), &got[(size_t) sub * kHeads * kHeadDim], g2.size() * 4);
                cudaFree(out2);
            }
            if (window) {
                cudaFree(dks);
                cudaFree(dvs);
            }
            cudaFree(dkc);
            cudaFree(dvc);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
    if (g_no_bench) return;
    // timing: a 2,048-row chunk of a window layer, and of a full layer after 8K, 32K and 128K positions, in each format
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4})
        for (const int64_t ctx : {(int64_t) 0, (int64_t) 8192, (int64_t) 32768, (int64_t) 131072}) {
            const int R = 2048;
            const bool window = ctx == 0;
            const int64_t pos0 = window ? 8192 : ctx, cap = window ? kExtent + 8 : ctx + R;
            uint8_t* kc = zeros<uint8_t>((size_t) kKvHeads * cap * kv_bytes(kv));
            uint8_t* vc = zeros<uint8_t>((size_t) kKvHeads * cap * kv_bytes(kv));
            uint8_t* st = zeros<uint8_t>((size_t) kKvHeads * R * kv_bytes(kv));
            uint8_t* sv = zeros<uint8_t>((size_t) kKvHeads * R * kv_bytes(kv));
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.8f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            float *dq = dev(q), *drs = dev(rs), *dsink = zeros<float>((size_t) R * kHeads), *dt = dev(randn((size_t) kRel * kExtent, 0.3f));
            float* out = zeros<float>((size_t) R * kHeads * kHeadDim);
            AttnPromptArgs a;
            a.q = dq;
            a.r = drs;
            a.sink = dsink;
            a.rel_table = dt;
            a.pos0 = pos0;
            a.k_cache = kc;
            a.v_cache = vc;
            a.cap = cap;
            a.k_chunk = window ? st : kc;
            a.v_chunk = window ? sv : vc;
            a.chunk_cap = window ? R : cap;
            a.fp8 = kv == kE4M3;
            a.int8 = kv == kI8;
            a.nvfp4 = kv == kNvfp4;
            a.window = window ? kExtent : 0;
            const double us = time_us([&] { attention_prompt(a, R, out, S); }, 10);
            double pairs = 0;   // (query, key) pairs
            for (int r = 0; r < R; ++r) pairs += window ? kExtent : (double) (pos0 + r + 1);
            const double flop = pairs * kHeads * kHeadDim * 4;
            const char* where = window ? "window" : ctx == 8192 ? "full at 8K" : ctx == 32768 ? "full at 32K" : "full at 128K";
            std::printf("  attention_prompt %s %s, 2048 rows: %.0f us (%.1f TFLOP/s of QK and PV)\n", where, kv_name(kv), us,
                        flop / us / 1e6);
            cudaFree(kc);
            cudaFree(vc);
            cudaFree(st);
            cudaFree(sv);
            cudaFree(dq);
            cudaFree(drs);
            cudaFree(dsink);
            cudaFree(dt);
            cudaFree(out);
        }
}

// A chunk's staged rows into the window ring (stage_to_ring): the last `keep` positions of the chunk, cell for cell, in each
// format, past the ring's wrap; the ring's other cells untouched.
void test_stage_to_ring() {
    for (const Kv kv : {kF16, kE4M3, kI8, kNvfp4}) {
        const int R = 3000, keep = kExtent;
        const int64_t pos0 = 5000, stage_cap = 4096, ring_cap = kExtent + 8;
        KeyBank kb;
        kb.make(kv, pos0 + R);
        const std::vector<uint8_t> ks = kb.cache(true, stage_cap, pos0, pos0 + R), vs = kb.cache(false, stage_cap, pos0, pos0 + R);
        std::vector<uint8_t> kr = kb.cache(true, ring_cap, pos0 - ring_cap, pos0), vr = kb.cache(false, ring_cap, pos0 - ring_cap, pos0);
        uint8_t *dks = dev(ks), *dvs = dev(vs), *dkr = dev(kr), *dvr = dev(vr);
        stage_to_ring(dks, dvs, stage_cap, dkr, dvr, ring_cap, pos0, R, keep, (int) kv_bytes(kv), S);
        const std::vector<uint8_t> gk = host(dkr, kr.size()), gv = host(dvr, vr.size());
        // the ring before, its cells of the chunk's last `keep` positions replaced
        std::vector<uint8_t> wk = kr, wv = vr;
        const std::vector<uint8_t> nk = kb.cache(true, ring_cap, pos0 + R - keep, pos0 + R), nv = kb.cache(false, ring_cap, pos0 + R - keep, pos0 + R);
        const size_t cell = (size_t) kKvHeads * kv_bytes(kv);
        for (int64_t p = pos0 + R - keep; p < pos0 + R; ++p) {
            std::memcpy(&wk[(size_t) (p % ring_cap) * cell], &nk[(size_t) (p % ring_cap) * cell], cell);
            std::memcpy(&wv[(size_t) (p % ring_cap) * cell], &nv[(size_t) (p % ring_cap) * cell], cell);
        }
        char name[64];
        std::snprintf(name, sizeof name, "stage_to_ring %s (keys)", kv_name(kv));
        same_bits(name, gk.data(), wk.data(), wk.size());
        std::snprintf(name, sizeof name, "stage_to_ring %s (values)", kv_name(kv));
        same_bits(name, gv.data(), wv.data(), wv.size());
        cudaFree(dks);
        cudaFree(dvs);
        cudaFree(dkr);
        cudaFree(dvr);
    }
}


}  // namespace inkling2_prompt_parity_detail
