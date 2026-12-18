// Reference arithmetic, edge cases and device self-tests for the gateless expert parity suite.
#pragma once

// Keep the host-only SIMD headers out of nvcc's device pass on Arm64.
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_precise_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/native_precise.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace native_expert_parity_test {
namespace {

using basalt::kernels::f16_from_f32;
using basalt::kernels::precise_amax;
using basalt::kernels::precise_block_sum;
using basalt::kernels::precise_div;
using basalt::kernels::precise_fma;
using basalt::kernels::precise_mul;
using basalt::kernels::precise_q8_code;
using basalt::kernels::precise_q8_d;
using basalt::kernels::precise_q8_scale;
using basalt::kernels::q8_1_finite;
using basalt::kernels::quantize_q8_1_rows;
using basalt::kernels::tanh_pinned;

uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

uint16_t le16(const void* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// ---------------------------------------------------------------- the reference: the canonical block, spelled once

struct ref_q8_block {
    uint16_t dbits, sbits;
    int8_t qs[32];
};

ref_q8_block ref_quantize_block(const float* x) {
    const float amax = precise_amax(x, 32);
    const precise_q8_scale sc = precise_q8_d(amax);
    ref_q8_block b{};
    b.dbits = sc.bits;
    float blk[32];
    std::memcpy(blk, x, sizeof(float) * 32);
    b.sbits = f16_from_f32(q8_1_finite(precise_block_sum(blk)));
    for (int i = 0; i < 32; ++i) b.qs[i] = precise_q8_code(x[i], sc.id);
    return b;
}

// ---------------------------------------------------------------- the edge cases

struct edge_case {
    const char* name;
    std::vector<float> x;   // always 32 values
};

bool is_random_label(const char* name) {
    return std::strcmp(name, "normal-rand") == 0 || std::strcmp(name, "wide-rand") == 0;
}

std::vector<edge_case> edge_cases() {
    std::vector<edge_case> out;
    auto add = [&](const char* name, const std::vector<float>& v) {
        edge_case e{name, {}};
        e.x.assign(32, 0.0f);
        for (size_t i = 0; i < v.size() && i < 32; ++i) e.x[i] = v[i];
        out.push_back(std::move(e));
    };
    add("zero", {});
    add("ones", std::vector<float>(32, 1.0f));
    {   // amax = 127/128: d = 2^-7 and id = 128 exactly, so every (2m+1)/256 lands on a .5 tie
        std::vector<float> tie;
        tie.push_back(0.9921875f);
        for (int m = 0; m < 15; ++m) {
            tie.push_back((2 * m + 1) / 256.0f);
            tie.push_back(-(2 * m + 1) / 256.0f);
        }
        add("tie", tie);
    }
    {   // amax past 127 * 65504: d clamps to the largest finite half, the big values saturate
        std::vector<float> sat(32, 0.0f);
        sat[0] = 1e30f;
        sat[1] = 1e6f;
        sat[2] = -1e6f;
        sat[3] = 0.5f;
        add("sat", sat);
        std::vector<float> clamp(32, 0.0f);
        clamp[0] = 8.4e6f;
        add("amax-clamp", clamp);
    }
    {   // NaN among finite values: the amax fold ignores them; and a whole NaN block
        std::vector<float> nanmix(32, 0.25f);
        nanmix[3] = NAN;
        nanmix[7] = -NAN;
        add("nan-mixed", nanmix);
        add("nan-all", std::vector<float>(32, NAN));
    }
    {   // infinities: amax inf clamps d; the sum overflows and clamps; the codes saturate
        std::vector<float> infb(32, 0.0f);
        infb[0] = INFINITY;
        infb[1] = -INFINITY;
        infb[2] = 0.5f;
        infb[3] = -0.25f;
        add("inf", infb);
    }
    {   // subnormal scales: 1e-40/127 stays subnormal (stored bits zero, id overflows to inf),
        // 1e-44/127 underflows to zero (d = 0, id = inf), and a mixed subnormal/normal block
        add("denorm-amax", std::vector<float>(32, 1e-40f));
        std::vector<float> denormtiny(32, 0.0f);
        denormtiny[0] = 1e-44f;
        add("denorm-tiny", denormtiny);
        std::vector<float> denormmix(32, 0.0f);
        denormmix[0] = 1e-40f;
        denormmix[1] = 1.0f;
        add("denorm-mix", denormmix);
    }
    {   // near FLT_MAX: every code saturates, the block sum overflows to inf and clamps
        add("huge", std::vector<float>(32, 3e38f));
        add("huge-neg", std::vector<float>(32, -3e38f));
    }
    // random blocks: ordinary activations, then wide-exponent ones with the odd NaN/inf sprinkled in
    std::mt19937 rng(20261218);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (int i = 0; i < 2000; ++i) {
        std::vector<float> b(32);
        for (float& v : b) v = nd(rng);
        out.push_back({"normal-rand", std::move(b)});
    }
    std::uniform_int_distribution<int> ed(-40, 30);
    std::uniform_real_distribution<float> md(0.5f, 2.0f);
    for (int i = 0; i < 2000; ++i) {
        std::vector<float> b(32);
        for (float& v : b) v = (float) std::ldexp((double) md(rng), ed(rng)) * ((rng() & 1u) ? -1.0f : 1.0f);
        if (i % 97 == 5) b[3] = NAN;
        if (i % 89 == 7) b[11] = INFINITY;
        out.push_back({"wide-rand", std::move(b)});
    }
    return out;
}

// ---------------------------------------------------------------- the hardcoded expectations of the reference

int check_reference_expectations() {
    int failures = 0;
    const std::vector<edge_case> edges = edge_cases();
    std::map<std::string, ref_q8_block> refs;
    for (const edge_case& e : edges) {
        if (is_random_label(e.name)) continue;
        refs[e.name] = ref_quantize_block(e.x.data());
    }
    const auto at = [&refs](const char* name) -> const ref_q8_block* {
        const auto it = refs.find(name);
        return it == refs.end() ? nullptr : &it->second;
    };
    const auto fail = [&failures](const char* what, const char* fmt, auto... args) {
        std::printf("FAIL reference %s: ", what);
        std::printf(fmt, args...);
        std::printf("\n");
        ++failures;
    };
    const auto all_codes = [](const ref_q8_block& b, int8_t v) {
        for (int i = 0; i < 32; ++i)
            if (b.qs[i] != v) return false;
        return true;
    };

    if (const ref_q8_block* b = at("zero")) {
        if (b->dbits != 0 || b->sbits != 0 || !all_codes(*b, 0))
            fail("zero", "dbits %04x sbits %04x", b->dbits, b->sbits);
    } else fail("zero", "missing", "");
    if (const ref_q8_block* b = at("ones")) {
        if (!all_codes(*b, 127)) fail("ones", "not all 127 (id = 1/fl(1/127) rounds every 1.0 to 127)", "");
    } else fail("ones", "missing", "");
    if (const ref_q8_block* b = at("tie")) {
        // d = 2^-7 exactly, id = 128 exactly: (2m+1)/256 * 128 = m + 0.5, ties to even
        bool ok = b->qs[0] == 127;   // 0.9921875 * 128 = 127 exactly
        for (int m = 0; m < 15 && ok; ++m) {
            const int8_t even = (int8_t) (m % 2 == 0 ? m : m + 1);
            ok = b->qs[1 + 2 * m] == even && b->qs[2 + 2 * m] == (int8_t) -even;
        }
        if (!ok) fail("tie", "round-to-nearest-even not what the ties demand", "");
    } else fail("tie", "missing", "");
    if (const ref_q8_block* b = at("sat")) {
        if (b->qs[0] != 127 || b->qs[1] != 15 || b->qs[2] != -15 || b->qs[3] != 0 || b->dbits != 0x7BFF ||
            b->sbits != 0x7BFF)
            fail("sat", "d clamps to 65504 (bits %04x), codes %d %d %d %d, sum clamps (bits %04x)", b->dbits, b->qs[0],
                 b->qs[1], b->qs[2], b->qs[3], b->sbits);
    } else fail("sat", "missing", "");
    if (const ref_q8_block* b = at("amax-clamp")) {
        if (b->qs[0] != 127 || b->dbits != 0x7BFF || b->sbits != 0x7BFF)
            fail("amax-clamp", "8.4e6 > 127*65504 clamps d and saturates the code and the sum", "");
    } else fail("amax-clamp", "missing", "");
    if (const ref_q8_block* b = at("nan-mixed")) {
        bool ok = b->qs[3] == 0 && b->qs[7] == 0;
        for (int i = 0; i < 32 && ok; ++i)
            if (i != 3 && i != 7 && b->qs[i] != 127) ok = false;   // amax = 0.25 (the fold ignores the NaNs)
        if (!ok) fail("nan-mixed", "the NaN values are code 0, the finite ones scale against the NaN-free amax", "");
    } else fail("nan-mixed", "missing", "");
    if (const ref_q8_block* b = at("nan-all")) {
        // amax NaN -> d NaN -> stored bits the quiet-NaN half; every code 0 (NaN * anything is NaN)
        if (!all_codes(*b, 0) || b->dbits != 0x7E00 || b->sbits != 0x7E00)
            fail("nan-all", "dbits %04x sbits %04x: an all-NaN block is deterministic, not UB", b->dbits, b->sbits);
    } else fail("nan-all", "missing", "");
    if (const ref_q8_block* b = at("inf")) {
        // the butterfly pairs +inf (position 0) with -inf (position 1) at offset 1: the sum is a NaN, and every
        // stored NaN half is the same quiet NaN regardless of the payload
        const bool sb_nan = (b->sbits & 0x7FFFu) == 0x7E00u;
        if (b->qs[0] != 127 || b->qs[1] != -127 || b->qs[2] != 0 || b->qs[3] != 0 || b->dbits != 0x7BFF || !sb_nan)
            fail("inf", "the infinities saturate, d clamps to 65504 (bits %04x), the +-inf pair sums to NaN (bits %04x)",
                 b->dbits, b->sbits);
    } else fail("inf", "missing", "");
    if (const ref_q8_block* b = at("denorm-amax")) {
        // 1e-40/127 stays a subnormal fp32: the stored fp16 bits are zero and 1/d overflows to inf, so every
        // nonzero value's code saturates while a reader reconstructs d as 0 - the block contributes nothing.
        if (!all_codes(*b, 127) || b->dbits != 0 || b->sbits != 0)
            fail("denorm-amax", "dbits %04x sbits %04x codes[0] %d", b->dbits, b->sbits, b->qs[0]);
    } else fail("denorm-amax", "missing", "");
    if (const ref_q8_block* b = at("denorm-tiny")) {
        // 1e-44/127 underflows to zero: d = 0, id = inf, the nonzero value's code is +-127, the zeros' 0*inf is NaN -> 0
        bool ok = b->qs[0] == 127 && b->dbits == 0 && b->sbits == 0;
        for (int i = 1; i < 32 && ok; ++i) ok = b->qs[i] == 0;
        if (!ok) fail("denorm-tiny", "qs[0] %d dbits %04x sbits %04x", b->qs[0], b->dbits, b->sbits);
    } else fail("denorm-tiny", "missing", "");
    if (const ref_q8_block* b = at("denorm-mix")) {
        // the normal value dominates the amax: the subnormal one codes to 0, the sum is 1.0
        if (b->qs[0] != 0 || b->qs[1] != 127 || b->sbits != 0x3C00)
            fail("denorm-mix", "qs[0] %d qs[1] %d sbits %04x", b->qs[0], b->qs[1], b->sbits);
    } else fail("denorm-mix", "missing", "");
    if (const ref_q8_block* b = at("huge")) {
        if (!all_codes(*b, 127) || b->dbits != 0x7BFF || b->sbits != 0x7BFF)
            fail("huge", "3e38 saturates every code; the sum overflows to inf and clamps", "");
    } else fail("huge", "missing", "");
    if (const ref_q8_block* b = at("huge-neg")) {
        // the amax fold sees |x|: d is the CLAMPED POSITIVE 65504, only the sum runs to -inf and clamps to -65504
        if (!all_codes(*b, -127) || b->dbits != 0x7BFF || b->sbits != 0xFBFF)
            fail("huge-neg", "dbits %04x sbits %04x: d from the |x| amax, the sum from the signed values", b->dbits,
                 b->sbits);
    } else fail("huge-neg", "missing", "");
    return failures;
}

// ---------------------------------------------------------------- the selftest: the primitives, host vs device

__global__ void precise_selftest_kernel(const float* xv, const float* rows, int n, float* ty, float* qy, float* dy,
                                        float* ay, float* sy, const uint8_t* eb, float* sc) {
    for (int i = 0; i < n; ++i) {
        ty[i] = tanh_pinned(xv[i]);
        const precise_q8_scale s = precise_q8_d(fabsf(xv[i]));
        qy[i] = (float) precise_q8_code(xv[i], s.id);
        dy[i] = (float) s.bits;
        ay[i] = precise_amax(rows + (size_t) i * 32, 32);
        float blk[32];
        for (int k = 0; k < 32; ++k) blk[k] = rows[(size_t) i * 32 + k];
        sy[i] = precise_block_sum(blk);
        sc[i] = mxfp4_scale(eb[i]);
    }
}

int check_precise_selftest() {
    int failures = 0;
    std::vector<float> x;
    const int N = 20000;
    x.reserve(N + 64);
    for (int i = 0; i < N; ++i) x.push_back(-10.0f + 20.0f * (float) i / (float) (N - 1));
    const float edges[] = {0.5f,    0.4999999f, 0.5000001f, 8.999999f,  9.0f,       1e-30f, 1e-40f,
                           1e30f,   3e38f,      -0.5f,      -9.0f,      3.0f,       2.5f,    1.5f,
                           0.25f,   7.0f,       6.5f,       5.5f,       4.5f,       3.5f,    2.0f,
                           0.0f,    -0.0f,      1e-45f,     -1e-45f,    127.0f,     -127.0f, 127.5f,
                           -127.5f, 0.9921875f, 1.0f / 127.0f, 127.0f / 128.0f};
    for (float e : edges) x.push_back(e);
    x.push_back(NAN);
    x.push_back(INFINITY);
    x.push_back(-INFINITY);
    const int M = (int) x.size();

    // host
    double maxrel = 0;
    std::vector<float> ht(M), hq(M), hd(M), hs(M), hsc(M), ham(M), rows((size_t) M * 32);
    for (int i = 0; i < M; ++i) {
        ht[i] = tanh_pinned(x[i]);
        const precise_q8_scale s = precise_q8_d(fabsf(x[i]));
        hq[i] = (float) precise_q8_code(x[i], s.id);
        hd[i] = (float) s.bits;
        hsc[i] = mxfp4_scale((uint8_t) (i * 7 + 3));
    }
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < 32; ++k) rows[(size_t) i * 32 + k] = (float) ((i * 131 + k * 17) % 1000) / 500.0f - 1.0f;
        float blk[32];
        for (int k = 0; k < 32; ++k) blk[k] = rows[(size_t) i * 32 + k];
        hs[i] = precise_block_sum(blk);
        ham[i] = precise_amax(&rows[(size_t) i * 32], 32);
    }
    for (int i = 0; i < M; ++i) {
        if (std::isfinite(x[i])) {
            const double t = std::tanh((double) x[i]);
            if (t != 0.0) maxrel = std::fmax(maxrel, std::fabs(((double) ht[i] - t) / t));
        }
    }
    if (!(maxrel <= 3e-7)) {
        std::printf("FAIL selftest: tanh_pinned max rel %.3e exceeds 2 ulp\n", maxrel);
        ++failures;
    }
    if (!(tanh_pinned(NAN) != tanh_pinned(NAN))) {
        std::printf("FAIL selftest: tanh_pinned(NAN) is not NaN\n");
        ++failures;
    }
    if (tanh_pinned(INFINITY) != 1.0f || tanh_pinned(-INFINITY) != -1.0f) {
        std::printf("FAIL selftest: tanh_pinned(inf) is not +-1\n");
        ++failures;
    }

    // device
    std::vector<uint8_t> eb(M);
    for (int i = 0; i < M; ++i) eb[i] = (uint8_t) (i * 7 + 3);
    std::vector<float> dt(M), dq(M), dd(M), da(M), ds(M), dsc(M);
    float *dxv, *drows, *d1, *d2, *d3, *d4, *d5, *d6;
    uint8_t* deb;
    if (cudaMalloc(&dxv, (size_t) M * 4) != cudaSuccess || cudaMalloc(&drows, rows.size() * 4) != cudaSuccess ||
        cudaMalloc(&d1, (size_t) M * 4) != cudaSuccess || cudaMalloc(&d2, (size_t) M * 4) != cudaSuccess ||
        cudaMalloc(&d3, (size_t) M * 4) != cudaSuccess || cudaMalloc(&d4, (size_t) M * 4) != cudaSuccess ||
        cudaMalloc(&d5, (size_t) M * 4) != cudaSuccess || cudaMalloc(&d6, (size_t) M * 4) != cudaSuccess ||
        cudaMalloc(&deb, M) != cudaSuccess) {
        std::printf("FAIL selftest: cudaMalloc\n");
        return failures + 1;
    }
    cudaMemcpy(dxv, x.data(), (size_t) M * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(drows, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(deb, eb.data(), M, cudaMemcpyHostToDevice);
    precise_selftest_kernel<<<(M + 255) / 256, 256>>>(dxv, drows, M, d1, d2, d3, d4, d5, deb, d6);
    cudaDeviceSynchronize();
    cudaMemcpy(dt.data(), d1, (size_t) M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(dq.data(), d2, (size_t) M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(dd.data(), d3, (size_t) M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(da.data(), d4, (size_t) M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(ds.data(), d5, (size_t) M * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(dsc.data(), d6, (size_t) M * 4, cudaMemcpyDeviceToHost);
    cudaFree(dxv);
    cudaFree(drows);
    cudaFree(d1);
    cudaFree(d2);
    cudaFree(d3);
    cudaFree(d4);
    cudaFree(d5);
    cudaFree(d6);
    cudaFree(deb);

    const char* names[6] = {"tanh_pinned", "precise_q8_code", "precise_q8_d bits", "precise_amax",
                            "precise_block_sum", "mxfp4_scale"};
    const std::vector<float>* hostv[6] = {&ht, &hq, &hd, &ham, &hs, &hsc};
    const std::vector<float>* devv[6] = {&dt, &dq, &dd, &da, &ds, &dsc};
    for (int k = 0; k < 6; ++k) {
        int kb = 0;
        for (int i = 0; i < M; ++i) {
            const float a = (*hostv[k])[i], b = (*devv[k])[i];
            // fmaxf and the butterfly's NaN payload may differ between host and device; every stored bit
            // downstream normalizes a NaN to the same half, so "both NaN" is the same answer
            const bool both_nan = k >= 3 && (a != a) && (b != b);
            if (fbits(a) != fbits(b) && !both_nan) {
                if (++kb < 4)
                    std::printf("FAIL selftest %s[%d] in %08x: device %08x vs host %08x\n", names[k], i, fbits(x[i]),
                                fbits(b), fbits(a));
            }
        }
        if (kb) {
            std::printf("FAIL selftest %s: %d host/device mismatches\n", names[k], kb);
            failures += kb;
        }
    }
    if (!failures)
        std::printf(
            "selftest: the pinned primitives are bitwise host == device (tanh within %.1e of the double reference)\n",
            maxrel);
    return failures;
}

// ---------------------------------------------------------------- the squared ReLU: reference vs the two current formulas

__global__ void relu2_legacy_kernel(const float* u, int n, float cap, float* h) {
    for (int i = 0; i < n; ++i) {
        // relu2_q8_1_entries_kernel's arithmetic as it stands (iq_kernels.cu, no fast-math there)
        const float r = fmaxf(cap * tanhf(u[i] / cap), 0.0f);
        h[i] = __fmul_rn(r, r);
    }
}

float relu2_ref(const float u, const float cap) {
    const float v = precise_mul(cap, tanh_pinned(precise_div(u, cap)));
    const float r = v > 0.0f ? v : 0.0f;   // not fmaxf: the +-0 and NaN cases are pinned to +0
    return precise_mul(r, r);
}

float relu2_cpu_legacy(const float u, const float cap) {
    // native_expert.cpp's gateless branch as it stands
    const float v = std::max(cap * std::tanh(u / cap), 0.f);
    return v * v;
}

int check_relu2(cudaStream_t s) {
    int failures = 0;
    const float cap = 16.0f;
    std::vector<float> u;
    const float edges[] = {0.0f,     -0.0f,     1e-40f,  -1e-40f, 1e-45f,   -1e-45f,  0.5f,     -0.5f,
                           1e-3f,    -1e-3f,    cap,     -cap,     1e30f,   -1e30f,   3e38f,    -3e38f,
                           INFINITY, -INFINITY, NAN,     8.9999f,  -9.0001f, 20.0f,   -20.0f,   3.7f,
                           -3.7f,    0.9921875f, 1.0f};
    for (float e : edges) u.push_back(e);
    for (int i = 0; i < 500; ++i) u.push_back(-40.0f + 80.0f * (float) i / 499.0f);
    const size_t nu = u.size();

    // the reference's structure, hardcoded
    if (fbits(relu2_ref(NAN, cap)) != 0u) { std::printf("FAIL relu2 ref: h(NaN) is not +0\n"); ++failures; }
    if (fbits(relu2_ref(0.0f, cap)) != 0u || fbits(relu2_ref(-0.0f, cap)) != 0u) {
        std::printf("FAIL relu2 ref: h(+-0) is not +0\n");
        ++failures;
    }
    if (fbits(relu2_ref(-INFINITY, cap)) != 0u) { std::printf("FAIL relu2 ref: h(-inf) is not +0\n"); ++failures; }
    if (fbits(relu2_ref(INFINITY, cap)) != fbits(cap * cap)) {
        std::printf("FAIL relu2 ref: h(+inf) is not cap^2\n");
        ++failures;
    }
    for (float v : u)
        if (v < 0.0f && fbits(relu2_ref(v, cap)) != 0u) {
            std::printf("FAIL relu2 ref: h(%g) is not +0 for a negative u\n", v);
            ++failures;
            break;
        }
    {   // positive u: strictly positive past the underflow floor, and monotone in u
        std::vector<float> pos;
        for (float v : u)
            if (v >= 0.01f) pos.push_back(v);
        std::sort(pos.begin(), pos.end());
        float prev = -1.0f;
        bool mono = true;
        for (float v : pos) {
            const float h = relu2_ref(v, cap);
            if (!(h > 0.0f) || h < prev) mono = false;
            prev = h;
        }
        if (!mono) { std::printf("FAIL relu2 ref: h is not positive and monotone over u >= 0.01\n"); ++failures; }
        const double exact = std::pow((double) cap * std::tanh(1.0), 2.0);
        const float got = relu2_ref(cap, cap);
        if (std::fabs((double) got - exact) / exact > 1e-5) {
            std::printf("FAIL relu2 ref: h(cap) = %g, the true value is %g\n", got, exact);
            ++failures;
        }
    }

    // the GPU's current formula, on the device
    std::vector<float> hg(nu), hr(nu), hc(nu);
    for (size_t i = 0; i < nu; ++i) hr[i] = relu2_ref(u[i], cap);
    if (cpu::cpu_avx512_ok()) {
        std::vector<float> ha = u;
        cpu::relu2_pinned_avx512(ha.data(), (int) nu, cap);
        int bad = 0;
        for (size_t i = 0; i < nu; ++i) {
            if (fbits(ha[i]) == fbits(hr[i])) continue;
            if (bad < 4) std::printf("FAIL relu2 avx512: u %a: avx %a, scalar %a\n", (double) u[i], (double) ha[i],
                                     (double) hr[i]);
            ++bad;
        }
        if (bad) {
            std::printf("FAIL relu2 avx512: %d of %zu values differ\n", bad, nu);
            failures += bad;
        } else std::printf("relu2 avx512: bitwise == the scalar reference over %zu values\n", nu);
    }
    float *du, *dh;
    if (cudaMalloc(&du, nu * 4) != cudaSuccess || cudaMalloc(&dh, nu * 4) != cudaSuccess) {
        std::printf("FAIL relu2: cudaMalloc\n");
        return failures + 1;
    }
    cudaMemcpy(du, u.data(), nu * 4, cudaMemcpyHostToDevice);
    relu2_legacy_kernel<<<(unsigned) ((nu + 255) / 256), 256, 0, s>>>(du, (int) nu, cap, dh);
    cudaStreamSynchronize(s);
    cudaMemcpy(hg.data(), dh, nu * 4, cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < nu; ++i) hc[i] = relu2_cpu_legacy(u[i], cap);
    int dg = 0, dc = 0, both = 0;
    for (size_t i = 0; i < nu; ++i) {
        const bool mg = fbits(hr[i]) != fbits(hg[i]), mc = fbits(hr[i]) != fbits(hc[i]);
        dg += mg;
        dc += mc;
        both += mg && mc;
    }
    std::printf("relu2 (informational): of %zu values, the GPU's current formula differs from the reference in %d, "
                "the CPU's in %d, both in %d\n",
                nu, dg, dc, both);

    // and the divergence's effect on the stored h blocks: the reference h through the three quantizers
    const size_t nb = (nu + 31) / 32;
    std::vector<float> hp(nb * 32, 0.0f);
    for (size_t i = 0; i < nb * 32; ++i) hp[i] = i < nu ? hr[i] : 0.0f;
    std::vector<uint8_t> ygb(nb * 36), ycb(nb * 34);
    float* dhp;
    uint8_t* dyg;
    if (cudaMalloc(&dhp, nb * 32 * 4) != cudaSuccess || cudaMalloc(&dyg, nb * 36) != cudaSuccess) {
        std::printf("FAIL relu2: cudaMalloc (blocks)\n");
        return failures + 1;
    }
    cudaMemcpy(dhp, hp.data(), nb * 32 * 4, cudaMemcpyHostToDevice);
    quantize_q8_1_rows(dhp, (int64_t) nb, 32, dyg, s);
    cudaStreamSynchronize(s);
    cudaMemcpy(ygb.data(), dyg, nb * 36, cudaMemcpyDeviceToHost);
    cudaFree(du);
    cudaFree(dh);
    cudaFree(dhp);
    cudaFree(dyg);
    int qg = 0, qc = 0, qn = 0;
    for (size_t b = 0; b < nb; ++b) {
        const ref_q8_block rr = ref_quantize_block(&hp[b * 32]);
        const uint16_t gdbits = le16(ygb.data() + b * 36);
        const int8_t* gqs = (const int8_t*) (ygb.data() + b * 36 + 4);
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(&hp[b * 32], ycb.data() + b * 34, 32);
        const uint16_t cdbits = le16(ycb.data() + b * 34);
        const int8_t* cqs = (const int8_t*) (ycb.data() + b * 34 + 2);
        bool mg = gdbits != rr.dbits, mc = cdbits != rr.dbits;
        for (int i = 0; i < 32; ++i) {
            mg = mg || gqs[i] != rr.qs[i];
            mc = mc || cqs[i] != rr.qs[i];
        }
        qg += mg;
        qc += mc;
        qn += mg && mc;
    }
    std::printf("relu2 blocks (informational): of %zu h blocks, the GPU's current quantizer stores %d differently "
                "from the reference, the CPU's %d, both %d\n",
                nb, qg, qc, qn);
    return failures;
}

// ---------------------------------------------------------------- the legacy quantizers' divergence (informational)

int report_legacy_quantizer_divergence(cudaStream_t s) {
    const std::vector<edge_case> edges = edge_cases();
    const size_t nb = edges.size();
    std::vector<float> x(nb * 32);
    std::vector<ref_q8_block> refs(nb);
    for (size_t b = 0; b < nb; ++b) {
        std::memcpy(&x[b * 32], edges[b].x.data(), sizeof(float) * 32);
        refs[b] = ref_quantize_block(&x[b * 32]);
    }
    float* dx;
    uint8_t *dyp, *dym;
    if (cudaMalloc(&dx, nb * 32 * 4) != cudaSuccess || cudaMalloc(&dyp, nb * 36) != cudaSuccess ||
        cudaMalloc(&dym, nb * 36) != cudaSuccess) {
        std::printf("FAIL quantizer report: cudaMalloc\n");
        return 1;
    }
    cudaMemcpy(dx, x.data(), nb * 32 * 4, cudaMemcpyHostToDevice);
    quantize_q8_1_rows(dx, (int64_t) nb, 32, dyp, s);                        // the peer path's quantizer
    for (size_t base = 0; base < nb;) {   // the card's own, fast-math TU: at most MAX_QUANT_NCOLS columns per call
        const int cnt = (int) std::min((size_t) 320, nb - base);
        basalt::kernels::native_quantize_q8_1(dx + base * 32, dym + base * 36, 32, cnt, s);
        base += (size_t) cnt;
    }
    cudaStreamSynchronize(s);
    std::vector<uint8_t> yp(nb * 36), ym(nb * 36), yc(34);
    cudaMemcpy(yp.data(), dyp, nb * 36, cudaMemcpyDeviceToHost);
    cudaMemcpy(ym.data(), dym, nb * 36, cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dyp);
    cudaFree(dym);

    struct tally {
        int d = 0, s = 0, q = 0;
    } tp, tm, tc;
    std::vector<std::string> first_p, first_m, first_c;
    // the numeric tail is bounded (4 hex + eight int8 decimals); only the label is not, so it is a std::string
    const auto tail = [](const char* fmt, auto... a) {
        char t[128];
        std::snprintf(t, sizeof(t), fmt, a...);
        return std::string(t);
    };
    for (size_t b = 0; b < nb; ++b) {
        const ref_q8_block& r = refs[b];
        std::string label = edges[b].name;
        if (is_random_label(edges[b].name)) label = std::string(edges[b].name) + "#" + std::to_string(b);
        {   // the peer path
            const uint16_t db = le16(yp.data() + b * 36), sb = le16(yp.data() + b * 36 + 2);
            const int8_t* qs = (const int8_t*) (yp.data() + b * 36 + 4);
            bool md = db != r.dbits, ms = sb != r.sbits, mq = false;
            for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
            tp.d += md;
            tp.s += ms;
            tp.q += mq;
            if ((md || ms || mq) && first_p.size() < 3)
                first_p.push_back(label + tail(": d %04x/%04x s %04x/%04x q[0..3] %d,%d,%d,%d / %d,%d,%d,%d", db,
                                               r.dbits, sb, r.sbits, qs[0], r.qs[0], qs[1], r.qs[1], qs[2], r.qs[2],
                                               qs[3], r.qs[3]));
        }
        {   // the card's own
            const uint16_t db = le16(ym.data() + b * 36), sb = le16(ym.data() + b * 36 + 2);
            const int8_t* qs = (const int8_t*) (ym.data() + b * 36 + 4);
            bool md = db != r.dbits, ms = sb != r.sbits, mq = false;
            for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
            tm.d += md;
            tm.s += ms;
            tm.q += mq;
            if ((md || ms || mq) && first_m.size() < 3)
                first_m.push_back(label + tail(": d %04x/%04x s %04x/%04x q[0..3] %d,%d,%d,%d / %d,%d,%d,%d", db,
                                               r.dbits, sb, r.sbits, qs[0], r.qs[0], qs[1], r.qs[1], qs[2], r.qs[2],
                                               qs[3], r.qs[3]));
        }
        {   // the CPU
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(&x[b * 32], yc.data(), 32);
            const uint16_t db = le16(yc.data());
            const int8_t* qs = (const int8_t*) (yc.data() + 2);
            bool md = db != r.dbits, mq = false;
            for (int i = 0; i < 32; ++i) mq = mq || qs[i] != r.qs[i];
            tc.d += md;
            tc.q += mq;
            if ((md || mq) && first_c.size() < 3)
                first_c.push_back(
                    label + tail(": d %04x/%04x q[0..3] %d,%d,%d,%d / %d,%d,%d,%d", db, r.dbits, qs[0], r.qs[0],
                                 qs[1], r.qs[1], qs[2], r.qs[2], qs[3], r.qs[3]));
        }
    }
    std::printf("quantizer (informational): %zu blocks (edges + 4000 random) against the canonical reference\n", nb);
    std::printf("  peer GPU (iq_kernels, div.rn + roundf):   d-bits %d, sum-bits %d, codes %d blocks differ\n", tp.d,
                tp.s, tp.q);
    for (const std::string& f : first_p) std::printf("    %s\n", f.c_str());
    std::printf("  card GPU (native_mmvq, fast-math):        d-bits %d, sum-bits %d, codes %d blocks differ\n", tm.d,
                tm.s, tm.q);
    for (const std::string& f : first_m) std::printf("    %s\n", f.c_str());
    std::printf("  CPU (traits Q8_0 from_float):             d-bits %d, codes %d blocks differ\n", tc.d, tc.q);
    for (const std::string& f : first_c) std::printf("    %s\n", f.c_str());
    return 0;   // informational: the legacy paths are expected to differ; the precise paths gate on it
}

}  // namespace
}  // namespace native_expert_parity_test
