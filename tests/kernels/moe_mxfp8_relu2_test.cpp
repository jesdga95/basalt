// tests/kernels/moe_mxfp8_relu2_test.cpp - the MXFP4-weight expert product with the squared ReLU quantized in its epilogue
// (Product::q_act) against the product followed by relu2_quantize: every byte of the activation planes the same, on
// uneven expert row counts (empty, one row, 127, 128, 129 and larger) at Mistral 5 Nano's expert shapes. --bench: the two paths'
// microseconds a call. The first section also checks the product's planes against a host double precision reference (see
// host_section). Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"

#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fill_mxfp4(uint8_t* dst, int64_t rows, int64_t cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto* blk = reinterpret_cast<block_mxfp4*>(dst);
    for (int64_t i = 0; i < rows * cols / 32; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        blk[i].e = (uint8_t) (118 + (x % 5));
        for (int k = 0; k < 16; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].qs[k] = (uint8_t) (x >> 32);
        }
    }
}

double e4m3_d(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}

double ue8m0_d(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }

double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// The scale byte the quantizer picks for a block whose largest magnitude is `amax` (its ceil(log2(amax / 448)), clamped).
int scale_byte_d(double amax) {
    if (!(amax > 0.0)) return 0;
    int ex = 0;
    const double m = std::frexp(amax / 448.0, &ex);
    int e = m == 0.5 ? ex - 1 : ex;
    e = std::min(127, std::max(-127, e));
    return e + 127;
}

// The step of E4M3 around a value of magnitude `v` in units of the block scale (3 mantissa bits, subnormals at 2^-9).
double e4m3_step(double v) {
    if (v < std::ldexp(1.0, -6)) return std::ldexp(1.0, -9);
    int ex = 0;
    std::frexp(v, &ex);
    return std::ldexp(1.0, ex - 1 - 3);
}

// The fused product's planes against double precision on the host: small shapes (3 column tiles, 4 K blocks) and expert row counts
// that put an expert's first and last rows, a second tile's first row and an empty expert on the tile borders. Every row of every
// expert is checked, column by column: the value the codes and scale give, against relu2 of the double precision product
// (the stored activation codes and E2M1 codes), within half an E4M3 step of the block scale plus 2e-5 of the block's largest value
// (the FP32 accumulation of the product; the existing product test bounds it at 2e-5); and the scale byte, within the range the
// same slop allows. Rows an expert does not have must keep the fill.
int host_section() {
    const int R = 384, C = 512, tokens = 91, n = 6;
    const int counts[n] = {0, 1, 127, 128, 129, 300};
    int pairs = 0;
    std::vector<int32_t> hb(n + 1, 0);
    for (int j = 0; j < n; ++j) { pairs += counts[j]; hb[j + 1] = pairs; }
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + (size_t) j * stride, R, C, 700 + (uint64_t) j);
    std::mt19937 rng(21);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hids((size_t) pairs);
    for (int i = 0; i < pairs; ++i) hids[(size_t) i] = (int32_t) ((i * 17 + 3) % tokens);

    uint8_t* dw; float* dx; void* dq; int32_t *db, *dids, *dblk; void* da;
    ck(cudaMalloc(&dw, hw.size()), "w"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "w up");
    ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "a");
    ck(cudaMalloc(&db, (n + 1) * 4), "b"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "b up");
    ck(cudaMalloc(&dids, (size_t) pairs * 4), "ids"); ck(cudaMemcpy(dids, hids.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice), "ids up");
    ck(cudaMalloc(&dblk, (n + 1) * 4), "blk");
    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
    const size_t ab = mx::act_bytes(pairs, R), guard = 4096;
    ck(cudaMalloc(&dq, ab + guard), "q");
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    ck(cudaDeviceSynchronize(), "quantize");
    ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "ha");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;

    // the double precision products, once
    std::vector<double> prod((size_t) pairs * R);
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + (size_t) j * stride) + (size_t) r * (C / 32);
                double sum = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        part += e4m3_d(ha[(size_t) hids[(size_t) i] * C + (size_t) b * 32 + (size_t) k]) * e2m1_d(c);
                    }
                    sum += part * ue8m0_d(ha[soff + (size_t) hids[(size_t) i] * (C / 32) + (size_t) b]) * ue8m0_d(wb[b].e);
                }
                prod[(size_t) i * R + (size_t) r] = sum;
            }

    mx::Product f{};
    f.base = dw; f.stride = stride; f.w_rows = R; f.w_cols = C; f.n = n; f.act = da; f.act_rows = tokens; f.bounds = db;
    f.blk_off = dblk; f.blocks = mx::max_blocks(pairs, n); f.ids = dids; f.ld_dst = R; f.w_mxfp4 = true;
    f.q_act = dq; f.q_rows = pairs;
    int bad = 0;
    for (float cap : {1.0f, 10.0f}) {
        f.q_cap = cap;
        ck(cudaMemset(dq, 0xAB, ab + guard), "fill");
        mx::run(f, nullptr);
        ck(cudaDeviceSynchronize(), "fused product");
        std::vector<uint8_t> hq(ab + guard);
        ck(cudaMemcpy(hq.data(), dq, ab + guard, cudaMemcpyDeviceToHost), "hq");
        const size_t qsoff = ((size_t) pairs * R + 15) & ~(size_t) 15;
        size_t checked = 0, scale_off_range = 0, value_off = 0;
        double worst = 0.0, max_abs = 0.0, max_rel = 0.0;
        for (int i = 0; i < pairs; ++i)
            for (int b = 0; b < R / 32; ++b) {
                double v[32], amax = 0.0;
                for (int k = 0; k < 32; ++k) {
                    const double x = prod[(size_t) i * R + (size_t) b * 32 + (size_t) k];
                    const double c = std::max(cap * std::tanh(x / cap), 0.0);
                    v[k] = c * c;
                    amax = std::max(amax, v[k]);
                }
                const int sb = hq[qsoff + (size_t) i * (R / 32) + (size_t) b];
                if (sb < scale_byte_d(amax * (1.0 - 4e-5)) || sb > scale_byte_d(amax * (1.0 + 4e-5))) ++scale_off_range;
                const double sc = ue8m0_d((uint8_t) sb);
                for (int k = 0; k < 32; ++k) {
                    const double got = e4m3_d(hq[(size_t) i * R + (size_t) b * 32 + (size_t) k]) * sc;
                    const double tol = 0.5 * sc * e4m3_step(std::max(v[k], got) / sc) + 2e-5 * amax;
                    const double err = std::fabs(got - v[k]);
                    max_abs = std::max(max_abs, err);
                    if (v[k] > 0.0) max_rel = std::max(max_rel, err / v[k]);
                    worst = std::max(worst, tol > 0.0 ? err / tol : (err > 0.0 ? 1e9 : 0.0));
                    value_off += err > tol;
                    ++checked;
                }
            }
        size_t stray = 0;   // the guard past the planes keeps its fill
        for (size_t i = ab; i < ab + guard; ++i) stray += hq[i] != 0xAB;
        std::printf("host reference cap %.1f: %zu values, %zu out of tolerance, %zu scale bytes out of range, worst err/tol %.2f, "
                    "%zu stray bytes %s\n", cap, checked, value_off, scale_off_range, worst, stray,
                    value_off == 0 && scale_off_range == 0 && stray == 0 ? "PASS" : "FAIL");
        bad += value_off != 0 || scale_off_range != 0 || stray != 0;
        std::printf("  max abs error %.8g, max relative error at nonzero values %.8g\n", max_abs, max_rel);

        // The last token of a multi-tile expert also occurs earlier in this expert. Compare those positions
        // to running just that one token through the same weights, with its scales immediately after the codes.
        int32_t bounds[n + 1] = {};
        bounds[n] = 1;
        ck(cudaMemcpy(db, bounds, sizeof(bounds), cudaMemcpyHostToDevice), "one row");
        mx::plan_blocks(db, n, dblk, nullptr);
        mx::Product one = f;
        one.ids = dids + pairs - 1;
        one.q_rows = 1;
        one.blocks = mx::max_blocks(1, n);
        ck(cudaMemset(dq, 0xAB, ab), "fill one");
        mx::run(one, nullptr);
        std::vector<uint8_t> row(mx::act_bytes(1, R));
        ck(cudaMemcpy(row.data(), dq, row.size(), cudaMemcpyDeviceToHost), "one result");
        int probes = 0, mismatches = 0;
        for (int i = hb[n - 1]; i < pairs; ++i) {
            if (hids[i] != hids.back()) continue;
            ++probes;
            mismatches += std::memcmp(row.data(), hq.data() + i * R, R) != 0 ||
                          std::memcmp(row.data() + R, hq.data() + qsoff + i * (R / 32), R / 32) != 0;
        }
        std::printf("  one row vs %d positions: %d differing\n", probes, mismatches);
        bad += probes < 2 || mismatches != 0;
        ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "restore");
        mx::plan_blocks(db, n, dblk, nullptr);
    }
    for (void* q : {(void*) dw, (void*) dx, dq, da, (void*) db, (void*) dids, (void*) dblk}) cudaFree(q);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    if (host_section() != 0) {
        std::printf("FAILED\n");
        return 1;
    }
    const int n = 512, rows = bench ? 16384 : 4096, k = 10, L = 768, F = 4096;
    const int64_t P = (int64_t) rows * k;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + (size_t) j * stride, F, L, 500 + j);
    uint8_t* dw; ck(cudaMalloc(&dw, hw.size()), "weights");
    ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "weights up");

    // uneven row counts: some empty, one row, 127, 128, 129, the rest spread (sum P)
    std::mt19937 rng(11);
    std::vector<int32_t> cnt(n, 0);
    const int special[] = {0, 1, 127, 128, 129, 255, 256, 257, 300};
    int64_t left = P;
    for (int j = 0; j < n && j < 9; ++j) { cnt[j] = special[j]; left -= special[j]; }
    for (int j = 9; j < n; ++j) {
        const int64_t hi = std::min<int64_t>(left, (int64_t) (2 * P / n));
        cnt[j] = j == n - 1 ? (int) left : (int) (rng() % (uint64_t) (hi + 1));
        left -= cnt[j];
    }
    std::vector<int32_t> hb(n + 1, 0), hids((size_t) P);
    for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + cnt[j];
    for (int64_t i = 0; i < P; ++i) hids[(size_t) i] = (int32_t) (rng() % (uint64_t) rows);
    int32_t *db, *dids, *dblk;
    ck(cudaMalloc(&db, (n + 1) * 4), "b"); ck(cudaMalloc(&dids, P * 4), "ids"); ck(cudaMalloc(&dblk, (n + 1) * 4), "blk");
    ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "b up");
    ck(cudaMemcpy(dids, hids.data(), P * 4, cudaMemcpyHostToDevice), "ids up");
    mx::plan_blocks(db, n, dblk, nullptr);

    // activations: random rows of a few magnitudes, quantized as the engine does
    std::vector<float> hx((size_t) rows * L);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t r = 0; r < rows; ++r) {
        const float scale = std::ldexp(1.0f, (int) (r % 7) - 3);
        for (int c = 0; c < L; ++c) hx[(size_t) r * L + c] = nd(rng) * scale;
    }
    float* dx; ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    void* dax; ck(cudaMalloc(&dax, mx::act_bytes(rows, L)), "ax");
    mx::quantize_tokens(dx, rows, L, L, dax, nullptr);

    float* dh; ck(cudaMalloc(&dh, (size_t) P * F * 4), "h");
    const size_t ab = mx::act_bytes(P, F);
    void *qa, *qb; ck(cudaMalloc(&qa, ab), "qa"); ck(cudaMalloc(&qb, ab), "qb");
    ck(cudaMemset(qa, 0xAB, ab), "qa set"); ck(cudaMemset(qb, 0xAB, ab), "qb set");

    mx::Product u{};
    u.base = dw; u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n; u.act = dax; u.act_rows = rows; u.bounds = db;
    u.blk_off = dblk; u.blocks = mx::max_blocks(P, n); u.ids = dids; u.dst = dh; u.ld_dst = F; u.w_mxfp4 = true;
    mx::Product f = u;
    f.q_act = qb; f.q_rows = P; f.dst = nullptr;

    int bad = 0;
    for (float cap : {10.0f, 0.5f}) {
        f.q_cap = cap;
        ck(cudaMemset(qa, 0xAB, ab), "qa set"); ck(cudaMemset(qb, 0xAB, ab), "qb set");
        mx::run(u, nullptr);
        mx::relu2_quantize(dh, P, F, F, cap, qa, nullptr);
        mx::run(f, nullptr);
        ck(cudaDeviceSynchronize(), "run");
        std::vector<uint8_t> ha(ab), hq(ab);
        ck(cudaMemcpy(ha.data(), qa, ab, cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(hq.data(), qb, ab, cudaMemcpyDeviceToHost), "hq");
        size_t diff = 0, zeros = 0;
        const size_t codes = (size_t) P * F;
        for (size_t i = 0; i < ab; ++i) diff += ha[i] != hq[i];
        for (size_t i = 0; i < codes; ++i) zeros += ha[i] == 0;
        std::printf("relu2 epilogue cap %.1f: %zu of %zu bytes differ (%zu code bytes zero, %.1f%%) %s\n", cap, diff, ab, zeros,
                    100.0 * zeros / codes, diff == 0 ? "PASS" : "FAIL");
        bad += diff != 0;
    }
    if (bench) {
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        f.q_cap = 10.0f;
        auto meas = [&](const char* label, auto fn) {
            for (int i = 0; i < 3; ++i) fn();
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            std::printf("  %-34s %8.1f us\n", label, ms * 100.0);
            return ms * 100.0;
        };
        for (int round = 0; round < 3; ++round) {   // A B B A order per round
            const double a1 = meas("up product + relu2_quantize", [&] { mx::run(u, nullptr); mx::relu2_quantize(dh, P, F, F, 10.0f, qa, nullptr); });
            const double b1 = meas("up product with fused epilogue", [&] { mx::run(f, nullptr); });
            const double b2 = meas("up product with fused epilogue", [&] { mx::run(f, nullptr); });
            const double a2 = meas("up product + relu2_quantize", [&] { mx::run(u, nullptr); mx::relu2_quantize(dh, P, F, F, 10.0f, qa, nullptr); });
            std::printf("round %d: A %.1f B %.1f B %.1f A %.1f  (B vs A %+.1f%%)\n", round + 1, a1, b1, b2, a2,
                        ((b1 + b2) / (a1 + a2) - 1.0) * 100.0);
        }
        meas("up product alone (fp32 out)", [&] { mx::run(u, nullptr); });
        meas("relu2_quantize alone", [&] { mx::relu2_quantize(dh, P, F, F, 10.0f, qa, nullptr); });
    }
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
