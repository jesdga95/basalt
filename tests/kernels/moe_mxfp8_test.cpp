// tests/kernels/moe_mxfp8_test.cpp - prefill::mxfp8 parity against double-precision CPU reference on real Inkling 2
// Mini expert shapes (E=2304, F=1152), the MXFP4-weight product (W4A8) against the same reference over its E2M1 codes,
// and --bench TOP/s (the MXFP4 product at Mistral 5 Nano's expert shapes too). Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "../../src/kernels/cpu/sectors/planes.hpp"
#define GGML_COMMON_DECL_CPP
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_mxfp8_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
double e4m3_d(uint8_t b) {
    int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0;
    double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
// The MXFP4 product's error is taken against the sum it should have. Below sm_100 each 32 inputs sum in FP16, whose error
// follows the size of the terms, so there it is taken against the sum of their magnitudes.
#if BASALT_CUDA_CC >= 100
constexpr double kW4Tol = 2e-5;
double w4_rel(double err, double sum, double) { return err / std::max(1.0, std::abs(sum)); }
#else
constexpr double kW4Tol = 5e-4;   // two rounded FP16 sums can reach about 1e-3 at worst; 2.3e-4 seen here
double w4_rel(double err, double, double mag) { return err / std::max(1e-30, mag); }
#endif
double ue8m0_d(uint8_t u) {
    if (u == 255) return 0.0;
    return std::ldexp(1.0, (int) u - 127);
}
double h2d(uint16_t u) {
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}
void fill_blocks(std::vector<uint8_t>& buf, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const size_t nblk = buf.size() / sizeof(block_mxfp8);
    auto* blk = reinterpret_cast<block_mxfp8*>(buf.data());
    for (size_t i = 0; i < nblk; ++i) {
        for (int s = 0; s < 4; ++s) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            blk[i].d[s] = (uint8_t) (115 + (x % 6)); // 2^-12 .. 2^-7 (realistic weights)
        }
        for (int k = 0; k < 128; ++k) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            uint8_t b = (uint8_t) (x >> 24);
            if ((b & 0x7f) == 0x7f) b = 0x38;
            blk[i].qs[k] = b;
        }
    }
}
double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8) ? -v[c & 7] : v[c & 7];
}

// Random MXFP4 rows: `rows` x `cols` (cols a multiple of 32) of block_mxfp4.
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

// The MXFP4-weight product: experts of [256 x C] with 0, 56, 67, 96, 97, 191 and 271 rows (0-row, 56-row
// warp_m=1 LiveMT=1 path, 96/97 block boundary, 191 just short of two full blocks and a tail past two blocks) gathered
// from 91 tokens and scattered, against double precision over the stored activation codes and E2M1 codes; and a row
// alone the same bits. The non-GATHER instantiation (ids = null, the down product's) runs the same pairs too.
int mxfp4_section(int C) {
    const int R = 256, tokens = 91;
    const int counts[] = {0, 56, 67, 96, 97, 191, 271};
    const int n = (int) (sizeof(counts) / sizeof(counts[0]));
    int pairs = 0;
    for (int c : counts) pairs += c;
    const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
    const size_t stride = (mat + 15) / 16 * 16;
    std::vector<uint8_t> hw((size_t) n * stride, 0);
    for (int j = 0; j < n; ++j) fill_mxfp4(hw.data() + j * stride, R, C, 300 + j);
    // Exercise the reserved scale in every lane of a group on the first nonempty expert.
    auto* first = reinterpret_cast<block_mxfp4*>(hw.data() + stride);
    for (int r = 0; r < 4; ++r) first[r * (C / 32) + r].e = 255;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * C);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb(n + 1, 0);
    for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + counts[j];
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }
    uint8_t* dw; float *dx, *dout; void* da; int32_t *db, *dids, *ddst, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
    ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
    ck(cudaMalloc(&db, (n + 1) * 4), "malloc"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dids, pairs * 4), "malloc"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = tokens;
    p.bounds = db; p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n); p.ids = dids; p.dst_ids = ddst; p.dst = dout;
    p.ld_dst = R; p.w_mxfp4 = true;
    mx::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "mxfp4 product");
    std::vector<uint8_t> ha(mx::act_bytes(tokens, C));
    std::vector<float> hout((size_t) pairs * R);
    ck(cudaMemcpy(ha.data(), da, ha.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t soff = ((size_t) tokens * C + 15) & ~(size_t) 15;
    double worst = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0, mag = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0, part_mag = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        const double p = e4m3_d(ha[(size_t) hids[i] * C + b * 32 + k]) * e2m1_d(c);
                        part += p;
                        part_mag += std::abs(p);
                    }
                    const double s = ue8m0_d(ha[soff + (size_t) hids[i] * (C / 32) + b]) * ue8m0_d(wb[b].e);
                    sum += part * s;
                    mag += part_mag * s;
                }
                const double got = hout[(size_t) hdst[i] * R + r];
                if (!std::isfinite(got)) worst = INFINITY;
                worst = std::max(worst, w4_rel(std::abs(got - sum), sum, mag));
            }
    // one pair alone: the last expert's first row through a one-row plan
    const int last = n - 1;
    std::vector<int32_t> one_b(n + 1, 0);
    one_b[n] = 1;
    ck(cudaMemcpy(db, one_b.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data() + hb[last], 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data() + hb[last], 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    p.blocks = mx::max_blocks_w4(1, n);
    ck(cudaMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    std::vector<float> alone(R);
    ck(cudaMemcpy(alone.data(), dout + (size_t) hdst[hb[last]] * R, R * 4, cudaMemcpyDeviceToHost), "copy");
    const bool same = std::memcmp(alone.data(), hout.data() + (size_t) hdst[hb[last]] * R, R * 4) == 0;
    std::printf("moe_mxfp8 MXFP4 weights: max_rel=%.3e, a pair alone %s\n", worst, same ? "the same bits" : "DIFFERS");

    // The squared-ReLU epilogue (cap 2: the clamp bites) into MXFP8 planes of the scattered rows, against the FP32
    // product's rows through the same relu2 and quantizer on the host (the host's tanhf may differ from the card's in
    // the last bit, so a code a step away is allowed at a few elements; the zero blocks and the scales of the rest match).
    const float cap = 2.0f;
    ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    void* dh;
    ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
    ck(cudaMemset(dh, 0xff, mx::act_bytes(pairs, R)), "memset");
    mx::Product f = p;
    f.blocks = mx::max_blocks_w4(pairs, n);
    f.dst = nullptr;
    f.relu2_act = dh;
    f.relu2_rows = pairs;
    f.relu2_cap = cap;
    mx::run(f, nullptr);
    ck(cudaDeviceSynchronize(), "relu2 product");
    std::vector<uint8_t> hh(mx::act_bytes(pairs, R));
    ck(cudaMemcpy(hh.data(), dh, hh.size(), cudaMemcpyDeviceToHost), "copy");
    const size_t hsoff = ((size_t) pairs * R + 15) & ~(size_t) 15;
    int64_t code_off = 0, code_far = 0, scale_off_n = 0;
    for (int i = 0; i < pairs; ++i)
        for (int b = 0; b < R / 32; ++b) {
            float v[32], amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const float c = std::fmax(cap * std::tanh(hout[(size_t) i * R + b * 32 + k] / cap), 0.0f);
                v[k] = c * c;
                amax = std::fmax(amax, v[k]);
            }
            uint8_t sb = 0;
            float inv = 0.0f;
            if (amax > 0.0f) {
                uint32_t bits;
                const float ratio = amax * (1.0f / 448.0f);
                std::memcpy(&bits, &ratio, 4);
                int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
                e = std::max(-127, std::min(127, e));
                sb = (uint8_t) (e + 127);
                const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
                std::memcpy(&inv, &ib, 4);
            }
            if (hh[hsoff + (size_t) i * (R / 32) + b] != sb) {   // amax across a power of two: the block's codes follow it
                ++scale_off_n;
                continue;
            }
            for (int k = 0; k < 32; ++k) {
                const uint8_t want = (uint8_t) __nv_cvt_float_to_fp8(v[k] * inv, __NV_SATFINITE, __NV_E4M3);
                const uint8_t got = hh[(size_t) i * R + b * 32 + k];
                if (got != want) (std::abs((int) got - (int) want) == 1 ? code_off : code_far)++;
            }
        }
    const int64_t n_codes = (int64_t) pairs * R;
    std::printf("moe_mxfp8 MXFP4 weights, squared-ReLU planes: %lld of %lld codes a step off, %lld further, %lld scales differ\n",
                (long long) code_off, (long long) n_codes, (long long) code_far, (long long) scale_off_n);
    const bool relu2_ok = code_far == 0 && code_off * 10000 <= n_codes && scale_off_n * 1000 <= (int64_t) pairs * (R / 32);
    // The non-GATHER instantiation (ids = null, the down product's): the same pair rows quantized into pair-indexed
    // activation planes, scattered to the same outputs, checked against double precision.
    void* da_n;
    ck(cudaMalloc(&da_n, mx::act_bytes(pairs, C)), "malloc");
    mx::quantize_rows(dx, dids, pairs, C, C, da_n, nullptr);
    std::vector<uint8_t> han(mx::act_bytes(pairs, C));
    ck(cudaMemcpy(han.data(), da_n, han.size(), cudaMemcpyDeviceToHost), "copy");
    p.act = da_n;
    p.act_rows = pairs;
    p.ids = nullptr;
    p.blocks = mx::max_blocks_w4(pairs, n);
    ck(cudaMemset(dout, 0, (size_t) pairs * R * 4), "memset");
    mx::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "mxfp4 product (no gather)");
    std::vector<float> houtn((size_t) pairs * R);
    ck(cudaMemcpy(houtn.data(), dout, houtn.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const size_t nsoff = ((size_t) pairs * C + 15) & ~(size_t) 15;
    double worst_n = 0.0;
    for (int j = 0; j < n; ++j)
        for (int i = hb[j]; i < hb[j + 1]; ++i)
            for (int r = 0; r < R; ++r) {
                const auto* wb = reinterpret_cast<const block_mxfp4*>(hw.data() + j * stride) + (size_t) r * (C / 32);
                double sum = 0.0, mag = 0.0;
                for (int b = 0; b < C / 32; ++b) {
                    double part = 0.0, part_mag = 0.0;
                    for (int k = 0; k < 32; ++k) {
                        const unsigned c = k < 16 ? wb[b].qs[k] & 15 : wb[b].qs[k - 16] >> 4;
                        const double p = e4m3_d(han[(size_t) i * C + b * 32 + k]) * e2m1_d(c);
                        part += p;
                        part_mag += std::abs(p);
                    }
                    const double s = ue8m0_d(han[nsoff + (size_t) i * (C / 32) + b]) * ue8m0_d(wb[b].e);
                    sum += part * s;
                    mag += part_mag * s;
                }
                const double got = houtn[(size_t) hdst[i] * R + r];
                if (!std::isfinite(got)) worst_n = INFINITY;
                worst_n = std::max(worst_n, w4_rel(std::abs(got - sum), sum, mag));
            }
    std::printf("moe_mxfp8 MXFP4 weights, non-GATHER: max_rel=%.3e\n", worst_n);
    for (void* q : {(void*) dw, (void*) dx, (void*) dout, da, (void*) db, (void*) dids, (void*) ddst, (void*) dblk, dh, da_n}) cudaFree(q);
    return worst < kW4Tol && worst_n < kW4Tol && same && relu2_ok ? 0 : 1;
}

// The resident down product must give the same bits as the ordinary W4 product
// after the CPU restores the disk layout. Cover a short tile and a one-row tail.
bool resident_down() {
    namespace sectors = basalt::kernels::cpu::sectors;
    constexpr int R = 768, C = 4096, n = 2, rows = 17 + 97;
    static_assert(R * (C / 32) * sizeof(block_mxfp4) == sectors::kPlane);
    std::mt19937 rng(351);
    std::vector<uint8_t> w(n * sectors::kPlane);
    for (auto& byte : w) byte = (uint8_t) rng();
    for (size_t off = 0; off < w.size(); off += sectors::kParity) {
        for (int i = 0; i < 4096; ++i) w[off + i] = (uint8_t) (118 + rng() % 5);
        for (int i = 0; i < 4; ++i) w[off + i * 65] = 255;   // reserved scale
    }
    std::vector<float> x(rows * C);
    for (auto& v : x) v = (float) (int(rng() % 4097) - 2048) / 2048.f;
    const int32_t bounds[n + 1] = {0, 17, rows};
    // The same input in a full 96-row tile and in the final one-row tile.
    std::copy_n(x.data() + bounds[1] * C, C, x.data() + (rows - 1) * C);
    int32_t *db, *blocks;
    uint8_t* dw;
    void* act;
    float *dx, *out;
    ck(cudaMalloc(&db, sizeof(bounds)), "sector bounds");
    ck(cudaMalloc(&blocks, sizeof(bounds)), "sector blocks");
    ck(cudaMalloc(&dw, w.size()), "sector weights");
    ck(cudaMalloc(&dx, x.size() * sizeof(float)), "sector inputs");
    ck(cudaMalloc(&act, mx::act_bytes(rows, C)), "sector planes");
    ck(cudaMalloc(&out, rows * R * sizeof(float)), "sector outputs");
    ck(cudaMemcpy(db, bounds, sizeof(bounds), cudaMemcpyHostToDevice), "sector bounds");
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "sector inputs");
    mx::plan_blocks_w4(db, n, blocks, nullptr);
    mx::quantize_tokens(dx, rows, C, C, act, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = sectors::kPlane; p.w_rows = R; p.w_cols = C; p.n = n; p.act = act; p.act_rows = rows;
    p.bounds = db; p.blk_off = blocks; p.blocks = mx::max_blocks_w4(rows, n); p.dst = out; p.ld_dst = R; p.w_mxfp4 = true;
    const auto run = [&](bool resident) {
        p.down_sectors = resident;
        std::vector<float> y(rows * R);
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "sector weights");
        ck(cudaMemset(out, 0xff, y.size() * sizeof(float)), "clear sector result");
        mx::run(p, nullptr);
        ck(cudaMemcpy(y.data(), out, y.size() * sizeof(float), cudaMemcpyDeviceToHost), "sector result");
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "timer");
        ck(cudaEventCreate(&b), "timer");
        ck(cudaEventRecord(a), "start");
        for (int i = 0; i < 128; ++i) mx::run(p, nullptr);
        ck(cudaEventRecord(b), "stop");
        ck(cudaEventSynchronize(b), "sync");
        float ms;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        const double us = ms * 1000. / 128;
        std::printf("  prompt down %s, 17 + 97 rows: %.3f us, %.2f TFLOP/s\n",
                    resident ? "sectors" : "ordinary", us, 2. * rows * R * C / us / 1e6);
        cudaEventDestroy(a);
        cudaEventDestroy(b);
        return y;
    };
    const auto got = run(true);
    for (int j = 0; j < n; ++j) sectors::revert(w.data() + j * sectors::kPlane);
    const auto ref = run(false);
    std::vector<uint8_t> a(mx::act_bytes(rows, C));
    ck(cudaMemcpy(a.data(), act, a.size(), cudaMemcpyDeviceToHost), "sector activations");
    for (void* q : {(void*) db, (void*) blocks, (void*) dw, (void*) dx, act, (void*) out}) cudaFree(q);
    const bool same = std::all_of(got.begin(), got.end(), [](float v) { return std::isfinite(v); }) &&
                      !std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) &&
                      !std::memcmp(got.data() + bounds[1] * R, got.data() + (rows - 1) * R, R * sizeof(float));
    // Check every output channel on both sides of the expert and token-tile boundaries in double precision.
    double abs_err = 0.0, rel_err = 0.0;
    for (const int i : {0, 16, 17, rows - 2, rows - 1}) {
        const auto* plane = reinterpret_cast<const block_mxfp4*>(w.data() + (i >= bounds[1] ? sectors::kPlane : 0));
        for (int r = 0; r < R; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int b = 0; b < C / 32; ++b) {
                const auto& block = plane[r * (C / 32) + b];
                double part = 0.0, part_mag = 0.0;
                for (int k = 0; k < 32; ++k) {
                    const unsigned code = k < 16 ? block.qs[k] & 15 : block.qs[k - 16] >> 4;
                    const double p = e4m3_d(a[i * C + b * 32 + k]) * e2m1_d(code);
                    part += p;
                    part_mag += std::abs(p);
                }
                const double s = ue8m0_d(a[rows * C + i * (C / 32) + b]) * ue8m0_d(block.e);
                sum += part * s;
                mag += part_mag * s;
            }
            const double err = std::abs(got[i * R + r] - sum);
            abs_err = std::max(abs_err, err);
            rel_err = std::max(rel_err, w4_rel(err, sum, mag));
        }
    }
    std::printf("moe_mxfp8 MXFP4 resident down: %s, CPU max_abs=%.3e max_rel=%.3e\n",
                same ? "bitwise equal" : "FAILED", abs_err, rel_err);
    return same && rel_err < kW4Tol;
}

// Row-major MXFP4 rows [rows][cols / 32 blocks] into the column-major layout (Product::colmajor_w4): group cg at
// cg * rows * 17 - the rows' scales, then 32 columns of rows / 2 bytes, byte ch * 32 + k of column c holding row
// ch * 64 + k's code of column cg * 32 + c (low nibble) and row ch * 64 + 32 + k's (high).
std::vector<uint8_t> to_colmajor(const uint8_t* rm, int64_t rows, int64_t cols) {
    const int64_t ng = cols / 32;
    std::vector<uint8_t> cm((size_t) rows * ng * 17, 0);
    for (int64_t cg = 0; cg < ng; ++cg) {
        uint8_t* g = cm.data() + (size_t) cg * rows * 17;
        for (int64_t r = 0; r < rows; ++r) {
            const auto& b = reinterpret_cast<const block_mxfp4*>(rm)[r * ng + cg];
            g[r] = b.e;
            for (int c = 0; c < 32; ++c) {
                const unsigned code = c < 16 ? b.qs[c] & 15 : b.qs[c - 16] >> 4;
                g[rows + (size_t) c * (rows / 2) + (r / 64) * 32 + (r % 32)] |= (uint8_t) (code << ((r % 64) < 32 ? 0 : 4));
            }
        }
    }
    return cm;
}

// colmajor_w4 against the row-major product, bit for bit: [w_rows x w_cols] of 768 x 4096, 128 x 256 and 256 x 512, 1, 8
// and 32 experts of 1..384 rows each, gathered (ids) and not, scattered, into FP32 rows and (once a shape) the
// squared-ReLU planes.
int colmajor_section() {
    struct Shape { int64_t R, C; };
    const int lens[] = {1, 2, 17, 48, 95, 96, 97, 143, 191, 256, 320, 384};
    constexpr int kLens = (int) (sizeof(lens) / sizeof(lens[0]));
    int bad = 0, runs = 0;
    for (const Shape sh : {Shape{768, 4096}, Shape{128, 256}, Shape{256, 512}}) {
        const int64_t R = sh.R, C = sh.C;
        for (const int n : {1, 8, 32}) {
            for (int v = 0; v < (n == 1 ? 3 : 1); ++v) {
                std::vector<int32_t> hb(n + 1, 0);
                for (int j = 0; j < n; ++j)
                    hb[j + 1] = hb[j] + (n == 1 ? (v == 0 ? 1 : v == 1 ? 97 : 384) : lens[(j * 5 + n) % kLens]);
                const int pairs = hb[n], tokens = 384;
                const size_t mat = (size_t) R * (C / 32) * 17, stride = (mat + 64 + 15) / 16 * 16, w_off = 32;
                std::vector<uint8_t> hrm((size_t) n * stride, 0), hcm((size_t) n * stride, 0);
                for (int j = 0; j < n; ++j) {
                    fill_mxfp4(hrm.data() + j * stride + w_off, R, C, 700 + 31 * j + (uint64_t) R);
                    const std::vector<uint8_t> c = to_colmajor(hrm.data() + j * stride + w_off, R, C);
                    std::memcpy(hcm.data() + j * stride + w_off, c.data(), c.size());
                }
                std::mt19937 rng(11 + n + (int) R);
                std::normal_distribution<float> nd(0.0f, 0.5f);
                std::vector<float> hx((size_t) tokens * C);
                for (float& x : hx) x = nd(rng);
                std::vector<int32_t> hids(pairs), hdst(pairs);
                for (int i = 0; i < pairs; ++i) { hids[i] = (i * 37 + 5) % tokens; hdst[i] = pairs - 1 - i; }
                uint8_t *drm, *dcm; float *dx, *dout; void *da, *dap, *dh; int32_t *db, *dids, *ddst, *dblk;
                ck(cudaMalloc(&drm, hrm.size()), "malloc"); ck(cudaMalloc(&dcm, hcm.size()), "malloc");
                ck(cudaMemcpy(drm, hrm.data(), hrm.size(), cudaMemcpyHostToDevice), "copy");
                ck(cudaMemcpy(dcm, hcm.data(), hcm.size(), cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dx, hx.size() * 4), "malloc");
                ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dout, (size_t) pairs * R * 4), "malloc");
                ck(cudaMalloc(&da, mx::act_bytes(tokens, C)), "malloc");
                ck(cudaMalloc(&dap, mx::act_bytes(pairs, C)), "malloc");
                ck(cudaMalloc(&dh, mx::act_bytes(pairs, R)), "malloc");
                ck(cudaMalloc(&db, (n + 1) * 4), "malloc");
                ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dids, pairs * 4), "malloc");
                ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&ddst, pairs * 4), "malloc");
                ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy");
                ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
                mx::plan_blocks_w4(db, n, dblk, nullptr);
                mx::quantize_tokens(dx, tokens, C, C, da, nullptr);
                mx::quantize_rows(dx, dids, pairs, C, C, dap, nullptr);
                mx::Product p{};
                p.stride = stride; p.w_off = w_off; p.w_rows = R; p.w_cols = C; p.n = n; p.bounds = db; p.blk_off = dblk;
                p.blocks = mx::max_blocks_w4(pairs, n); p.dst_ids = ddst; p.dst = dout; p.ld_dst = R; p.w_mxfp4 = true;
                auto out = [&](const mx::Product& q, bool cm) {
                    mx::Product r = q;
                    r.base = cm ? dcm : drm;
                    r.colmajor_w4 = cm;
                    ck(cudaMemset(dout, 0xff, (size_t) pairs * R * 4), "memset");
                    ck(cudaMemset(dh, 0x5a, mx::act_bytes(pairs, R)), "memset");
                    mx::run(r, nullptr);
                    ck(cudaDeviceSynchronize(), "colmajor product");
                    std::vector<uint8_t> h(r.relu2_act ? mx::act_bytes(pairs, R) : (size_t) pairs * R * 4);
                    ck(cudaMemcpy(h.data(), r.relu2_act ? dh : (void*) dout, h.size(), cudaMemcpyDeviceToHost), "copy");
                    return h;
                };
                for (const bool gather : {true, false}) {
                    mx::Product q = p;
                    q.act = gather ? da : dap;
                    q.act_rows = gather ? tokens : pairs;
                    q.ids = gather ? dids : nullptr;
                    ++runs;
                    if (out(q, false) != out(q, true)) {
                        ++bad;
                        std::printf("  colmajor_w4 %lldx%lld n=%d rows=%d %s: DIFFERS\n", (long long) R, (long long) C, n, pairs,
                                    gather ? "gather" : "plain");
                    }
                    if (n == 8 && gather) {   // the squared-ReLU planes too
                        q.dst = nullptr; q.relu2_act = dh; q.relu2_rows = pairs; q.relu2_cap = 2.0f;
                        ++runs;
                        if (out(q, false) != out(q, true)) {
                            ++bad;
                            std::printf("  colmajor_w4 %lldx%lld n=%d relu2 planes: DIFFER\n", (long long) R, (long long) C, n);
                        }
                    }
                }
                for (void* q : {(void*) drm, (void*) dcm, (void*) dx, (void*) dout, da, dap, dh, (void*) db, (void*) dids,
                                (void*) ddst, (void*) dblk})
                    cudaFree(q);
            }
        }
    }
    std::printf("moe_mxfp8 MXFP4 weights column-major: %d of %d products bitwise equal to row-major (768x4096, 128x256, "
                "256x512; 1, 8, 32 experts of 1..384 rows; gather and plain; relu2 planes)\n", runs - bad, runs);
    return bad == 0 && cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// The column-major against the row-major product at [768 x 4096] (the down product's shape), 28 experts of 320 rows:
// us a call, the median of 9 rounds of 20 calls, alternating.
void colmajor_bench() {
    const int n = 28, per = 320, pairs = n * per;
    const int64_t R = 768, C = 4096;
    const size_t stride = ((size_t) R * (C / 32) * 17 + 15) / 16 * 16;
    uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride); cudaMemset(dw, 0x22, (size_t) n * stride);
    void* da; cudaMalloc(&da, mx::act_bytes(pairs, C)); cudaMemset(da, 0x30, mx::act_bytes(pairs, C));
    float* dout; cudaMalloc(&dout, (size_t) pairs * R * 4);
    std::vector<int32_t> hb(n + 1);
    for (int j = 0; j <= n; ++j) hb[j] = j * per;
    int32_t *db, *dblk; cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
    cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::Product p{};
    p.base = dw; p.stride = stride; p.w_rows = R; p.w_cols = C; p.n = n; p.act = da; p.act_rows = pairs; p.bounds = db;
    p.blk_off = dblk; p.blocks = mx::max_blocks_w4(pairs, n); p.dst = dout; p.ld_dst = R; p.w_mxfp4 = true;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    std::vector<float> t[2];
    for (int round = 0; round < 9; ++round)
        for (const bool cm : {false, true}) {
            p.colmajor_w4 = cm;
            mx::run(p, nullptr);
            cudaEventRecord(a);
            for (int i = 0; i < 20; ++i) mx::run(p, nullptr);
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b);
            t[cm].push_back(ms * 1e3f / 20.0f);
        }
    for (auto& v : t) std::sort(v.begin(), v.end());
    const double rm = t[0][4], cmt = t[1][4];
    std::printf("mxfp4 768x4096, 28 experts x 320 rows: row-major %.1f us, column-major %.1f us (%+.1f%%, %.1f TOP/s)\n", rm,
                cmt, 100.0 * (cmt / rm - 1.0), 2.0 * pairs * (double) R * C / (cmt * 1e6));
    for (void* q : {(void*) dw, da, (void*) dout, (void*) db, (void*) dblk}) cudaFree(q);
}

// The MXFP4 product at Mistral 5 Nano's shapes: 8,192 tokens x 10 experts over 512 experts, up [4096 x 768] and down
// [768 x 4096].
void mxfp4_bench() {
    const int n = 512, rows = 8192, pairs = rows * 10, L = 768, F = 4096;
    const size_t up = (size_t) F * (L / 32) * 17, dn = (size_t) L * (F / 32) * 17, stride = (up + dn + 15) / 16 * 16;
    uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride + 64); cudaMemset(dw, 0x22, (size_t) n * stride);
    void *dax, *dah; cudaMalloc(&dax, mx::act_bytes(rows, L)); cudaMalloc(&dah, mx::act_bytes(pairs, F));
    cudaMemset(dax, 0x30, mx::act_bytes(rows, L)); cudaMemset(dah, 0x30, mx::act_bytes(pairs, F));
    float* dout; cudaMalloc(&dout, (size_t) pairs * F * 4);
    std::vector<int32_t> hb(n + 1), hids(pairs);
    for (int j = 0; j <= n; ++j) hb[j] = (int) ((int64_t) j * pairs / n);
    for (int i = 0; i < pairs; ++i) hids[i] = i % rows;
    int32_t *db, *dids, *dblk;
    cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&dblk, (n + 1) * 4);
    cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
    mx::plan_blocks_w4(db, n, dblk, nullptr);
    mx::Product u{};
    u.base = dw; u.stride = stride; u.w_rows = F; u.w_cols = L; u.n = n; u.act = dax; u.act_rows = rows; u.bounds = db;
    u.blk_off = dblk; u.blocks = mx::max_blocks_w4(pairs, n); u.ids = dids; u.dst = dout; u.ld_dst = F; u.w_mxfp4 = true;
    mx::Product d = u;
    d.w_off = up; d.w_rows = L; d.w_cols = F; d.act = dah; d.act_rows = pairs; d.ids = nullptr; d.ld_dst = L;
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (const mx::Product* pr : {&u, &d}) {
        mx::run(*pr, nullptr);
        cudaEventRecord(a);
        for (int i = 0; i < 5; ++i) mx::run(*pr, nullptr);
        cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); ms /= 5.0f;
        std::printf("mxfp4 %-4s 8192 tok x 10 of 512: %7.1f us (%5.1f TOP/s)\n", pr == &u ? "up" : "down", ms * 1e3,
                    2.0 * pairs * (double) L * F / (ms * 1e9));
    }
    for (void* q : {(void*) dw, dax, dah, (void*) dout, (void*) db, (void*) dids, (void*) dblk}) cudaFree(q);
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;

    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const int E = 2304, F = 1152, n = 128, rows = 4096, k_used = 8, pairs = rows * k_used;
        const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
        const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
        const size_t blob = gu_bytes + d_bytes;
        const size_t stride = ((blob + 15) / 16) * 16;
        uint8_t* dw; cudaMalloc(&dw, (size_t) n * stride + 64); cudaMemset(dw, 0x38, (size_t) n * stride);
        float *dx, *dout; cudaMalloc(&dx, (size_t) rows * E * 4); cudaMalloc(&dout, (size_t) pairs * E * 4);
        uint16_t* dh16; cudaMalloc(&dh16, (size_t) pairs * F * 2);
        void *da_x, *da_h;
        cudaMalloc(&da_x, mx::act_bytes(rows, E));
        cudaMalloc(&da_h, mx::act_bytes(pairs, F));
        std::vector<int32_t> hb(n + 1), hids(pairs), hdst(pairs);
        for (int j = 0; j <= n; ++j) hb[j] = j * (pairs / n);
        for (int i = 0; i < pairs; ++i) { hids[i] = i % rows; hdst[i] = i; }
        int32_t *db, *dids, *ddst, *dtile, *dblk;
        cudaMalloc(&db, (n + 1) * 4); cudaMalloc(&dids, pairs * 4); cudaMalloc(&ddst, pairs * 4);
        cudaMalloc(&dtile, (n + 1) * 4); cudaMalloc(&dblk, (n + 1) * 4);
        cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice);
        mx::plan_blocks(db, n, dblk, nullptr);

        mx::Product gu{};
        gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
        gu.act = da_x; gu.act_rows = rows; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
        gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;

        mx::Product dn{};
        dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
        dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
        dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;

        mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
        mx::run(gu, nullptr);
        mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
        mx::run(dn, nullptr);
        cudaDeviceSynchronize();

        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
        auto meas = [&](const char* label, double ops, auto fn) {
            cudaEventRecord(a);
            for (int i = 0; i < 10; ++i) fn();
            cudaEventRecord(b); cudaEventSynchronize(b);
            float ms; cudaEventElapsedTime(&ms, a, b); ms /= 10.0f;
            std::printf("%-14s: %7.1f us (%5.1f TOP/s)\n", label, ms * 1e3, ops / (ms * 1e9));
        };
        meas("quant_x", 0.0, [&]{ mx::quantize_tokens(dx, rows, E, E, da_x, nullptr); });
        meas("gu+swiglu", 2.0 * pairs * (2 * F) * E, [&]{ mx::run(gu, nullptr); });
        meas("quant_h16", 0.0, [&]{ mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr); });
        meas("down", 2.0 * pairs * E * F, [&]{ mx::run(dn, nullptr); });
        meas("full_layer", 2.0 * pairs * (3 * F) * E, [&]{
            mx::quantize_tokens(dx, rows, E, E, da_x, nullptr);
            mx::run(gu, nullptr);
            mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
            mx::run(dn, nullptr);
        });
        mxfp4_bench();
        return 0;
    }

    // Full parity test: 3 experts, uneven row counts (0, 67, 135 rows -> tests 0-row, 1-tile, 2-tile, tail masking)
    const int E = 256, F = 128, n = 3, tokens = 91;
    const int counts[3] = {0, 67, 271};
    const int pairs = counts[0] + counts[1] + counts[2];
    const size_t gu_bytes = (size_t) (2 * F) * (E / 128) * sizeof(block_mxfp8);
    const size_t d_bytes = (size_t) E * (F / 128) * sizeof(block_mxfp8);
    const size_t stride = ((gu_bytes + d_bytes + 15) / 16) * 16;

    std::vector<uint8_t> hw((size_t) n * stride + 64, 0);
    for (int j = 0; j < n; ++j) {
        std::vector<uint8_t> tmp(gu_bytes + d_bytes);
        fill_blocks(tmp, 100 + j);
        std::memcpy(hw.data() + j * stride, tmp.data(), tmp.size());
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> hx((size_t) tokens * E);
    for (float& v : hx) v = nd(rng);
    std::vector<int32_t> hb = {0, counts[0], counts[0] + counts[1], pairs};
    std::vector<int32_t> hids(pairs), hdst(pairs);
    for (int i = 0; i < pairs; ++i) { hids[i] = (i * 17 + 3) % tokens; hdst[i] = pairs - 1 - i; }

    uint8_t* dw; float *dx, *dout; uint16_t* dh16; void *da_x, *da_h;
    int32_t *db, *dids, *ddst, *dtile, *dblk;
    ck(cudaMalloc(&dw, hw.size()), "malloc dw"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy dw");
    ck(cudaMalloc(&dx, hx.size() * 4), "malloc dx"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMalloc(&dh16, (size_t) pairs * F * 2), "malloc dh16");
    ck(cudaMalloc(&dout, (size_t) pairs * E * 4), "malloc dout");
    ck(cudaMalloc(&da_x, mx::act_bytes(tokens, E)), "malloc da_x");
    ck(cudaMalloc(&da_h, mx::act_bytes(pairs, F)), "malloc da_h");
    ck(cudaMalloc(&db, 4 * 4), "malloc db"); ck(cudaMemcpy(db, hb.data(), 16, cudaMemcpyHostToDevice), "copy db");
    ck(cudaMalloc(&dids, pairs * 4), "malloc dids"); ck(cudaMemcpy(dids, hids.data(), pairs * 4, cudaMemcpyHostToDevice), "copy dids");
    ck(cudaMalloc(&ddst, pairs * 4), "malloc ddst"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "copy ddst");
    ck(cudaMalloc(&dtile, 16), "malloc dtile"); ck(cudaMalloc(&dblk, 16), "malloc dblk");

    mx::plan_blocks(db, n, dblk, nullptr);
    mx::quantize_tokens(dx, tokens, E, E, da_x, nullptr);

    mx::Product gu{};
    gu.base = dw; gu.stride = stride; gu.w_off = 0; gu.w_rows = 2 * F; gu.w_cols = E; gu.n = n;
    gu.act = da_x; gu.act_rows = tokens; gu.bounds = db; gu.blk_off = dblk; gu.blocks = mx::max_blocks(pairs, n);
    gu.ids = dids; gu.dst_f16 = dh16; gu.ld_dst = F; gu.swiglu = true; gu.gate_softcap = 15.0f; gu.up_softcap = 15.0f;
    mx::run(gu, nullptr);

    mx::quantize_f16(dh16, pairs, F, F, da_h, nullptr);
    mx::Product dn{};
    dn.base = dw; dn.stride = stride; dn.w_off = gu_bytes; dn.w_rows = E; dn.w_cols = F; dn.n = n;
    dn.act = da_h; dn.act_rows = pairs; dn.bounds = db; dn.blk_off = dblk; dn.blocks = mx::max_blocks(pairs, n);
    dn.dst_ids = ddst; dn.dst = dout; dn.ld_dst = E; dn.swiglu = false;
    mx::run(dn, nullptr);
    ck(cudaDeviceSynchronize(), "sync parity");

    // Read back quantized activations and outputs and compare against double-precision CPU reference on the exact same MXFP8 codes
    const size_t ax_bytes = mx::act_bytes(tokens, E);
    const size_t ah_bytes = mx::act_bytes(pairs, F);
    std::vector<uint8_t> hax(ax_bytes), hah(ah_bytes);
    std::vector<uint16_t> hh16((size_t) pairs * F);
    std::vector<float> hout((size_t) pairs * E);
    ck(cudaMemcpy(hax.data(), da_x, ax_bytes, cudaMemcpyDeviceToHost), "copy hax");
    ck(cudaMemcpy(hah.data(), da_h, ah_bytes, cudaMemcpyDeviceToHost), "copy hah");
    ck(cudaMemcpy(hh16.data(), dh16, hh16.size() * 2, cudaMemcpyDeviceToHost), "copy hh16");
    ck(cudaMemcpy(hout.data(), dout, hout.size() * 4, cudaMemcpyDeviceToHost), "copy hout");

    const size_t ax_soff = ((size_t) tokens * E + 15) & ~(size_t) 15;
    const size_t ah_soff = ((size_t) pairs * F + 15) & ~(size_t) 15;
    auto dot_row = [](const uint8_t* ac, const uint8_t* as, const block_mxfp8* wb, int cols, double* abs_sum = nullptr) {
        double sum = 0.0, mag = 0.0;
        for (int b = 0; b < cols / 128; ++b) {
            for (int sb = 0; sb < 4; ++sb) {
                double d_a = ue8m0_d(as[b * 4 + sb]);
                double d_w = ue8m0_d(wb[b].d[sb]);
                double part = 0.0, part_mag = 0.0;
                for (int k = 0; k < 32; ++k) {
                    const double p = e4m3_d(ac[b * 128 + sb * 32 + k]) * e4m3_d(wb[b].qs[sb * 32 + k]);
                    part += p;
                    part_mag += std::abs(p);
                }
                sum += part * d_a * d_w;
                mag += part_mag * d_a * d_w;
            }
        }
        if (abs_sum) *abs_sum = mag;
        return sum;
    };

    double max_h_err = 0.0, max_d_err = 0.0;
    double max_h_mag = 0.0, max_d_mag = 0.0;
    int non_finite = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w_gu = hw.data() + j * stride;
        const uint8_t* w_dn = w_gu + gu_bytes;
        const int row_blks_gu = E / 128, row_blks_dn = F / 128;
        for (int i = hb[j]; i < hb[j + 1]; ++i) {
            const int tk = hids[i];
            for (int r = 0; r < F; ++r) {
                double mag_g = 0.0, mag_u = 0.0;
                const double g = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + r * row_blks_gu, E, &mag_g);
                const double u = dot_row(hax.data() + tk * E, hax.data() + ax_soff + tk * (E / 32),
                                         reinterpret_cast<const block_mxfp8*>(w_gu) + (F + r) * row_blks_gu, E, &mag_u);
                const double sig_g = 1.0 / (1.0 + std::exp(-g));
                const double g_cap = 15.0 * std::tanh(g / 15.0), u_cap = 15.0 * std::tanh(u / 15.0);
                const double ref_h = g_cap * sig_g * u_cap;
                const double got_h = h2d(hh16[(size_t) i * F + r]);
                const double err = std::abs(got_h - ref_h) / std::max(1.0, std::abs(ref_h));
                const double dg = std::abs(mag_g * (sig_g * (1.0 / std::pow(std::cosh(g / 15.0), 2.0)) + g_cap * sig_g * (1.0 - sig_g)) * u_cap);
                const double du = std::abs(mag_u * (g_cap * sig_g) * (1.0 / std::pow(std::cosh(u / 15.0), 2.0)));
                const double err_mag = std::abs(got_h - ref_h) / std::max(1.0, std::max(std::abs(ref_h), dg + du));
                if (!std::isfinite(got_h) || !std::isfinite(err) || !std::isfinite(err_mag)) ++non_finite;
                else {
                    max_h_err = std::max(max_h_err, err);
                    max_h_mag = std::max(max_h_mag, err_mag);
                }
            }
            const int out_r = hdst[i];
            for (int r = 0; r < E; ++r) {
                double mag_d = 0.0;
                const double ref_d = dot_row(hah.data() + i * F, hah.data() + ah_soff + i * (F / 32),
                                             reinterpret_cast<const block_mxfp8*>(w_dn) + r * row_blks_dn, F, &mag_d);
                const double got_d = (double) hout[(size_t) out_r * E + r];
                const double err = std::abs(got_d - ref_d) / std::max(1.0, std::abs(ref_d));
                const double err_mag = std::abs(got_d - ref_d) / std::max(mag_d, 1e-30);
                if (!std::isfinite(got_d) || !std::isfinite(err) || !std::isfinite(err_mag)) ++non_finite;
                else {
                    max_d_err = std::max(max_d_err, err);
                    max_d_mag = std::max(max_d_mag, err_mag);
                }
            }
        }
    }
    ck(cudaGetLastError(), "final");
#if BASALT_CUDA_CC >= 100
    std::printf("moe_mxfp8 parity: max_h_rel=%.3e (fp16), max_down_rel=%.3e (fp32), non_finite=%d\n", max_h_err, max_d_err, non_finite);
    if (non_finite > 0 || !std::isfinite(max_h_err) || !std::isfinite(max_d_err) || max_h_err > 2e-3 || max_d_err > 2e-5) {
        std::printf("FAIL parity!\n");
        return 1;
    }
#else
    std::printf("moe_mxfp8 parity (sm_89 FP22): max_h_mag=%.3e, max_down_mag=%.3e, non_finite=%d\n",
                max_h_mag, max_d_mag, non_finite);
    if (non_finite > 0 || !std::isfinite(max_h_mag) || !std::isfinite(max_d_mag) || max_h_mag > 2e-3 || max_d_mag > 2e-3) {
        std::printf("FAIL parity!\n");
        return 1;
    }
#endif
    // Five slices per row cycle the row starts through all four offsets inside a 16-byte segment.
    if (mxfp4_section(512) != 0 || mxfp4_section(640) != 0 || !resident_down()) {
        std::printf("FAIL MXFP4 weights!\n");
        return 1;
    }
    if (colmajor_section() != 0) {
        std::printf("FAIL MXFP4 column-major weights!\n");
        return 1;
    }
    // Weighted scatter-add (dst_tok + dst_weights) parity vs explicit scatter + host weighted sum.
    {
        const int R = 768, C = 4096, tokens = 128, n = 16, k = 5, pairs = tokens * k;
        const size_t mat = (size_t) R * (C / 32) * sizeof(block_mxfp4);
        const size_t stride = (mat + 15) / 16 * 16;
        std::vector<uint8_t> hw((size_t) n * stride, 0), hw_cm((size_t) n * stride, 0);
        for (int j = 0; j < n; ++j) {
            fill_mxfp4(hw.data() + j * stride, R, C, 700 + j);
            const std::vector<uint8_t> c = to_colmajor(hw.data() + j * stride, R, C);
            std::memcpy(hw_cm.data() + j * stride, c.data(), c.size());
        }
        std::mt19937 rng2(77);
        std::normal_distribution<float> nd2(0.0f, 0.5f);
        std::vector<float> hx((size_t) pairs * C), hrw(pairs);
        for (float& v : hx) v = nd2(rng2);
        for (float& v : hrw) v = 0.05f + 0.3f * std::abs(nd2(rng2));
        std::vector<int32_t> hb(n + 1, 0), htok(pairs), hdst(pairs);
        for (int j = 0; j < n; ++j) hb[j + 1] = hb[j] + pairs / n;
        for (int i = 0; i < pairs; ++i) { htok[i] = i % tokens; hdst[i] = (i * 13 + 5) % pairs; }
        uint8_t *dw, *dw_cm; float *dx, *drw, *dref, *dsum; void* da; int32_t *db, *dtok, *ddst, *dblk;
        ck(cudaMalloc(&dw, hw.size()), "malloc"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&dw_cm, hw_cm.size()), "malloc");
        ck(cudaMemcpy(dw_cm, hw_cm.data(), hw_cm.size(), cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&dx, hx.size() * 4), "malloc"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&drw, pairs * 4), "malloc"); ck(cudaMemcpy(drw, hrw.data(), pairs * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&dref, (size_t) pairs * R * 4), "malloc");
        ck(cudaMalloc(&dsum, (size_t) tokens * R * 4), "malloc");
        ck(cudaMalloc(&da, mx::act_bytes(pairs, C)), "malloc");
        ck(cudaMalloc(&db, (n + 1) * 4), "malloc"); ck(cudaMemcpy(db, hb.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&dtok, pairs * 4), "malloc"); ck(cudaMemcpy(dtok, htok.data(), pairs * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&ddst, pairs * 4), "malloc"); ck(cudaMemcpy(ddst, hdst.data(), pairs * 4, cudaMemcpyHostToDevice), "cp");
        ck(cudaMalloc(&dblk, (n + 1) * 4), "malloc");
        mx::plan_blocks_w4(db, n, dblk, nullptr);
        mx::quantize_tokens(dx, pairs, C, C, da, nullptr);
        mx::Product pr{};
        pr.base = dw; pr.stride = stride; pr.w_rows = R; pr.w_cols = C; pr.n = n; pr.act = da; pr.act_rows = pairs;
        pr.bounds = db; pr.blk_off = dblk; pr.blocks = mx::max_blocks_w4(pairs, n); pr.dst_ids = ddst; pr.dst = dref;
        pr.ld_dst = R; pr.w_mxfp4 = true;
        mx::run(pr, nullptr);
        std::vector<float> href((size_t) pairs * R), hsum((size_t) tokens * R);
        ck(cudaMemcpy(href.data(), dref, href.size() * 4, cudaMemcpyDeviceToHost), "cp");
        std::vector<double> exp_sum((size_t) tokens * R, 0.0);
        for (int i = 0; i < pairs; ++i)
            for (int r = 0; r < R; ++r)
                exp_sum[(size_t) htok[i] * R + r] += (double) href[(size_t) hdst[i] * R + r] * (double) hrw[hdst[i]];
        double worst_rm = 0.0, worst_cm = 0.0;
        for (const bool cm : {false, true}) {
            ck(cudaMemset(dsum, 0, (size_t) tokens * R * 4), "zero");
            mx::Product pa = pr;
            pa.base = cm ? dw_cm : dw;
            pa.colmajor_w4 = cm;
            pa.dst_tok = dtok;
            pa.dst_weights = drw;
            pa.dst = dsum;
            mx::run(pa, nullptr);
            ck(cudaDeviceSynchronize(), "scatter-add");
            ck(cudaMemcpy(hsum.data(), dsum, hsum.size() * 4, cudaMemcpyDeviceToHost), "cp");
            double worst = 0.0;
            for (size_t i = 0; i < exp_sum.size(); ++i)
                worst = std::max(worst, std::abs((double) hsum[i] - exp_sum[i]) / std::max(1.0, std::abs(exp_sum[i])));
            (cm ? worst_cm : worst_rm) = worst;
        }
        std::printf("moe_mxfp8 weighted scatter-add: row-major max_rel=%.3e, colmajor_w4 max_rel=%.3e\n", worst_rm,
                    worst_cm);
        for (void* q : {(void*) dw, (void*) dw_cm, (void*) dx, (void*) drw, (void*) dref, (void*) dsum, da,
                        (void*) db, (void*) dtok, (void*) ddst, (void*) dblk})
            cudaFree(q);
        if (worst_rm > 2e-6 || worst_cm > 2e-6) { std::printf("FAIL weighted scatter-add!\n"); return 1; }
    }
    // UE8M0 0xFF sentinel blocks must contribute literal 0.0f across all four weight layouts even with
    // non-zero weight codes and large activations (where clamping 0xFF to 0x00 = 2^-127 leaks ~1e-5).
    {
        namespace sectors = basalt::kernels::cpu::sectors;
        constexpr int R = 768, C = 4096, rows = 16;
        std::vector<float> hx((size_t) rows * C, 1.0e30f);
        const int32_t hb[2] = {0, rows};
        float *dx, *dout; void* da; int32_t *db, *dblk4, *dblk8;
        ck(cudaMalloc(&dx, hx.size() * 4), "zb dx");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "zb dx cp");
        ck(cudaMalloc(&da, mx::act_bytes(rows, C)), "zb da");
        ck(cudaMalloc(&dout, (size_t) rows * R * 4), "zb out");
        ck(cudaMalloc(&db, sizeof(hb)), "zb db");
        ck(cudaMemcpy(db, hb, sizeof(hb), cudaMemcpyHostToDevice), "zb db cp");
        ck(cudaMalloc(&dblk4, sizeof(hb)), "zb blk4");
        ck(cudaMalloc(&dblk8, sizeof(hb)), "zb blk8");
        mx::quantize_tokens(dx, rows, C, C, da, nullptr);
        mx::plan_blocks_w4(db, 1, dblk4, nullptr);
        mx::plan_blocks(db, 1, dblk8, nullptr);

        auto run_zb = [&](const std::vector<uint8_t>& hw, bool w4, bool cm, bool sec) {
            uint8_t* dw;
            ck(cudaMalloc(&dw, hw.size()), "zb dw");
            ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "zb dw cp");
            ck(cudaMemset(dout, 0xff, (size_t) rows * R * 4), "zb clear");
            mx::Product pr{};
            pr.base = dw; pr.stride = hw.size(); pr.w_rows = R; pr.w_cols = C; pr.n = 1;
            pr.act = da; pr.act_rows = rows; pr.bounds = db;
            pr.blk_off = w4 ? dblk4 : dblk8;
            pr.blocks = w4 ? mx::max_blocks_w4(rows, 1) : mx::max_blocks(rows, 1);
            pr.dst = dout; pr.ld_dst = R; pr.w_mxfp4 = w4; pr.colmajor_w4 = cm; pr.down_sectors = sec;
            mx::run(pr, nullptr);
            std::vector<float> hy((size_t) rows * R);
            ck(cudaMemcpy(hy.data(), dout, hy.size() * 4, cudaMemcpyDeviceToHost), "zb out cp");
            cudaFree(dw);
            float max_abs = 0.0f;
            for (float v : hy) {
                if (!std::isfinite(v)) return INFINITY;
                max_abs = std::max(max_abs, std::abs(v));
            }
            return max_abs;
        };

        std::vector<uint8_t> w4_rm((size_t) R * (C / 32) * sizeof(block_mxfp4), 0x77);
        for (size_t i = 0; i < (size_t) R * (C / 32); ++i)
            reinterpret_cast<block_mxfp4*>(w4_rm.data())[i].e = 255;
        const std::vector<uint8_t> w4_cm = to_colmajor(w4_rm.data(), R, C);
        std::vector<uint8_t> w4_sec(sectors::kPlane, 0x77);
        for (size_t off = 0; off < w4_sec.size(); off += sectors::kParity)
            std::memset(w4_sec.data() + off, 0xff, 4096);
        std::vector<uint8_t> w8((size_t) R * (C / 128) * sizeof(block_mxfp8), 0x7e);
        for (size_t i = 0; i < (size_t) R * (C / 128); ++i)
            std::memset(reinterpret_cast<block_mxfp8*>(w8.data())[i].d, 0xff, 4);

        const float e_rm = run_zb(w4_rm, true, false, false);
        const float e_cm = run_zb(w4_cm, true, true, false);
        const float e_sec = run_zb(w4_sec, true, false, true);
        const float e_mx8 = run_zb(w8, false, false, false);
        for (void* q : {(void*) dx, da, (void*) dout, (void*) db, (void*) dblk4, (void*) dblk8}) cudaFree(q);
        std::printf("moe_mxfp8 UE8M0 0xFF zero-block: w4=%.3e cm=%.3e sectors=%.3e mxfp8=%.3e\n", e_rm, e_cm, e_sec, e_mx8);
        if (e_rm != 0.0f || e_cm != 0.0f || e_sec != 0.0f || e_mx8 != 0.0f) {
            std::printf("FAIL UE8M0 0xFF zero-block!\n");
            return 1;
        }
    }
    mxfp4_bench();
    colmajor_bench();
    std::printf("moe_mxfp8_test: PASS\n");
    return 0;
}
