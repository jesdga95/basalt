// tests/kernels/mx8_dense_test.cpp - prefill::mxfp8::dense (TMA tiles over the weights' 132-byte blocks, persistent CTAs)
// against moe_mxfp8::run with n = 1 (one launch an output, the same numerics) on Qwen4-35B-A3B's dense projection
// shapes and Mistral 5 Nano's plain products, on the same activation planes (quantize_f16):
//
//   - every output bit for bit, at T = 4096, 8192, 16384, a ragged T (3000 + 77) and T below one warp's 16 tokens (1,
//     13), with 16-byte runs and with a row pitch that takes the pairwise stores: FP32 against moe_mxfp8's FP32 sums,
//     BF16 against those sums rounded to nearest even on the host; the FP32 rows at T = 4096 also against frozen hashes
//     (moe_mxfp8 n = 1's, main); one launch with the most outputs it takes (kDenseMaxOut);
//   - NaN and infinite activations: the same bits as moe_mxfp8 n = 1, and only the tokens that hold them change;
//   - which shapes the product takes (dense_fits): K not a multiple of 512 (640, 1152), rows not whole 128-row tiles,
//     misaligned or odd-pitched outputs go to the caller's dequantizing path;
//   - a token's row: the same bits at T = 3077 as at T = 16384 (batch width), and the same bits when its window starts
//     100 tokens later (position);
//   - sampled token rows against a CPU double reference (the blocks dequantized, the sums in double): on the activation
//     planes the kernel reads (its own error), on the FP16 activations (with the activation rounding), and the
//     dequantizing path it replaces (dequant_f16, then a cuBLAS FP16 product with FP32 sums) on the FP16 activations;
//     max absolute error, max abs over the reference's largest magnitude, and the largest elementwise relative error
//     (over values with |ref| >= 1e-3 of the largest);
//   - --bench: us a call and TFLOP/s at T = 4096, 8192, 16384: moe_mxfp8 n = 1 (an output a launch), the TMA product,
//     the activation quantize, and for the Qwen4 shapes the dequantizing path (dequant_f16 of the blocks + a cuBLAS
//     FP16 product with FP32 sums, every call), which qwen4exp takes for the products dense_fits refuses.
// Exit 77 without a GPU.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mx8_dense_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Shape {
    const char* name;
    int64_t K;
    std::vector<int64_t> N;
};
// Qwen4-35B-A3B's dense projections (several outputs of one X), then Mistral 5 Nano's plain products (one each)
const std::vector<Shape> kShapes = {
    {"gdn qkv+z", 2048, {8192, 4096}},
    {"attn q+k+v", 2048, {8192, 512, 512}},
    {"out", 4096, {2048}},
    {"z", 2048, {4096}},
    {"m5 gdp in", 3072, {18432}},
    {"m5 qkv", 3072, {4608}},
    {"m5 idx q", 3072, {512}},
    {"m5 sh up", 3072, {4096}},
    {"m5 ffn up", 3072, {12288}},
    {"m5 out", 4096, {3072}},
    {"m5 gdp out", 3072, {3072}},
    {"m5 down", 12288, {3072}},
    {"m5 K 1536", 1536, {3072}},
    {"5 outputs", 2048, {2048, 512, 512, 1024, 256}},
};

// FP32 output rows at T = 4096 (pitch N), FNV-1a 64, from moe_mxfp8::run n = 1 (main's kernel) on this test's inputs
const std::vector<std::pair<std::string, uint64_t>> kFrozen = {
    {"gdn qkv+z/0", 0x76c2b3e50ef0202cull},
    {"gdn qkv+z/1", 0x85ad2f0779fef372ull},
    {"attn q+k+v/0", 0x77415bd940871475ull},
    {"attn q+k+v/1", 0xbdf2469671da3b9full},
    {"attn q+k+v/2", 0x04bcac709e84212eull},
    {"out/0", 0xf00c060f4de46fc8ull},
    {"z/0", 0xa6e917b719821642ull},
    {"m5 gdp in/0", 0xb955c12881d73590ull},
    {"m5 qkv/0", 0xf5c0f310d1fc2d0aull},
    {"m5 idx q/0", 0x8d20a2376b307840ull},
    {"m5 sh up/0", 0xdb94e4120445a115ull},
    {"m5 ffn up/0", 0xefb147cedc382536ull},
    {"m5 out/0", 0x1cfcb10c747e708bull},
    {"m5 gdp out/0", 0xd327dfce8ff4dc0aull},
    {"m5 down/0", 0x76c1becf313c2ef6ull},
    {"m5 K 1536/0", 0x7078e59e2d6f1211ull},
    {"5 outputs/0", 0x8d079dff705f1097ull},
    {"5 outputs/1", 0xe647b3cbbd9062b4ull},
    {"5 outputs/2", 0x651ea55fb87a7fc4ull},
    {"5 outputs/3", 0x1f8d55c7a6918f2cull},
    {"5 outputs/4", 0xd34ee7f4a115cd11ull},
};

// realistic MXFP8 weight blocks: scales 2^-12 .. 2^-7, codes random (no NaN code), a few NaN scale bytes
void fill_blocks(std::vector<uint8_t>& b, std::mt19937& rng) {
    for (size_t i = 0; i < b.size() / 132; ++i) {
        uint8_t* blk = b.data() + i * 132;
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (115 + rng() % 6);
        if (rng() % 50000 == 0) blk[rng() % 4] = 0xFF;
        for (int k = 4; k < 132; ++k) {
            uint8_t c = (uint8_t) rng();
            if ((c & 0x7F) == 0x7F) c = 0x38;
            b[i * 132 + k] = c;
        }
    }
}
// FP16 activations with block magnitudes from 2^-8 to 2^6, some all-zero blocks
void fill_x(std::vector<uint16_t>& x, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < x.size(); i += 32) {
        const int r = (int) (rng() % 64);
        const float m = r == 0 ? 0.0f : std::ldexp(1.0f, (int) (rng() % 15) - 8);
        for (int k = 0; k < 32; ++k) {
            const __half h = __float2half(nd(rng) * m);
            x[i + k] = *reinterpret_cast<const uint16_t*>(&h);
        }
    }
}

struct Bufs {
    std::vector<uint8_t*> w;
    uint16_t* x = nullptr;
    void* act = nullptr;
    int32_t* bounds = nullptr;   // {0, T} then the block plan
    std::vector<void*> y_n1, y_tma;
    uint16_t* wh = nullptr;      // --bench: the largest weight dequantized to FP16
    cublasHandle_t blas = nullptr;
};

// moe_mxfp8::run with n = 1, an output a launch, FP32 sums (the oracle of both output types)
void per_output(const Shape& s, const Bufs& b, int64_t T, int64_t pad, const std::vector<void*>& y) {
    const int32_t hb[2] = {0, (int32_t) T};
    ck(cudaMemcpy(b.bounds, hb, 8, cudaMemcpyHostToDevice), "bounds");
    mx::plan_blocks(b.bounds, 1, b.bounds + 2, nullptr);
    for (size_t i = 0; i < s.N.size(); ++i) {
        mx::Product p;
        p.base = b.w[i];
        p.w_rows = s.N[i];
        p.w_cols = s.K;
        p.n = 1;
        p.act = b.act;
        p.act_rows = T;
        p.bounds = b.bounds;
        p.blk_off = b.bounds + 2;
        p.blocks = mx::max_blocks(T, 1);
        p.ld_dst = s.N[i] + pad;
        p.dst = static_cast<float*>(y[i]);
        mx::run(p, nullptr);
    }
}
void tma_path(const Shape& s, const Bufs& b, int64_t T, bool bf16, int64_t pad, const std::vector<void*>& y) {
    mx::DenseOut o[mx::kDenseMaxOut];
    for (size_t i = 0; i < s.N.size(); ++i) o[i] = {b.w[i], s.N[i], y[i], s.N[i] + pad};
    mx::dense(o, (int) s.N.size(), s.K, b.act, T, bf16, nullptr);
}

// the outputs at T tokens, a value at a time: `a_f32` FP32 rows (rounded to BF16, nearest even, when `bf16`), else rows
// of the type `bf16` names; `b` rows of that type. Returns the mismatching values and the largest difference.
struct Cmp {
    int64_t bad = 0, total = 0;
    double maxd = 0.0;
};
uint16_t bf16_rne(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((u >> 16) | 0x40u);   // NaN stays NaN
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
float as_f32(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// value i of rows of `esz`-byte elements, as bits of the compared type (BF16 bits when `bf16`)
uint32_t bits(const std::vector<uint8_t>& v, size_t i, size_t esz, bool bf16) {
    if (esz == 2) return (uint32_t) (v[2 * i] | (v[2 * i + 1] << 8));
    uint32_t u;
    std::memcpy(&u, v.data() + 4 * i, 4);
    return bf16 ? bf16_rne(as_f32(u)) : u;
}
float value(uint32_t b, bool bf16) { return bf16 ? as_f32(b << 16) : as_f32(b); }
void compare(const Shape& s, const std::vector<void*>& ya, bool a_f32, const std::vector<void*>& yb, int64_t rows, bool bf16,
             int64_t pad, Cmp& c) {
    const size_t ea = a_f32 || !bf16 ? 4 : 2, eb = bf16 ? 2 : 4;
    for (size_t i = 0; i < s.N.size(); ++i) {
        const int64_t ld = s.N[i] + pad;
        std::vector<uint8_t> a((size_t) rows * ld * ea), b((size_t) rows * ld * eb);
        ck(cudaMemcpy(a.data(), ya[i], a.size(), cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(b.data(), yb[i], b.size(), cudaMemcpyDeviceToHost), "d2h");
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t r = 0; r < s.N[i]; ++r) {
                const size_t k = (size_t) (t * ld + r);
                ++c.total;
                const uint32_t va = bits(a, k, ea, bf16), vb = bits(b, k, eb, bf16);
                if (va != vb) {
                    ++c.bad;
                    c.maxd = std::max(c.maxd, (double) std::fabs(value(va, bf16) - value(vb, bf16)));
                }
            }
    }
}
// FNV-1a 64 over an output's FP32 rows [rows][N] (pitch N)
uint64_t fnv(const void* dev, int64_t rows, int64_t N) {
    std::vector<uint8_t> h((size_t) rows * N * 4);
    ck(cudaMemcpy(h.data(), dev, h.size(), cudaMemcpyDeviceToHost), "hash");
    uint64_t x = 1469598103934665603ull;
    for (uint8_t v : h) x = (x ^ v) * 1099511628211ull;
    return x;
}

// E4M3 code -> value; UE8M0 byte -> 2^(e - 127), 0xFF as 0 (as the dequantizing path reads it)
double e4m3(uint8_t c) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3))); }
double ue8m0(uint8_t e) { return e == 0xFF ? 0.0 : std::ldexp(1.0, (int) e - 127); }
double h2d(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return (double) __half2float(h);
}

struct Err {
    double max_abs = 0.0, max_ref = 0.0;
    std::vector<std::pair<double, double>> v;   // (|got - ref|, |ref|)
    void add(double got, double ref) {
        max_abs = std::max(max_abs, std::fabs(got - ref));
        max_ref = std::max(max_ref, std::fabs(ref));
        v.emplace_back(std::fabs(got - ref), std::fabs(ref));
    }
    double rel() const { return max_ref > 0.0 ? max_abs / max_ref : max_abs; }
    // the largest elementwise |got - ref| / |ref| over the values with |ref| >= 1e-3 of the largest
    double rel_elem() const {
        double m = 0.0;
        for (const auto& [d, r] : v)
            if (r >= 1e-3 * max_ref && r > 0.0) m = std::max(m, d / r);
        return m;
    }
};

// Sampled token rows of every output at T tokens against the CPU double reference: the TMA product (FP32, `y_tma`) on
// the planes it read and on the FP16 activations, and the dequantizing path (dequant_f16 + cublasGemmEx) on the FP16
// activations. Returns whether the TMA product is within FP32 summation error of the reference on its own planes.
bool reference(const Shape& s, const std::vector<std::vector<uint8_t>>& hw, const std::vector<uint16_t>& hx,
               const Bufs& b, int64_t T) {
    const int64_t K = s.K;
    std::vector<int64_t> toks;
    for (int64_t i = 0; i < 96; ++i) toks.push_back(i * (T - 1) / 95);
    // the activation planes the kernel read, decoded
    std::vector<uint8_t> act(mx::act_bytes(T, K));
    ck(cudaMemcpy(act.data(), b.act, act.size(), cudaMemcpyDeviceToHost), "act");
    const size_t soff = mx::scale_off(T, K);
    std::vector<double> xq((size_t) toks.size() * K), xh((size_t) toks.size() * K);
    for (size_t i = 0; i < toks.size(); ++i)
        for (int64_t k = 0; k < K; ++k) {
            const int64_t t = toks[i];
            xq[i * K + k] = e4m3(act[(size_t) t * K + k]) * ue8m0(act[soff + (size_t) t * (K / 32) + k / 32]);
            xh[i * K + k] = h2d(hx[(size_t) t * K + k]);
        }
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "mx8_dense_test: cublasCreate failed\n");
        std::exit(1);
    }
    Err tma_q, tma_x, deq_x, tma_deq;
    std::vector<double> w(K);
    for (size_t o = 0; o < s.N.size(); ++o) {
        const int64_t N = s.N[o];
        // the dequantizing path (dequant_f16 + cuBLAS): the blocks to FP16, then FP16 x FP16 with FP32 sums
        uint16_t* wh;
        float* yd;
        ck(cudaMalloc(&wh, (size_t) N * K * 2), "wh");
        ck(cudaMalloc(&yd, (size_t) T * N * 4), "yd");
        basalt::kernels::dequant_f16(46, b.w[o], 0, N, K, wh, nullptr);
        const float one = 1.0f, zero = 0.0f;
        if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, wh, CUDA_R_16F, (int) K, b.x,
                         CUDA_R_16F, (int) K, &zero, yd, CUDA_R_32F, (int) N, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "mx8_dense_test: cublasGemmEx failed\n");
            std::exit(1);
        }
        ck(cudaDeviceSynchronize(), "deq");
        std::vector<float> ynew((size_t) T * N), ydeq((size_t) T * N);
        ck(cudaMemcpy(ynew.data(), b.y_tma[o], ynew.size() * 4, cudaMemcpyDeviceToHost), "ynew");
        ck(cudaMemcpy(ydeq.data(), yd, ydeq.size() * 4, cudaMemcpyDeviceToHost), "ydeq");
        cudaFree(wh);
        cudaFree(yd);
        for (int64_t r = 0; r < N; ++r) {
            const uint8_t* row = hw[o].data() + (size_t) r * (K / 128) * 132;
            for (int64_t k = 0; k < K; ++k) {
                const uint8_t* blk = row + (k / 128) * 132;
                w[k] = e4m3(blk[4 + k % 128]) * ue8m0(blk[(k % 128) / 32]);
            }
            for (size_t i = 0; i < toks.size(); ++i) {
                double rq = 0.0, rx = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    rq += w[k] * xq[i * K + k];
                    rx += w[k] * xh[i * K + k];
                }
                const size_t at = (size_t) toks[i] * N + r;
                tma_q.add(ynew[at], rq);
                tma_x.add(ynew[at], rx);
                deq_x.add(ydeq[at], rx);
                tma_deq.add(ynew[at], ydeq[at]);
            }
        }
    }
    cublasDestroy(h);
    const bool ok = tma_q.rel() <= 1e-5;
    std::printf("%-11s K %5lld T %5lld vs CPU double (%zu tokens x every row; rel = max abs / max |ref|, elem = largest "
                "elementwise rel where |ref| >= 1e-3 max |ref|):\n"
                "    TMA on its MXFP8 planes      max_abs %.3e rel %.3e elem %.3e %s\n"
                "    TMA on the FP16 activations  max_abs %.3e rel %.3e elem %.3e\n"
                "    dequantizing path (dequant_f16 + FP16 GEMM) on the FP16 activations max_abs %.3e rel %.3e elem %.3e\n"
                "    TMA vs the dequantizing path max_abs %.3e rel %.3e elem %.3e\n",
                s.name, (long long) K, (long long) T, toks.size(), tma_q.max_abs, tma_q.rel(), tma_q.rel_elem(),
                ok ? "OK" : "FAIL", tma_x.max_abs, tma_x.rel(), tma_x.rel_elem(), deq_x.max_abs, deq_x.rel(),
                deq_x.rel_elem(), tma_deq.max_abs, tma_deq.rel(), tma_deq.rel_elem());
    return ok;
}

// the shapes the TMA product takes: the caller (qwen4exp's Gemm::mx8_fits) sends any other to the dequantizing path
int fits_cases() {
    alignas(16) static uint8_t w[16], y[64];
    const auto one = [&](int64_t K, int64_t N, const void* wp, void* yp, int64_t ld) {
        const mx::DenseOut o = {wp, N, yp, ld};
        return mx::dense_fits(K, &o, 1);
    };
    struct Case {
        const char* what;
        bool got, want;
    } cs[] = {
        {"K 2048 N 8192", one(2048, 8192, w, y, 8192), true},
        {"K 640 (not a multiple of 512)", one(640, 2048, w, y, 2048), false},
        {"K 1152 (not a multiple of 512)", one(1152, 2048, w, y, 2048), false},
        {"N 200 (not whole 128-row tiles)", one(2048, 200, w, y, 200), false},
        {"weights 8 bytes off 16", one(2048, 2048, w + 8, y, 2048), false},
        {"output 4 bytes off 8", one(2048, 2048, w, y + 4, 2048), false},
        {"odd output pitch", one(2048, 2048, w, y, 2049), false},
        {"pitch below the rows", one(2048, 2048, w, y, 1024), false},
    };
    int fails = 0;
    for (const Case& c : cs) {
        fails += c.got != c.want;
        std::printf("dense_fits %-32s %s (%s)\n", c.what, c.got ? "takes it" : "dequantizing path", c.got == c.want ? "OK" : "FAIL");
    }
    mx::DenseOut five[mx::kDenseMaxOut + 1];
    for (auto& o : five) o = {w, 128, y, 128};
    const bool f5 = mx::dense_fits(2048, five, mx::kDenseMaxOut), f6 = mx::dense_fits(2048, five, mx::kDenseMaxOut + 1);
    fails += !f5 + f6;
    std::printf("dense_fits %d outputs %s, %d outputs %s (%s)\n", mx::kDenseMaxOut, f5 ? "takes it" : "refused",
                mx::kDenseMaxOut + 1, f6 ? "takes it" : "refused", f5 && !f6 ? "OK" : "FAIL");
    return fails;
}

// NaN and infinite FP16 activations in a few tokens (one NaN, one +inf, one -inf, one block all NaN, one token all inf)
// at T = 3077, FP32 and BF16, both store forms: the TMA product against moe_mxfp8 n = 1 bit for bit, and every token
// without such a value has the bits it has without them (a non-finite value stays in its token's rows).
template <class Clear>
int special_values(const Shape& s, const Bufs& b, std::vector<uint16_t> hx, const Clear& clear) {
    const int64_t T = 3077;
    const uint16_t nan = 0x7E00, pinf = 0x7C00, ninf = 0xFC00;
    const int64_t toks[] = {0, 17, 1500, 2049, 3076};
    hx[(size_t) toks[0] * s.K + 5] = nan;
    hx[(size_t) toks[1] * s.K + 700] = pinf;
    hx[(size_t) toks[2] * s.K + s.K - 1] = ninf;
    for (int k = 0; k < 32; ++k) hx[(size_t) toks[3] * s.K + 1024 + k] = nan;
    for (int64_t k = 0; k < s.K; ++k) hx[(size_t) toks[4] * s.K + k] = pinf;
    uint16_t* xs = nullptr;
    ck(cudaMalloc(&xs, (size_t) T * s.K * 2), "xs");
    ck(cudaMemcpy(xs, hx.data(), (size_t) T * s.K * 2, cudaMemcpyHostToDevice), "xs");
    int fails = 0;
    for (int bf = 0; bf < 2; ++bf)
        for (int64_t pad : {(int64_t) 0, (int64_t) 2}) {
            // the clean rows: TMA product of the unchanged activations
            mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr);
            clear(b.y_n1);
            tma_path(s, b, T, bf, pad, b.y_n1);
            ck(cudaDeviceSynchronize(), "sync");
            const size_t es = bf ? 2 : 4;
            std::vector<std::vector<uint8_t>> clean;
            for (size_t i = 0; i < s.N.size(); ++i) {
                clean.emplace_back((size_t) T * (s.N[i] + pad) * es);
                ck(cudaMemcpy(clean.back().data(), b.y_n1[i], clean.back().size(), cudaMemcpyDeviceToHost), "d2h");
            }
            mx::quantize_f16(xs, T, s.K, s.K, b.act, nullptr);
            clear(b.y_n1);
            clear(b.y_tma);
            per_output(s, b, T, pad, b.y_n1);
            tma_path(s, b, T, bf, pad, b.y_tma);
            ck(cudaDeviceSynchronize(), "sync");
            Cmp c;
            compare(s, b.y_n1, true, b.y_tma, T, bf, pad, c);
            // rows of the tokens without a non-finite value: unchanged; rows of the others: not all finite
            int64_t moved = 0, finite_marked = 0;
            for (size_t i = 0; i < s.N.size(); ++i) {
                const int64_t ld = s.N[i] + pad;
                std::vector<uint8_t> got((size_t) T * ld * es);
                ck(cudaMemcpy(got.data(), b.y_tma[i], got.size(), cudaMemcpyDeviceToHost), "d2h");
                for (int64_t t = 0; t < T; ++t) {
                    const bool marked = std::find(std::begin(toks), std::end(toks), t) != std::end(toks);
                    const size_t off = (size_t) t * ld * es, len = (size_t) s.N[i] * es;
                    if (!marked) {
                        moved += std::memcmp(got.data() + off, clean[i].data() + off, len) != 0;
                        continue;
                    }
                    bool any = false;
                    for (int64_t r = 0; r < s.N[i] && !any; ++r) {
                        const float v = value(bits(got, (size_t) (t * ld + r), es, bf), bf);
                        any = !std::isfinite(v);
                    }
                    finite_marked += !any;
                }
            }
            const bool ok = c.bad == 0 && moved == 0 && finite_marked == 0;
            fails += !ok;
            std::printf("%-11s K %5lld T %5lld %s pitch %s NaN/inf activations: %lld / %lld values differ, %lld clean token rows "
                        "changed, %lld marked token rows all finite %s\n",
                        s.name, (long long) s.K, (long long) T, bf ? "BF16" : "FP32", pad ? "N+2 " : "N   ", (long long) c.bad,
                        (long long) c.total, (long long) moved, (long long) finite_marked, ok ? "OK" : "FAIL");
        }
    cudaFree(xs);
    return fails;
}

int run(bool bench) {
    std::mt19937 rng(20261218);
    int fails = bench ? 0 : fits_cases();
    const int64_t Tmax = 16384, pad_max = 2;
    for (const Shape& s : kShapes) {
        Bufs b;
        std::vector<std::vector<uint8_t>> hw;
        std::vector<uint16_t> hx((size_t) Tmax * s.K);
        for (int64_t n : s.N) {
            std::vector<uint8_t> h((size_t) n * (s.K / 128) * 132);
            fill_blocks(h, rng);
            hw.push_back(h);
            uint8_t* d;
            ck(cudaMalloc(&d, h.size()), "w");
            ck(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice), "w");
            b.w.push_back(d);
            void *yo, *yn;
            ck(cudaMalloc(&yo, (size_t) Tmax * (n + pad_max) * 4), "yo");
            ck(cudaMalloc(&yn, (size_t) Tmax * (n + pad_max) * 4), "yn");
            b.y_n1.push_back(yo);
            b.y_tma.push_back(yn);
        }
        {
            fill_x(hx, rng);
            ck(cudaMalloc(&b.x, hx.size() * 2), "x");
            ck(cudaMemcpy(b.x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), "x");
        }
        ck(cudaMalloc(&b.act, mx::act_bytes(Tmax, s.K)), "act");
        ck(cudaMalloc(&b.bounds, 16 * 4), "bounds");
        if (bench) {
            int64_t nmax = 0;
            for (int64_t n : s.N) nmax = std::max(nmax, n);
            ck(cudaMalloc(&b.wh, (size_t) nmax * s.K * 2), "wh");
            if (cublasCreate(&b.blas) != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "mx8_dense_test: cublasCreate failed\n");
                std::exit(1);
            }
        }
        const auto clear = [&](const std::vector<void*>& y) {
            for (size_t i = 0; i < y.size(); ++i) ck(cudaMemset(y[i], 0xA5, (size_t) Tmax * (s.N[i] + pad_max) * 4), "clr");
        };
        if (!bench) {
            for (int64_t T : {(int64_t) 4096, (int64_t) 8192, (int64_t) 16384, (int64_t) 3077, (int64_t) 1, (int64_t) 13})
                for (int bf = 0; bf < 2; ++bf)
                    for (int64_t pad : {(int64_t) 0, (int64_t) 2}) {
                        mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr);
                        clear(b.y_n1);
                        clear(b.y_tma);
                        per_output(s, b, T, pad, b.y_n1);
                        tma_path(s, b, T, bf, pad, b.y_tma);
                        ck(cudaDeviceSynchronize(), "sync");
                        Cmp c;
                        compare(s, b.y_n1, true, b.y_tma, T, bf, pad, c);
                        // a token's row at T = 3077 is its row at T = 16384 (new path both times)
                        Cmp inv;
                        if (T == 16384) {
                            // keep the T = 16384 rows in y_n1's buffers (n = 1 == TMA checked above)
                            mx::quantize_f16(b.x, 3077, s.K, s.K, b.act, nullptr);
                            clear(b.y_tma);
                            tma_path(s, b, 3077, bf, pad, b.y_tma);
                            ck(cudaDeviceSynchronize(), "sync");
                            compare(s, b.y_n1, true, b.y_tma, 3077, bf, pad, inv);
                            // the same 3077 tokens from token 100 on: rows 100.. of the T = 16384 product
                            mx::quantize_f16(b.x + 100 * s.K, 3077, s.K, s.K, b.act, nullptr);
                            clear(b.y_tma);
                            tma_path(s, b, 3077, bf, pad, b.y_tma);
                            ck(cudaDeviceSynchronize(), "sync");
                            std::vector<void*> shifted;
                            for (size_t i = 0; i < b.y_n1.size(); ++i)
                                shifted.push_back(static_cast<uint8_t*>(b.y_n1[i]) + 100 * (s.N[i] + pad) * 4);
                            compare(s, shifted, true, b.y_tma, 3077, bf, pad, inv);
                        }
                        const bool ok = c.bad == 0 && inv.bad == 0;
                        fails += !ok;
                        std::printf("%-11s K %5lld T %5lld %s pitch %s: %lld / %lld values differ (max |d| %.3g)%s %s\n", s.name,
                                    (long long) s.K, (long long) T, bf ? "BF16" : "FP32", pad ? "N+2 " : "N   ",
                                    (long long) c.bad, (long long) c.total, c.maxd,
                                    T == 16384 ? (inv.bad == 0 ? ", rows at T 3077 and from token 100 same bits"
                                                               : ", rows at T 3077 or from token 100 DIFFER") : "",
                                    ok ? "OK" : "FAIL");
                        if (T == 4096 && !bf && pad == 0) {
                            fails += !reference(s, hw, hx, b, T);
                            for (size_t i = 0; i < s.N.size(); ++i) {
                                const std::string key = std::string(s.name) + "/" + std::to_string(i);
                                const uint64_t h = fnv(b.y_tma[i], T, s.N[i]);
                                uint64_t want = 0;
                                for (const auto& [k, v] : kFrozen)
                                    if (key == k) want = v;
                                const bool hok = want == h;
                                fails += !hok;
                                std::printf("%-11s output %zu T 4096 FP32 hash %016llx: %s\n", s.name, i, (unsigned long long) h,
                                            want == 0 ? "NOT FROZEN" : hok ? "frozen OK" : "FROZEN DIFFERS");
                            }
                        }
                    }
            if (&s == &kShapes[0]) fails += special_values(s, b, hx, clear);
        } else {
            cudaEvent_t e0, e1;
            ck(cudaEventCreate(&e0), "ev");
            ck(cudaEventCreate(&e1), "ev");
            int64_t nsum = 0;
            for (int64_t n : s.N) nsum += n;
            for (int64_t T : {(int64_t) 4096, (int64_t) 8192, (int64_t) 16384})
                for (int bf = 0; bf < 2; ++bf) {
                    mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr);
                    const auto time = [&](auto&& f) {
                        for (int i = 0; i < 3; ++i) f();
                        ck(cudaEventRecord(e0), "rec");
                        const int reps = 20;
                        for (int i = 0; i < reps; ++i) f();
                        ck(cudaEventRecord(e1), "rec");
                        ck(cudaEventSynchronize(e1), "sync");
                        float ms = 0.0f;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
                        return 1000.0 * ms / reps;
                    };
                    const double us_q = time([&] { mx::quantize_f16(b.x, T, s.K, s.K, b.act, nullptr); });
                    const double us_old = time([&] { per_output(s, b, T, 0, b.y_n1); });
                    const double us_new = time([&] { tma_path(s, b, T, bf, 0, b.y_tma); });
                    // the dequantizing path: each weight dequantized to FP16, then cuBLAS FP16 with FP32 sums (Qwen4
                    // shapes only; written as FP32 here, the engine writes BF16)
                    double us_deq = 0.0;
                    if (std::strncmp(s.name, "m5", 2) != 0 && std::strncmp(s.name, "5 ", 2) != 0 && !bf) {
                        us_deq = time([&] {
                            for (size_t i = 0; i < s.N.size(); ++i) {
                                basalt::kernels::dequant_f16(46, b.w[i], 0, s.N[i], s.K, b.wh, nullptr);
                                const float one = 1.0f, zero = 0.0f;
                                cublasGemmEx(b.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) s.N[i], (int) T, (int) s.K, &one, b.wh,
                                             CUDA_R_16F, (int) s.K, b.x, CUDA_R_16F, (int) s.K, &zero, b.y_n1[i], CUDA_R_32F,
                                             (int) s.N[i], CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                            }
                        });
                    }
                    const double fl = 2.0 * (double) T * (double) nsum * (double) s.K;
                    char deq[64] = "n/a";
                    if (us_deq > 0.0)
                        std::snprintf(deq, sizeof deq, "%.1f (%.2fx)", us_deq, us_deq / (us_new + us_q));
                    std::printf("| %-11s | %5lld | %s | %8.1f | %6.1f | %8.1f | %6.1f | %5.2fx | %6.1f | %s |\n", s.name, (long long) T,
                                bf ? "BF16" : "FP32", us_old, fl / us_old * 1e-6, us_new, fl / us_new * 1e-6, us_old / us_new,
                                us_q, deq);
                }
        }
        for (size_t i = 0; i < b.w.size(); ++i) {
            cudaFree(b.w[i]);
            cudaFree(b.y_n1[i]);
            cudaFree(b.y_tma[i]);
        }
        cudaFree(b.x);
        cudaFree(b.act);
        cudaFree(b.bounds);
        if (b.wh) cudaFree(b.wh);
        if (b.blas) cublasDestroy(b.blas);
    }
    return fails;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("mx8_dense_test: no CUDA device, skipped\n");
        return 77;
    }
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (bench)
        std::printf("| shape | T | out | moe n=1 us | TFLOP/s | TMA us | TFLOP/s | vs n=1 | quantize us | dequant + cuBLAS us "
                    "(vs TMA + quantize) |\n| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    const int fails = run(bench);
    if (!bench) std::printf("mx8_dense_test: %s\n", fails == 0 ? "all bitwise equal" : "FAILED");
    return fails == 0 ? 0 : 1;
}
