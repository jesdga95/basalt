// src/models/hy4flash/kernels/kernels_parity_exl3.cpp - the dense EXL3 (mul1) projection kernels and the EXL3
// routed-expert MXFP8 prompt chain against a double-precision reference: the reference dequantizes the trellis with
// the CPU inner-matrix decoder and applies the normalized 128-point Sylvester Hadamard blocks and fp16 suh/svh in
// double. The dense prompt path (dequant to Q8 planes + prefill::q8::gemm) is compared against the reference and
// against the decode-path product. Prints microbench lines of the dense and EXL3 MXFP8 prompt kernels.
#include "kernels_parity_common.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace hy4flash_kernels_parity_detail {
namespace {

namespace bk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace q8 = basalt::prefill::q8;
namespace mx8 = basalt::prefill::mxfp8;

// In place over each 128-value block: H x / sqrt(128), H the Sylvester Hadamard matrix.
void had128(std::vector<double>& v) {
    const double scale = 1.0 / std::sqrt((double) cpu::kExl3Had);
    for (size_t b0 = 0; b0 < v.size(); b0 += (size_t) cpu::kExl3Had) {
        double* p = v.data() + b0;
        for (int len = 1; len < cpu::kExl3Had; len <<= 1)
            for (int i = 0; i < cpu::kExl3Had; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = p[j], c = p[j + len];
                    p[j] = a + c;
                    p[j + len] = a - c;
                }
        for (int i = 0; i < cpu::kExl3Had; ++i) p[i] *= scale;
    }
}

std::vector<uint16_t> randn_f16(std::mt19937& gen, size_t n) {   // sign * [0.25, 1.5]
    std::uniform_real_distribution<float> sd(0.25f, 1.5f);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2h((gen() & 1 ? 1.f : -1.f) * sd(gen));
    return v;
}

void fill_trellis(std::mt19937& gen, uint8_t* p, size_t bytes) {
    for (size_t i = 0; i < bytes; i += 4) {
        const uint32_t w = gen();
        std::memcpy(p + i, &w, std::min<size_t>(4, bytes - i));
    }
}

struct DenseBlob {
    std::vector<uint8_t> bytes;   // [trellis output-major | suh fp16 n_in | svh fp16 rows_p]
    std::vector<uint16_t> suh, svh;
    int64_t n_in = 0, rows_p = 0;
    int k2 = 0;
    size_t vec_off = 0;
};
DenseBlob make_dense_blob(int64_t n_in, int64_t rows_p, int k2, uint32_t seed) {
    std::mt19937 gen(seed);
    DenseBlob b;
    b.n_in = n_in;
    b.rows_p = rows_p;
    b.k2 = k2;
    b.vec_off = (size_t) (n_in * rows_p * k2 / 16);
    b.suh = randn_f16(gen, (size_t) n_in);
    b.svh = randn_f16(gen, (size_t) rows_p);
    b.bytes.resize(bk::dense_exl3_blob_bytes(n_in, rows_p, k2));
    fill_trellis(gen, b.bytes.data(), b.vec_off);
    std::memcpy(b.bytes.data() + b.vec_off, b.suh.data(), b.suh.size() * 2);
    std::memcpy(b.bytes.data() + b.vec_off + b.suh.size() * 2, b.svh.data(), b.svh.size() * 2);
    return b;
}

// y[t][r] = H128(inner (H128(suh * x[t])))[r] * svh[r], in double, with inner from the CPU trellis decoder.
std::vector<double> dense_ref(const DenseBlob& b, const std::vector<float>& x, int R) {
    const int64_t n_in = b.n_in, rows_p = b.rows_p;
    std::vector<float> inner((size_t) rows_p * (size_t) n_in);
    cpu::exl3_dequant_inner(cpu::kExl3TypeBase + b.k2, b.bytes.data(), (int) n_in, (int) rows_p, inner.data());
    std::vector<double> y((size_t) R * (size_t) rows_p), vin((size_t) n_in), u((size_t) rows_p);
    for (int t = 0; t < R; ++t) {
        for (int64_t k = 0; k < n_in; ++k) vin[(size_t) k] = (double) x[(size_t) t * (size_t) n_in + (size_t) k] * (double) h2f(b.suh[(size_t) k]);
        had128(vin);
        for (int64_t r = 0; r < rows_p; ++r) {
            const float* row = &inner[(size_t) r * (size_t) n_in];
            double s = 0;
            for (int64_t k = 0; k < n_in; ++k) s += (double) row[(size_t) k] * vin[(size_t) k];
            u[(size_t) r] = s;
        }
        had128(u);
        for (int64_t r = 0; r < rows_p; ++r) y[(size_t) t * (size_t) rows_p + (size_t) r] = u[(size_t) r] * (double) h2f(b.svh[(size_t) r]);
    }
    return y;
}

// Drop the padded rows from a dense reference [R][rows_p] to [R][rows_true].
std::vector<double> compact_rows(const std::vector<double>& ref, int R, int64_t rows_true, int64_t rows_p) {
    std::vector<double> out((size_t) R * (size_t) rows_true);
    for (int t = 0; t < R; ++t)
        std::memcpy(&out[(size_t) t * (size_t) rows_true], &ref[(size_t) t * (size_t) rows_p], (size_t) rows_true * sizeof(double));
    return out;
}

struct ErrStats {
    double agg_rel = 0, nmse_pct = 0, cos = 0, max_abs = 0, max_rel = 0;
};
ErrStats err_stats(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats s;
    double se = 0, sr = 0, g2 = 0, gr = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], r = ref[i], d = g - r;
        se += d * d;
        sr += r * r;
        g2 += g * g;
        gr += g * r;
        s.max_abs = std::max(s.max_abs, std::fabs(d));
        if (std::fabs(r) > 1e-2) s.max_rel = std::max(s.max_rel, std::fabs(d) / std::fabs(r));
    }
    s.agg_rel = sr > 0 ? std::sqrt(se / sr) : 0;
    s.nmse_pct = 100.0 * s.agg_rel;
    s.cos = (g2 > 0 && sr > 0) ? gr / std::sqrt(g2 * sr) : 0;
    return s;
}

void report_agg(const char* what, const std::vector<float>& got, const std::vector<double>& ref, double tol) {
    const ErrStats s = err_stats(got, ref);
    const bool ok = s.agg_rel <= tol && std::isfinite(s.agg_rel);
    std::printf("%-46s agg_rel %.3e  NMSE %.3f%%  cos %.5f  max abs %.3e  %s\n", what, s.agg_rel, s.nmse_pct, s.cos,
                s.max_abs, ok ? "ok" : "FAIL");
    failures += !ok;
}

void dense_case(const char* what, int64_t n_in, int64_t rows_true, int k2, int R, uint32_t seed) {
    const int64_t rows_p = bk::dense_exl3_rows_padded(rows_true);
    const DenseBlob b = make_dense_blob(n_in, rows_p, k2, seed);
    uint8_t* dblob = dev(b.bytes);
    const std::vector<float> x = randn((size_t) R * (size_t) n_in);
    float* dx = dev(x);
    float* dy = devf((size_t) R * (size_t) rows_true);
    const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows_true);
    void* dscr = nullptr;
    cudaMalloc(&dscr, sb);
    bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb, nullptr);
    const std::vector<float> got = host(dy, (size_t) R * (size_t) rows_true);
    report_agg(what, got, compact_rows(dense_ref(b, x, R), R, rows_true, rows_p), 1e-3);
    cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr);
}

// The scratch check is sized by the chunk the launcher actually runs (at most min(R, kDenseMul1Rows) rows): a
// caller's own short-call scratch (dense_mul1_scratch_bytes(R, n_in, n_out) for R below kDenseMul1Rows) is accepted,
// one byte less is still refused before any launch, and R above kDenseMul1Rows runs its chunks through the full
// 256-row allocation.
void dense_scratch_case() {
    const int64_t n_in = 1536, rows_true = 1536;
    {   // short call: R=16, k2=4, scratch reported for 16 rows
        const int k2 = 4, R = 16;
        const DenseBlob b = make_dense_blob(n_in, rows_true, k2, 4203);
        uint8_t* dblob = dev(b.bytes);
        const std::vector<float> x = randn((size_t) R * (size_t) n_in);
        float* dx = dev(x);
        float* dy = devf((size_t) R * (size_t) rows_true);
        const size_t sb = bk::dense_mul1_scratch_bytes(R, n_in, rows_true);
        void* dscr = nullptr;
        cudaMalloc(&dscr, sb);
        bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb, nullptr);
        const std::vector<float> got = host(dy, (size_t) R * (size_t) rows_true);
        report_agg("dense_mul1_gemm 1536x1536 k2=4 R=16 own scratch", got, dense_ref(b, x, R), 1e-3);
        // negative control: the same scratch one byte short is refused before any launch
        bool threw = false, named = false;
        try {
            bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb - 1, nullptr);
        } catch (const std::exception& e) {
            threw = true;
            named = std::strstr(e.what(), "scratch_bytes below the layout size") != nullptr;
        }
        const bool neg_ok = threw && named;
        std::printf("%-46s %s\n", "  R=16 scratch minus 1 byte refused", neg_ok ? "refused" : "FAIL");
        failures += !neg_ok;
        cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr);
    }
    {   // R above kDenseMul1Rows: two chunks (256 + 44 rows) through the full allocation
        const int k2 = 4, R = 300;
        const DenseBlob b = make_dense_blob(n_in, rows_true, k2, 4204);
        uint8_t* dblob = dev(b.bytes);
        const std::vector<float> x = randn((size_t) R * (size_t) n_in);
        float* dx = dev(x);
        float* dy = devf((size_t) R * (size_t) rows_true);
        const size_t sb = bk::dense_mul1_scratch_bytes(R, n_in, rows_true);
        void* dscr = nullptr;
        cudaMalloc(&dscr, sb);
        bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows_true, R, k2, dscr, sb, nullptr);
        const std::vector<float> got = host(dy, (size_t) R * (size_t) rows_true);
        std::vector<float> xsub, sub;
        for (int r : {0, 255, 256, 299}) {
            xsub.insert(xsub.end(), x.begin() + (size_t) r * n_in, x.begin() + (size_t) (r + 1) * n_in);
            sub.insert(sub.end(), got.begin() + (size_t) r * rows_true, got.begin() + (size_t) (r + 1) * rows_true);
        }
        report_agg("dense_mul1_gemm 1536x1536 k2=4 R=300 chunks", sub, dense_ref(b, xsub, 4), 1e-3);
        cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr);
    }
}

// The dense EXL3 projections: the decode/window kernel against the double reference, and the prompt Q8 path
// (dequantized Q8 planes + prefill::q8::gemm) against the reference and the decode-path product.
void dense_prompt_case() {
    const int64_t n_in = 1536, rows = 1536;
    const int k2 = 12, R = 48;
    const DenseBlob b = make_dense_blob(n_in, rows, k2, 4201);
    uint8_t* dblob = dev(b.bytes);
    const std::vector<float> x = randn((size_t) 64 * (size_t) n_in);
    float* dx = dev(x);
    float* dyq = devf((size_t) 64 * (size_t) rows);
    float* dyd = devf((size_t) R * (size_t) rows);
    const size_t q8b = bk::dense_q8_scratch_bytes(rows, n_in);
    void* dq8 = nullptr;
    cudaMalloc(&dq8, q8b);
    bk::dense_mul1_to_q8(dblob, dq8, q8b, (int) n_in, (int) rows, k2, nullptr);
    const int8_t* codes = (const int8_t*) dq8;
    const uint16_t* scales = (const uint16_t*) ((const char*) dq8 + bk::dense_q8_scales_offset(rows, n_in));
    const size_t ab = q8::act_bytes(64, n_in);
    void* dact = nullptr;
    cudaMalloc(&dact, ab);
    q8::quantize(dx, R, n_in, n_in, dact, nullptr);
    q8::gemm(codes, scales, rows, n_in, dact, R, dyq, rows, q8::Epilogue::Store, nullptr);
    const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows);
    void* dscr = nullptr;
    cudaMalloc(&dscr, sb);
    bk::dense_mul1_gemm(dblob, dx, dyd, (int) n_in, (int) rows, R, k2, dscr, sb, nullptr);
    const std::vector<float> gotq = host(dyq, (size_t) R * (size_t) rows);
    const std::vector<float> gotd = host(dyd, (size_t) R * (size_t) rows);
    const std::vector<double> ref = dense_ref(b, x, R);
    report_agg("dense_mul1_to_q8 + q8::gemm 1536x1536 k2=12 R=48", gotq, ref, 2e-2);
    report_agg("  decode path, same R", gotd, ref, 1e-3);
    report_agg("  prompt vs decode", gotq, std::vector<double>(gotd.begin(), gotd.end()), 2e-2);
    // Row invariance: R = 40 and R = 64 on the same first vectors, first 40 rows bitwise
    float* dy40 = devf((size_t) 40 * (size_t) rows);
    q8::quantize(dx, 40, n_in, n_in, dact, nullptr);
    q8::gemm(codes, scales, rows, n_in, dact, 40, dy40, rows, q8::Epilogue::Store, nullptr);
    q8::quantize(dx, 64, n_in, n_in, dact, nullptr);
    q8::gemm(codes, scales, rows, n_in, dact, 64, dyq, rows, q8::Epilogue::Store, nullptr);
    const std::vector<float> r40 = host(dy40, (size_t) 40 * (size_t) rows);
    const std::vector<float> r64 = host(dyq, (size_t) 64 * (size_t) rows);
    const bool same = std::memcmp(r40.data(), r64.data(), r40.size() * 4) == 0;
    std::printf("%-46s %s\n", "  q8 row invariance R=40 vs R=64", same ? "bitwise" : "FAIL");
    failures += !same;
    cudaFree(dblob); cudaFree(dx); cudaFree(dyq); cudaFree(dyd); cudaFree(dq8); cudaFree(dact); cudaFree(dscr); cudaFree(dy40);
}

// One expert's full MXFP8 prompt chain at L = F = 1536: decoded once to block_mxfp8 weights, H(suh*x) activation
// planes, gate/up through prefill::mxfp8::run, output Hadamard + clamped SwiGLU + down input transform, down product
// and the down output Hadamard. Compared stage by stage against the double reference and row-invariance at 1 vs 4.
void mxfp8_prompt_case() {
    const int64_t L = 1536, F = 1536;
    const int k2 = 12, type = cpu::kExl3TypeBase + k2;   // k2 is already 2 K (160 + 2 .. 160 + 16)
    const float limit = 10.0f;
    const size_t mbytes = (size_t) L * (size_t) L * (size_t) k2 / 16;
    const size_t vbytes = cpu::exl3_vec_bytes(L, F);
    std::vector<uint8_t> blob(3 * mbytes + vbytes);
    std::mt19937 gen(5101);
    fill_trellis(gen, blob.data(), 3 * mbytes);
    const std::vector<uint16_t> vec = randn_f16(gen, vbytes / 2);   // [suh_g][svh_g][suh_u][svh_u][suh_d][svh_d]
    std::memcpy(blob.data() + 3 * mbytes, vec.data(), vbytes);
    const int64_t vec_off = (int64_t) (3 * mbytes);
    uint8_t* dblob = dev(blob);
    const size_t stride = bk::exl3_mxfp8_expert_bytes(L, L);
    const size_t up_off = (size_t) F * (size_t) (L / cpu::kExl3Had) * 132;

    auto run_chain = [&](int rows, const std::vector<float>& x, std::vector<float>& z_out, std::vector<float>& out) {
        std::vector<int32_t> tok((size_t) rows);
        for (int i = 0; i < rows; ++i) tok[(size_t) i] = i;
        std::vector<int32_t> bounds = {0, rows};
        const int blocks = (int) mx8::max_blocks(rows, 1);
        std::vector<int32_t> blkoff((size_t) blocks, 0);
        blkoff[0] = 0;
        blkoff[1] = (rows + 127) / 128;
        std::vector<unsigned long long> bv = {(unsigned long long) (uintptr_t) dblob};
        float* dx = dev(x);
        int32_t* dtok = dev(tok);
        int32_t* dbounds = dev(bounds);
        int32_t* dblkoff = dev(blkoff);
        unsigned long long* dblobs = dev(bv);
        uint8_t* dw = nullptr;
        cudaMalloc(&dw, stride);
        float* dz = devf((size_t) rows * 2 * (size_t) F);
        void *dg = nullptr, *du = nullptr, *dh = nullptr;
        cudaMalloc(&dg, mx8::act_bytes(rows, L));
        cudaMalloc(&du, mx8::act_bytes(rows, L));
        cudaMalloc(&dh, mx8::act_bytes(rows, F));
        float* dout = devf((size_t) rows * (size_t) L);
        bk::exl3_expert_to_mxfp8((const void* const*) dblobs, 1, L, k2, dw, stride, nullptr);
        bk::exl3_act_gu_mxfp8(dx, dtok, (const void* const*) dblobs, dbounds, 1, L, vec_off, (uint8_t*) dg,
                              (uint8_t*) du, rows, nullptr);
        mx8::Product p{};
        p.base = dw;
        p.stride = stride;
        p.w_rows = F;
        p.w_cols = L;
        p.n = 1;
        p.act_rows = rows;
        p.bounds = dbounds;
        p.blk_off = dblkoff;
        p.blocks = mx8::max_blocks(rows, 1);
        p.ld_dst = 2 * F;
        p.w_off = 0;
        p.act = dg;
        p.dst = dz;
        mx8::run(p, nullptr);
        p.w_off = up_off;
        p.act = du;
        p.dst = dz + F;
        mx8::run(p, nullptr);
        z_out = host(dz, (size_t) rows * 2 * (size_t) F);
        bk::exl3_swiglu_out_mxfp8(dz, (const void* const*) dblobs, dbounds, 1, L, F, vec_off, limit, (uint8_t*) dh, rows,
                                  nullptr);
        p.w_off = 2 * up_off;
        p.w_rows = L;
        p.w_cols = F;
        p.act = dh;
        p.dst = dout;
        p.ld_dst = L;
        mx8::run(p, nullptr);
        bk::exl3_down_out(dout, (const void* const*) dblobs, dbounds, 1, L, vec_off, rows, nullptr);
        out = host(dout, (size_t) rows * (size_t) L);
        cudaFree(dx); cudaFree(dtok); cudaFree(dbounds); cudaFree(dblkoff); cudaFree(dblobs); cudaFree(dw);
        cudaFree(dz); cudaFree(dg); cudaFree(du); cudaFree(dh); cudaFree(dout);
    };

    // double reference: dequantized inner matrices, H128 blocks, fp16 suh/svh
    std::vector<float> inner[3];
    for (int m = 0; m < 3; ++m) {
        inner[m].resize((size_t) L * (size_t) L);
        cpu::exl3_dequant_inner(type, blob.data() + (size_t) m * mbytes, (int) L, (int) L, inner[m].data());
    }
    auto matvec = [&](int m, const uint16_t* suh, const uint16_t* svh, const std::vector<double>& x) {
        std::vector<double> v((size_t) L), u((size_t) L);
        for (int64_t i = 0; i < L; ++i) v[(size_t) i] = x[(size_t) i] * (double) h2f(suh[i]);
        had128(v);
        for (int64_t r = 0; r < L; ++r) {
            const float* row = &inner[m][(size_t) r * (size_t) L];
            double s = 0;
            for (int64_t k = 0; k < L; ++k) s += (double) row[(size_t) k] * v[(size_t) k];
            u[(size_t) r] = s;
        }
        had128(u);
        for (int64_t r = 0; r < L; ++r) u[(size_t) r] *= (double) h2f(svh[r]);
        return u;
    };
    // The raw product prefill::mxfp8::run writes for gate/up: inner^T H128(suh * x), before the output transform the
    // swiglu kernel applies to z (H128(z) * svh).
    auto raw = [&](int m, const uint16_t* suh, const std::vector<double>& x) {
        std::vector<double> v((size_t) L), u((size_t) L);
        for (int64_t i = 0; i < L; ++i) v[(size_t) i] = x[(size_t) i] * (double) h2f(suh[i]);
        had128(v);
        for (int64_t r = 0; r < L; ++r) {
            const float* row = &inner[m][(size_t) r * (size_t) L];
            double s = 0;
            for (int64_t k = 0; k < L; ++k) s += (double) row[(size_t) k] * v[(size_t) k];
            u[(size_t) r] = s;
        }
        return u;
    };
    const uint16_t* suh_g = vec.data() + 0 * L;
    const uint16_t* svh_g = vec.data() + 1 * L;
    const uint16_t* suh_u = vec.data() + 2 * L;
    const uint16_t* svh_u = vec.data() + 3 * L;
    const uint16_t* suh_d = vec.data() + 4 * L;
    const uint16_t* svh_d = vec.data() + 5 * L;

    const int rows = 4;
    const std::vector<float> x = randn((size_t) rows * (size_t) L);
    std::vector<float> z, out;
    run_chain(rows, x, z, out);
    for (int stage = 0; stage < 3; ++stage) {   // 0 gate z, 1 up z, 2 down out
        std::vector<float> got;
        std::vector<double> ref;
        for (int t = 0; t < rows; ++t) {
            std::vector<double> xt((size_t) L);
            for (int64_t i = 0; i < L; ++i) xt[(size_t) i] = x[(size_t) t * (size_t) L + (size_t) i];
            // g/u are the post-transform gate/up the clamped SwiGLU consumes; gate/up z in `z` are the pre-transform
            // products (the swiglu kernel applies H128(z) * svh itself)
            const std::vector<double> g = matvec(0, suh_g, svh_g, xt);
            const std::vector<double> u = matvec(1, suh_u, svh_u, xt);
            std::vector<double> hh((size_t) L);
            for (int64_t i = 0; i < L; ++i) {
                const double gg = std::min(g[(size_t) i], (double) limit);
                const double uu = std::min(std::max(u[(size_t) i], -(double) limit), (double) limit);
                hh[(size_t) i] = gg / (1.0 + std::exp(-gg)) * uu;
            }
            if (stage == 0 || stage == 1) {
                const std::vector<double> src = stage == 0 ? raw(0, suh_g, xt) : raw(1, suh_u, xt);
                ref.insert(ref.end(), src.begin(), src.end());
                const float* zr = &z[(size_t) t * 2 * (size_t) F + (stage == 0 ? 0 : F)];
                got.insert(got.end(), zr, zr + F);
            } else {
                const std::vector<double> o = matvec(2, suh_d, svh_d, hh);
                ref.insert(ref.end(), o.begin(), o.end());
                const float* orow = &out[(size_t) t * (size_t) L];
                got.insert(got.end(), orow, orow + L);
            }
        }
        const ErrStats s = err_stats(got, ref);
        // nmse_pct is RMS percent (100 * sqrt(se / sr)); the shared kernel parity test reports the variance ratio
        // (100 * se / sd), so its 1% / 2% bounds are 10% / 14.15% RMS here. The E4M3 block-scaled MXFP8 floor on
        // this fixture measured gate 3.80%, up 3.77%, down 9.72% RMS (independent emulation 3.70% / 3.72% / 9.80%,
        // cos 0.9952); accept inside the shared test's bounds with tighter gate/up cos.
        const double nmse_max = stage < 2 ? 10.0 : 14.15;
        const double cos_min = stage < 2 ? 0.998 : 0.99;
        const bool ok = s.nmse_pct < nmse_max && s.cos > cos_min;
        char line[64];
        std::snprintf(line, sizeof line, "exl3 mxfp8 prompt 1536 %s", stage == 0 ? "gate z" : stage == 1 ? "up z" : "down out");
        std::printf("%-46s rms NMSE %.3f%%  cos %.5f  max abs %.3e  max rel %.3e  %s\n", line, s.nmse_pct, s.cos, s.max_abs,
                    s.max_rel, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    // Row invariance: row 0 alone against row 0 of the 4-row run
    std::vector<float> z1, out1;
    run_chain(1, std::vector<float>(x.begin(), x.begin() + L), z1, out1);
    const bool bit = std::memcmp(out1.data(), out.data(), (size_t) L * 4) == 0;
    if (bit) {
        std::printf("%-46s bitwise\n", "exl3 mxfp8 prompt row 0 alone vs 4 rows");
    } else {
        const std::vector<float> got(out.begin(), out.begin() + L);
        const std::vector<double> ref = [&] {
            std::vector<double> r(out1.begin(), out1.end());
            return r;
        }();
        const ErrStats s = err_stats(got, ref);
        const bool ok = s.agg_rel < 1e-4;
        std::printf("%-46s agg_rel %.3e  %s\n", "exl3 mxfp8 prompt row 0 alone vs 4 rows", s.agg_rel, ok ? "ok" : "FAIL");
        failures += !ok;
    }
    cudaFree(dblob);
}

// Microbench: us a call and the achieved GB/s over the bytes the call reads and writes.
template <class F>
double bench_us(F&& f, int iters) {
    for (int i = 0; i < 3; ++i) f();
    cudaDeviceSynchronize();
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0); cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return (double) ms * 1e3 / iters;
}
void bench_line(const char* what, int64_t cols, int64_t rows, double us, double bytes) {
    std::printf("bench: %-22s %lldx%lld: %.1f us (%.1f GB/s)\n", what, (long long) cols, (long long) rows, us,
                bytes / us / 1e3);
}

// Dense EXL3 kernels: dense_mul1_gemm (decode-path product) and dense_mul1_to_q8 (prompt Q8 dequant).
void bench_exl3_dense() {
    const int64_t n_in = 1536, rows = 1536;
    const int k2 = 12, R = 48;
    const DenseBlob b = make_dense_blob(n_in, rows, k2, 4203);
    uint8_t* dblob = dev(b.bytes);
    const std::vector<float> x = randn((size_t) R * (size_t) n_in);
    float* dx = dev(x);
    float* dy = devf((size_t) R * (size_t) rows);
    const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows);
    const size_t q8b = bk::dense_q8_scratch_bytes(rows, n_in);
    void *dscr = nullptr, *dq8 = nullptr;
    cudaMalloc(&dscr, sb);
    cudaMalloc(&dq8, q8b);
    const double blob_b = (double) bk::dense_exl3_blob_bytes(n_in, rows, k2);
    bench_line("dense_mul1_gemm", n_in, rows,
               bench_us([&] { bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows, R, k2, dscr, sb, nullptr); }, 20),
               blob_b + (double) R * (n_in + rows) * 4.0);
    bench_line("dense_mul1_to_q8", n_in, rows,
               bench_us([&] { bk::dense_mul1_to_q8(dblob, dq8, q8b, (int) n_in, (int) rows, k2, nullptr); }, 20),
               blob_b + (double) q8b);
    cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dscr); cudaFree(dq8);
}

// EXL3 MXFP8 prompt kernels at 1536x1536 k2=12, 1024 rows: exl3_expert_to_mxfp8, exl3_act_gu_mxfp8,
// exl3_swiglu_out_mxfp8 and exl3_down_out.
void bench_exl3_mxfp8_prompt() {
    const int64_t L = 1536, F = 1536, rows = 1024;
    const int k2 = 12;
    const float limit = 10.0f;
    const size_t mbytes = (size_t) L * L * k2 / 16;
    const size_t vbytes = cpu::exl3_vec_bytes(L, F);
    std::vector<uint8_t> blob(3 * mbytes + vbytes);
    std::mt19937 gen(5201);
    fill_trellis(gen, blob.data(), 3 * mbytes);
    const std::vector<uint16_t> vec = randn_f16(gen, vbytes / 2);
    std::memcpy(blob.data() + 3 * mbytes, vec.data(), vbytes);
    const int64_t vec_off = (int64_t) (3 * mbytes);
    uint8_t* dblob = dev(blob);
    const size_t stride = bk::exl3_mxfp8_expert_bytes(L, F);
    std::vector<int32_t> tok((size_t) rows), bounds = {0, rows};
    for (int i = 0; i < rows; ++i) tok[(size_t) i] = i;
    const int blocks = (int) mx8::max_blocks(rows, 1);
    std::vector<int32_t> blkoff((size_t) blocks, 0);
    blkoff[0] = 0;
    blkoff[1] = (rows + 127) / 128;
    int32_t *dtok = dev(tok), *dbounds = dev(bounds), *dblkoff = dev(blkoff);
    std::vector<unsigned long long> bv = {(unsigned long long) (uintptr_t) dblob};
    unsigned long long* dblobs = dev(bv);
    const std::vector<float> x = randn((size_t) rows * L);
    float* dx = dev(x);
    uint8_t* dw = nullptr;
    cudaMalloc(&dw, stride);
    void *dg = nullptr, *du = nullptr, *dh = nullptr;
    cudaMalloc(&dg, mx8::act_bytes(rows, L));
    cudaMalloc(&du, mx8::act_bytes(rows, L));
    cudaMalloc(&dh, mx8::act_bytes(rows, F));
    float* dz = devf((size_t) rows * 2 * F);
    bench_line("exl3_expert_to_mxfp8", L, F,
               bench_us([&] {
                   bk::exl3_expert_to_mxfp8((const void* const*) dblobs, 1, L, k2, dw, stride, nullptr);
               }, 10),
               (double) (3 * mbytes + vbytes) + (double) stride);
    bench_line("exl3_act_gu_mxfp8", L, F,
               bench_us([&] {
                   bk::exl3_act_gu_mxfp8(dx, dtok, (const void* const*) dblobs, dbounds, 1, L, vec_off, (uint8_t*) dg,
                                         (uint8_t*) du, rows, nullptr);
               }, 10),
               (double) rows * L * 4.0 + (double) vbytes + 2.0 * (double) mx8::act_bytes(rows, L));
    bench_line("exl3_swiglu_out_mxfp8", L, F,
               bench_us([&] {
                   bk::exl3_swiglu_out_mxfp8(dz, (const void* const*) dblobs, dbounds, 1, L, F, vec_off, limit,
                                             (uint8_t*) dh, rows, nullptr);
               }, 10),
               (double) rows * 2 * F * 4.0 + (double) vbytes + (double) mx8::act_bytes(rows, F));
    bench_line("exl3_down_out", L, F,
               bench_us([&] {
                   bk::exl3_down_out(dz, (const void* const*) dblobs, dbounds, 1, L, vec_off, rows, nullptr);
               }, 10),
               2.0 * (double) rows * L * 4.0);
    cudaFree(dblob); cudaFree(dtok); cudaFree(dbounds); cudaFree(dblkoff); cudaFree(dblobs);
    cudaFree(dx); cudaFree(dw); cudaFree(dg); cudaFree(du); cudaFree(dh); cudaFree(dz);
}

}  // namespace

void test_exl3_dense() {
    // (1) square latent 1536x1536 k2=12: double reference and R=1 vs R=16 row identity
    dense_case("dense_mul1_gemm 1536x1536 k2=12 R=16", 1536, 1536, 12, 16, 4101);
    {
        const int64_t n_in = 1536, rows = 1536;
        const int k2 = 12, R = 16;
        const DenseBlob b = make_dense_blob(n_in, rows, k2, 4101);
        uint8_t* dblob = dev(b.bytes);
        const std::vector<float> x = randn((size_t) R * (size_t) n_in);
        float *dx = dev(x), *dy = devf((size_t) R * (size_t) rows), *dy1 = devf((size_t) rows);
        const size_t sb = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, n_in, rows);
        void* dscr = nullptr;
        cudaMalloc(&dscr, sb);
        bk::dense_mul1_gemm(dblob, dx, dy, (int) n_in, (int) rows, R, k2, dscr, sb, nullptr);
        const std::vector<float> got = host(dy, (size_t) R * (size_t) rows);
        bk::dense_mul1_gemm(dblob, dx, dy1, (int) n_in, (int) rows, 1, k2, dscr, sb, nullptr);
        const std::vector<float> one = host(dy1, (size_t) rows);
        const bool same = std::memcmp(one.data(), got.data(), (size_t) rows * 4) == 0;
        std::printf("%-46s %s\n", "  dense_mul1_gemm R=1 vs R=16 row 0", same ? "bitwise" : "FAIL");
        failures += !same;
        cudaFree(dblob); cudaFree(dx); cudaFree(dy); cudaFree(dy1); cudaFree(dscr);
    }
    // (2) padded-row class: 3072 inputs, 576 true rows (640 stored, the attn_kv_a_mqa-wide tail), k2=12, R=4
    dense_case("dense_mul1_gemm 3072->576 (640 padded) k2=12 R=4", 3072, 576, 12, 4, 4102);
    // (3) small 256x256 R=4 across the mul1 rates
    for (int k2 : {2, 4, 8, 10, 12, 14, 16}) {
        char name[64];
        std::snprintf(name, sizeof name, "dense_mul1_gemm 256x256 k2=%-2d R=4", k2);
        dense_case(name, 256, 256, k2, 4, (uint32_t) (4110 + k2));
    }
    // (4) prompt Q8 path vs the reference and the decode path, row invariance
    dense_prompt_case();
    dense_scratch_case();
    bench_exl3_dense();
}

void test_exl3_mxfp8_prompt() {
    mxfp8_prompt_case();
    bench_exl3_mxfp8_prompt();
}

}  // namespace hy4flash_kernels_parity_detail
