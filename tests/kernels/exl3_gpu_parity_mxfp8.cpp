// tests/kernels/exl3_gpu_parity_mxfp8.cpp - standalone GPU parity check for EXL3 -> block_mxfp8 dequant
// and W8A8 prefill::mxfp8::run against an FP64 CPU reference.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "exl3_reference.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

std::string bpw(int k2) {
    char b[16];
    std::snprintf(b, sizeof(b), "%d.%d", k2 / 2, (k2 & 1) ? 5 : 0);
    return b;
}
void put_f16(uint8_t* p, float v) {
    const uint16_t h = __half_as_ushort(__float2half_rn(v));
    std::memcpy(p, &h, 2);
}
void fwht128_d(double* v) {
    for (int step = 1; step < 128; step <<= 1)
        for (int i = 0; i < 128; i += 2 * step)
            for (int j = 0; j < step; ++j) {
                const double a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
    constexpr double s = 1.0 / 11.313708498984760;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}
std::vector<double> weight_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out) {
    std::vector<double> w((size_t) n_out * n_in);
    std::vector<double> su(n_in), sv(n_out);
    for (int i = 0; i < n_in; ++i) { uint16_t h; std::memcpy(&h, suh + 2 * i, 2); su[i] = (double) __half2float(__ushort_as_half(h)); }
    for (int r = 0; r < n_out; ++r) { uint16_t h; std::memcpy(&h, svh + 2 * r, 2); sv[r] = (double) __half2float(__ushort_as_half(h)); }
    for (int r = 0; r < n_out; ++r)
        for (int i = 0; i < n_in; ++i) w[(size_t) r * n_in + i] = (double) inner[(size_t) r * n_in + i];
    for (int r = 0; r < n_out; ++r)
        for (int kb = 0; kb < n_in; kb += 128) fwht128_d(&w[(size_t) r * n_in + kb]);
    std::vector<double> col(128);
    for (int rb = 0; rb < n_out; rb += 128)
        for (int i = 0; i < n_in; ++i) {
            for (int j = 0; j < 128; ++j) col[j] = w[(size_t) (rb + j) * n_in + i];
            fwht128_d(col.data());
            for (int j = 0; j < 128; ++j) w[(size_t) (rb + j) * n_in + i] = col[j];
        }
    for (int r = 0; r < n_out; ++r)
        for (int i = 0; i < n_in; ++i) w[(size_t) r * n_in + i] *= sv[r] * su[i];
    return w;
}
// Decode one E4M3 byte to double (exact; bias 7, 3 mantissa bits, 0x7f/0xff = NaN).
double e4m3_to_double(uint8_t c) {
    const bool neg = (c >> 7) != 0;
    const int e = (c >> 3) & 0x0f;
    const int m = c & 0x07;
    if (e == 15 && m == 7) return std::numeric_limits<double>::quiet_NaN();
    const double v = (e == 0) ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return neg ? -v : v;
}

// Decode one element (row r, col k) from a [n_out][n_in] block_mxfp8 weight matrix (132 B per 128-value block).
double block_mxfp8_elem(const uint8_t* mat, int n_in, int r, int k, double* out_scale = nullptr) {
    const int nkb = n_in / 128;
    const int kb = k / 128, lk = k & 127;
    const uint8_t* blk = mat + ((size_t) r * nkb + kb) * 132u;
    const uint8_t sb = blk[lk >> 5];
    const double sc = std::ldexp(1.0, (int) sb - 127);
    if (out_scale) *out_scale = sc;
    return e4m3_to_double(blk[4 + lk]) * sc;
}

// Decode one element (row r, col k) from MXFP8 activation planes ([rows][cols] codes, padded to 16 B, then scales).
double act_mxfp8_elem(const uint8_t* act, int64_t rows, int cols, int64_t r, int k) {
    const size_t sc_off = ((size_t) rows * (size_t) cols + 15u) & ~(size_t) 15u;
    const uint8_t sb = act[sc_off + (size_t) r * (size_t) (cols >> 5) + (size_t) (k >> 5)];
    const double sc = std::ldexp(1.0, (int) sb - 127);
    return e4m3_to_double(act[(size_t) r * (size_t) cols + (size_t) k]) * sc;
}

// Gateless squared-ReLU EXL3 -> block_mxfp8 + prefill::mxfp8::run (W8A8) parity check:
// 768 x 4096, cap = 16.0f across {6,6}, {7,7}, {8,8}, {7,6}, NE = 8 split into 2 batches of B = 4
// with uneven row counts {0, 1, 67, 129} per batch (dead experts sentinel-checked, single x3_w_ reuse,
// 2-batch vs 1-batch bit-identical, block_mxfp8 dequant <= 0.52*e4m3_ulp + 1e-6, FP64 dot < 5e-5,
// end-to-end L1 rel < 0.065 vs FP64 (E4M3 W8A8 + relu2 Gaussian theoretical floor ~5.6%).
int gateless_relu2_mxfp8_prefill_check(cudaStream_t s) {
    namespace mx = basalt::prefill::mxfp8;
    constexpr int kG = 768, kF = 4096, kNE = 8, kB = 4, kT = 32;
    constexpr float kCap = 16.0f;
    constexpr int kCounts[kNE] = {0, 1, 67, 129, 0, 1, 67, 129};
    int failures = 0;

    std::vector<int32_t> h_bounds(kNE + 1, 0), h_tok, h_dst;
    for (int e = 0; e < kNE; ++e) {
        h_bounds[e + 1] = h_bounds[e] + kCounts[e];
    }
    const int total_pairs = h_bounds[kNE];
    if (h_bounds[0] != 0 || h_bounds[kB] <= 0) {
        std::printf("gateless mxfp8 prefill: invalid test bounds\n");
        return 1;
    }
    h_tok.resize((size_t) total_pairs);
    h_dst.resize((size_t) total_pairs);
    std::mt19937 rng(0x5a7e1234u);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> su(0.02f, 0.08f), sv(0.8f, 2.0f);
    for (int p = 0; p < total_pairs; ++p) {
        h_tok[(size_t) p] = (p * 7 + (int) (rng() & 31)) % kT;
        h_dst[(size_t) p] = total_pairs - 1 - p;   // reversed scatter to verify dst_ids
    }
    std::vector<float> x((size_t) kT * kG);
    for (float& v : x) v = nd(rng) * 2.5f;

    const size_t up_bytes = k::exl3_mxfp8_matrix_bytes(kF, kG);
    const size_t dn_bytes = k::exl3_mxfp8_matrix_bytes(kG, kF);
    const size_t slot_bytes = std::max(up_bytes, dn_bytes);
    const size_t w_buf_bytes = (size_t) kNE * slot_bytes + 256u;
    const size_t xq_lat_bytes = mx::act_bytes(kT, kG);
    const size_t xq_h_bytes = mx::act_bytes(total_pairs, kF);

    float *d_x = nullptr, *d_out_2b = nullptr, *d_out_1b = nullptr;
    uint8_t *d_w_buf = nullptr, *d_xq_lat = nullptr, *d_xq_h = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_dst = nullptr, *d_blk = nullptr;
    void** d_ptrs = nullptr;
    CK(cudaMalloc(&d_x, x.size() * 4));
    CK(cudaMalloc(&d_out_2b, (size_t) total_pairs * kG * 4));
    CK(cudaMalloc(&d_out_1b, (size_t) total_pairs * kG * 4));
    CK(cudaMalloc(&d_w_buf, w_buf_bytes));
    CK(cudaMalloc(&d_xq_lat, xq_lat_bytes));
    CK(cudaMalloc(&d_xq_h, xq_h_bytes));
    CK(cudaMalloc(&d_bounds, (size_t) (kNE + 1) * 4));
    CK(cudaMalloc(&d_tok, (size_t) total_pairs * 4));
    CK(cudaMalloc(&d_dst, (size_t) total_pairs * 4));
    CK(cudaMalloc(&d_blk, (size_t) (kNE + 1) * 4));
    CK(cudaMalloc(&d_ptrs, (size_t) kNE * sizeof(void*)));
    CK(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, h_bounds.data(), (size_t) (kNE + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), (size_t) total_pairs * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, h_dst.data(), (size_t) total_pairs * 4, cudaMemcpyHostToDevice));
    mx::quantize_tokens(d_x, kT, kG, kG, d_xq_lat, s);
    std::vector<uint8_t> h_xq_lat(xq_lat_bytes);
    CK(cudaMemcpyAsync(h_xq_lat.data(), d_xq_lat, xq_lat_bytes, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    for (const auto& [gk, dk] : {std::pair<int, int>{6, 6}, {7, 7}, {8, 8}, {7, 6}}) {
        const int gtype = cpu::kExl3TypeBase + gk, dtype = cpu::kExl3TypeBase + dk;
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(gtype, dtype, kG, kF, f, err)) {
            std::printf("gateless mxfp8 (%d,%d): native_fmt failed: %s\n", gk, dk, err.c_str());
            return 1;
        }
        cpu::native_fmt_gateless(f, kCap);
        k::NativeExpertLayout L = k::native_expert_layout(gtype, dtype, kG, kF);
        k::native_expert_gateless(L, kCap);
        const size_t tr = f.bytes - f.tail;

        std::vector<std::vector<uint8_t>> h_blobs(kNE);
        uint8_t* d_blobs[kNE] = {};
        std::vector<void*> h_ptrs(kNE, nullptr);
        for (int e = 0; e < kNE; ++e) {
            if (kCounts[e] == 0) continue;   // leave pointer null for dead experts to verify early return
            h_blobs[(size_t) e].resize(f.bytes, 0);
            for (size_t i = 0; i < tr; ++i) h_blobs[(size_t) e][i] = (uint8_t) rng();
            uint8_t* vec = h_blobs[(size_t) e].data() + tr;
            for (int i = 0; i < kG; ++i) put_f16(vec + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
            for (int i = 0; i < kF; ++i) put_f16(vec + 2 * (kG + i), ((rng() & 1) ? -1.f : 1.f) * sv(rng));
            uint8_t* vd = vec + 4 * (kG + kF);
            for (int i = 0; i < kF; ++i) put_f16(vd + 2 * i, ((rng() & 1) ? -1.f : 1.f) * su(rng));
            for (int i = 0; i < kG; ++i) put_f16(vd + 2 * (kF + i), ((rng() & 1) ? -1.f : 1.f) * sv(rng));
            CK(cudaMalloc(&d_blobs[e], f.bytes));
            CK(cudaMemcpy(d_blobs[e], h_blobs[(size_t) e].data(), f.bytes, cudaMemcpyHostToDevice));
            h_ptrs[(size_t) e] = d_blobs[e];
        }
        CK(cudaMemcpy(d_ptrs, h_ptrs.data(), (size_t) kNE * sizeof(void*), cudaMemcpyHostToDevice));

        // --- 2-batch run (B = 4, reusing a single x3_w_ slice [0, kB * slot_bytes + 256)) ---
        const size_t x3_2b_bytes = (size_t) kB * slot_bytes + 256u;
        CK(cudaMemsetAsync(d_out_2b, 0, (size_t) total_pairs * kG * 4, s));
        CK(cudaMemsetAsync(d_xq_h, 0, xq_h_bytes, s));
        size_t dq_bad = 0, dq_nf = 0, sentinel_bad = 0;
        double dq_max_ulp = 0.0;
        std::vector<uint8_t> h_wu((size_t) kB * up_bytes), h_wd((size_t) kB * dn_bytes);
        std::vector<std::vector<uint8_t>> saved_wd(kNE);
        std::vector<uint8_t> saved_wu1;
        for (int e0 = 0; e0 < kNE; e0 += kB) {
            mx::plan_blocks(d_bounds + e0, kB, d_blk, s);
            const int64_t blocks = mx::max_blocks(total_pairs, kB);

            // Up dequant with sentinel fill to verify dead experts stay untouched.
            CK(cudaMemsetAsync(d_w_buf, 0xA5, x3_2b_bytes, s));
            k::exl3_dequant_gu_mxfp8_batch(L, d_ptrs + e0, d_bounds + e0, d_w_buf, kB, s);
            CK(cudaMemcpyAsync(h_wu.data(), d_w_buf, (size_t) kB * up_bytes, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            for (int b = 0; b < kB; ++b) {
                const int e = e0 + b;
                const uint8_t* m = h_wu.data() + (size_t) b * up_bytes;
                if (kCounts[e] == 0) {
                    for (size_t i = 0; i < up_bytes; ++i) sentinel_bad += (m[i] != 0xA5u);
                    continue;
                }
                if (e == 1) saved_wu1.assign(m, m + up_bytes);
                const uint8_t* vb = h_blobs[(size_t) e].data() + tr;
                std::vector<float> ui((size_t) kF * kG);
                cpu::exl3_dequant_inner(gtype, h_blobs[(size_t) e].data() + f.up_off, kG, kF, ui.data());
                const std::vector<double> wu_ref = weight_d(ui, vb, vb + 2 * kG, kG, kF);
                for (int r = 0; r < kF; ++r) {
                    for (int c = 0; c < kG; ++c) {
                        double sc = 0.0;
                        const double gv = block_mxfp8_elem(m, kG, r, c, &sc);
                        const double rv = wu_ref[(size_t) r * kG + c];
                        if (!std::isfinite(gv)) { ++dq_nf; continue; }
                        const double ulp = std::ldexp(1.0, std::max(-9, std::ilogb(std::fabs(rv) / sc + 1e-30) - 3)) * sc;
                        const double d = std::fabs(gv - rv);
                        if (d > 1e-6) dq_max_ulp = std::max(dq_max_ulp, d / ulp);
                        if (!(d <= 0.52 * ulp + 1e-6)) ++dq_bad;
                    }
                }
            }
            mx::Product up;
            up.base = d_w_buf;
            up.stride = up_bytes;
            up.w_rows = kF;
            up.w_cols = kG;
            up.n = kB;
            up.act = d_xq_lat;
            up.act_rows = kT;
            up.bounds = d_bounds + e0;
            up.blk_off = d_blk;
            up.blocks = blocks;
            up.ids = d_tok;
            up.relu2_act = d_xq_h;
            up.relu2_rows = total_pairs;
            up.relu2_cap = kCap;
            mx::run(up, s);

            // Down dequant reuses the exact same d_w_buf with sentinel check for dead experts.
            CK(cudaMemsetAsync(d_w_buf, 0xA5, x3_2b_bytes, s));
            k::exl3_dequant_down_mxfp8_batch(L, d_ptrs + e0, d_bounds + e0, d_w_buf, kB, s);
            CK(cudaMemcpyAsync(h_wd.data(), d_w_buf, (size_t) kB * dn_bytes, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            for (int b = 0; b < kB; ++b) {
                const int e = e0 + b;
                const uint8_t* m = h_wd.data() + (size_t) b * dn_bytes;
                if (kCounts[e] == 0) {
                    for (size_t i = 0; i < dn_bytes; ++i) sentinel_bad += (m[i] != 0xA5u);
                    continue;
                }
                saved_wd[(size_t) e].assign(m, m + dn_bytes);
                const uint8_t* vdb = h_blobs[(size_t) e].data() + tr + 4 * (kG + kF);
                std::vector<float> di((size_t) kG * kF);
                cpu::exl3_dequant_inner(dtype, h_blobs[(size_t) e].data() + f.down_off, kF, kG, di.data());
                const std::vector<double> wd_ref = weight_d(di, vdb, vdb + 2 * kF, kF, kG);
                for (int r = 0; r < kG; ++r) {
                    for (int c = 0; c < kF; ++c) {
                        double sc = 0.0;
                        const double gv = block_mxfp8_elem(m, kF, r, c, &sc);
                        const double rv = wd_ref[(size_t) r * kF + c];
                        if (!std::isfinite(gv)) { ++dq_nf; continue; }
                        const double ulp = std::ldexp(1.0, std::max(-9, std::ilogb(std::fabs(rv) / sc + 1e-30) - 3)) * sc;
                        const double d = std::fabs(gv - rv);
                        if (d > 1e-6) dq_max_ulp = std::max(dq_max_ulp, d / ulp);
                        if (!(d <= 0.52 * ulp + 1e-6)) ++dq_bad;
                    }
                }
            }
            mx::Product dn;
            dn.base = d_w_buf;
            dn.stride = dn_bytes;
            dn.w_rows = kG;
            dn.w_cols = kF;
            dn.n = kB;
            dn.act = d_xq_h;
            dn.act_rows = total_pairs;
            dn.bounds = d_bounds + e0;
            dn.blk_off = d_blk;
            dn.blocks = blocks;
            dn.dst_ids = d_dst;
            dn.dst = d_out_2b;
            dn.ld_dst = kG;
            mx::run(dn, s);
        }
        std::vector<float> h_out_2b((size_t) total_pairs * kG);
        std::vector<uint8_t> h_xq_h(xq_h_bytes);
        CK(cudaMemcpyAsync(h_out_2b.data(), d_out_2b, h_out_2b.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(h_xq_h.data(), d_xq_h, xq_h_bytes, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));

        // --- 1-batch run (all NE = 8 at once) ---
        CK(cudaMemsetAsync(d_out_1b, 0, (size_t) total_pairs * kG * 4, s));
        CK(cudaMemsetAsync(d_xq_h, 0, xq_h_bytes, s));
        mx::plan_blocks(d_bounds, kNE, d_blk, s);
        const int64_t blocks1 = mx::max_blocks(total_pairs, kNE);
        k::exl3_dequant_gu_mxfp8_batch(L, d_ptrs, d_bounds, d_w_buf, kNE, s);
        {
            mx::Product up;
            up.base = d_w_buf;
            up.stride = up_bytes;
            up.w_rows = kF;
            up.w_cols = kG;
            up.n = kNE;
            up.act = d_xq_lat;
            up.act_rows = kT;
            up.bounds = d_bounds;
            up.blk_off = d_blk;
            up.blocks = blocks1;
            up.ids = d_tok;
            up.relu2_act = d_xq_h;
            up.relu2_rows = total_pairs;
            up.relu2_cap = kCap;
            mx::run(up, s);
        }
        k::exl3_dequant_down_mxfp8_batch(L, d_ptrs, d_bounds, d_w_buf, kNE, s);
        {
            mx::Product dn;
            dn.base = d_w_buf;
            dn.stride = dn_bytes;
            dn.w_rows = kG;
            dn.w_cols = kF;
            dn.n = kNE;
            dn.act = d_xq_h;
            dn.act_rows = total_pairs;
            dn.bounds = d_bounds;
            dn.blk_off = d_blk;
            dn.blocks = blocks1;
            dn.dst_ids = d_dst;
            dn.dst = d_out_1b;
            dn.ld_dst = kG;
            mx::run(dn, s);
        }
        std::vector<float> h_out_1b((size_t) total_pairs * kG);
        CK(cudaMemcpyAsync(h_out_1b.data(), d_out_1b, h_out_1b.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));

        const bool batch_eq = std::memcmp(h_out_2b.data(), h_out_1b.data(), h_out_2b.size() * 4) == 0;

        // --- FP64 dot-product match (< 5e-5) on decoded block_mxfp8 down weights * xq_h ---
        double dot_num = 0.0, dot_den = 0.0;
        size_t dot_nf = 0;
        for (int e : {1, 2, 3, 5, 6, 7}) {
            const int p0 = h_bounds[e], p1 = h_bounds[e + 1];
            for (const int p : {p0, (p0 + p1) / 2, p1 - 1}) {
                const int out_row = h_dst[(size_t) p];
                std::vector<double> hv((size_t) kF);
                for (int c = 0; c < kF; ++c) hv[(size_t) c] = act_mxfp8_elem(h_xq_h.data(), total_pairs, kF, p, c);
                for (int r = 0; r < kG; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < kF; ++c) acc += hv[(size_t) c] * block_mxfp8_elem(saved_wd[(size_t) e].data(), kF, r, c);
                    const float gv = h_out_2b[(size_t) out_row * kG + r];
                    if (!std::isfinite(gv)) { ++dot_nf; continue; }
                    dot_num += std::fabs((double) gv - acc);
                    dot_den += std::fabs(acc);
                }
            }
        }
        const double dot_rel = dot_num / (dot_den + 1e-30);

        // --- End-to-end L1 rel error (< 0.065) vs unrounded FP64 reference, plus tight fused-relu2 up check ---
        // (On zero-mean Gaussian weights/activations, E4M3 W8A8 + relu2 has a theoretical floor of ~5.6%.)
        size_t up_bad = 0, up_nf = 0;
        double up_max_ulp = 0.0;
        double e2e_num = 0.0, e2e_den = 0.0;
        size_t e2e_nf = 0;
        const size_t h_sc_off = ((size_t) total_pairs * (size_t) kF + 15u) & ~(size_t) 15u;
        for (int e : {1, 2, 3, 5, 6, 7}) {
            const uint8_t* vb = h_blobs[(size_t) e].data() + tr;
            const uint8_t* vdb = vb + 4 * (kG + kF);
            std::vector<float> ui((size_t) kF * kG), di((size_t) kG * kF);
            cpu::exl3_dequant_inner(gtype, h_blobs[(size_t) e].data() + f.up_off, kG, kF, ui.data());
            cpu::exl3_dequant_inner(dtype, h_blobs[(size_t) e].data() + f.down_off, kF, kG, di.data());
            const int p0 = h_bounds[e], p1 = h_bounds[e + 1];
            for (const int p : {p0, p1 - 1}) {
                const int tok = h_tok[(size_t) p];
                const int out_row = h_dst[(size_t) p];
                std::vector<double> xd(x.begin() + (size_t) tok * kG, x.begin() + (size_t) (tok + 1) * kG);
                std::vector<double> uu((size_t) kF), hh((size_t) kF), yy((size_t) kG);
                exl3_reference::matrix_d(ui, vb, vb + 2 * kG, kG, kF, xd.data(), uu.data());
                for (int r = 0; r < kF; ++r) {
                    const double v = std::max((double) kCap * std::tanh(uu[(size_t) r] / (double) kCap), 0.0);
                    hh[(size_t) r] = v * v;
                }
                if (e == 1 && p == p0) {
                    std::vector<double> xq(kG);
                    for (int c = 0; c < kG; ++c) xq[(size_t) c] = act_mxfp8_elem(h_xq_lat.data(), kT, kG, tok, c);
                    for (int r = 0; r < kF; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < kG; ++c) acc += xq[(size_t) c] * block_mxfp8_elem(saved_wu1.data(), kG, r, c);
                        const double hv = std::max((double) kCap * std::tanh(acc / (double) kCap), 0.0);
                        const double h2 = hv * hv;
                        const uint8_t sb_h = h_xq_h[h_sc_off + (size_t) p * (size_t) (kF >> 5) + (size_t) (r >> 5)];
                        const double sc_h = std::ldexp(1.0, (int) sb_h - 127);
                        const double h_gpu = e4m3_to_double(h_xq_h[(size_t) p * (size_t) kF + (size_t) r]) * sc_h;
                        if (!std::isfinite(h_gpu)) { ++up_nf; continue; }
                        const double ulp = std::ldexp(1.0, std::max(-9, std::ilogb(std::fabs(h2) / sc_h + 1e-30) - 3)) * sc_h;
                        const double d = std::fabs(h_gpu - h2);
                        if (d > 1e-4) up_max_ulp = std::max(up_max_ulp, d / ulp);
                        if (!(d <= 0.55 * ulp + 1e-4)) ++up_bad;
                    }
                }
                exl3_reference::matrix_d(di, vdb, vdb + 2 * kF, kF, kG, hh.data(), yy.data());
                for (int r = 0; r < kG; ++r) {
                    const float gv = h_out_2b[(size_t) out_row * kG + r];
                    if (!std::isfinite(gv)) { ++e2e_nf; continue; }
                    e2e_num += std::fabs((double) gv - yy[(size_t) r]);
                    e2e_den += std::fabs(yy[(size_t) r]);
                }
            }
        }
        const double e2e_rel = e2e_num / (e2e_den + 1e-30);

        const bool ok = dq_bad == 0 && dq_nf == 0 && sentinel_bad == 0 && batch_eq &&
                        up_bad == 0 && up_nf == 0 &&
                        dot_nf == 0 && dot_rel < 5e-5 && e2e_nf == 0 && e2e_rel < 0.065;
        if (!ok) ++failures;
        std::printf("gateless mxfp8 (%s/%s) 768x4096 cap=%.1f NE=%d (2xB=%d): dq bad=%zu nf=%zu ulp=%.3f sent=%zu | up bad=%zu ulp=%.3f | 2b==1b %s | dot %.3e | e2e %.3e %s\n",
                    bpw(gk).c_str(), bpw(dk).c_str(), kCap, kNE, kB, dq_bad, dq_nf, dq_max_ulp, sentinel_bad,
                    up_bad, up_max_ulp, batch_eq ? "BIT-EXACT" : "DIFF", dot_rel, e2e_rel, ok ? "ok" : "FAIL");
        for (int e = 0; e < kNE; ++e)
            if (d_blobs[e]) cudaFree(d_blobs[e]);
    }
    cudaFree(d_x);
    cudaFree(d_out_2b);
    cudaFree(d_out_1b);
    cudaFree(d_w_buf);
    cudaFree(d_xq_lat);
    cudaFree(d_xq_h);
    cudaFree(d_bounds);
    cudaFree(d_tok);
    cudaFree(d_dst);
    cudaFree(d_blk);
    cudaFree(d_ptrs);
    return failures;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("exl3_gpu_parity_mxfp8: no GPU\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    const int fail = gateless_relu2_mxfp8_prefill_check(s);
    CK(cudaStreamDestroy(s));
    std::printf(fail ? "exl3_gpu_parity_mxfp8: %d failed\n" : "exl3_gpu_parity_mxfp8: all passed\n", fail);
    return fail ? 1 : 0;
}
