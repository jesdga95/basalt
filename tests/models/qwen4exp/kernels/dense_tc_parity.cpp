// tests/models/qwen4exp/kernels/dense_tc_parity.cpp - dense_tc (DEC_DTC) against native_mmvq, and its column contract.
//
//     build/dense_tc_parity [--bench]
//
// Random GGUF blocks (fp16 scales rewritten as normal values) and normal activations, one q8_1 quantization shared
// by both paths, at the model's projection shapes.  Checks:
//   - every column of a T-column dense_tc call is bitwise equal to the same column of the widest call (T = 1..40:
//     more columns than one mma takes, so the wide launches' column groups), and the widest call's columns to the
//     one-column calls (the batch identity);
//   - the int8-row form's columns of wide windows (41..256, one matrix and a pair) bitwise equal to each column alone;
//   - the error against native_mmvq's single-column outputs (the current numerics): max |diff| / max |ref| and the
//     RMS of the diff over the RMS of ref, per case; it fails above 1e-3 RMS.
// --bench: native_mmvq and dense_tc timed per T as CUDA graphs over enough weight copies that the L2 holds none
// (launched as programmatic dependents under PDL=1).
#include "basalt/ggml/ggml.h"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct Case {
    const char* name;
    int type, n_in, n_out;
    int block_bytes;
    int scale_at[2];
};

const Case CASES[] = {
    {"qkv Q6_K", 14, 2560, 10240, 210, {208, -1}},
    {"qkv Q4_K", 12, 2560, 10240, 144, {0, 2}},
    {"qkv Q5_K", 13, 2560, 10240, 176, {0, 2}},
    {"qkv IQ4_XS", 23, 2560, 10240, 136, {0, -1}},
    {"z Q6_K", 14, 2560, 6144, 210, {208, -1}},
    {"z IQ4_XS", 23, 2560, 6144, 136, {0, -1}},
    {"z IQ3_S", 21, 2560, 6144, 110, {0, -1}},
    {"out Q6_K", 14, 6144, 2560, 210, {208, -1}},
    {"out IQ4_XS", 23, 6144, 2560, 136, {0, -1}},
    {"out Q4_K", 12, 6144, 2560, 144, {0, 2}},
    {"out Q5_K", 13, 6144, 2560, 176, {0, 2}},
    {"out IQ3_S", 21, 6144, 2560, 110, {0, -1}},
    {"q Q6_K", 14, 2560, 12288, 210, {208, -1}},
    {"kv Q6_K", 14, 2560, 512, 210, {208, -1}},
    {"tail Q4_K", 12, 1024, 1000, 144, {0, 2}},
    {"tail Q6_K", 14, 1536, 999, 210, {208, -1}},
    {"qkv Q3_K", 11, 2560, 10240, 110, {108, -1}},
    {"z Q3_K", 11, 2560, 6144, 110, {108, -1}},
    {"out Q3_K", 11, 6144, 2560, 110, {108, -1}},
    {"q Q3_K", 11, 2560, 12288, 110, {108, -1}},
    {"qkv Q2_0", 42, 2560, 10240, 18, {0, -1}},
    {"z Q2_0", 42, 2560, 6144, 18, {0, -1}},
    {"q Q2_0", 42, 2560, 12288, 18, {0, -1}},
    {"tail Q3_K", 11, 1536, 999, 110, {108, -1}},
    {"tail Q2_0", 42, 1024, 1000, 18, {0, -1}},
    {"qkv Q8_0", 8, 2560, 10240, 34, {0, -1}},
    {"z Q8_0", 8, 2560, 6144, 34, {0, -1}},
    {"out Q8_0", 8, 6144, 2560, 34, {0, -1}},
    {"q Q8_0", 8, 2560, 12288, 34, {0, -1}},
    {"kv Q8_0", 8, 2560, 512, 34, {0, -1}},
    {"tail Q8_0", 8, 1024, 1000, 34, {0, -1}},
    {"tail2 Q8_0", 8, 1536, 999, 34, {0, -1}},
    {"out Q8_0 a3b", 8, 4096, 2048, 34, {0, -1}},
    {"qkv Q8_0 a3b", 8, 2048, 8192, 34, {0, -1}},
    {"out Q6_K a3b", 14, 4096, 2048, 210, {208, -1}},
    {"kv IQ3_S", 21, 6144, 512, 110, {0, -1}},
    // the int8-row form (codes, then a float scale a row): Qwen4-35B-A3B's attention q, k/v and output, GDN qkv / z
    {"q I8ROW", 1001, 2048, 8192, 32, {-1, -1}},
    {"kv I8ROW", 1001, 2048, 512, 32, {-1, -1}},
    {"out I8ROW", 1001, 4096, 2048, 32, {-1, -1}},
    {"qkv I8ROW", 1001, 2048, 8192, 32, {-1, -1}},
    {"z I8ROW", 1001, 2048, 4096, 32, {-1, -1}},
    {"qkv IQ3_S", 21, 2560, 10240, 110, {0, -1}},
    {"q IQ3_S", 21, 2560, 12288, 110, {0, -1}},
    {"kv2 IQ3_S", 21, 2560, 512, 110, {0, -1}},
    {"split IQ3_S", 21, 2048, 3999, 110, {0, -1}},
    {"tail IQ3_S", 21, 1536, 999, 110, {0, -1}},
    {"wide IQ3_S", 21, 7168, 512, 110, {0, -1}},
    {"ring IQ3_S", 21, 7680, 999, 110, {0, -1}},
};

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

std::vector<uint8_t> make_weights(const Case& c, std::mt19937& rng) {
    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    if (c.type == 1001) {   // the row scales: normal floats
        std::normal_distribution<float> sd(0.01f, 0.002f);
        for (int r = 0; r < c.n_out; ++r) {
            const float v = sd(rng);
            std::memcpy(&w[(std::size_t) c.n_out * c.n_in + (std::size_t) r * 4], &v, 4);
        }
        return w;
    }
    const std::size_t nb = wbytes / (std::size_t) c.block_bytes;
    for (std::size_t k = 0; k < nb; ++k)
        for (int at : c.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
    return w;
}

double h2f(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (1024 + m), e - 25);
    return (h >> 15) ? -v : v;
}

// float64 reference for Q8_0: sum over blocks of d_w * d_x * (exact integer dot), from the same q8_1 columns
std::vector<double> cpu_q8_0(const Case& c, const std::vector<uint8_t>& w, const std::vector<uint8_t>& xq, int cols) {
    const int nb = c.n_in / 32;
    const std::size_t qcol = (std::size_t) nb * 36;
    std::vector<double> y((std::size_t) cols * c.n_out);
    for (int j = 0; j < cols; ++j)
        for (int r = 0; r < c.n_out; ++r) {
            double sum = 0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* wb = &w[((std::size_t) r * nb + b) * 34];
                const uint8_t* xb = &xq[j * qcol + (std::size_t) b * 36];
                uint16_t dwh, dxh;
                std::memcpy(&dwh, wb, 2);
                std::memcpy(&dxh, xb, 2);
                long dot = 0;
                for (int k = 0; k < 32; ++k) dot += (long) (int8_t) wb[2 + k] * (int8_t) xb[4 + k];
                sum += h2f(dwh) * h2f(dxh) * (double) dot;
            }
            y[(std::size_t) j * c.n_out + r] = sum;
        }
    return y;
}

// float64 reference via ggml row dequantization and double accumulation over the q8_1 columns
std::vector<double> cpu_dequant_dot(const Case& c, const std::vector<uint8_t>& w, const std::vector<uint8_t>& xq,
                                    int cols) {
    const int nb = c.n_in / 32;
    const std::size_t qcol = (std::size_t) nb * 36, rb = w.size() / (std::size_t) c.n_out;
    std::vector<double> xd((std::size_t) cols * c.n_in);
    for (int j = 0; j < cols; ++j)
        for (int b = 0; b < nb; ++b) {
            const uint8_t* xb = &xq[j * qcol + (std::size_t) b * 36];
            uint16_t dxh;
            std::memcpy(&dxh, xb, 2);
            const double dx = h2f(dxh);
            for (int k = 0; k < 32; ++k) xd[(std::size_t) j * c.n_in + b * 32 + k] = dx * (double) (int8_t) xb[4 + k];
        }
    const auto* tr = ggml_get_type_traits((ggml_type) c.type);
    std::vector<float> row(c.n_in);
    std::vector<double> y((std::size_t) cols * c.n_out);
    for (int r = 0; r < c.n_out; ++r) {
        tr->to_float(&w[(std::size_t) r * rb], row.data(), c.n_in);
        for (int j = 0; j < cols; ++j) {
            double sum = 0;
            for (int e = 0; e < c.n_in; ++e) sum += (double) row[e] * xd[(std::size_t) j * c.n_in + e];
            y[(std::size_t) j * c.n_out + r] = sum;
        }
    }
    return y;
}

bool parity(const Case& c, cudaStream_t s) {
    constexpr int TM = 40;
    std::mt19937 rng(777u + (unsigned) c.type * 31u + (unsigned) c.n_out);
    const std::vector<uint8_t> w = make_weights(c, rng);
    std::vector<float> x((std::size_t) TM * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);
    void *dw = nullptr, *xq = nullptr;
    float *dx = nullptr, *yref = nullptr, *yt = nullptr;
    const std::size_t ybytes = (std::size_t) TM * c.n_out * 4;
    if (!ck(cudaMalloc(&dw, w.size()), "malloc") || !ck(cudaMalloc(&xq, qcol * TM), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&yref, ybytes), "malloc") ||
        !ck(cudaMalloc(&yt, ybytes * (TM + 1)), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    const auto lay = basalt::kernels::dense_tc_layout(c.type, c.n_in, c.n_out, dw);
    if (!basalt::kernels::dense_tc_supported(c.type, c.n_in) ||
        !basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, dw) ||
        basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, nullptr) ||
        basalt::kernels::dense_tc_layout(c.type, c.n_in, c.n_out, nullptr) != basalt::kernels::DenseTcLayout::none ||
        basalt::kernels::dense_tc_supported(c.type, c.n_in, c.n_out, (const uint8_t*) dw + 1) ||
        basalt::kernels::dense_tc_layout(c.type, c.n_in, c.n_out, (const uint8_t*) dw + 1) !=
            basalt::kernels::DenseTcLayout::none ||
        (c.type != 1001 && lay == basalt::kernels::DenseTcLayout::none)) {
        std::printf("%-12s %5d x %5d  FAIL: unexpected dense_tc_supported/layout predicate\n", c.name, c.n_in, c.n_out);
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
        return false;
    }
    cudaDeviceSynchronize();   // pageable copies may still be in flight for a non-blocking stream
    basalt::kernels::native_quantize_q8_1(dx, xq, c.n_in, TM, s);
    for (int j = 0; j < TM; ++j)
        basalt::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + j * qcol, yref + (std::size_t) j * c.n_out,
                                     c.n_in, c.n_out, 1, s);
    cudaMemsetAsync(yt, 0xff, ybytes * (TM + 1), s);
    for (int T = 1; T <= TM; ++T)
        basalt::kernels::dense_tc(c.type, dw, xq, yt + (std::size_t) T * TM * c.n_out, c.n_in, c.n_out, T, s);
    // each column alone (into the unused row 0 of yt, a column at a time)
    std::vector<float> one((std::size_t) TM * c.n_out);
    for (int j = 0; j < TM; ++j) {
        basalt::kernels::dense_tc(c.type, dw, (const uint8_t*) xq + j * qcol, yt, c.n_in, c.n_out, 1, s);
        cudaMemcpyAsync(one.data() + (std::size_t) j * c.n_out, yt, (std::size_t) c.n_out * 4, cudaMemcpyDeviceToHost, s);
    }
    if (!ck(cudaStreamSynchronize(s), "run")) return false;
    std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
    cudaMemcpy(ref.data(), yref, ybytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(got.data(), yt, got.size() * 4, cudaMemcpyDeviceToHost);
    long long bits = 0, nonfinite = 0, alone = 0;
    const float* g8 = got.data() + (std::size_t) TM * TM * c.n_out;
    for (std::size_t i = 0; i < one.size(); ++i) alone += std::memcmp(&one[i], &g8[i], 4) != 0;
    bits += alone;
    for (int T = 1; T <= TM; ++T)
        for (int j = 0; j < T; ++j)
            for (int r = 0; r < c.n_out; ++r) {
                const float a = got[((std::size_t) T * TM + j) * c.n_out + r], b = g8[(std::size_t) j * c.n_out + r];
                if (std::memcmp(&a, &b, 4) != 0) ++bits;
                if (!std::isfinite(a)) ++nonfinite;
            }
    double maxd = 0, maxr = 0, sd = 0, sr = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) g8[i] - (double) ref[i]);
        maxd = std::max(maxd, d);
        maxr = std::max(maxr, std::fabs((double) ref[i]));
        sd += d * d;
        sr += (double) ref[i] * ref[i];
    }
    const double rms = std::sqrt(sd / std::max(sr, 1e-300));
    bool ok = bits == 0 && nonfinite == 0 && rms < 1e-3;
    if (c.type == 8 || c.type == 21) {   // against float64, for every T's columns; native_mmvq's own error alongside
        std::vector<uint8_t> xh(qcol * TM);
        cudaMemcpy(xh.data(), xq, xh.size(), cudaMemcpyDeviceToHost);
        const std::vector<double> ex = c.type == 8 ? cpu_q8_0(c, w, xh, TM) : cpu_dequant_dot(c, w, xh, TM);
        double dd = 0, dn = 0, rr = 0, mx = 0, max_ref_abs = 0;
        for (std::size_t i = 0; i < ex.size(); ++i) {
            const double de = std::fabs((double) g8[i] - ex[i]);
            dd += de * de;
            dn += (ref[i] - ex[i]) * (ref[i] - ex[i]);
            rr += ex[i] * ex[i];
            mx = std::max(mx, std::fabs(ex[i]));
            max_ref_abs = std::max(max_ref_abs, de);
        }
        const double rd = std::sqrt(dd / std::max(rr, 1e-300)), rn = std::sqrt(dn / std::max(rr, 1e-300));
        double tmax = 0;   // every T's column j against float64 too
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                for (int r = 0; r < c.n_out; ++r)
                    tmax = std::max(tmax, std::fabs(got[((std::size_t) T * TM + j) * c.n_out + r] -
                                                    ex[(std::size_t) j * c.n_out + r]));
        // column position invariance (even/odd mma lanes) and, for IQ3_S, 4-byte-aligned ring fallback
        long long pos_bits = 0, off4_bits = 0;
        bool off4_layout_ok = true;
        if (c.type == 21) {
            void *xrep = nullptr, *dw4 = nullptr;
            if (!ck(cudaMalloc(&xrep, qcol * TM), "malloc") || !ck(cudaMalloc(&dw4, w.size() + 32), "malloc")) {
                cudaFree(xrep); cudaFree(dw4);
                cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
                return false;
            }
            std::vector<uint8_t> hrep(qcol * TM);
            for (int j = 0; j < TM; ++j) std::memcpy(&hrep[j * qcol], xh.data(), qcol);
            cudaMemcpy(xrep, hrep.data(), hrep.size(), cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            cudaMemsetAsync(yt, 0xff, ybytes, s);
            basalt::kernels::dense_tc(c.type, dw, xrep, yt, c.n_in, c.n_out, TM, s);
            cudaStreamSynchronize(s);
            std::vector<float> ypos((std::size_t) TM * c.n_out);
            cudaMemcpy(ypos.data(), yt, ypos.size() * 4, cudaMemcpyDeviceToHost);
            for (int j = 0; j < TM; ++j)
                for (int r = 0; r < c.n_out; ++r) {
                    const float vp = ypos[(std::size_t) j * c.n_out + r];
                    if (!std::isfinite(vp)) ++nonfinite;
                    if (std::memcmp(&vp, &g8[r], 4) != 0) ++pos_bits;
                }
            cudaMemset(dw4, 0xff, w.size() + 32);
            uint8_t* w4 = static_cast<uint8_t*>(dw4) + 4;
            cudaMemcpy(w4, w.data(), w.size(), cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            const auto lay4 = basalt::kernels::dense_tc_layout(c.type, c.n_in, c.n_out, w4);
            off4_layout_ok = (lay4 == basalt::kernels::DenseTcLayout::split2 ||
                              lay4 == basalt::kernels::DenseTcLayout::split1);
            cudaMemsetAsync(yt, 0xff, ybytes * (TM + 1), s);
            const int off4_ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, TM};
            for (int T : off4_ts)
                basalt::kernels::dense_tc(c.type, w4, xq, yt + (std::size_t) T * TM * c.n_out,
                                          c.n_in, c.n_out, T, s);
            cudaStreamSynchronize(s);
            std::vector<float> got4((std::size_t) (TM + 1) * TM * c.n_out);
            cudaMemcpy(got4.data(), yt, got4.size() * 4, cudaMemcpyDeviceToHost);
            const float* g4_tm = got4.data() + (std::size_t) TM * TM * c.n_out;
            for (int T : off4_ts)
                for (int j = 0; j < T; ++j)
                    for (int r = 0; r < c.n_out; ++r) {
                        const float v4 = got4[((std::size_t) T * TM + j) * c.n_out + r];
                        if (!std::isfinite(v4)) ++nonfinite;
                        if (std::memcmp(&v4, &g4_tm[(std::size_t) j * c.n_out + r], 4) != 0) ++off4_bits;
                    }
            for (std::size_t i = 0; i < ex.size(); ++i) {
                if (!std::isfinite(g4_tm[i])) ++nonfinite;
                else tmax = std::max(tmax, std::fabs((double) g4_tm[i] - ex[i]));
            }
            cudaFree(xrep);
            cudaFree(dw4);
        }
        const bool k = nonfinite == 0 && rd < 1e-5 && tmax < 1e-4 * mx && pos_bits == 0 && off4_bits == 0 &&
                       off4_layout_ok;
        if (c.type == 21)
            std::printf("   %s float64: max|d| %.3e  max|d|/max|ref| %.3e  dense_tc rms %.3e  native_mmvq rms %.3e  "
                        "worst |d| over all T %.3e  pos/off4 diff %lld/%lld  %s\n",
                        c.name, max_ref_abs, max_ref_abs / std::max(mx, 1e-30), rd, rn, tmax, pos_bits, off4_bits,
                        k ? "PASS" : "FAIL");
        else
            std::printf("   %s float64: max|d| %.3e  max|d|/max|ref| %.3e  dense_tc rms %.3e  native_mmvq rms %.3e  "
                        "worst |d| over all T %.3e  %s\n",
                        c.name, max_ref_abs, max_ref_abs / std::max(mx, 1e-30), rd, rn, tmax, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    std::printf("%-12s %5d x %5d  T-columns bitwise: %s (%lld diff, %lld nonfinite)  vs native: max|d| %.3e  "
                "max|d|/max|ref| %.3e  rms %.3e  %s\n",
                c.name, c.n_in, c.n_out, bits == 0 ? "yes" : "NO", bits, nonfinite, maxd, maxd / std::max(maxr, 1e-30),
                rms, ok ? "PASS" : "FAIL");
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(yref); cudaFree(yt);
    return ok;
}

// dense_tc_pair of a qkv and a z case: each output's T columns bitwise equal to the 8-column call, and its error
// against native_mmvq
bool pair_parity(const Case& a, const Case& b, cudaStream_t s) {
    constexpr int TM = 40;
    std::mt19937 rng(4242u + (unsigned) a.type * 7u + (unsigned) b.type);
    const std::vector<uint8_t> wa = make_weights(a, rng), wb = make_weights(b, rng);
    std::vector<float> x((std::size_t) TM * a.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(a.n_in, 1);
    void *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ra = nullptr, *rb = nullptr, *ya = nullptr, *yb = nullptr;
    cudaMalloc(&dwa, wa.size()); cudaMalloc(&dwb, wb.size()); cudaMalloc(&xq, qcol * TM);
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&ra, (std::size_t) TM * a.n_out * 4); cudaMalloc(&rb, (std::size_t) TM * b.n_out * 4);
    cudaMalloc(&ya, (std::size_t) (TM + 1) * TM * a.n_out * 4); cudaMalloc(&yb, (std::size_t) (TM + 1) * TM * b.n_out * 4);
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, TM, s);
    for (int j = 0; j < TM; ++j) {
        basalt::kernels::native_mmvq(a.type, dwa, (const uint8_t*) xq + j * qcol, ra + (std::size_t) j * a.n_out, a.n_in,
                                     a.n_out, 1, s);
        basalt::kernels::native_mmvq(b.type, dwb, (const uint8_t*) xq + j * qcol, rb + (std::size_t) j * b.n_out, b.n_in,
                                     b.n_out, 1, s);
    }
    for (int T = 1; T <= TM; ++T)
        basalt::kernels::dense_tc_pair(a.type, dwa, ya + (std::size_t) T * TM * a.n_out, a.n_out, b.type, dwb,
                                       yb + (std::size_t) T * TM * b.n_out, b.n_out, xq, a.n_in, T, s);
    if (!ck(cudaStreamSynchronize(s), "pair run")) return false;
    bool ok = true;
    for (int m = 0; m < 2; ++m) {
        const Case& c = m == 0 ? a : b;
        float* dy = m == 0 ? ya : yb;
        float* dr = m == 0 ? ra : rb;
        std::vector<float> ref((std::size_t) TM * c.n_out), got((std::size_t) (TM + 1) * TM * c.n_out);
        cudaMemcpy(ref.data(), dr, ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
        long long bits = 0;
        const float* g8 = got.data() + (std::size_t) TM * TM * c.n_out;
        for (int T = 1; T <= TM; ++T)
            for (int j = 0; j < T; ++j)
                for (int r = 0; r < c.n_out; ++r)
                    if (std::memcmp(&got[((std::size_t) T * TM + j) * c.n_out + r], &g8[(std::size_t) j * c.n_out + r], 4))
                        ++bits;
        double maxd = 0, maxr = 0, sd = 0, sr = 0;
        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double d = std::fabs((double) g8[i] - (double) ref[i]);
            maxd = std::max(maxd, d);
            maxr = std::max(maxr, std::fabs((double) ref[i]));
            sd += d * d;
            sr += (double) ref[i] * ref[i];
        }
        const double rms = std::sqrt(sd / std::max(sr, 1e-300));
        const bool k = bits == 0 && rms < 1e-3;
        uint64_t h = 1469598103934665603ull;   // FNV-1a of the 8-column output
        const uint8_t* hb = reinterpret_cast<const uint8_t*>(g8);
        for (std::size_t i = 0; i < (std::size_t) TM * c.n_out * 4; ++i) h = (h ^ hb[i]) * 1099511628211ull;
        std::printf("pair %-10s + %-10s [%d] T-columns bitwise: %s (%lld)  vs native: max|d|/max|ref| %.3e  rms %.3e  "
                    "hash %016llx  %s\n",
                    a.name, b.name, m, bits == 0 ? "yes" : "NO", bits, maxd / std::max(maxr, 1e-30), rms,
                    (unsigned long long) h, k ? "PASS" : "FAIL");
        ok = ok && k;
    }
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ra); cudaFree(rb); cudaFree(ya); cudaFree(yb);
    return ok;
}

// µs per call: NL calls on NL distinct weight copies (> L2), captured once as a graph, best of `reps` replays
template<typename F>
double time_graph(F&& call, int NL, cudaStream_t s, int reps = 7) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    {
        basalt::kernels::PdlScope ps(true);   // with PDL=1, as the verify graphs launch them
        for (int l = 0; l < NL; ++l) call(l);
    }
    cudaStreamEndCapture(s, &g);
    cudaGraphInstantiate(&ge, g, 0);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaGraphLaunch(ge, s);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0, s);
        cudaGraphLaunch(ge, s);
        cudaEventRecord(e1, s);
        cudaEventSynchronize(e1);
        float m = 0;
        cudaEventElapsedTime(&m, e0, e1);
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 1000.0 * ms[ms.size() / 2] / NL;
}

bool match_cases(const char* name, const char* pick) {
    if (pick == nullptr) return true;
    const std::string all(pick), nm(name);
    for (std::size_t a = 0; a <= all.size();) {
        std::size_t b = all.find(',', a);
        if (b == std::string::npos) b = all.size();
        if (b > a && nm.find(all.substr(a, b - a)) != std::string::npos) return true;
        a = b + 1;
    }
    return false;
}

// --bench-cases NAMES (comma-separated substrings) picks the cases; --bench-warm replays one weight copy (L2-warm)
void bench(cudaStream_t s, const char* pick, bool warm) {
    std::vector<const Case*> sel;
    for (const Case& c : CASES) {
        const bool on = pick == nullptr ? (&c == &CASES[0] || &c == &CASES[1] || &c == &CASES[3] || &c == &CASES[4] ||
                                           &c == &CASES[7] || &c == &CASES[12])
                                        : match_cases(c.name, pick);
        if (on) sel.push_back(&c);
    }
    std::printf("\nbench: us per call (median of 7 graph replays), GB/s of the weight bytes%s\n", warm ? ", L2-warm" : "");
    for (const Case* c : sel) {
        const std::size_t wb = basalt::kernels::native_mmvq_weight_bytes(c->type, c->n_in, c->n_out);
        const int NL = warm ? 16 : (int) std::max<std::size_t>(8, (400u << 20) / wb);
        std::mt19937 rng(99u);
        const std::vector<uint8_t> w = make_weights(*c, rng);
        uint8_t* dw = nullptr;
        void* xq = nullptr;
        float *dx = nullptr, *y = nullptr;
        cudaMalloc(&dw, wb * NL);
        for (int l = 0; l < (warm ? 1 : NL); ++l) cudaMemcpy(dw + wb * l, w.data(), wb, cudaMemcpyHostToDevice);
        constexpr int TB = 224;   // the widest window timed
        cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(c->n_in, TB));
        cudaMalloc(&dx, (std::size_t) TB * c->n_in * 4);
        cudaMalloc(&y, (std::size_t) TB * c->n_out * 4);
        std::vector<float> x((std::size_t) TB * c->n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, c->n_in, TB, s);
        std::printf("%-12s %5d x %5d  %.1f MB  floor %.2f us at 1.79 TB/s\n", c->name, c->n_in, c->n_out, wb / 1e6,
                    wb / 1.79e6);
        std::printf("   T   native us   GB/s   dtc us   GB/s   speedup   dtc as 8-column launches us\n");
        const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c->n_in, 1);
        for (const int T : {1, 2, 4, 8, 16, 32, 64, 128, TB}) {
            const double tn = time_graph([&](int l) {
                basalt::kernels::native_mmvq(c->type, dw + wb * (warm ? 0 : l), xq, y, c->n_in, c->n_out, T, s);
            }, NL, s);
            const double td = time_graph([&](int l) {
                basalt::kernels::dense_tc(c->type, dw + wb * (warm ? 0 : l), xq, y, c->n_in, c->n_out, T, s);
            }, NL, s);
            const double t8 = time_graph([&](int l) {
                for (int c0 = 0; c0 < T; c0 += 8)
                    basalt::kernels::dense_tc(c->type, dw + wb * (warm ? 0 : l), (const uint8_t*) xq + c0 * qcol,
                                              y + (std::size_t) c0 * c->n_out, c->n_in, c->n_out, std::min(8, T - c0), s);
            }, NL, s);
            std::printf("  %3d  %8.2f %7.0f %8.2f %7.0f   %.2fx   %8.2f\n", T, tn, wb / tn / 1e3, td, wb / td / 1e3, tn / td, t8);
        }
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y);
    }
}

// --bench-pair: dense_tc_pair of qkv + z against dense_tc qkv then native z, L2-cold (--bench-warm: L2-warm)
void bench_pair(cudaStream_t s, bool warm) {
    const int pairs[][2] = {{0, 6}, {1, 5}, {3, 5}, {0, 4}, {1, 6}, {3, 6}, {25, 26}};
    std::printf("\npair bench: us per call (median of 7 graph replays)\n");
    for (const auto& pr : pairs) {
        const Case &a = CASES[pr[0]], &b = CASES[pr[1]];
        const std::size_t wba = basalt::kernels::native_mmvq_weight_bytes(a.type, a.n_in, a.n_out);
        const std::size_t wbb = basalt::kernels::native_mmvq_weight_bytes(b.type, b.n_in, b.n_out);
        const std::size_t wb = ((wba + 255) & ~(std::size_t) 255) + ((wbb + 255) & ~(std::size_t) 255);
        const int NL = warm ? 16 : (int) std::max<std::size_t>(8, (400u << 20) / wb), NW = warm ? 1 : NL;
        std::mt19937 rng(5u);
        const std::vector<uint8_t> w0 = make_weights(a, rng), w1 = make_weights(b, rng);
        uint8_t* dw = nullptr;
        void* xq = nullptr;
        float *dx = nullptr, *y0 = nullptr, *y1 = nullptr;
        cudaMalloc(&dw, wb * NW);
        const std::size_t off1 = (wba + 255) & ~(std::size_t) 255;
        for (int l = 0; l < NW; ++l) {
            cudaMemcpy(dw + wb * l, w0.data(), wba, cudaMemcpyHostToDevice);
            cudaMemcpy(dw + wb * l + off1, w1.data(), wbb, cudaMemcpyHostToDevice);
        }
        cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(a.n_in, 8));
        cudaMalloc(&dx, (std::size_t) 8 * a.n_in * 4);
        cudaMalloc(&y0, (std::size_t) 8 * a.n_out * 4);
        cudaMalloc(&y1, (std::size_t) 8 * b.n_out * 4);
        std::vector<float> x((std::size_t) 8 * a.n_in);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, 8, s);
        std::printf("%-10s + %-10s %.1f MB  floor %.2f us at 1.79 TB/s\n   T   serial us   pair us   GB/s\n", a.name,
                    b.name, (wba + wbb) / 1e6, (wba + wbb) / 1.79e6);
        for (int T = 1; T <= 4; ++T) {
            const double ts = time_graph([&](int l0) {
                const int l = warm ? 0 : l0;
                basalt::kernels::dense_tc(a.type, dw + wb * l, xq, y0, a.n_in, a.n_out, T, s);
                basalt::kernels::native_mmvq(b.type, dw + wb * l + off1, xq, y1, b.n_in, b.n_out, T, s);
            }, NL, s);
            const double tp = time_graph([&](int l0) {
                const int l = warm ? 0 : l0;
                basalt::kernels::dense_tc_pair(a.type, dw + wb * l, y0, a.n_out, b.type, dw + wb * l + off1, y1, b.n_out,
                                               xq, a.n_in, T, s);
            }, NL, s);
            std::printf("  %2d  %8.2f  %8.2f  %6.0f\n", T, ts, tp, (wba + wbb) / tp / 1e3);
        }
        cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(y0); cudaFree(y1);
    }
}

}  // namespace

// The shared expert's down projection: native_i8row_swiglu_down (1 to 3 columns, one launch) and the unfused
// native_swiglu_quantize_q8_1 + native_i8row_mmvq_tiles (1 to 3 columns) against the unfused native_swiglu_quantize_q8_1 +
// native_mmvq of the same rows inside windows of 1, 3, 4, 8 and 32 columns: every column has the same bits at every
// window width.
bool swiglu_down_identity(int n_ff, int n_embd, cudaStream_t s) {
    constexpr int TM = 32;
    std::mt19937 rng(99u + (unsigned) n_ff);
    std::vector<uint8_t> w(basalt::kernels::native_mmvq_weight_bytes(1001, n_ff, n_embd));
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    std::normal_distribution<float> sd(0.01f, 0.002f), nd(0.f, 2.f);
    for (int r = 0; r < n_embd; ++r) {
        const float v = sd(rng);
        std::memcpy(&w[(std::size_t) n_embd * n_ff + (std::size_t) r * 4], &v, 4);
    }
    std::vector<float> gate((std::size_t) TM * n_ff), up(gate.size());
    for (auto& v : gate) v = nd(rng);
    for (auto& v : up) v = nd(rng);
    uint8_t* dw = nullptr;
    uint8_t* xq = nullptr;
    float *dg = nullptr, *du = nullptr, *y = nullptr;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&xq, basalt::kernels::native_q8_1_bytes(n_ff, TM));
    cudaMalloc(&dg, gate.size() * 4);
    cudaMalloc(&du, up.size() * 4);
    cudaMalloc(&y, (std::size_t) TM * n_embd * 4);
    cudaMemcpyAsync(dw, w.data(), w.size(), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(du, up.data(), up.size() * 4, cudaMemcpyHostToDevice, s);
    std::vector<float> ref((std::size_t) TM * n_embd), got((std::size_t) 3 * n_embd);
    long long diff = 0;
    for (const int T : {32, 1, 3, 4, 8}) {   // the unfused window, the widest first
        basalt::kernels::native_swiglu_quantize_q8_1(dg, du, xq, n_ff, T, s);
        basalt::kernels::native_mmvq(1001, dw, xq, y, n_ff, n_embd, T, s);
        cudaStreamSynchronize(s);
        std::vector<float> win((std::size_t) T * n_embd);
        cudaMemcpy(win.data(), y, win.size() * 4, cudaMemcpyDeviceToHost);
        if (T == 32) ref = win;
        else
            for (int j = 0; j < T; ++j)
                diff += std::memcmp(&win[(std::size_t) j * n_embd], &ref[(std::size_t) j * n_embd], 4 * n_embd) != 0;
    }
    // the fused launch's columns, then the tile blocks', against the same rows of the widest window
    for (int k = 0; k < 6; ++k) {
        const int T = k % 3 + 1;
        if (k < 3) basalt::kernels::native_i8row_swiglu_down(dg, du, dw, y, n_ff, n_embd, T, s);
        else {
            basalt::kernels::native_swiglu_quantize_q8_1(dg, du, xq, n_ff, T, s);
            basalt::kernels::native_i8row_mmvq_tiles(dw, xq, y, n_ff, n_embd, T, s);
        }
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), y, (std::size_t) T * n_embd * 4, cudaMemcpyDeviceToHost);
        for (int j = 0; j < T; ++j)
            diff += std::memcmp(&got[(std::size_t) j * n_embd], &ref[(std::size_t) j * n_embd], 4 * n_embd) != 0;
    }
    cudaFree(dw); cudaFree(xq); cudaFree(dg); cudaFree(du); cudaFree(y);
    std::printf("swiglu-down %d -> %d  fused and tiles T=1..3, unfused T=1,3,4,8 vs the T=32 window: %lld columns differ  %s\n", n_ff,
                n_embd, diff, diff == 0 ? "PASS" : "FAIL");
    return diff == 0;
}

// The int8-row form past 40 columns (every tile shape the dispatch takes, one matrix and a pair): each column of a wide
// window bitwise equal to the same column computed alone.
bool i8_wide_identity(const Case& a, const Case* b, cudaStream_t s) {
    constexpr int TM = 256;
    const int widths[] = {41, 48, 63, 64, 65, 96, 128, 129, 192, 223, 224, 225, 255, 256};
    std::mt19937 rng(4242u + (unsigned) a.n_out + (b ? (unsigned) b->n_out * 7u : 0u));
    const std::vector<uint8_t> wa = make_weights(a, rng), wb = b ? make_weights(*b, rng) : std::vector<uint8_t>();
    std::vector<float> x((std::size_t) TM * a.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(a.n_in, 1);
    const int nb = b ? b->n_out : 0;
    void *dwa = nullptr, *dwb = nullptr, *xq = nullptr;
    float *dx = nullptr, *ya = nullptr, *yb = nullptr, *oa = nullptr, *ob = nullptr;
    if (!ck(cudaMalloc(&dwa, wa.size()), "malloc") || (b && !ck(cudaMalloc(&dwb, wb.size()), "malloc")) ||
        !ck(cudaMalloc(&xq, qcol * TM), "malloc") || !ck(cudaMalloc(&dx, x.size() * 4), "malloc") ||
        !ck(cudaMalloc(&ya, (std::size_t) TM * a.n_out * 4), "malloc") || !ck(cudaMalloc(&oa, (std::size_t) TM * a.n_out * 4), "malloc") ||
        !ck(cudaMalloc(&yb, (std::size_t) TM * (nb + 1) * 4), "malloc") || !ck(cudaMalloc(&ob, (std::size_t) TM * (nb + 1) * 4), "malloc"))
        return false;
    cudaMemcpy(dwa, wa.data(), wa.size(), cudaMemcpyHostToDevice);
    if (b) cudaMemcpy(dwb, wb.data(), wb.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    basalt::kernels::native_quantize_q8_1(dx, xq, a.n_in, TM, s);
    auto run = [&](const void* xc, float* y0, float* y1, int cols) {
        if (b) basalt::kernels::dense_tc_pair(a.type, dwa, y0, a.n_out, b->type, dwb, y1, nb, xc, a.n_in, cols, s);
        else basalt::kernels::dense_tc(a.type, dwa, xc, y0, a.n_in, a.n_out, cols, s);
    };
    for (int j = 0; j < TM; ++j)   // each column alone
        run((const uint8_t*) xq + j * qcol, oa + (std::size_t) j * a.n_out, ob + (std::size_t) j * nb, 1);
    std::vector<float> one_a((std::size_t) TM * a.n_out), one_b((std::size_t) TM * nb);
    cudaMemcpyAsync(one_a.data(), oa, one_a.size() * 4, cudaMemcpyDeviceToHost, s);
    if (b) cudaMemcpyAsync(one_b.data(), ob, one_b.size() * 4, cudaMemcpyDeviceToHost, s);
    long long diff = 0;
    std::vector<float> got_a(one_a.size()), got_b(one_b.size());
    auto check_window = [&](const void* input, int T) {
        cudaMemsetAsync(ya, 0xff, (std::size_t) TM * a.n_out * 4, s);
        cudaMemsetAsync(yb, 0xff, (std::size_t) TM * (nb + 1) * 4, s);
        run(input, ya, yb, T);
        cudaMemcpyAsync(got_a.data(), ya, (std::size_t) T * a.n_out * 4, cudaMemcpyDeviceToHost, s);
        if (b) cudaMemcpyAsync(got_b.data(), yb, (std::size_t) T * nb * 4, cudaMemcpyDeviceToHost, s);
        if (!ck(cudaStreamSynchronize(s), "run")) return false;
        diff += std::memcmp(got_a.data(), one_a.data(), (std::size_t) T * a.n_out * 4) != 0 ? 1 : 0;
        if (b) diff += std::memcmp(got_b.data(), one_b.data(), (std::size_t) T * nb * 4) != 0 ? 1 : 0;
        return true;
    };
    for (int T : widths)
        if (!check_window(xq, T)) return false;
    if (a.type == 1001) {
        // dense_sk accepts q8_1 inputs on a four-byte boundary. Reuse the second half of xq for shifted copies.
        constexpr int cols = 41;
        for (int offset : {4, 8, 12}) {
            auto* shifted = static_cast<uint8_t*>(xq) + (TM / 2) * qcol + offset;
            if (!ck(cudaMemcpyAsync(shifted, xq, cols * qcol, cudaMemcpyDeviceToDevice, s), "shift q8_1")) return false;
            for (int t = 2; t <= 8; ++t)
                if (!check_window(shifted, t)) return false;
            if (!check_window(shifted, cols)) return false;
        }
    }
    std::printf("%-10s%s%-10s T=41..256 columns vs alone: %lld widths differ  %s\n", a.name, b ? " + " : "", b ? b->name : "",
                diff, diff == 0 ? "PASS" : "FAIL");
    cudaFree(dwa); cudaFree(dwb); cudaFree(xq); cudaFree(dx); cudaFree(ya); cudaFree(yb); cudaFree(oa); cudaFree(ob);
    return diff == 0;
}

bool i8_dispatch_check(int active_sms) {
    alignas(16) uint8_t aligned_buf[16]{};
    const void* x16 = aligned_buf;
    const void* x4 = aligned_buf + 4;
    auto eq = [](const basalt::kernels::DenseSkMmaPlan& p, int bm, int bn, int st) {
        return p.bm == bm && p.bn == bn && p.st == st;
    };
    bool ok = true;
    for (int sms : {36, 48, 64, 65, 96, 97, 128, 129, 170, active_sms}) {
        // q I8ROW and qkv I8ROW (2048 -> 8192): must keep BM=128 at both T=32 and T=64 (never 1-CTA/SM BM=64).
        for (int n_out : {8192}) {
            ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 16, n_out, 0, x16, sms), 128, 32, 4);
            ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 32, n_out, 0, x16, sms), 128, 32, 4);
            ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 48, n_out, 0, x16, sms), 128, 64, 2);
            ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 64, n_out, 0, x16, sms), 128, 64, 2);
            ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 128, n_out, 0, x16, sms), 128, 64, 2);
            ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 224, n_out, 0, x16, sms), 128, 64, 2);
        }
        // qkv+z pair (2048 -> 8192+4096) and z (2048 -> 4096)
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 32, 8192, 4096, x16, sms), 128, 32, 4);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 64, 8192, 4096, x16, sms), 128, 64, 2);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 32, 4096, 0, x16, sms), 128, 32, 4);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 64, 4096, 0, x16, sms), 128, 64, 2);
        // out (4096 -> 2048): 32x32 st4 on smaller SM counts at T<=64, fallback below 32*sms on larger SMs at T<=32.
        const int out32_bm = sms <= 64 ? 32 : 0;
        const int out32_st = sms <= 64 ? 4 : 0;
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(4096, 32, 2048, 0, x16, sms), out32_bm, out32_bm, out32_st);
        for (bool discrete : {false, true}) {
            for (int t : {63, 64, 65, 128, 192, 223, 224, 225, 256}) {
                const auto p = basalt::kernels::dense_sk_mma_plan(4096, t, 2048, 0, x16, sms, discrete);
                ok = ok && p.rows_on_x == (discrete && (t == 64 || (t == 224 && sms > 128)));
                if (t >= 223) ok = ok && (sms > 128 ? eq(p, 128, 32, 4) : eq(p, 64, 64, 2));
                if (t <= 64) ok = ok && eq(p, 32, 32, 4);
            }
        }
        ok = ok && !basalt::kernels::dense_sk_mma_plan(4096, 64, 1024, 1024, x16, sms, true).rows_on_x;
        ok = ok && !basalt::kernels::dense_sk_mma_plan(2048, 64, 2048, 0, x16, sms, true).rows_on_x;
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(4096, 64, 2048, 0, x4, sms, true), 0, 0, 0);
        ok = ok && !basalt::kernels::dense_sk_mma_plan(4096, 224, 1024, 1024, x16, sms, true).rows_on_x;
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(4096, 224, 2048, 0, x4, sms, true), 0, 0, 0);
        // A 64x64 grid covers 64, 96 or 128 SMs at these widths. Check both sides of each transition.
        for (int t : {65, 128}) {
            const auto p = basalt::kernels::dense_sk_mma_plan(4096, t, 2048, 0, x16, sms);
            ok = ok && (sms > 64 ? eq(p, 32, 32, 4) : eq(p, 64, 64, 2));
        }
        for (int t : {129, 192, 193, 224, 256}) {
            const auto p = basalt::kernels::dense_sk_mma_plan(4096, t, 2048, 0, x16, sms);
            ok = ok && (sms > (t <= 192 ? 96 : 128) ? eq(p, 128, 32, 4) : eq(p, 64, 64, 2));
        }
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(4096, 224, 2048, 0, x4, sms), 0, 0, 0);
        // kv (2048 -> 512) and unaligned activations: fallback to dense_sk<1..8> when needed.
        if (sms >= 36) ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 32, 512, 0, x16, sms), 0, 0, 0);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 64, 512, 0, x16, sms), 32, 32, 4);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 224, 512, 0, x16, sms), 64, 64, 2);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 32, 8192, 0, x4, sms), 0, 0, 0);
        ok = ok && eq(basalt::kernels::dense_sk_mma_plan(2048, 64, 8192, 0, x4, sms), 0, 0, 0);
    }
    const auto q32 = basalt::kernels::dense_sk_mma_plan(2048, 32, 8192, 0, x16, active_sms);
    const auto q64 = basalt::kernels::dense_sk_mma_plan(2048, 64, 8192, 0, x16, active_sms);
    std::printf("I8ROW dispatch: q/qkv (sms=%d): T=32 -> %dx%d st%d, T=64 -> %dx%d st%d  %s\n",
                active_sms, q32.bm, q32.bn, q32.st, q64.bm, q64.bn, q64.st, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char** argv) {
    int dev = 0, major = 0, minor = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major < 8 || (major == 8 && minor < 6)) {
        std::printf("dense_tc requires sm_86+; skipped\n");
        return 77;
    }
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    bool only_bench = false, run_bench = false, pair_only = false, bench_pair_on = false, warm = false;
    const char *pick = nullptr, *parity_pick = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench-only") only_bench = run_bench = true;
        else if (a == "--bench") run_bench = true;
        else if (a == "--pair-only") pair_only = true;          // only the dense_tc_pair checks
        else if (a == "--bench-pair") bench_pair_on = true;
        else if (a == "--bench-warm") warm = true;
        else if (a == "--cases" && i + 1 < argc) parity_pick = argv[++i];
        else if (a == "--bench-cases" && i + 1 < argc) pick = argv[++i];
        else {
            std::printf("usage: dense_tc_parity [--cases NAMES] [--bench | --bench-only] [--bench-cases NAMES] "
                        "[--bench-warm] [--bench-pair] [--pair-only]\n");
            return 2;
        }
    }
    bool ok = true;
    if (!only_bench) {
        if (!pair_only && (parity_pick == nullptr || match_cases("q I8ROW", parity_pick) || match_cases("qkv I8ROW", parity_pick) ||
                           match_cases("out I8ROW", parity_pick))) {
            int sms = 0;
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            ok = i8_dispatch_check(sms) && ok;
        }
        if (!pair_only)
            for (const Case& c : CASES)
                if (match_cases(c.name, parity_pick)) ok = parity(c, s) && ok;
        const int pairs[][2] = {{0, 6}, {1, 5}, {2, 4}, {3, 6}, {0, 5}, {16, 17}, {3, 17}, {20, 21}, {16, 21}, {1, 17},
                                {20, 17}, {25, 26}, {25, 4}, {0, 26}, {36, 37}, {39, 40}, {15, 45}, {45, 23}, {23, 15}};
        for (const auto& pr : pairs)
            if (match_cases(CASES[pr[0]].name, parity_pick) || match_cases(CASES[pr[1]].name, parity_pick))
                ok = pair_parity(CASES[pr[0]], CASES[pr[1]], s) && ok;
        if (parity_pick == nullptr) {
            ok = swiglu_down_identity(512, 2048, s) && ok;
            ok = swiglu_down_identity(1024, 4096, s) && ok;
        }
        for (const Case& c : CASES)
            if ((c.type == 1001 || c.type == 8) && match_cases(c.name, parity_pick))
                ok = i8_wide_identity(c, nullptr, s) && ok;
        const Case* q = nullptr; const Case* z = nullptr; const Case* kv = nullptr;
        const Case* q8 = nullptr; const Case* z8 = nullptr;
        for (const Case& c : CASES) {
            if (std::strcmp(c.name, "qkv I8ROW") == 0) q = &c;
            if (std::strcmp(c.name, "z I8ROW") == 0) z = &c;
            if (std::strcmp(c.name, "kv I8ROW") == 0) kv = &c;
            if (std::strcmp(c.name, "qkv Q8_0") == 0) q8 = &c;
            if (std::strcmp(c.name, "z Q8_0") == 0) z8 = &c;
        }
        if (match_cases(q->name, parity_pick) || match_cases(z->name, parity_pick))
            ok = i8_wide_identity(*q, z, s) && ok;     // the GDN qkv and z pair
        if (match_cases(kv->name, parity_pick))
            ok = i8_wide_identity(*kv, kv, s) && ok;   // the attention k and v pair
        if (match_cases(q8->name, parity_pick) || match_cases(z8->name, parity_pick))
            ok = i8_wide_identity(*q8, z8, s) && ok;   // the Q8_0 GDN qkv and z pair
    }
    if (run_bench) {
        if (bench_pair_on) bench_pair(s, warm);
        else bench(s, pick, warm);
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
