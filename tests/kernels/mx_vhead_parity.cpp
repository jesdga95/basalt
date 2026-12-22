// tests/kernels/mx_vhead_parity.cpp - the shared two-stage MXFP8 verify head (mx_vhead) against native_mxfp8_mmvq and
// a CPU reference, for n_in in {2048, 3072, 4096}, on random MXFP8 rows scaled to a head's logit spread and quantized
// random columns, 1..64 columns:
//   - the copy: a CPU fit of the dequantized rows gives the same levels and scales;
//   - the rows near each column's top are exact (the bits of native_mxfp8_mmvq), every other row is the CPU score of
//     the copy, and the argmax and top-64 match the exact reference;
//   - every column is bitwise the column computed alone, at every width;
//   - with the first k columns marked discarded (`col_from`), the others keep the full call's bits and the first k
//     their approximate scores; with every column discarded nothing is written, and the next call is exact again;
//   - CUDA Graph capture and repeated replay match eager mx_vhead bit-for-bit;
// for two sets of columns: all at a head's spread, and with flat columns (a small spread puts most rows within the
// margin, as a prompt row folded into a window can); then a cold microbench of both kernels per set.
//   mx_vhead_parity [rows] [iters] [n_in] [spread|flat]     (iters 0: no microbench, e.g. under compute-sanitizer)
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

constexpr int kMxBlk = 132;  // 4 UE8M0 scales + 128 E4M3 codes

float ue8m0_cpu(uint8_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 23;
    if (u == 0u) bits = 0x00400000u;
    if (u == 0xFFu) bits = 0u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

float e4m3_cpu(uint8_t c) {
    if ((c & 0x7Fu) == 0x7Fu) return 0.0f;  // NaN code; generator avoids 0x7F/0xFF
    const float sign = (c & 0x80u) ? -1.0f : 1.0f;
    const int exp = (c >> 3) & 0xF;
    const int man = c & 0x7;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(man), -9);
    return sign * std::ldexp(static_cast<float>(8 + man), exp - 10);
}

uint8_t f32_to_e4m3_cpu(float v) {
    const uint8_t sign = v < 0.0f ? 0x80u : 0x00u;
    const float av = std::min(448.0f, std::fabs(v));
    if (av < 0.0009765625f) return sign;
    uint32_t bits = 0u;
    std::memcpy(&bits, &av, sizeof(bits));
    const int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    if (exp_unbiased < -6) {
        const int man = std::min(7, std::max(0, static_cast<int>(std::lround(std::ldexp(av, 9)))));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(man));
    }
    const int e4 = exp_unbiased + 7;
    const int man = static_cast<int>(((bits >> 20) & 7u) + ((bits >> 19) & 1u));
    int code = (e4 << 3) + man;
    if (code > 126) code = 126;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(code));
}

void dequant_row(const uint8_t* row, int qpr, float* out) {
    for (int q = 0; q < qpr; ++q) {
        const uint8_t* bp = row + static_cast<size_t>(q) * kMxBlk;
        for (int g = 0; g < 4; ++g) {
            const float sc = ue8m0_cpu(bp[g]);
            const uint8_t* qs = bp + 4 + g * 32;
            float* y = out + static_cast<size_t>(q) * 128 + static_cast<size_t>(g) * 32;
            for (int l = 0; l < 32; ++l) y[l] = sc * e4m3_cpu(qs[l]);
        }
    }
}

int level(float w, float sh) { return std::min(3, std::max(0, static_cast<int>(std::floor(w / sh + 2.0f)))); }

// head_proxy.cuh's fit_group<true> on the CPU: the levels and the stored scale.
float fit_group(const float* w, int* q) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * static_cast<float>(t));
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = (static_cast<float>(level(w[l], sh)) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        q[l] = level(w[l], sh);
        ww += w[l] * w[l];
        wr += w[l] * (static_cast<float>(q[l]) - 1.5f) * sh;
    }
    return wr > 0.0f ? __half2float(__float2half(sh * std::sqrt(ww / wr))) : sh;
}

// The copy's level and scale of (row, group, l) as mx_vhead.cu lays them out.
struct Copy {
    const std::vector<uint32_t>& w;
    const std::vector<__half>& s;
    int vq;
    int lvl(int64_t row, int g, int l) const {
        const size_t tile = static_cast<size_t>(row >> 4);
        const int rr = static_cast<int>(row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        const int half = l / 16, t = (l % 16) / 4, bb = l % 4;
        const uint32_t word = w[((tile * static_cast<size_t>(vq) + static_cast<size_t>(q)) * 32 +
                                 static_cast<size_t>(gg * 4 + t)) *
                                    4 +
                                static_cast<size_t>(kk)];
        return static_cast<int>((word >> (8 * bb + 2 * (2 * half + hi8))) & 3u);
    }
    float scale(int64_t row, int g) const {
        const size_t tile = static_cast<size_t>(row >> 4);
        const int rr = static_cast<int>(row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        return __half2float(s[(((tile * static_cast<size_t>(vq) + static_cast<size_t>(q)) * 8 +
                                static_cast<size_t>(gg)) *
                                   4 +
                               static_cast<size_t>(kk)) *
                                  2 +
                              static_cast<size_t>(hi8)]);
    }
};
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) / 16 * 16 : 65536;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
    int n_in = 3072;
    std::string only;
    for (int a = 3; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "spread" || arg == "flat") only = arg;
        else n_in = std::atoi(argv[a]);
    }
    if (!k::mx_vhead_supported(n_in, rows, 1)) {
        std::fprintf(stderr, "unsupported shape n_in=%d rows=%d\n", n_in, rows);
        return 2;
    }
    const int qpr = n_in / 128;
    const int xblk = n_in / 32;
    const int vq = qpr;
    const int MT = k::kMxVheadMaxCols;
    const size_t wbytes = static_cast<size_t>(rows) * static_cast<size_t>(qpr) * kMxBlk;

    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> hw(wbytes);
    // Populate realistic Gaussian-quantized MXFP8 blocks (shared UE8M0 scale per 32 weights, quantized E4M3 codes).
    float grp_w[32];
    for (size_t b = 0; b < static_cast<size_t>(rows) * static_cast<size_t>(qpr); ++b) {
        uint8_t* bp = &hw[b * kMxBlk];
        for (int g = 0; g < 4; ++g) {
            float amax = 1e-6f;
            for (int l = 0; l < 32; ++l) {
                grp_w[l] = nd(rng) * 0.04f;
                amax = std::max(amax, std::fabs(grp_w[l]));
            }
            const int exp = std::min(254, std::max(1, static_cast<int>(std::ceil(std::log2(amax / 448.0f))) + 127));
            bp[g] = static_cast<uint8_t>(exp);
            const float inv_sc = 1.0f / ue8m0_cpu(bp[g]);
            for (int l = 0; l < 32; ++l) bp[4 + g * 32 + l] = f32_to_e4m3_cpu(grp_w[l] * inv_sc);
        }
    }

    void *w = nullptr, *xq = nullptr, *proxy = nullptr, *scratch = nullptr;
    float *x = nullptr, *y0 = nullptr, *y1 = nullptr;
    ck(cudaMalloc(&w, wbytes), "w");
    ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up");

    std::vector<float> hx(static_cast<size_t>(MT) * static_cast<size_t>(n_in));
    for (auto& v : hx) v = nd(rng);
    ck(cudaMalloc(&x, hx.size() * 4), "x");
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    const std::vector<float> hx0 = hx;

    ck(cudaMalloc(&xq, k::native_q8_1_bytes(n_in, MT)), "xq");
    ck(cudaMalloc(&y0, static_cast<size_t>(MT) * static_cast<size_t>(rows) * 4), "y0");
    ck(cudaMalloc(&y1, static_cast<size_t>(MT) * static_cast<size_t>(rows) * 4), "y1");

    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    k::native_quantize_q8_1(x, xq, n_in, MT, s);

    // Shift block exponents so column 0's logits have a realistic head spread (sd ~ 4).
    {
        k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, 1, s);
        std::vector<float> l0(static_cast<size_t>(rows));
        ck(cudaMemcpy(l0.data(), y0, l0.size() * 4, cudaMemcpyDeviceToHost), "l0");
        double m1 = 0, m2 = 0;
        for (float v : l0) {
            m1 += v;
            m2 += static_cast<double>(v) * v;
        }
        const double sd = std::sqrt(std::max(1e-12, m2 / rows - (m1 / rows) * (m1 / rows)));
        const int delta_exp = static_cast<int>(std::lround(std::log2(4.0 / sd)));
        if (delta_exp != 0) {
            for (size_t b = 0; b < static_cast<size_t>(rows) * static_cast<size_t>(qpr); ++b) {
                uint8_t* bp = &hw[b * kMxBlk];
                for (int g = 0; g < 4; ++g) {
                    const int ne = std::min(254, std::max(1, static_cast<int>(bp[g]) + delta_exp));
                    bp[g] = static_cast<uint8_t>(ne);
                }
            }
            ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up2");
        }
    }

    const size_t pb = k::mx_vproxy_bytes(n_in, rows);
    ck(cudaMalloc(&proxy, pb), "proxy");
    ck(cudaMalloc(&scratch, k::mx_vhead_scratch_bytes()), "scratch");
    ck(cudaMemset(scratch, 0, k::mx_vhead_scratch_bytes()), "scratch0");
    k::mx_vproxy_pack(w, n_in, rows, proxy, s);
    ck(cudaStreamSynchronize(s), "pack");
    int fail = 0;

    // Verify the packed 2-bit copy against the CPU fit.
    const size_t lv_words = static_cast<size_t>(rows) / 16 * static_cast<size_t>(vq) * 32 * 4;
    std::vector<uint32_t> hwq(lv_words);
    std::vector<__half> hsc(static_cast<size_t>(rows) / 16 * static_cast<size_t>(vq) * 8 * 8);
    ck(cudaMemcpy(hwq.data(), proxy, lv_words * 4, cudaMemcpyDeviceToHost), "copy w");
    ck(cudaMemcpy(hsc.data(), static_cast<char*>(proxy) + lv_words * 4, hsc.size() * 2, cudaMemcpyDeviceToHost),
       "copy s");
    const Copy cp{hwq, hsc, vq};
    {
        std::vector<float> dq(static_cast<size_t>(n_in));
        int q[32];
        long lv_bad = 0, sc_bad = 0, n_lv = 0;
        for (int r = 0; r < rows; r += std::max(1, rows / 3000)) {
            dequant_row(&hw[static_cast<size_t>(r) * static_cast<size_t>(qpr) * kMxBlk], qpr, dq.data());
            for (int g = 0; g < xblk; ++g) {
                const float sc = fit_group(&dq[static_cast<size_t>(g) * 32], q);
                sc_bad += std::fabs(sc - cp.scale(r, g)) > 1e-3f * std::fabs(sc);
                for (int l = 0; l < 32; ++l) lv_bad += q[l] != cp.lvl(r, g, l);
                n_lv += 32;
            }
        }
        std::printf("n_in %d rows %d copy: %ld of %ld levels and %ld scales differ from the CPU fit\n", n_in, rows,
                    lv_bad, n_lv, sc_bad);
        if (lv_bad > n_lv / 1000 || sc_bad > n_lv / 32 / 100) fail = 1;
    }

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    void* flush = nullptr;
    ck(cudaMalloc(&flush, 256u << 20), "flush");
    int* d_cf = nullptr;
    ck(cudaMalloc(&d_cf, sizeof(int)), "col_from");

    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 32, 40, 64};
    auto run_set = [&](const char* set, const float* scale) {
        for (int c = 0; c < MT; ++c)
            for (int i = 0; i < n_in; ++i)
                hx[static_cast<size_t>(c) * static_cast<size_t>(n_in) + static_cast<size_t>(i)] =
                    hx0[static_cast<size_t>(c) * static_cast<size_t>(n_in) + static_cast<size_t>(i)] * scale[c & 7];
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x set");
        k::native_quantize_q8_1(x, xq, n_in, MT, s);
        ck(cudaStreamSynchronize(s), "quantize");

        std::vector<int8_t> hq(static_cast<size_t>(MT) * static_cast<size_t>(n_in));
        std::vector<float> hd(static_cast<size_t>(MT) * static_cast<size_t>(xblk));
        {
            std::vector<uint8_t> raw(k::native_q8_1_bytes(n_in, MT));
            ck(cudaMemcpy(raw.data(), xq, raw.size(), cudaMemcpyDeviceToHost), "xq down");
            for (int b = 0; b < MT * xblk; ++b) {
                __half dh;
                std::memcpy(&dh, &raw[static_cast<size_t>(b) * 36], 2);
                hd[static_cast<size_t>(b)] = __half2float(dh);
                std::memcpy(&hq[static_cast<size_t>(b) * 32], &raw[static_cast<size_t>(b) * 36 + 4], 32);
            }
        }
        std::vector<float> approx(static_cast<size_t>(MT) * static_cast<size_t>(rows));
        {
            std::vector<int> lv(static_cast<size_t>(n_in));
            std::vector<float> sc(static_cast<size_t>(xblk));
            std::vector<long> sq(static_cast<size_t>(MT) * static_cast<size_t>(xblk), 0);
            for (int c = 0; c < MT; ++c)
                for (int i = 0; i < n_in; ++i)
                    sq[static_cast<size_t>(c) * static_cast<size_t>(xblk) + static_cast<size_t>(i / 32)] +=
                        hq[static_cast<size_t>(c) * static_cast<size_t>(n_in) + static_cast<size_t>(i)];
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < xblk; ++g) {
                    sc[static_cast<size_t>(g)] = cp.scale(r, g);
                    for (int l = 0; l < 32; ++l) lv[static_cast<size_t>(g) * 32 + static_cast<size_t>(l)] = cp.lvl(r, g, l);
                }
                for (int c = 0; c < MT; ++c) {
                    double acc = 0;
                    const int8_t* qc = &hq[static_cast<size_t>(c) * static_cast<size_t>(n_in)];
                    for (int g = 0; g < xblk; ++g) {
                        int p = 0;
                        for (int l = 0; l < 32; ++l) p += lv[static_cast<size_t>(g) * 32 + static_cast<size_t>(l)] * qc[g * 32 + l];
                        acc += static_cast<double>(sc[static_cast<size_t>(g)]) *
                               static_cast<double>(hd[static_cast<size_t>(c) * static_cast<size_t>(xblk) + static_cast<size_t>(g)]) *
                               (static_cast<double>(p) -
                                1.5 * static_cast<double>(sq[static_cast<size_t>(c) * static_cast<size_t>(xblk) + static_cast<size_t>(g)]));
                    }
                    approx[static_cast<size_t>(c) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                        static_cast<float>(acc);
                }
            }
        }

        const size_t xcol = k::native_q8_1_bytes(n_in, 1);
        std::vector<float> alone(static_cast<size_t>(MT) * static_cast<size_t>(rows));
        for (int c = 0; c < MT; ++c) {
            k::mx_vhead(proxy, w, static_cast<const char*>(xq) + static_cast<size_t>(c) * xcol, y1, n_in, rows, 1,
                        scratch, s);
            ck(cudaMemcpy(&alone[static_cast<size_t>(c) * static_cast<size_t>(rows)], y1,
                          static_cast<size_t>(rows) * 4, cudaMemcpyDeviceToHost),
               "alone");
        }

        for (int nc : widths) {
            k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, nc, s);
            k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
            ck(cudaStreamSynchronize(s), "sync");

            std::vector<float> a(static_cast<size_t>(nc) * static_cast<size_t>(rows));
            std::vector<float> b(static_cast<size_t>(nc) * static_cast<size_t>(rows));
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "b");

            long width_bad = 0;
            for (int c = 0; c < nc; ++c)
                width_bad += std::memcmp(&alone[static_cast<size_t>(c) * static_cast<size_t>(rows)],
                                         &b[static_cast<size_t>(c) * static_cast<size_t>(rows)],
                                         static_cast<size_t>(rows) * 4) != 0;

            long missed = 0, off_cpu = 0, n_exact = 0, argmax_bad = 0;
            double max_dev = 0;
            for (int c = 0; c < nc; ++c) {
                const float* ap = &approx[static_cast<size_t>(c) * static_cast<size_t>(rows)];
                const float* ac = &a[static_cast<size_t>(c) * static_cast<size_t>(rows)];
                const float* bc = &b[static_cast<size_t>(c) * static_cast<size_t>(rows)];
                std::vector<float> srt(ap, ap + rows);
                std::nth_element(srt.begin(), srt.begin() + 63, srt.end(), std::greater<float>());
                const float must = srt[63] - 3.99f;
                int am = 0, bm = 0;
                for (int r = 0; r < rows; ++r) {
                    const bool exact = std::memcmp(&ac[r], &bc[r], 4) == 0;
                    n_exact += exact;
                    if (ap[r] >= must && !exact) ++missed;
                    if (!exact) {
                        const double dv = std::fabs(static_cast<double>(bc[r]) - static_cast<double>(ap[r]));
                        max_dev = std::max(max_dev, dv);
                        off_cpu += dv > 2e-3 * (1.0 + std::fabs(static_cast<double>(ap[r])));
                    }
                    if (ac[r] > ac[am]) am = r;
                    if (bc[r] > bc[bm]) bm = r;
                }
                argmax_bad += am != bm;
            }
            const double avg_exact = static_cast<double>(n_exact) / nc;

            long skip_bad = 0;
            if (nc == 4 || nc == 8 || nc == 9 || nc == 16 || nc == 40 || nc == 64) {
                const int kk = nc == 9 ? 8 : nc == 16 ? 10 : nc == 40 ? 21 : nc / 2;
                const int all = nc;
                ck(cudaMemcpy(d_cf, &kk, sizeof(int), cudaMemcpyHostToDevice), "col_from k");
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip k");
                std::vector<float> cbuf(static_cast<size_t>(nc) * static_cast<size_t>(rows));
                ck(cudaMemcpy(cbuf.data(), y1, cbuf.size() * 4, cudaMemcpyDeviceToHost), "c");
                skip_bad += std::memcmp(&cbuf[static_cast<size_t>(kk) * static_cast<size_t>(rows)],
                                        &b[static_cast<size_t>(kk) * static_cast<size_t>(rows)],
                                        static_cast<size_t>(nc - kk) * static_cast<size_t>(rows) * 4) != 0;
                for (int col = 0; col < kk; ++col)
                    for (int r = 0; r < rows; ++r) {
                        const double ap = approx[static_cast<size_t>(col) * static_cast<size_t>(rows) + static_cast<size_t>(r)];
                        skip_bad += std::fabs(static_cast<double>(cbuf[static_cast<size_t>(col) * static_cast<size_t>(rows) +
                                                                       static_cast<size_t>(r)]) -
                                              ap) > 2e-3 * (1.0 + std::fabs(ap));
                    }
                ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "col_from all");
                ck(cudaMemset(y1, 0xff, static_cast<size_t>(nc) * static_cast<size_t>(rows) * 4), "sentinel");
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip all");
                std::vector<uint32_t> u(static_cast<size_t>(nc) * static_cast<size_t>(rows));
                ck(cudaMemcpy(u.data(), y1, u.size() * 4, cudaMemcpyDeviceToHost), "u");
                for (uint32_t v : u) skip_bad += v != 0xffffffffu;
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamSynchronize(s), "after skip");
                ck(cudaMemcpy(cbuf.data(), y1, cbuf.size() * 4, cudaMemcpyDeviceToHost), "c2");
                skip_bad += std::memcmp(cbuf.data(), b.data(), cbuf.size() * 4) != 0;
            }

            // CUDA Graph capture and repeated replay check for nc in {1, 4}.
            long graph_bad = 0;
            if (nc == 1 || nc == 4) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), "graph begin");
                k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamEndCapture(s, &graph), "graph end");
                ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph inst");
                std::vector<float> gbuf(static_cast<size_t>(nc) * static_cast<size_t>(rows));
                for (int rep = 0; rep < 2; ++rep) {
                    ck(cudaMemsetAsync(y1, 0, gbuf.size() * 4, s), "graph clear");
                    ck(cudaGraphLaunch(exec, s), "graph launch");
                    ck(cudaStreamSynchronize(s), "graph sync");
                    ck(cudaMemcpy(gbuf.data(), y1, gbuf.size() * 4, cudaMemcpyDeviceToHost), "graph copy");
                    graph_bad += std::memcmp(gbuf.data(), b.data(), gbuf.size() * 4) != 0;
                }
                ck(cudaGraphExecDestroy(exec), "graph exec destroy");
                ck(cudaGraphDestroy(graph), "graph destroy");
            }

            float tot[3] = {0, 0, 0};
            for (int it = 0; it < iters; ++it)
                for (int v = 0; v < 3; ++v) {
                    if (v == 2 && nc <= 8) continue;
                    ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                    ck(cudaEventRecord(e0, s), "e0 rec");
                    if (v == 0) k::native_mxfp8_mmvq(w, xq, y0, n_in, rows, nc, s);
                    else if (v == 1) k::mx_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                    else {
                        for (int c0 = 0; c0 < nc; c0 += 8) {
                            const int sc = std::min(8, nc - c0);
                            k::mx_vhead(proxy, w, static_cast<const char*>(xq) + static_cast<size_t>(c0) * xcol,
                                        y1 + static_cast<size_t>(c0) * rows, n_in, rows, sc, scratch, s);
                        }
                    }
                    ck(cudaEventRecord(e1, s), "e1 rec");
                    ck(cudaEventSynchronize(e1), "e1 sync");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                    tot[v] += ms;
                }

            const double u0 = iters > 0 ? 1e3 * tot[0] / iters : 0.0;
            const double u1 = iters > 0 ? 1e3 * tot[1] / iters : 0.0;
            const double u2 = iters > 0 && nc > 8 ? 1e3 * tot[2] / iters : 0.0;
            const bool no_prune = std::strcmp(set, "spread") == 0 && rows >= 4096 && avg_exact >= 0.5 * rows;
            const bool bad = missed || off_cpu || argmax_bad || width_bad || skip_bad || graph_bad || no_prune;
            if (nc > 8) {
                std::printf(
                    "%-6s T=%-2d  exact=%7.0f (%4.1f%%)  missed=%ld off=%ld argmax=%ld wbad=%ld skip=%ld "
                    "graph=%ld  mmvq=%6.0f us  vhead=%6.0f us  (8x=%6.0f us)  x%.2f  %s\n",
                    set, nc, avg_exact, 100.0 * avg_exact / rows, missed, off_cpu, argmax_bad, width_bad,
                    skip_bad, graph_bad, u0, u1, u2, u1 > 0.0 ? u0 / u1 : 0.0, bad ? "FAIL" : "OK");
            } else {
                std::printf(
                    "%-6s T=%-2d  exact=%7.0f (%4.1f%%)  missed=%ld off=%ld argmax=%ld wbad=%ld skip=%ld "
                    "graph=%ld  mmvq=%6.0f us  vhead=%6.0f us  x%.2f  %s\n",
                    set, nc, avg_exact, 100.0 * avg_exact / rows, missed, off_cpu, argmax_bad, width_bad,
                    skip_bad, graph_bad, u0, u1, u1 > 0.0 ? u0 / u1 : 0.0, bad ? "FAIL" : "OK");
            }
            if (bad) {
                std::fprintf(stderr, "  max_dev=%.6g no_prune=%d\n", max_dev, no_prune ? 1 : 0);
                fail = 1;
            }
        }
    };

    const float spread_scale[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    const float flat_scale[8] = {1.0f, 0.05f, 1.0f, 0.02f, 1.0f, 0.1f, 0.05f, 1.0f};
    if (only.empty() || only == "spread") run_set("spread", spread_scale);
    if (only.empty() || only == "flat") run_set("flat", flat_scale);

    ck(cudaFree(d_cf), "free cf");
    ck(cudaFree(flush), "free flush");
    ck(cudaEventDestroy(e0), "free e0");
    ck(cudaEventDestroy(e1), "free e1");
    ck(cudaFree(scratch), "free scratch");
    ck(cudaFree(proxy), "free proxy");
    ck(cudaFree(y1), "free y1");
    ck(cudaFree(y0), "free y0");
    ck(cudaFree(xq), "free xq");
    ck(cudaFree(x), "free x");
    ck(cudaFree(w), "free w");
    ck(cudaStreamDestroy(s), "free stream");
    return fail;
}
