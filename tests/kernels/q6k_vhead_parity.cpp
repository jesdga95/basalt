// tests/kernels/q6k_vhead_parity.cpp - the shared two-stage Q6_K verify head (q6k_vhead) against native_mmvq(14) and a
// CPU reference, for n_in 2560 or 5120, on random Q6_K rows scaled to a head's logit spread and quantized random
// columns, 1..64 columns:
//   - the copy: a CPU fit of the dequantized rows gives the same levels and scales (a few boundary levels may differ
//     under fast math);
//   - the rows near each column's top are exact (the bits of native_mmvq type 14), every other row is the CPU score of
//     the copy, and the argmax is the exact one;
//   - every column is bitwise the column computed alone, at every width;
//   - with the first k columns marked discarded (`col_from`), the others keep the full call's bits and the first k
//     their approximate scores; with every column discarded nothing is written, and the next call is exact again;
// for two sets of columns: all at a head's spread, and with flat columns (a small spread puts most rows within the
// margin, as a prompt row folded into a window can); then a cold microbench of both kernels per set.
//   q6k_vhead_parity [rows] [iters] [n_in] [spread|flat]     (iters 0: no microbench, e.g. under compute-sanitizer)
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q6k_vhead.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

constexpr int kBlk = 210;

// ggml's Q6_K layout, one row
void dequant_row(const uint8_t* row, int bpr, float* out) {
    for (int b = 0; b < bpr; ++b) {
        const uint8_t* bp = row + (size_t) b * kBlk;
        const uint8_t *ql = bp, *qh = bp + 128;
        const int8_t* sc = (const int8_t*) (bp + 192);
        __half dh;
        std::memcpy(&dh, bp + 208, 2);
        const float d = __half2float(dh);
        for (int n = 0; n < 2; ++n)
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[64 * n + l] & 0xF) | (((qh[32 * n + l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[64 * n + l + 32] & 0xF) | (((qh[32 * n + l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[64 * n + l] >> 4) | (((qh[32 * n + l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[64 * n + l + 32] >> 4) | (((qh[32 * n + l] >> 6) & 3) << 4)) - 32;
                float* y = out + (size_t) b * 256 + 128 * n;
                y[l] = d * sc[8 * n + is] * q1;
                y[l + 32] = d * sc[8 * n + is + 2] * q2;
                y[l + 64] = d * sc[8 * n + is + 4] * q3;
                y[l + 96] = d * sc[8 * n + is + 6] * q4;
            }
    }
}

int level(float w, float sh) {
    if (sh == 0.0f) return 2;   // A rounded-zero step reconstructs every level as zero.
    return std::min(3, std::max(0, (int) std::floor(w / sh + 2.0f)));
}

// head_proxy.cuh's fit_group<true> on the CPU: the levels and the stored scale
float fit_group(const float* w, int* q) {
    float amax = 1e-9f;
    for (int l = 0; l < 32; ++l) amax = std::max(amax, std::fabs(w[l]));
    float best_s = amax / 1.5f, best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float s = amax / 1.5f * (1.0f - 0.1f * (float) t);
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float r = ((float) level(w[l], sh) - 1.5f) * sh - w[l];
            e += r * r;
        }
        if (e < best_e) { best_e = e; best_s = s; }
    }
    const float sh = __half2float(__float2half(best_s));
    float ww = 0.0f, wr = 0.0f;
    for (int l = 0; l < 32; ++l) {
        q[l] = level(w[l], sh);
        ww += w[l] * w[l];
        wr += w[l] * ((float) q[l] - 1.5f) * sh;
    }
    return wr > 0.0f ? __half2float(__float2half(sh * std::sqrt(ww / wr))) : sh;
}

// The copy's level and scale of (row, group, l) as q6k_vhead.cu lays them out.
struct Copy {
    const std::vector<uint32_t>& w;
    const std::vector<__half>& s;
    int vq;
    int lvl(int64_t row, int g, int l) const {
        const size_t tile = (size_t) (row >> 4);
        const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        const int half = l / 16, t = (l % 16) / 4, bb = l % 4;
        const uint32_t word = w[((tile * (size_t) vq + (size_t) q) * 32 + (size_t) (gg * 4 + t)) * 4 + (size_t) kk];
        return (int) ((word >> (8 * bb + 2 * (2 * half + hi8))) & 3u);
    }
    float scale(int64_t row, int g) const {
        const size_t tile = (size_t) (row >> 4);
        const int rr = (int) (row & 15), gg = rr & 7, hi8 = rr >> 3, q = g / 4, kk = g % 4;
        return __half2float(s[(((tile * (size_t) vq + (size_t) q) * 8 + (size_t) gg) * 4 + (size_t) kk) * 2 + (size_t) hi8]);
    }
};
}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) / 16 * 16 : 129280;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 40;
    int n_in = 2560;
    std::string only;
    for (int a = 3; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "spread" || arg == "flat") only = arg;
        else n_in = std::atoi(argv[a]);
    }
    if (!k::q6k_vhead_supported(n_in, rows, 1)) {
        std::fprintf(stderr, "unsupported shape n_in=%d rows=%d\n", n_in, rows);
        return 2;
    }
    const int bpr = n_in / 256;
    const int xblk = n_in / 32;
    const int vq = bpr * 2;
    const int MT = k::kQ6kVheadMaxCols;
    const size_t wbytes = (size_t) rows * (size_t) bpr * kBlk;
    std::mt19937 rng(11);
    std::vector<uint8_t> hw(wbytes);
    for (size_t i = 0; i < wbytes; i += 4) {
        const uint32_t r = rng();
        std::memcpy(&hw[i], &r, 4);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    for (size_t b = 0; b < (size_t) rows * (size_t) bpr; ++b) {
        const __half d = __float2half(std::fabs(nd(rng)) * 0.01f);
        std::memcpy(&hw[b * kBlk + 208], &d, 2);
    }
    void *w = nullptr, *xq = nullptr, *proxy = nullptr, *scratch = nullptr;
    float *x = nullptr, *y0 = nullptr, *y1 = nullptr;
    ck(cudaMalloc(&w, wbytes), "w");
    ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up");
    std::vector<float> hx((size_t) MT * (size_t) n_in);
    for (auto& v : hx) v = nd(rng);
    ck(cudaMalloc(&x, hx.size() * 4), "x");
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
    const std::vector<float> hx0 = hx;
    ck(cudaMalloc(&xq, k::native_q8_1_bytes(n_in, MT)), "xq");
    ck(cudaMalloc(&y0, (size_t) MT * (size_t) rows * 4), "y0");
    ck(cudaMalloc(&y1, (size_t) MT * (size_t) rows * 4), "y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    k::native_quantize_q8_1(x, xq, n_in, MT, s);
    // scale the block scales so a column's logits spread like a head's (sd 4)
    {
        k::native_mmvq(14, w, xq, y0, n_in, rows, 1, s);
        std::vector<float> l0((size_t) rows);
        ck(cudaMemcpy(l0.data(), y0, l0.size() * 4, cudaMemcpyDeviceToHost), "l0");
        double m1 = 0, m2 = 0;
        for (float v : l0) { m1 += v; m2 += (double) v * v; }
        const float f = (float) (4.0 / std::sqrt(m2 / rows - (m1 / rows) * (m1 / rows)));
        for (size_t b = 0; b < (size_t) rows * (size_t) bpr; ++b) {
            __half d;
            std::memcpy(&d, &hw[b * kBlk + 208], 2);
            d = __float2half(__half2float(d) * f);
            std::memcpy(&hw[b * kBlk + 208], &d, 2);
        }
        ck(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice), "w up2");
    }
    const size_t pb = k::q6k_vproxy_bytes(n_in, rows);
    ck(cudaMalloc(&proxy, pb), "proxy");
    ck(cudaMalloc(&scratch, k::q6k_vhead_scratch_bytes()), "scratch");
    ck(cudaMemset(scratch, 0, k::q6k_vhead_scratch_bytes()), "scratch0");
    k::q6k_vproxy_pack(w, n_in, rows, proxy, s);
    ck(cudaStreamSynchronize(s), "pack");
    int fail = 0;

    // the copy against the CPU fit
    const size_t lv_words = (size_t) rows / 16 * (size_t) vq * 32 * 4;
    std::vector<uint32_t> hwq(lv_words);
    std::vector<__half> hsc((size_t) rows / 16 * (size_t) vq * 8 * 8);
    ck(cudaMemcpy(hwq.data(), proxy, lv_words * 4, cudaMemcpyDeviceToHost), "copy w");
    ck(cudaMemcpy(hsc.data(), (char*) proxy + lv_words * 4, hsc.size() * 2, cudaMemcpyDeviceToHost), "copy s");
    const Copy cp{hwq, hsc, vq};
    {
        std::vector<float> dq((size_t) n_in);
        int q[32];
        long lv_bad = 0, sc_bad = 0, n_lv = 0;
        for (int r = 0; r < rows; r += std::max(1, rows / 3000)) {
            dequant_row(&hw[(size_t) r * (size_t) bpr * kBlk], bpr, dq.data());
            for (int g = 0; g < xblk; ++g) {
                const float sc = fit_group(&dq[(size_t) g * 32], q);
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
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    void* flush = nullptr;
    ck(cudaMalloc(&flush, 256u << 20), "flush");
    int* d_cf = nullptr;   // the kernel's col_from
    ck(cudaMalloc(&d_cf, sizeof(int)), "col_from");
    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 32, 40, 64};
    auto run_set = [&](const char* set, const float* scale) {
        for (int c = 0; c < MT; ++c)
            for (int i = 0; i < n_in; ++i) hx[(size_t) c * (size_t) n_in + (size_t) i] = hx0[(size_t) c * (size_t) n_in + (size_t) i] * scale[c & 7];
        ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x set");
        k::native_quantize_q8_1(x, xq, n_in, MT, s);
        ck(cudaStreamSynchronize(s), "quantize");
        std::vector<int8_t> hq((size_t) MT * (size_t) n_in);
        std::vector<float> hd((size_t) MT * (size_t) xblk);
        {
            std::vector<uint8_t> raw(k::native_q8_1_bytes(n_in, MT));
            ck(cudaMemcpy(raw.data(), xq, raw.size(), cudaMemcpyDeviceToHost), "xq down");
            for (int b = 0; b < MT * xblk; ++b) {
                __half dh;
                std::memcpy(&dh, &raw[(size_t) b * 36], 2);
                hd[(size_t) b] = __half2float(dh);
                std::memcpy(&hq[(size_t) b * 32], &raw[(size_t) b * 36 + 4], 32);
            }
        }
        std::vector<float> approx((size_t) MT * (size_t) rows);
        {
            std::vector<int> lv((size_t) n_in);
            std::vector<float> sc((size_t) xblk);
            std::vector<long> sq((size_t) MT * (size_t) xblk, 0);
            for (int c = 0; c < MT; ++c)
                for (int i = 0; i < n_in; ++i) sq[(size_t) c * (size_t) xblk + (size_t) (i / 32)] += hq[(size_t) c * (size_t) n_in + (size_t) i];
            for (int r = 0; r < rows; ++r) {
                for (int g = 0; g < xblk; ++g) {
                    sc[(size_t) g] = cp.scale(r, g);
                    for (int l = 0; l < 32; ++l) lv[(size_t) g * 32 + (size_t) l] = cp.lvl(r, g, l);
                }
                for (int c = 0; c < MT; ++c) {
                    double acc = 0;
                    const int8_t* qc = &hq[(size_t) c * (size_t) n_in];
                    for (int g = 0; g < xblk; ++g) {
                        int p = 0;
                        for (int l = 0; l < 32; ++l) p += lv[(size_t) g * 32 + (size_t) l] * qc[g * 32 + l];
                        acc += (double) sc[(size_t) g] * hd[(size_t) c * (size_t) xblk + (size_t) g] *
                               ((double) p - 1.5 * (double) sq[(size_t) c * (size_t) xblk + (size_t) g]);
                    }
                    approx[(size_t) c * (size_t) rows + (size_t) r] = (float) acc;
                }
            }
        }

        std::vector<double> exact_rows(MT + 1, 0);
        const size_t xcol = k::native_q8_1_bytes(n_in, 1);
        std::vector<float> alone((size_t) MT * (size_t) rows);
        for (int c = 0; c < MT; ++c) {
            k::q6k_vhead(proxy, w, (const char*) xq + (size_t) c * xcol, y1, n_in, rows, 1, scratch, s);
            ck(cudaMemcpy(&alone[(size_t) c * (size_t) rows], y1, (size_t) rows * 4, cudaMemcpyDeviceToHost), "alone");
        }
        for (int nc : widths) {
            k::native_mmvq(14, w, xq, y0, n_in, rows, nc, s);
            // Force a different grid to finish on this scratch immediately before the checked launch.
            k::q6k_vhead(proxy, w, xq, y1, n_in, rows, nc == 1 ? MT : 1, scratch, s);
            ck(cudaMemsetAsync(y1, 0xff, (size_t) nc * rows * sizeof(float), s), "poison scores");
            k::q6k_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
            ck(cudaStreamSynchronize(s), "sync");
            std::vector<float> a((size_t) nc * (size_t) rows), b((size_t) nc * (size_t) rows);
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "b");
            long width_bad = 0;
            for (int c = 0; c < nc; ++c)
                width_bad += std::memcmp(&alone[(size_t) c * (size_t) rows], &b[(size_t) c * (size_t) rows], (size_t) rows * 4) != 0;
            long missed = 0, off_cpu = 0, n_exact = 0, argmax_bad = 0;
            double max_dev = 0;
            for (int c = 0; c < nc; ++c) {
                const float* ap = &approx[(size_t) c * (size_t) rows];
                std::vector<float> srt(ap, ap + rows);
                std::nth_element(srt.begin(), srt.begin() + 63, srt.end(), std::greater<float>());
                const float must = srt[63] - 3.99f;
                int am = 0, bm = 0;
                for (int r = 0; r < rows; ++r) {
                    const size_t i = (size_t) c * (size_t) rows + (size_t) r;
                    const bool exact = std::memcmp(&a[i], &b[i], 4) == 0;
                    n_exact += exact;
                    if (ap[r] >= must && !exact) ++missed;
                    if (!exact) {
                        const double dv = std::fabs((double) b[i] - (double) ap[r]);
                        max_dev = std::max(max_dev, dv);
                        off_cpu += dv > 2e-3 * (1.0 + std::fabs((double) ap[r]));
                    }
                    if (a[i] > a[(size_t) c * (size_t) rows + (size_t) am]) am = r;
                    if (b[i] > b[(size_t) c * (size_t) rows + (size_t) bm]) bm = r;
                }
                argmax_bad += am != bm;
            }
            exact_rows[nc] = (double) n_exact / nc;
            long skip_bad = 0;
            if (nc == 4 || nc == 8 || nc == 9 || nc == 16 || nc == 40 || nc == 64) {
                const int kk = nc == 9 ? 8 : nc == 16 ? 10 : nc == 40 ? 21 : nc / 2;
                const int all = nc;
                ck(cudaMemcpy(d_cf, &kk, sizeof(int), cudaMemcpyHostToDevice), "col_from k");
                k::q6k_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip k");
                std::vector<float> c((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(c.data(), y1, c.size() * 4, cudaMemcpyDeviceToHost), "c");
                skip_bad += std::memcmp(&c[(size_t) kk * (size_t) rows], &b[(size_t) kk * (size_t) rows], (size_t) (nc - kk) * (size_t) rows * 4) != 0;
                for (int col = 0; col < kk; ++col)
                    for (int r = 0; r < rows; ++r) {
                        const double ap = approx[(size_t) col * (size_t) rows + (size_t) r];
                        skip_bad += std::fabs((double) c[(size_t) col * (size_t) rows + (size_t) r] - ap) > 2e-3 * (1.0 + std::fabs(ap));
                    }
                ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "col_from all");
                ck(cudaMemset(y1, 0xff, (size_t) nc * (size_t) rows * 4), "sentinel");
                k::q6k_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip all");
                std::vector<uint32_t> u((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(u.data(), y1, u.size() * 4, cudaMemcpyDeviceToHost), "u");
                for (uint32_t v : u) skip_bad += v != 0xffffffffu;
                k::q6k_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                ck(cudaStreamSynchronize(s), "after skip");
                ck(cudaMemcpy(c.data(), y1, c.size() * 4, cudaMemcpyDeviceToHost), "c2");
                skip_bad += std::memcmp(c.data(), b.data(), c.size() * 4) != 0;
            }
            float tot[3] = {0, 0, 0};
            for (int it = 0; it < iters; ++it)
                for (int v = 0; v < 3; ++v) {
                    if (v == 2 && nc <= 8) continue;
                    ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                    cudaEventRecord(e0, s);
                    if (v == 0) k::native_mmvq(14, w, xq, y0, n_in, rows, nc, s);
                    else if (v == 1) k::q6k_vhead(proxy, w, xq, y1, n_in, rows, nc, scratch, s);
                    else {
                        for (int c0 = 0; c0 < nc; c0 += 8) {
                            const int sc = std::min(8, nc - c0);
                            k::q6k_vhead(proxy, w, (const char*) xq + (size_t) c0 * xcol, y1 + (size_t) c0 * rows, n_in,
                                         rows, sc, scratch, s);
                        }
                    }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms;
                    cudaEventElapsedTime(&ms, e0, e1);
                    tot[v] += ms;
                }
            const double u0 = iters > 0 ? 1e3 * tot[0] / iters : 0.0;
            const double u1 = iters > 0 ? 1e3 * tot[1] / iters : 0.0;
            const double u2 = iters > 0 && nc > 8 ? 1e3 * tot[2] / iters : 0.0;
            const bool no_prune = std::strcmp(set, "spread") == 0 && rows >= 4096 && exact_rows[nc] >= 0.5 * rows;
            const bool bad = missed || off_cpu || argmax_bad || width_bad || skip_bad || no_prune;
            if (nc > 8) {
                std::printf("%s n_in %d ncols %d: %s (near-top rows not exact %ld, approximate rows off the CPU score %ld, max dev "
                            "%.2e, argmax differs %ld, columns differing from the column alone %ld, discarded-columns errors %ld; exact "
                            "rows per column %.0f%s) | "
                            "cold: native_mmvq %6.1f us | vhead-8x %6.1f us | vhead %6.1f us | %.2fx vs mmvq, %.2fx vs 8x\n",
                            set, n_in, nc, bad ? "FAIL" : "ok", missed, off_cpu, max_dev, argmax_bad, width_bad, skip_bad,
                            exact_rows[nc], no_prune ? " [NO PRUNING]" : "", u0, u2, u1, u1 > 0.0 ? u0 / u1 : 0.0,
                            u1 > 0.0 ? u2 / u1 : 0.0);
            } else {
                std::printf("%s n_in %d ncols %d: %s (near-top rows not exact %ld, approximate rows off the CPU score %ld, max dev "
                            "%.2e, argmax differs %ld, columns differing from the column alone %ld, discarded-columns errors %ld; exact "
                            "rows per column %.0f%s) | "
                            "cold: native_mmvq %6.1f us | vhead %6.1f us | %.2fx\n",
                            set, n_in, nc, bad ? "FAIL" : "ok", missed, off_cpu, max_dev, argmax_bad, width_bad, skip_bad,
                            exact_rows[nc], no_prune ? " [NO PRUNING]" : "", u0, u1, u1 > 0.0 ? u0 / u1 : 0.0);
            }
            if (bad) fail = 1;
        }
    };
    const float spread[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const float flat[8] = {0.02f, 1, 0.1f, 1, 0.3f, 1, 0.02f, 1};
    if (only.empty() || only == "spread") run_set("spread", spread);
    if (only.empty() || only == "flat") run_set("flat", flat);
    std::printf("%s\n", fail ? "q6k_vhead_parity: FAIL" : "q6k_vhead_parity: OK");
    return fail;
}
