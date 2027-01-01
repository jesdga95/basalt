// tests/kernels/fitq_vhead_parity.cpp - verifies in-place hi3+lo5 FITQ_PLAIN8 verify head (fitq_plain8_vhead /
// fitq_plain8_vexact / fitq_plain8_vexact_from_act) against raw fitq_dense_gemm(kFitqPlain8) and a CPU hi3 reference.
//   fitq_vhead_parity [rows] [iters] [n_in] [spread|flat]     (iters 0: no microbench)
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/fitq_vhead.hpp"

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
namespace kc = basalt::kernels::cpu;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

void build_plain8_blob(int n_in, int n_out, int rot_in, uint32_t seed, kc::FitqMatHeader& hdr,
                       std::vector<uint8_t>& blob) {
    hdr = {};
    hdr.magic = kc::kFitqMatMagic;
    hdr.rot_in = (uint16_t) rot_in;
    hdr.rot_out = 1;
    const float unit = 1.0f;
    std::memcpy(&hdr.unit_bits, &unit, 4);
    hdr.groups = 1;
    hdr.n_out = (uint32_t) n_out;
    hdr.n_in = (uint32_t) n_in;

    const size_t total = kc::fitq_dense_blob_bytes(kc::kFitqPlain8, n_in, n_out, rot_in, 1);
    blob.assign(total, 0);
    std::memcpy(blob.data(), &hdr, sizeof(hdr));

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 33.f);
    uint8_t* w = blob.data() + sizeof(hdr);
    for (size_t i = 0; i < (size_t) n_in * (size_t) n_out; ++i) {
        int v = (int) std::lrintf(nd(rng));
        v = std::max(-127, std::min(127, v));
        w[i] = (uint8_t) (v ^ 0x80);
    }
    float* s_row = reinterpret_cast<float*>(blob.data() + kc::fitq_dense_srow_off(kc::kFitqPlain8, n_in, n_out));
    std::uniform_real_distribution<float> ud(0.001f, 0.005f);
    for (int r = 0; r < n_out; ++r) s_row[r] = ud(rng);
    if (rot_in > 1) {
        uint32_t* sign_in =
            reinterpret_cast<uint32_t*>(blob.data() + kc::fitq_dense_sign_in_off(kc::kFitqPlain8, n_in, n_out));
        for (int i = 0; i < (n_in + 31) / 32; ++i) sign_in[i] = rng();
    }
}

void scale_blob_for_spread(kc::FitqMatHeader& hdr, std::vector<uint8_t>& blob, int n_in, int n_out,
                           void* d_raw, const float* d_x1, void* d_act, float* d_y, cudaStream_t s) {
    ck(cudaMemcpy(d_raw, blob.data(), blob.size(), cudaMemcpyHostToDevice), "scale up");
    k::fitq_dense_gemm(kc::kFitqPlain8, hdr, d_raw, d_x1, d_y, n_in, n_out, 1, d_act, s);
    std::vector<float> l0((size_t) n_out);
    ck(cudaMemcpy(l0.data(), d_y, (size_t) n_out * 4, cudaMemcpyDeviceToHost), "scale l0");
    double m1 = 0, m2 = 0;
    for (float v : l0) { m1 += v; m2 += (double) v * v; }
    const double sd = std::sqrt(std::max(1e-12, m2 / n_out - (m1 / n_out) * (m1 / n_out)));
    const float f = (float) (4.0 / sd);
    float* s_row = reinterpret_cast<float*>(blob.data() + kc::fitq_dense_srow_off(kc::kFitqPlain8, n_in, n_out));
    for (int r = 0; r < n_out; ++r) s_row[r] *= f;
}

std::vector<float> cpu_hi3_ref(const std::vector<uint8_t>& raw_blob, int n_in, int n_out, int ncols,
                               const std::vector<int8_t>& h_a, const std::vector<float>& h_sc,
                               const std::vector<int32_t>& h_sa) {
    const int nb = n_in / 128;
    const uint8_t* w = raw_blob.data() + sizeof(kc::FitqMatHeader);
    const float* s_row =
        reinterpret_cast<const float*>(raw_blob.data() + kc::fitq_dense_srow_off(kc::kFitqPlain8, n_in, n_out));
    std::vector<float> xb((size_t) ncols, 0.0f);
    for (int c = 0; c < ncols; ++c)
        for (int b = 0; b < nb; ++b)
            xb[(size_t) c] += h_sc[(size_t) c * nb + b] * (float) h_sa[(size_t) c * nb + b];
    std::vector<float> out((size_t) ncols * (size_t) n_out, 0.0f);
    for (int r = 0; r < n_out; ++r) {
        const uint8_t* wr = w + (size_t) r * (size_t) n_in;
        const float sr = s_row[r];
        for (int c = 0; c < ncols; ++c) {
            const int8_t* ar = h_a.data() + (size_t) c * (size_t) n_in;
            float sum = 0.0f;
            for (int b = 0; b < nb; ++b) {
                int32_t is = 0;
                const int k0 = b * 128;
                for (int i = 0; i < 128; ++i) is += (int32_t) (wr[k0 + i] >> 5) * (int32_t) ar[k0 + i];
                sum += (float) is * h_sc[(size_t) c * nb + b];
            }
            out[(size_t) c * (size_t) n_out + (size_t) r] = sr * (32.0f * sum - 112.5f * xb[(size_t) c]);
        }
    }
    return out;
}

int run_rot_case(int n_in, int rows, int rot_in, int iters, const std::string& only, bool full_checks) {
    const int MT = k::kFitqVheadMaxCols;
    const int kExactMax = 64;
    const int nb = n_in / 128;
    kc::FitqMatHeader hdr{};
    std::vector<uint8_t> h_blob;
    build_plain8_blob(n_in, rows, rot_in, rot_in == 128 ? 17u : 29u, hdr, h_blob);
    if (!k::fitq_plain8_vhead_supported(hdr, n_in, rows, 1)) {
        std::fprintf(stderr, "unsupported shape n_in=%d rows=%d rot_in=%d\n", n_in, rows, rot_in);
        return 1;
    }

    std::mt19937 rng(101 + rot_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hx0((size_t) kExactMax * (size_t) n_in);
    for (float& v : hx0) v = nd(rng);
    std::vector<float> hx = hx0;

    void *d_raw = nullptr, *d_pack = nullptr, *d_act = nullptr, *d_act2 = nullptr, *d_ws = nullptr;
    float *d_x = nullptr, *d_y0 = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_raw, h_blob.size()), "d_raw");
    ck(cudaMalloc(&d_pack, h_blob.size()), "d_pack");
    ck(cudaMalloc(&d_x, hx.size() * 4), "d_x");
    ck(cudaMalloc(&d_act, k::fitq_dense_scratch_bytes(n_in, kExactMax)), "d_act");
    ck(cudaMalloc(&d_act2, k::fitq_dense_scratch_bytes(n_in, kExactMax)), "d_act2");
    ck(cudaMalloc(&d_ws, k::fitq_plain8_vhead_scratch_bytes()), "d_ws");
    ck(cudaMemset(d_ws, 0, k::fitq_plain8_vhead_scratch_bytes()), "d_ws0");
    ck(cudaMalloc(&d_y0, (size_t) kExactMax * (size_t) rows * 4), "d_y0");
    ck(cudaMalloc(&d_y1, (size_t) kExactMax * (size_t) rows * 4), "d_y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");

    ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "d_x up");
    scale_blob_for_spread(hdr, h_blob, n_in, rows, d_raw, d_x, d_act, d_y0, s);
    ck(cudaMemcpy(d_raw, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice), "d_raw up");
    ck(cudaMemcpy(d_pack, h_blob.data(), h_blob.size(), cudaMemcpyHostToDevice), "d_pack up");
    k::fitq_plain8_vpack(d_pack, hdr, n_in, rows, s);
    ck(cudaStreamSynchronize(s), "vpack");

    int fail = 0;

    // 1. Exact bitwise parity: fitq_plain8_vexact and fitq_plain8_vexact_from_act vs raw fitq_dense_gemm
    // (T<=8 matches dec_kernel<false>, 9..32 matches ws_kernel<4>, >32 matches ws_kernel<8>).
    for (int nc : {1, 6, 8, 16, 64}) {
        std::vector<float> a((size_t) nc * (size_t) rows), b((size_t) nc * (size_t) rows);
        k::fitq_dense_gemm(kc::kFitqPlain8, hdr, d_raw, d_x, d_y0, n_in, rows, nc, d_act, s);
        k::fitq_plain8_vexact(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, s);
        ck(cudaMemcpy(a.data(), d_y0, a.size() * 4, cudaMemcpyDeviceToHost), "ex a");
        ck(cudaMemcpy(b.data(), d_y1, b.size() * 4, cudaMemcpyDeviceToHost), "ex b");
        const bool ok1 = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;

        ck(cudaMemsetAsync(d_y1, 0xff, a.size() * 4, s), "clear y1");
        k::fitq_dense_quantize_act(kc::kFitqPlain8, hdr, d_pack, d_x, n_in, rows, nc, d_act2, s);
        k::fitq_plain8_vexact_from_act(hdr, d_pack, d_act2, d_y1, n_in, rows, nc, s);
        ck(cudaMemcpy(b.data(), d_y1, b.size() * 4, cudaMemcpyDeviceToHost), "ex b2");
        const bool ok2 = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;

        // Also test fitq_dense_act_slice parity for last row if nc in {2..8}
        bool ok3 = true;
        if (nc >= 2 && nc <= 8) {
            k::fitq_dense_act_slice(d_act2, nc, nc - 1, 1, n_in, d_act, s);
            k::fitq_plain8_vexact_from_act(hdr, d_pack, d_act, d_y1, n_in, rows, 1, s);
            std::vector<float> b3((size_t) rows);
            ck(cudaMemcpy(b3.data(), d_y1, (size_t) rows * 4, cudaMemcpyDeviceToHost), "ex b3");
            ok3 = std::memcmp(a.data() + (size_t) (nc - 1) * (size_t) rows, b3.data(), (size_t) rows * 4) == 0;
        }
        std::printf("rot_in=%d n_in=%d rows=%d nc=%2d vexact: %s (from_act=%s slice=%s)\n",
                    rot_in, n_in, rows, nc, (ok1 && ok2 && ok3) ? "ok" : "FAIL",
                    ok2 ? "ok" : "FAIL", ok3 ? "ok" : "FAIL");
        if (!ok1 || !ok2 || !ok3) fail = 1;
    }

    if (!full_checks) {
        cudaStreamDestroy(s);
        cudaFree(d_raw); cudaFree(d_pack); cudaFree(d_x); cudaFree(d_act); cudaFree(d_act2);
        cudaFree(d_ws); cudaFree(d_y0); cudaFree(d_y1);
        return fail;
    }

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    void* flush = nullptr;
    ck(cudaMalloc(&flush, 256u << 20), "flush");
    int* d_cf = nullptr;
    ck(cudaMalloc(&d_cf, sizeof(int)), "d_cf");

    const std::vector<int> widths = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16};
    auto run_set = [&](const char* set, const float* scale) {
        for (int c = 0; c < kExactMax; ++c)
            for (int i = 0; i < n_in; ++i)
                hx[(size_t) c * (size_t) n_in + (size_t) i] =
                    hx0[(size_t) c * (size_t) n_in + (size_t) i] * scale[c & 7];
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x set");
        k::fitq_dense_quantize_act(kc::kFitqPlain8, hdr, d_pack, d_x, n_in, rows, MT, d_act2, s);
        ck(cudaStreamSynchronize(s), "quant");
        const k::FitqActBuf act_h = k::fitq_act_buf_at(d_act2, n_in, nb, MT);
        std::vector<int8_t> h_a((size_t) MT * (size_t) n_in);
        std::vector<float> h_sc((size_t) MT * (size_t) nb);
        std::vector<int32_t> h_sa((size_t) MT * (size_t) nb);
        ck(cudaMemcpy(h_a.data(), act_h.a, h_a.size(), cudaMemcpyDeviceToHost), "ha");
        ck(cudaMemcpy(h_sc.data(), act_h.scale, h_sc.size() * 4, cudaMemcpyDeviceToHost), "hsc");
        ck(cudaMemcpy(h_sa.data(), act_h.sum_a, h_sa.size() * 4, cudaMemcpyDeviceToHost), "hsa");
        const std::vector<float> approx = cpu_hi3_ref(h_blob, n_in, rows, MT, h_a, h_sc, h_sa);

        std::vector<float> alone((size_t) MT * (size_t) rows);
        for (int c = 0; c < MT; ++c) {
            k::fitq_plain8_vhead(hdr, d_pack, d_x + (size_t) c * (size_t) n_in, d_y1, n_in, rows, 1, d_act, d_ws, s);
            ck(cudaMemcpy(&alone[(size_t) c * (size_t) rows], d_y1, (size_t) rows * 4, cudaMemcpyDeviceToHost),
               "alone");
        }
        // Full exact reference for all MT columns in decode (T<=8) slabs matching fitq_plain8_dec_kernel<false>.
        for (int c0 = 0; c0 < MT; c0 += 8) {
            const int sc = std::min(8, MT - c0);
            k::fitq_dense_gemm(kc::kFitqPlain8, hdr, d_raw, d_x + (size_t) c0 * (size_t) n_in,
                               d_y0 + (size_t) c0 * (size_t) rows, n_in, rows, sc, d_act, s);
        }
        std::vector<float> exact_all((size_t) MT * (size_t) rows);
        ck(cudaMemcpy(exact_all.data(), d_y0, exact_all.size() * 4, cudaMemcpyDeviceToHost), "exact_all");

        for (int nc : widths) {
            // Force a different grid size immediately before the tested launch
            k::fitq_plain8_vhead(hdr, d_pack, d_x, d_y1, n_in, rows, nc == 1 ? MT : 1, d_act, d_ws, s);
            ck(cudaMemsetAsync(d_y1, 0xff, (size_t) nc * (size_t) rows * 4, s), "poison");
            k::fitq_plain8_vhead(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, d_ws, s);
            ck(cudaStreamSynchronize(s), "vhead");
            std::vector<float> b((size_t) nc * (size_t) rows);
            ck(cudaMemcpy(b.data(), d_y1, b.size() * 4, cudaMemcpyDeviceToHost), "b");

            long width_bad = 0, missed = 0, off_cpu = 0, n_exact = 0, argmax_bad = 0, top64_bad = 0;
            double max_dev = 0.0;
            for (int c = 0; c < nc; ++c) {
                width_bad += std::memcmp(&alone[(size_t) c * (size_t) rows], &b[(size_t) c * (size_t) rows],
                                         (size_t) rows * 4) != 0;
                const float* ap = &approx[(size_t) c * (size_t) rows];
                const float* a = &exact_all[(size_t) c * (size_t) rows];
                const float* bc = &b[(size_t) c * (size_t) rows];
                std::vector<float> srt(ap, ap + rows);
                std::nth_element(srt.begin(), srt.begin() + 63, srt.end(), std::greater<float>());
                const float must = srt[63] - 5.49f;
                int am = 0, bm = 0;
                std::vector<int> idx(rows);
                for (int r = 0; r < rows; ++r) {
                    idx[r] = r;
                    const bool exact = std::memcmp(&a[r], &bc[r], 4) == 0;
                    n_exact += exact;
                    if (ap[r] >= must && !exact) ++missed;
                    if (!exact) {
                        const double dv = std::fabs((double) bc[r] - (double) ap[r]);
                        max_dev = std::max(max_dev, dv);
                        off_cpu += dv > 2e-3 * (1.0 + std::fabs((double) ap[r]));
                    }
                    if (a[r] > a[am]) am = r;
                    if (bc[r] > bc[bm]) bm = r;
                }
                argmax_bad += am != bm;
                std::nth_element(idx.begin(), idx.begin() + 64, idx.end(),
                                 [&](int i0, int i1) { return a[i0] > a[i1]; });
                for (int i = 0; i < 64; ++i)
                    if (std::memcmp(&a[idx[i]], &bc[idx[i]], 4) != 0) ++top64_bad;
            }
            const double exact_avg = (double) n_exact / nc;

            long skip_bad = 0;
            if (nc == 4 || nc == 8 || nc == 9 || nc == 16 || nc == 40 || nc == 64) {
                const int kk = nc == 9 ? 8 : nc == 16 ? 10 : nc == 40 ? 21 : nc / 2;
                const int all = nc;
                ck(cudaMemcpy(d_cf, &kk, sizeof(int), cudaMemcpyHostToDevice), "cf k");
                k::fitq_plain8_vhead(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, d_ws, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip k");
                std::vector<float> cvec((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(cvec.data(), d_y1, cvec.size() * 4, cudaMemcpyDeviceToHost), "cvec");
                skip_bad += std::memcmp(&cvec[(size_t) kk * (size_t) rows], &b[(size_t) kk * (size_t) rows],
                                        (size_t) (nc - kk) * (size_t) rows * 4) != 0;
                for (int col = 0; col < kk; ++col)
                    for (int r = 0; r < rows; ++r) {
                        const double ap = approx[(size_t) col * (size_t) rows + (size_t) r];
                        skip_bad += std::fabs((double) cvec[(size_t) col * (size_t) rows + (size_t) r] - ap) >
                                    2e-3 * (1.0 + std::fabs(ap));
                    }
                ck(cudaMemcpy(d_cf, &all, sizeof(int), cudaMemcpyHostToDevice), "cf all");
                ck(cudaMemset(d_y1, 0xff, (size_t) nc * (size_t) rows * 4), "sentinel");
                k::fitq_plain8_vhead(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, d_ws, s, d_cf);
                ck(cudaStreamSynchronize(s), "skip all");
                std::vector<uint32_t> u((size_t) nc * (size_t) rows);
                ck(cudaMemcpy(u.data(), d_y1, u.size() * 4, cudaMemcpyDeviceToHost), "u");
                for (uint32_t v : u) skip_bad += v != 0xffffffffu;
                k::fitq_plain8_vhead(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, d_ws, s);
                ck(cudaStreamSynchronize(s), "recover");
                ck(cudaMemcpy(cvec.data(), d_y1, cvec.size() * 4, cudaMemcpyDeviceToHost), "cvec2");
                skip_bad += std::memcmp(cvec.data(), b.data(), cvec.size() * 4) != 0;
            }

            float tot[3] = {0, 0, 0};
            if (iters > 0 && (nc <= 8 || nc == 16 || nc == 64)) {
                for (int it = 0; it < iters; ++it) {
                    for (int v = 0; v < 3; ++v) {
                        ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                        cudaEventRecord(e0, s);
                        if (v == 0) k::fitq_dense_gemm(kc::kFitqPlain8, hdr, d_raw, d_x, d_y0, n_in, rows, nc, d_act, s);
                        else if (v == 1) k::fitq_plain8_vexact(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, s);
                        else k::fitq_plain8_vhead(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, d_ws, s);
                        cudaEventRecord(e1, s);
                        cudaEventSynchronize(e1);
                        float ms = 0;
                        cudaEventElapsedTime(&ms, e0, e1);
                        tot[v] += ms;
                    }
                }
            }
            const bool no_prune = std::strcmp(set, "spread") == 0 && rows >= 4096 && exact_avg >= 0.05 * rows;
            const bool bad = missed || off_cpu || argmax_bad || width_bad || skip_bad || no_prune;
            if (iters > 0 && (nc <= 8 || nc == 16 || nc == 64)) {
                const double u0 = 1e3 * tot[0] / iters;
                const double u1 = 1e3 * tot[1] / iters;
                const double u2 = 1e3 * tot[2] / iters;
                std::printf("%s n_in %d nc %2d: %s (miss %ld top64 %ld off %ld dev %.2e am %ld wid %ld skp %ld ex %.0f%s) | "
                            "dense %6.1f us | vexact %6.1f us | vhead %6.1f us | %.2fx\n",
                            set, n_in, nc, bad ? "FAIL" : "ok", missed, top64_bad, off_cpu, max_dev, argmax_bad,
                            width_bad, skip_bad, exact_avg, no_prune ? " [NO PRUNE]" : "", u0, u1, u2,
                            u2 > 0 ? u0 / u2 : 0.0);
            } else {
                std::printf("%s n_in %d nc %2d: %s (miss %ld top64 %ld off %ld dev %.2e am %ld wid %ld skp %ld ex %.0f%s)\n",
                            set, n_in, nc, bad ? "FAIL" : "ok", missed, top64_bad, off_cpu, max_dev, argmax_bad,
                            width_bad, skip_bad, exact_avg, no_prune ? " [NO PRUNE]" : "");
            }
            if (bad) fail = 1;
        }
    };

    const float spread[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const float flat[8] = {0.02f, 1, 0.1f, 1, 0.3f, 1, 0.02f, 1};
    if (only.empty() || only == "spread") run_set("spread", spread);
    if (only.empty() || only == "flat") run_set("flat", flat);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(flush);
    cudaFree(d_cf);

    if (iters > 0 && only.empty()) {
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        ck(cudaMalloc(&flush, 256u << 20), "flush");
        for (int nc : {16, 64}) {
            float tot[2] = {0, 0};
            for (int it = 0; it < iters; ++it) {
                for (int v = 0; v < 2; ++v) {
                    ck(cudaMemsetAsync(flush, it, 256u << 20, s), "flush");
                    cudaEventRecord(e0, s);
                    if (v == 0) k::fitq_dense_gemm(kc::kFitqPlain8, hdr, d_raw, d_x, d_y0, n_in, rows, nc, d_act, s);
                    else k::fitq_plain8_vexact(hdr, d_pack, d_x, d_y1, n_in, rows, nc, d_act, s);
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, e0, e1);
                    tot[v] += ms;
                }
            }
            std::printf("vexact_ws n_in %d nc %2d: dense %6.1f us | vexact %6.1f us | %.2fx\n",
                        n_in, nc, 1e3 * tot[0] / iters, 1e3 * tot[1] / iters,
                        tot[1] > 0 ? tot[0] / tot[1] : 0.0);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(flush);
    }
    cudaStreamDestroy(s);
    cudaFree(d_raw); cudaFree(d_pack); cudaFree(d_x); cudaFree(d_act); cudaFree(d_act2);
    cudaFree(d_ws); cudaFree(d_y0); cudaFree(d_y1);
    return fail;
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) / 16 * 16 : 65536;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 5;
    int n_in = 5120;
    std::string only;
    for (int a = 3; a < argc; ++a) {
        const std::string arg = argv[a];
        if (arg == "spread" || arg == "flat") only = arg;
        else n_in = std::atoi(argv[a]);
    }
    int fail = 0;
    fail |= run_rot_case(n_in, rows, 1, 0, only, /*full_checks=*/false);
    fail |= run_rot_case(n_in, rows, 128, iters, only, /*full_checks=*/true);
    std::printf("%s\n", fail ? "fitq_vhead_parity: FAIL" : "fitq_vhead_parity: OK");
    return fail;
}
