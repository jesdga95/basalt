// tests/models/qwen4exp/prefill/prefill_output_hc_tap_test.cpp - regression tests for Issue #2082:
//
//   1. last_layer_tap_slot fires only at the model's final layer (g.n_layers), never at an intermediate
//      multi-GPU prompt-split stage boundary LE (e.g. l=19, LE=20 with dflash2 target_layers={19,23,27,31,35});
//   2. bf16_proj rejects a null activation pointer cleanly instead of launching thin_kernel<false>(nullptr);
//   3. run_output_hc_tap on BF16 and hc8 weights with null m.xn16/m.lo16/m.gated (dense_i8 without hc_fp8)
//      carves temporary buffers from the idle scratch region (single-pass and multi-slice), matches the
//      pre-allocated hc_bf16 path bit-for-bit, matches a double-precision CPU reference, and stays in bounds
//      under compute-sanitizer --padding 65536 even when nt < 16 (mixed_bf smaller than 80 KiB).
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/prefill/common.hpp"
#include "models/qwen4exp/prefill/layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace P = basalt::prefill;
namespace D = basalt::prefill::detail;
namespace K = basalt::kernels;
namespace Q = basalt::models::qwen4exp;

namespace {

uint16_t to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

double from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int g_fail = 0;

void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}

void test_last_layer_tap_slot() {
    // Qwen4-35B-A3B dflash2 target layers with 2-GPU peer prompt split cut at layer 20 (LE = 20 < n_layers = 40)
    const std::vector<int> a3b_targets = {19, 23, 27, 31, 35};
    expect(D::last_layer_tap_slot(19, 40, a3b_targets) == -1, "stage boundary l=19 must not trigger output_hc tap");
    expect(D::last_layer_tap_slot(35, 40, a3b_targets) == -1, "non-final layer l=35 must not trigger output_hc tap");
    expect(D::last_layer_tap_slot(39, 40, a3b_targets) == -1, "untargeted final layer l=39 returns -1");

    // Drafter targeting the final layer (l = 39)
    const std::vector<int> last_targets = {19, 23, 27, 31, 39};
    expect(D::last_layer_tap_slot(19, 40, last_targets) == -1, "l=19 still ignored when layer 39 is targeted");
    expect(D::last_layer_tap_slot(38, 40, last_targets) == -1, "l=38 still ignored when layer 39 is targeted");
    expect(D::last_layer_tap_slot(39, 40, last_targets) == 4, "final layer l=39 returns matching slot 4");

    // 48-layer shape
    const std::vector<int> flash_targets = {23, 35, 47};
    expect(D::last_layer_tap_slot(23, 48, flash_targets) == -1, "48-layer stage cut l=23 returns -1");
    expect(D::last_layer_tap_slot(47, 48, flash_targets) == 2, "48-layer final layer l=47 returns slot 2");
}

void test_shape(int shape_idx, const char* tag) {
    Q::active_shape_index_ref() = shape_idx;
    basalt::core::ModelGeometry g;
    D::sync_dims(g);
    const int64_t N = D::N, HC = D::HC, Ddim = D::D, LR = D::LR;

    cudaStream_t st = nullptr;
    expect(cudaStreamCreate(&st) == cudaSuccess, std::string(tag) + ": cudaStreamCreate");
    P::Gemm gm;
    std::string err;
    if (!gm.init(st, 32ll << 20, err)) {
        expect(false, std::string(tag) + ": gemm init: " + err);
        cudaStreamDestroy(st);
        return;
    }

    const int64_t T_max = 131;
    std::mt19937 rng(shape_idx == Q::kA3bShape ? 2082u : 2083u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint16_t> h_rb((size_t) T_max * Ddim);
    std::vector<float> h_hn((size_t) Ddim);
    std::vector<uint16_t> h_hd((size_t) LR * Ddim);
    std::vector<uint16_t> h_hu((size_t) Ddim * LR);
    for (auto& x : h_rb) x = to_bf16(0.6f * nd(rng));
    for (auto& x : h_hn) x = 1.0f + 0.25f * nd(rng);
    for (auto& x : h_hd) x = to_bf16(0.04f * nd(rng));
    for (auto& x : h_hu) x = to_bf16(0.04f * nd(rng));

    uint16_t *d_rb = nullptr, *d_hd = nullptr, *d_hu = nullptr;
    float* d_hn = nullptr;
    cudaMalloc((void**) &d_rb, h_rb.size() * sizeof(uint16_t));
    cudaMalloc((void**) &d_hn, h_hn.size() * sizeof(float));
    cudaMalloc((void**) &d_hd, h_hd.size() * sizeof(uint16_t));
    cudaMalloc((void**) &d_hu, h_hu.size() * sizeof(uint16_t));
    cudaMemcpy(d_rb, h_rb.data(), h_rb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hn, h_hn.data(), h_hn.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hd, h_hd.data(), h_hd.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_hu, h_hu.data(), h_hu.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    const void* d_hd_q = K::hc8_adopt(d_hd, LR, Ddim);
    const void* d_hu_q = K::hc8_adopt(d_hu, Ddim, LR);
    expect(d_hd_q != nullptr && d_hu_q != nullptr, std::string(tag) + ": hc8_adopt");

    basalt::core::WeightRef wn, wd_bf, wu_bf, wd_q, wu_q;
    wn.kind = basalt::core::WeightKind::F32;
    wn.data = d_hn;
    wn.ne0 = Ddim;
    wd_bf.kind = basalt::core::WeightKind::Bf16InF32;
    wd_bf.data = d_hd;
    wd_bf.ne0 = Ddim;
    wd_bf.ne1 = LR;
    wu_bf.kind = basalt::core::WeightKind::Bf16InF32;
    wu_bf.data = d_hu;
    wu_bf.ne0 = LR;
    wu_bf.ne1 = Ddim;
    wd_q = wd_bf;
    wd_q.data = const_cast<void*>(d_hd_q);
    wu_q = wu_bf;
    wu_q.data = const_cast<void*>(d_hu_q);

    // 1. bf16_proj must reject null X cleanly (no thin_kernel launch, no CUDA error)
    {
        float* d_lo_null = nullptr;
        cudaMalloc((void**) &d_lo_null, (size_t) 64 * LR * sizeof(float));
        std::string nerr;
        const bool ok = D::bf16_proj(gm, &wd_bf, nullptr, d_lo_null, 64, "output_hc_down.weight", nerr);
        const cudaError_t ce = cudaStreamSynchronize(st);
        expect(!ok && !nerr.empty(), std::string(tag) + ": bf16_proj rejects null X with error");
        expect(ce == cudaSuccess, std::string(tag) + ": no CUDA error after null X rejection");
        cudaFree(d_lo_null);
    }

    // Scratch allocations for the pre-allocated reference path and the region-carved fallback path
    float *d_grs = nullptr, *d_lo = nullptr, *d_gated = nullptr;
    uint16_t *d_xn16 = nullptr, *d_lo16 = nullptr;
    uint8_t* d_region = nullptr;
    const uint64_t full_region_bytes = (uint64_t) (T_max * (LR * 6 + Ddim * 4)) + 4096;
    const uint64_t tight_region_bytes = (uint64_t) (17 * (LR * 6 + Ddim * 4)) + 2048;   // forces multi-slice on nt=131
    cudaMalloc((void**) &d_grs, (size_t) T_max * HC * sizeof(float));
    cudaMalloc((void**) &d_lo, (size_t) T_max * LR * sizeof(float));
    cudaMalloc((void**) &d_xn16, (size_t) T_max * Ddim * sizeof(uint16_t));
    cudaMalloc((void**) &d_lo16, (size_t) T_max * LR * sizeof(uint16_t));
    cudaMalloc((void**) &d_gated, (size_t) T_max * Ddim * sizeof(float));
    cudaMalloc((void**) &d_region, full_region_bytes);

    constexpr int64_t kSlots = 5, kSlot = 4;
    const int64_t df_ld = kSlots * N;
    const float kSentinel = -123.5f;

    for (int wsel = 0; wsel < 2; ++wsel) {
        const basalt::core::WeightRef* wd = wsel == 0 ? &wd_bf : &wd_q;
        const basalt::core::WeightRef* wu = wsel == 0 ? &wu_bf : &wu_q;
        const char* wtag = wsel == 0 ? "bf16" : "hc8";

        for (int64_t nt : {int64_t{4}, int64_t{64}, int64_t{131}}) {
            // Allocate exact-sized mixed_bf/mixed_h for `nt` rows (at nt=4 this is 16-20 KiB, far smaller than
            // w_inj's 80 KiB: catches any accidental read through w_inj under compute-sanitizer --padding 65536).
            float *d_mx = nullptr, *d_taps_ref = nullptr, *d_taps_carve = nullptr, *d_taps_slice = nullptr;
            uint16_t *d_mbf = nullptr, *d_mh = nullptr;
            cudaMalloc((void**) &d_mx, (size_t) nt * N * sizeof(float));
            cudaMalloc((void**) &d_mbf, (size_t) nt * N * sizeof(uint16_t));
            cudaMalloc((void**) &d_mh, (size_t) nt * N * sizeof(uint16_t));
            cudaMalloc((void**) &d_taps_ref, (size_t) nt * df_ld * sizeof(float));
            cudaMalloc((void**) &d_taps_carve, (size_t) nt * df_ld * sizeof(float));
            cudaMalloc((void**) &d_taps_slice, (size_t) nt * df_ld * sizeof(float));

            std::vector<float> init_taps((size_t) nt * df_ld, kSentinel);
            cudaMemcpy(d_taps_ref, init_taps.data(), init_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_taps_carve, init_taps.data(), init_taps.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_taps_slice, init_taps.data(), init_taps.size() * sizeof(float), cudaMemcpyHostToDevice);

            auto make_base = [&](float* taps_buf) {
                D::OutputHcTapArgs a;
                a.gemm = &gm;
                a.hn = &wn;
                a.hd = wd;
                a.hu = wu;
                a.rb = d_rb;
                a.grs = d_grs;
                a.mixed = d_mx;
                a.mixed_bf = d_mbf;
                a.mixed_h = d_mh;
                a.df_tap_col = taps_buf + kSlot * N;
                a.df_ld = df_ld;
                a.nt = nt;
                a.stream = st;
                return a;
            };

            // Case A: pre-allocated hc_bf16 == true
            {
                D::OutputHcTapArgs a = make_base(d_taps_ref);
                a.lo = d_lo;
                a.xn16 = d_xn16;
                a.lo16 = d_lo16;
                a.gated = d_gated;
                std::string terr;
                expect(D::run_output_hc_tap(a, terr), std::string(tag) + "/" + wtag + " ref nt=" + std::to_string(nt) + ": " + terr);
            }
            // Case B: g.hc_bf16 == false (null xn16/lo16/gated), single-pass carve from region
            {
                cudaMemsetAsync(d_region, 0xaa, full_region_bytes, st);
                D::OutputHcTapArgs a = make_base(d_taps_carve);
                a.region = d_region;
                a.region_bytes = full_region_bytes;
                std::string terr;
                expect(D::run_output_hc_tap(a, terr), std::string(tag) + "/" + wtag + " carve nt=" + std::to_string(nt) + ": " + terr);
            }
            // Case C: g.hc_bf16 == false, tight region forcing multi-slice batching
            {
                cudaMemsetAsync(d_region, 0x55, tight_region_bytes, st);
                D::OutputHcTapArgs a = make_base(d_taps_slice);
                a.region = d_region;
                a.region_bytes = tight_region_bytes;
                std::string terr;
                expect(D::run_output_hc_tap(a, terr), std::string(tag) + "/" + wtag + " slice nt=" + std::to_string(nt) + ": " + terr);
            }
            expect(cudaStreamSynchronize(st) == cudaSuccess, std::string(tag) + "/" + wtag + " sync nt=" + std::to_string(nt));

            std::vector<float> ref(init_taps.size()), carve(init_taps.size()), slice(init_taps.size());
            cudaMemcpy(ref.data(), d_taps_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(carve.data(), d_taps_carve, carve.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(slice.data(), d_taps_slice, slice.size() * sizeof(float), cudaMemcpyDeviceToHost);

            size_t diff_carve = 0, diff_slice = 0, bad_sentinel = 0;
            for (int64_t r = 0; r < nt; ++r) {
                for (int64_t c = 0; c < df_ld; ++c) {
                    const size_t idx = (size_t) r * df_ld + c;
                    uint32_t br, bc, bs;
                    std::memcpy(&br, &ref[idx], 4);
                    std::memcpy(&bc, &carve[idx], 4);
                    std::memcpy(&bs, &slice[idx], 4);
                    if (c < kSlot * N) {
                        if (ref[idx] != kSentinel || carve[idx] != kSentinel || slice[idx] != kSentinel) ++bad_sentinel;
                    } else {
                        if (br != bc) ++diff_carve;
                        if (br != bs) ++diff_slice;
                    }
                }
            }
            expect(bad_sentinel == 0, std::string(tag) + "/" + wtag + " untargeted tap slots untouched nt=" + std::to_string(nt));
            expect(diff_carve == 0, std::string(tag) + "/" + wtag + " carve bitwise == ref nt=" + std::to_string(nt));
            expect(diff_slice == 0, std::string(tag) + "/" + wtag + " multi-slice bitwise == ref nt=" + std::to_string(nt));

            // Double-precision CPU reference check on BF16 weights for nt=4
            if (wsel == 0 && nt == 4) {
                double max_abs = 0.0, max_ref = 0.0;
                for (int64_t t = 0; t < nt; ++t) {
                    double rs[4] = {};
                    std::vector<double> xn((size_t) Ddim);
                    std::vector<uint16_t> xn16_cpu((size_t) Ddim);
                    for (int64_t c = 0; c < HC; ++c) {
                        double ss = 0.0;
                        for (int64_t d = 0; d < N; ++d) {
                            const double v = from_bf16(h_rb[(size_t) t * Ddim + c * N + d]);
                            ss += v * v;
                        }
                        rs[c] = 1.0 / std::sqrt(ss / (double) N + (double) D::EPS);
                        for (int64_t d = 0; d < N; ++d) {
                            const size_t j = (size_t) c * N + d;
                            const double x = from_bf16(h_rb[(size_t) t * Ddim + j]) * rs[c] * (double) h_hn[j];
                            xn[j] = x;
                            xn16_cpu[j] = to_bf16((float) x);
                        }
                    }
                    std::vector<uint16_t> lo16_cpu((size_t) LR);
                    for (int64_t l = 0; l < LR; ++l) {
                        double acc = 0.0;
                        for (int64_t j = 0; j < Ddim; ++j)
                            acc += from_bf16(xn16_cpu[(size_t) j]) * from_bf16(h_hd[(size_t) l * Ddim + j]);
                        const double x = acc / (double) HC;
                        lo16_cpu[(size_t) l] = to_bf16((float) (x / (1.0 + std::exp(-x))));
                    }
                    for (int64_t d = 0; d < N; ++d) {
                        double m = 0.0;
                        for (int64_t c = 0; c < HC; ++c) {
                            const size_t j = (size_t) c * N + d;
                            double gsum = 0.0;
                            for (int64_t l = 0; l < LR; ++l)
                                gsum += from_bf16(lo16_cpu[(size_t) l]) * from_bf16(h_hu[j * LR + l]);
                            m += xn[j] / (1.0 + std::exp(-gsum));
                        }
                        m /= (double) HC;
                        const double got = ref[(size_t) t * df_ld + kSlot * N + d];
                        max_abs = std::max(max_abs, std::fabs(got - m));
                        max_ref = std::max(max_ref, std::fabs(m));
                    }
                }
                const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
                std::printf("%s/%s CPU ref (nt=%lld): max_abs=%.3e rel=%.3e\n", tag, wtag, (long long) nt, max_abs, rel);
                expect(rel < 5e-4, std::string(tag) + "/" + wtag + " near CPU double reference");
            }

            // Region too small for even 1 row must fail cleanly with error and no CUDA error
            if (wsel == 0 && nt == 4) {
                D::OutputHcTapArgs a = make_base(d_taps_carve);
                a.region = d_region;
                a.region_bytes = 1024;
                std::string serr;
                const bool ok = D::run_output_hc_tap(a, serr);
                expect(!ok && !serr.empty(), std::string(tag) + ": tiny region rejected cleanly");
                expect(cudaStreamSynchronize(st) == cudaSuccess, std::string(tag) + ": no CUDA error after tiny region");
            }

            cudaFree(d_mx);
            cudaFree(d_mbf);
            cudaFree(d_mh);
            cudaFree(d_taps_ref);
            cudaFree(d_taps_carve);
            cudaFree(d_taps_slice);
        }
    }

    cudaFree(d_grs);
    cudaFree(d_lo);
    cudaFree(d_xn16);
    cudaFree(d_lo16);
    cudaFree(d_gated);
    cudaFree(d_region);
    cudaFree(d_rb);
    cudaFree(d_hn);
    cudaFree(d_hd);
    cudaFree(d_hu);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    test_last_layer_tap_slot();

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: GPU checks skipped\n");
        return g_fail ? 1 : 77;
    }

    test_shape(Q::kA3bShape, "a3b");
    test_shape(Q::kFlashShape, "flash");

    if (g_fail == 0) std::printf("PASS prefill_output_hc_tap_test\n");
    return g_fail ? 1 : 0;
}
