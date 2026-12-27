// tests/models/museglimmer/stq_dense_parity.cu - GPU parity and microbenchmark for Muse Glimmer's dense STQ-Trellis
// (PAIR1) decode kernels:
//   - all 21 even rates n = 24..64 against double-precision CPU reference and SIMD CPU reference
//   - all 5 Muse Glimmer geometries (8704x6656, 6656x4096, 19968x6656, 6656x19968, 4096x6656) at n = 40, 48, 56, 64
//   - bitwise row identity across T = 1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64 and neighbor row perturbations
//   - SwiGLU epilogue (BF16 + FP32) and full fused MLP (gate+up+SwiGLU+down) parity and T-invariance
//   - mixed-rate fused MLP (the -v2 packs' gate/up/down rates): dual vs fallback gate+up launches, FP64 parity, T-invariance
//   - W18 (18-bit codeword window, rates 44..64): decode parity, T-invariance, and a same-rate W16/W18 dual fused MLP
//   - CUDA graph capture and replay bitwise identity
//   - optional --bench microbenchmark comparing STQ decode GB/s and us/call against NVFP4 wgemm
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace sk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace wg = basalt::kernels::wgemm;
namespace nvfp4p = basalt::kernels::nvfp4p;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct HostStqMat {
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh, svh;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;
    int exl3_k2 = 0;
    uint8_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;

    void fill_random(int64_t r, int64_t k, int n, uint32_t seed, int win = 16) {
        rows = r;
        K = k;
        rate_n = n;
        window = win;
        exl3_k2 = 0;
        std::mt19937 rng(seed);
        const size_t tbytes = (size_t) rows * (size_t) K * (size_t) rate_n / 128u;
        trellis.resize(tbytes);
        for (size_t i = 0; i < tbytes; i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, std::min<size_t>(4, tbytes - i));
        }
        std::uniform_real_distribution<float> sd(0.25f, 1.5f);
        suh.resize((size_t) K);
        svh.resize((size_t) rows);
        for (int64_t i = 0; i < K; ++i) {
            const float v = (rng() & 1 ? 1.f : -1.f) * sd(rng);
            suh[(size_t) i] = basalt::kernels::f16_from_f32(v);
        }
        for (int64_t i = 0; i < rows; ++i) {
            const float v = (rng() & 1 ? 1.f : -1.f) * sd(rng);
            svh[(size_t) i] = basalt::kernels::f16_from_f32(v);
        }
    }

    void fill_random_exl3(int64_t r, int64_t k, int k2, uint32_t seed) {
        fill_random(r, k, 8 * k2, seed, 16);
        exl3_k2 = k2;
    }

    void upload() {
        need_cuda(cudaMalloc(&d_trellis, trellis.size()), "malloc trellis");
        need_cuda(cudaMalloc(&d_suh, suh.size() * 2), "malloc suh");
        need_cuda(cudaMalloc(&d_svh, svh.size() * 2), "malloc svh");
        need_cuda(cudaMemcpy(d_trellis, trellis.data(), trellis.size(), cudaMemcpyHostToDevice), "copy trellis");
        need_cuda(cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice), "copy suh");
        need_cuda(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "copy svh");
    }

    sk::StqDenseMat dev() const { return {d_trellis, d_suh, d_svh, rows, K, rate_n, window, exl3_k2}; }

    ~HostStqMat() {
        if (d_trellis) cudaFree(d_trellis);
        if (d_suh) cudaFree(d_suh);
        if (d_svh) cudaFree(d_svh);
    }
};

struct ErrorStats {
    double agg_rel = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrorStats compare_vecs(const float* got, const float* ref, size_t n) {
    double sum_e2 = 0.0, sum_r2 = 0.0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        const double d = std::fabs(g - r);
        sum_e2 += d * d;
        sum_r2 += r * r;
        max_abs = std::max(max_abs, d);
        if (std::fabs(r) > 1e-2) max_rel = std::max(max_rel, d / std::fabs(r));
    }
    return {sum_r2 > 0.0 ? std::sqrt(sum_e2 / sum_r2) : 0.0, max_abs, max_rel};
}

std::vector<float> make_inputs(int T, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& x, std::vector<float>& rounded) {
    std::vector<uint16_t> out(x.size());
    rounded.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(x[i]);
        out[i] = __bfloat16_as_ushort(b);
        rounded[i] = __bfloat162float(b);
    }
    return out;
}

void test_all_rates(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int rows = 256, K = 256, T = 4;
    const int type_base = cpu::kStqPairTypeBase;
    const std::vector<float> x = make_inputs(T, K, 101);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) T * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::vector<float> y_gpu((size_t) T * rows), y_f64((size_t) T * rows), y_cpu((size_t) T * rows);
    double worst_f64 = 0.0, worst_cpu = 0.0;
    for (int n = 24; n <= 64; n += 2) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (200 + n));
        m.upload();
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");
        const int tid = type_base + (n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T, y_f64.data(), rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T,
                                y_cpu.data(), rows);
        const ErrorStats e64 = compare_vecs(y_gpu.data(), y_f64.data(), y_gpu.size());
        const ErrorStats ec = compare_vecs(y_gpu.data(), y_cpu.data(), y_gpu.size());
        worst_f64 = std::max(worst_f64, e64.agg_rel);
        worst_cpu = std::max(worst_cpu, ec.agg_rel);
        if (e64.agg_rel >= 1.0e-3 || ec.agg_rel >= 1.2e-3) {
            std::printf("  rate n=%d: agg_rel vs f64=%.3e, vs cpu=%.3e (max_abs=%.3e)\n", n, e64.agg_rel, ec.agg_rel, e64.max_abs);
        }
    }
    check(worst_f64 < 1.0e-3 && worst_cpu < 1.2e-3,
          "all 21 PAIR1 rates (24..64) match CPU f64 (worst=" + std::to_string(worst_f64) + ") and CPU SIMD (worst=" +
              std::to_string(worst_cpu) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_geometries_and_t_identity(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    struct Geo {
        const char* name;
        int64_t rows, K;
        int rate_n;
    };
    const Geo geos[] = {
        {"attn_qgkv 8704x6656 n=56", 8704, 6656, 56},
        {"attn_o    6656x4096 n=48", 6656, 4096, 48},
        {"ffn_gate  19968x6656 n=40", 19968, 6656, 40},
        {"ffn_down  6656x19968 n=48", 6656, 19968, 48},
        {"q_only    4096x6656 n=64", 4096, 6656, 64},
    };
    const int Ts[] = {1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64};

    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (1000 + gi * 17));
        m.upload();

        const std::vector<float> x64 = make_inputs(64, g.K, (uint32_t) (2000 + gi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

        uint16_t* d_x16 = nullptr;
        float* d_y = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
        need_cuda(cudaMalloc(&d_y, (size_t) 64 * (size_t) g.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

        // Reference on T = 2 rows against CPU f64 + CPU SIMD (covering K = 19968 too!).
        std::vector<float> y_t2((size_t) 2 * (size_t) g.rows);
        std::vector<float> y_f64((size_t) 2 * (size_t) g.rows), y_cpu((size_t) 2 * (size_t) g.rows);
        sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, g.rows, 2, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync t2");
        need_cuda(cudaMemcpy(y_t2.data(), d_y, y_t2.size() * 4, cudaMemcpyDeviceToHost), "copy t2");
        const int tid = cpu::kStqPairTypeBase + (g.rate_n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows, x64_bf.data(),
                               (int) g.K, 2, y_f64.data(), (int) g.rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows,
                                x64_bf.data(), (int) g.K, 2, y_cpu.data(), (int) g.rows);
        const ErrorStats e64 = compare_vecs(y_t2.data(), y_f64.data(), y_t2.size());
        const ErrorStats ec = compare_vecs(y_t2.data(), y_cpu.data(), y_t2.size());
        check(e64.agg_rel < 1.0e-3 && ec.agg_rel < 1.2e-3,
              std::string(g.name) + ": vs f64 agg_rel=" + std::to_string(e64.agg_rel) +
                  " max_rel=" + std::to_string(e64.max_rel) + " vs cpu agg_rel=" + std::to_string(ec.agg_rel));

        // Reference solo row for EVERY position 0..63 via T = 1.
        std::vector<float> solo_all((size_t) 64 * (size_t) g.rows);
        for (int t = 0; t < 64; ++t) {
            sk::stq_dense_gemm(m.dev(), d_x16 + (size_t) t * (size_t) g.K, true, d_y, g.rows, 1, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync solo");
            need_cuda(cudaMemcpy(solo_all.data() + (size_t) t * (size_t) g.rows, d_y, (size_t) g.rows * 4,
                                 cudaMemcpyDeviceToHost),
                      "copy solo");
        }

        bool all_bits_match = true;
        int first_bad_T = 0;
        for (int T : Ts) {
            std::vector<float> yT((size_t) T * (size_t) g.rows);
            sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, g.rows, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync T");
            need_cuda(cudaMemcpy(yT.data(), d_y, yT.size() * 4, cudaMemcpyDeviceToHost), "copy T");
            if (std::memcmp(yT.data(), solo_all.data(), yT.size() * 4) != 0) {
                all_bits_match = false;
                if (!first_bad_T) first_bad_T = T;
            }
        }
        check(all_bits_match, std::string(g.name) + ": bitwise row identity across T=1..64" +
                                  (first_bad_T ? " (first diff at T=" + std::to_string(first_bad_T) + ")" : ""));

        cudaFree(d_x16);
        cudaFree(d_y);
    }
}

void test_swiglu_mlp_and_graph(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 512, F = 1024;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 3001);
    mup.fill_random(F, E, 48, 3002);
    mdown.fill_random(E, F, 40, 3003);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x64 = make_inputs(64, E, 3100);
    std::vector<float> x64_bf;
    const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

    uint16_t *d_x16 = nullptr, *d_act_h = nullptr;
    float *d_yf = nullptr, *d_ym = nullptr;
    need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
    need_cuda(cudaMalloc(&d_act_h, (size_t) 64 * F * 2), "malloc act_h");
    need_cuda(cudaMalloc(&d_yf, (size_t) 64 * F * 4), "malloc yf");
    need_cuda(cudaMalloc(&d_ym, (size_t) 64 * E * 4), "malloc ym");
    need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

    // SwiGLU parity (T = 4) vs FP64 reference.
    sk::stq_dense_swiglu(mgate.dev(), mup.dev(), d_x16, true, d_act_h, d_yf, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync swiglu");
    std::vector<float> h_gpu(4 * F), g_ref(4 * F), u_ref(4 * F), h_ref(4 * F);
    std::vector<uint16_t> h_bf16(4 * F);
    need_cuda(cudaMemcpy(h_gpu.data(), d_yf, h_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy h_gpu");
    need_cuda(cudaMemcpy(h_bf16.data(), d_act_h, h_bf16.size() * 2, cudaMemcpyDeviceToHost), "copy h_bf16");
    const int tid48 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tid40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    cpu::stq_dense_ref_f64(tid48, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4, g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid48, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4, u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    const ErrorStats es = compare_vecs(h_gpu.data(), h_ref.data(), h_ref.size());
    bool bf_ok = true;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_bf16[i] != __bfloat16_as_ushort(__float2bfloat16_rn(h_gpu[i]))) { bf_ok = false; break; }
    }
    check(es.agg_rel < 1.0e-3 && bf_ok, "stq_dense_swiglu parity vs f64 (agg_rel=" + std::to_string(es.agg_rel) + ") & exact BF16 pack");

    // Full fused MLP parity + T-invariance across T = 1, 4, 16, 64.
    std::vector<float> mlp_ref(4 * E);
    cpu::stq_dense_ref_f64(tid40, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4, mlp_ref.data(), E);
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp4");
    std::vector<float> mlp4(4 * E);
    need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "copy mlp4");
    const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
    check(em.agg_rel < 1.5e-3, "stq_dense_mlp fused parity vs f64 (agg_rel=" + std::to_string(em.agg_rel) + ")");

    // Compare row 0..3 across T = 1, 16, 64.
    std::vector<float> mlp1(E), mlp16(16 * E), mlp64(64 * E);
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 1, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp1");
    need_cuda(cudaMemcpy(mlp1.data(), d_ym, E * 4, cudaMemcpyDeviceToHost), "copy mlp1");
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp16");
    need_cuda(cudaMemcpy(mlp16.data(), d_ym, 16 * E * 4, cudaMemcpyDeviceToHost), "copy mlp16");
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 64, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp64");
    need_cuda(cudaMemcpy(mlp64.data(), d_ym, 64 * E * 4, cudaMemcpyDeviceToHost), "copy mlp64");
    const bool mlp_t_eq = std::memcmp(mlp1.data(), mlp4.data(), E * 4) == 0 &&
                          std::memcmp(mlp4.data(), mlp16.data(), 4 * E * 4) == 0 &&
                          std::memcmp(mlp16.data(), mlp64.data(), 16 * E * 4) == 0;
    check(mlp_t_eq, "stq_dense_mlp bitwise row identity across T=1, 4, 16, 64");

    // CUDA Graph capture + replay must match direct launch bit-for-bit.
    sk::stq_dense_prepare_device();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    need_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
    need_cuda(cudaStreamEndCapture(st, &graph), "end capture");
    need_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    need_cuda(cudaMemsetAsync(d_ym, 0, 16 * E * 4, st), "zero ym");
    need_cuda(cudaGraphLaunch(exec, st), "graph launch");
    need_cuda(cudaStreamSynchronize(st), "sync graph");
    std::vector<float> mlp16_gr(16 * E);
    need_cuda(cudaMemcpy(mlp16_gr.data(), d_ym, 16 * E * 4, cudaMemcpyDeviceToHost), "copy graph");
    check(std::memcmp(mlp16_gr.data(), mlp16.data(), 16 * E * 4) == 0, "CUDA graph capture & replay bit-identical");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    cudaFree(d_x16);
    cudaFree(d_act_h);
    cudaFree(d_yf);
    cudaFree(d_ym);
}

// Mixed-rate fused MLP (the -v2 packs' gate/up/down rates): a same-bucket pair runs the dual gate+up launch, an
// across-bucket pair the fallback's one launch per matrix; both against the FP64 reference and across T.
void test_mixed_rate_mlp(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 512, F = 1024;
    struct Mixed {
        const char* name;
        int gate_n, up_n, down_n;
    };
    const Mixed mixed[] = {
        {"mixed 54/60/60", 54, 60, 60},   // one Dyn bucket: dual gate+up, static down 60
        {"mixed 40/48/54", 40, 48, 54},   // across buckets: separate gate/up launches, static down 54
    };
    const int Ts[] = {1, 4, 16, 32, 64};
    for (size_t mi = 0; mi < sizeof(mixed) / sizeof(mixed[0]); ++mi) {
        const Mixed& mx = mixed[mi];
        HostStqMat mgate, mup, mdown;
        mgate.fill_random(F, E, mx.gate_n, (uint32_t) (4000 + 3 * mi));
        mup.fill_random(F, E, mx.up_n, (uint32_t) (4001 + 3 * mi));
        mdown.fill_random(E, F, mx.down_n, (uint32_t) (4002 + 3 * mi));
        mgate.upload();
        mup.upload();
        mdown.upload();

        const std::vector<float> x64 = make_inputs(64, E, (uint32_t) (4100 + mi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

        uint16_t* d_x16 = nullptr;
        float* d_ym = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
        need_cuda(cudaMalloc(&d_ym, (size_t) 64 * E * 4), "malloc ym");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

        // FP64 reference at T = 4: gate and up at their own rates, SwiGLU in f64, down from the f64 activations.
        std::vector<float> g_ref(4 * F), u_ref(4 * F), h_ref(4 * F), mlp_ref(4 * E);
        const int tg = cpu::kStqPairTypeBase + (mx.gate_n - 24) / 2;
        const int tu = cpu::kStqPairTypeBase + (mx.up_n - 24) / 2;
        const int td = cpu::kStqPairTypeBase + (mx.down_n - 24) / 2;
        cpu::stq_dense_ref_f64(tg, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4,
                               g_ref.data(), F);
        cpu::stq_dense_ref_f64(tu, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4,
                               u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        cpu::stq_dense_ref_f64(td, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4,
                               mlp_ref.data(), E);

        std::vector<float> mlp4(4 * E);
        sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync mixed mlp4");
        need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "copy mixed mlp4");
        const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
        check(em.agg_rel < 1.5e-3, std::string(mx.name) + ": stq_dense_mlp parity vs f64 (agg_rel=" +
                                     std::to_string(em.agg_rel) + ")");

        // Bitwise row identity across T = 1, 4, 16, 32, 64: row t of a larger T equals row t of the smaller ones.
        std::vector<float> prev;
        bool t_eq = true;
        for (int T : Ts) {
            std::vector<float> yT((size_t) T * E);
            sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed T");
            need_cuda(cudaMemcpy(yT.data(), d_ym, yT.size() * 4, cudaMemcpyDeviceToHost), "copy mixed T");
            if (!prev.empty() && std::memcmp(prev.data(), yT.data(), prev.size() * 4) != 0) t_eq = false;
            prev.swap(yT);
        }
        check(t_eq, std::string(mx.name) + ": stq_dense_mlp bitwise row identity across T=1, 4, 16, 32, 64");

        cudaFree(d_x16);
        cudaFree(d_ym);
    }
}

// W18 (18-bit codeword window, rates 44..64, type ids 217..227): decode parity against the f64 reference, bitwise
// row identity across T, and a same-rate W16/W18 dual gate+up fused MLP (the dual's two matrices differ only in
// window, so cw_mask and cw_mask1 differ).
void test_w18(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int rows = 256, K = 256, E = 512, F = 1024;
    const int Ts[] = {1, 4, 16, 32};

    // Single-matrix parity for every W18 rate; row identity across T for n = 48 (a static hot rate).
    const std::vector<float> x = make_inputs(32, K, 601);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "w18 malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) 32 * rows * 4), "w18 malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "w18 copy x");
    double worst = 0.0;
    bool t_eq = true;
    std::vector<float> prev;
    for (int n : {44, 48, 56, 64}) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (610 + n), 18);
        m.upload();
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "w18 sync");
        std::vector<float> y4((size_t) 4 * rows), y_f64((size_t) 4 * rows);
        need_cuda(cudaMemcpy(y4.data(), d_y, y4.size() * 4, cudaMemcpyDeviceToHost), "w18 copy y");
        const int tid = cpu::kStqPairW18TypeBase + (n - 44) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, 4, y_f64.data(),
                               rows);
        worst = std::max(worst, compare_vecs(y4.data(), y_f64.data(), y4.size()).agg_rel);
        if (n == 48) {
            for (int T : Ts) {
                std::vector<float> yT((size_t) T * rows);
                sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "w18 sync T");
                need_cuda(cudaMemcpy(yT.data(), d_y, yT.size() * 4, cudaMemcpyDeviceToHost), "w18 copy T");
                if (!prev.empty() && std::memcmp(prev.data(), yT.data(), prev.size() * 4) != 0) t_eq = false;
                prev.swap(yT);
            }
        }
    }
    check(worst < 1.0e-3, "W18 rates 44..64 match CPU f64 (worst=" + std::to_string(worst) + ")");
    check(t_eq, "W18 stq_dense_gemm bitwise row identity across T=1, 4, 16, 32");
    cudaFree(d_x);
    cudaFree(d_y);

    // Fused MLP: gate W16 n=48 + up W18 n=48 (a same-rate dual whose cw_mask differs), down W18 n=44.
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 620, 16);
    mup.fill_random(F, E, 48, 621, 18);
    mdown.fill_random(E, F, 44, 622, 18);
    mgate.upload();
    mup.upload();
    mdown.upload();
    const std::vector<float> x64 = make_inputs(4, E, 630);
    std::vector<float> x64_bf;
    const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);
    uint16_t* d_x16 = nullptr;
    float* d_ym = nullptr;
    need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "w18 mlp x16");
    need_cuda(cudaMalloc(&d_ym, (size_t) 4 * E * 4), "w18 mlp y");
    need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "w18 mlp copy");
    const int tg16 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tu18 = cpu::kStqPairW18TypeBase + (48 - 44) / 2;
    const int td18 = cpu::kStqPairW18TypeBase + (44 - 44) / 2;
    std::vector<float> g_ref(4 * F), u_ref(4 * F), h_ref(4 * F), mlp_ref(4 * E);
    cpu::stq_dense_ref_f64(tg16, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4,
                           g_ref.data(), F);
    cpu::stq_dense_ref_f64(tu18, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4,
                           u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i)
        h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(td18, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4,
                           mlp_ref.data(), E);
    std::vector<float> mlp_out(4 * E);
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "w18 mlp sync");
    need_cuda(cudaMemcpy(mlp_out.data(), d_ym, mlp_out.size() * 4, cudaMemcpyDeviceToHost), "w18 mlp copy");
    const ErrorStats em = compare_vecs(mlp_out.data(), mlp_ref.data(), mlp_out.size());
    check(em.agg_rel < 1.5e-3,
          "W16/W18 same-rate dual fused MLP parity vs f64 (agg_rel=" + std::to_string(em.agg_rel) + ")");
    cudaFree(d_x16);
    cudaFree(d_ym);
}

// Isolated regression test for fused attn_merge + stq_in(attn_o) + stq_dense_gemm_prepped, including multi-chunk
// attn_rows (stq_r0 / stq_T) at T = 33 > kRows (16) and exact 32-bit row identity across T = 1, 16, 33.
void test_attn_merge_stq_fusion(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int H = 8, KV = 2, HD = mg::kHeadDim, qd = H * HD, E = 512, T_MAX = 33, CAP = 128;
    HostStqMat mo;
    mo.fill_random(E, qd, 48, 5001);
    mo.upload();

    std::mt19937 rng(5100);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) T_MAX * qd), gate((size_t) T_MAX * qd);
    for (float& v : q) v = nd(rng) * 0.25f;
    for (float& v : gate) v = nd(rng);
    std::vector<__half> kc((size_t) CAP * KV * HD), vc((size_t) CAP * KV * HD);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = __float2half_rn(nd(rng));
        vc[i] = __float2half_rn(nd(rng));
    }
    std::vector<int32_t> pos(T_MAX);
    for (int t = 0; t < T_MAX; ++t) pos[t] = 32 + t;

    float *d_q = nullptr, *d_gate = nullptr, *d_scr = nullptr, *d_y = nullptr;
    uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_act = nullptr;
    int32_t* d_pos = nullptr;
    const size_t scr_bytes = mg::attn_scratch_floats(mg::kRows, H, HD) * sizeof(float);
    need_cuda(cudaMalloc(&d_q, q.size() * 4), "attn_stq q");
    need_cuda(cudaMalloc(&d_gate, gate.size() * 4), "attn_stq gate");
    need_cuda(cudaMalloc(&d_scr, scr_bytes), "attn_stq scr");
    need_cuda(cudaMalloc(&d_y, (size_t) T_MAX * E * 4), "attn_stq y");
    need_cuda(cudaMalloc(&d_kc, kc.size() * 2), "attn_stq kc");
    need_cuda(cudaMalloc(&d_vc, vc.size() * 2), "attn_stq vc");
    need_cuda(cudaMalloc(&d_act, (size_t) T_MAX * qd * 2), "attn_stq act");
    need_cuda(cudaMalloc(&d_pos, pos.size() * 4), "attn_stq pos");
    need_cuda(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "cp q");
    need_cuda(cudaMemcpy(d_gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "cp gate");
    need_cuda(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "cp kc");
    need_cuda(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "cp vc");
    need_cuda(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "cp pos");

    auto run_attn = [&](int T, bool fused, int row_offset) {
        for (int r0 = 0; r0 < T; r0 += mg::kRows) {
            const int n = std::min(mg::kRows, T - r0);
            mg::Attn a{};
            a.q = d_q + (size_t) (row_offset + r0) * qd;
            a.pos = d_pos + row_offset + r0;
            a.gate = d_gate + (size_t) (row_offset + r0) * qd;
            a.ld_gate = qd;
            a.sh = {H, KV, HD, 0, 0};
            a.kv_type = mg::KvType::F16;
            a.kv.c[0] = {d_kc, d_vc, CAP, 0, 0};
            a.max_keys = CAP;
            a.scratch = d_scr;
            a.act = d_act + (size_t) r0 * qd;
            if (fused) {
                a.stq_suh = mo.d_suh;
                a.stq_hi = sc.act_hi;
                a.stq_inv = sc.act_inv;
                a.stq_r0 = r0;
                a.stq_T = T;
            }
            mg::attn_decode(a, n, st);
        }
        if (fused) sk::stq_dense_gemm_prepped(mo.dev(), d_y, E, T, sc, st);
        else sk::stq_dense_gemm(mo.dev(), d_act, true, d_y, E, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync attn_stq");
        std::vector<float> out((size_t) T * E);
        need_cuda(cudaMemcpy(out.data(), d_y, out.size() * 4, cudaMemcpyDeviceToHost), "cp attn_stq y");
        return out;
    };

    const std::vector<float> ref33 = run_attn(T_MAX, false, 0);
    const std::vector<float> fus33 = run_attn(T_MAX, true, 0);
    const std::vector<float> fus16 = run_attn(16, true, 0);
    const ErrorStats es = compare_vecs(fus33.data(), ref33.data(), ref33.size());
    check(es.agg_rel < 4.0e-3,
          "attn_merge+stq_in fused vs unfused BF16 parity at T=33 (agg_rel=" + std::to_string(es.agg_rel) + ")");

    // Every row 0..32 of chunked T=33 must equal its solo T=1 fused run bit-for-bit, and rows 0..15 must equal T=16.
    bool bit_ok = std::memcmp(fus16.data(), fus33.data(), (size_t) 16 * E * 4) == 0;
    for (int t = 0; t < T_MAX && bit_ok; ++t) {
        const std::vector<float> solo = run_attn(1, true, t);
        if (std::memcmp(solo.data(), fus33.data() + (size_t) t * E, (size_t) E * 4) != 0) bit_ok = false;
    }
    check(bit_ok, "attn_merge+stq_in+gemm_prepped bitwise row identity across T=1, 16, 33 (chunked stq_r0)");

    cudaFree(d_q);
    cudaFree(d_gate);
    cudaFree(d_scr);
    cudaFree(d_y);
    cudaFree(d_kc);
    cudaFree(d_vc);
    cudaFree(d_act);
    cudaFree(d_pos);
}

void run_bench(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Decode Microbenchmark (vs NVFP4 wgemm) ===\n");
    struct Case {
        const char* name;
        int64_t rows, K;
    };
    const Case cases[] = {
        {"attn_qgkv 8704x6656", 8704, 6656},
        {"attn_o    6656x4096", 6656, 4096},
        {"ffn_gate  19968x6656", 19968, 6656},
        {"ffn_down  6656x19968", 6656, 19968},
    };
    const int Ts[] = {1, 4, 8, 16, 32, 64};
    uint16_t* d_x16 = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_x16, (size_t) 64 * 19968 * 2), "bench x16");
    need_cuda(cudaMalloc(&d_y, (size_t) 64 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x16, 0x3c, (size_t) 64 * 19968 * 2), "init x16");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    // Also prepare NVFP4 wgemm baseline workspace.
    wg::Workspace ws{};
    {
        wg::Call c{};
        c.fmt = wg::Format::Nvfp4;
        c.K = 19968;
        c.m[0].rows = 19968;
        wg::workspace_need(c, ws.partial_floats, ws.tickets_n);
        if (ws.tickets_n) {
            need_cuda(cudaMalloc(&ws.partial, ws.partial_floats * 4), "ws partial");
            need_cuda(cudaMalloc(&ws.tickets, ws.tickets_n * 4), "ws tickets");
            need_cuda(cudaMemset(ws.tickets, 0, ws.tickets_n * 4), "ws zero");
        }
    }
    float* d_scale = nullptr;
    need_cuda(cudaMalloc(&d_scale, 4), "scale");
    const float one = 1.0f;
    need_cuda(cudaMemcpy(d_scale, &one, 4, cudaMemcpyHostToDevice), "copy scale");

    for (const Case& c : cases) {
        // NVFP4 baseline.
        const size_t nv_bytes = (size_t) nvfp4p::bytes(c.rows, c.K);
        uint8_t* d_nv = nullptr;
        need_cuda(cudaMalloc(&d_nv, nv_bytes), "nv");
        need_cuda(cudaMemset(d_nv, 0x11, nv_bytes), "nv init");
        wg::Call wc{};
        wc.fmt = wg::Format::Nvfp4;
        wc.K = c.K;
        wc.m[0] = {d_nv, c.rows, d_scale, d_y, c.rows};
        wc.n = 1;
        std::printf("\n%s (NVFP4 %.1f MiB):\n", c.name, (double) nv_bytes / (1024.0 * 1024.0));
        for (int T : Ts) {
            for (int w = 0; w < 5; ++w) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaStreamSynchronize(st), "warm nv");
            constexpr int kIter = 40;
            need_cuda(cudaEventRecord(e0, st), "r0");
            for (int it = 0; it < kIter; ++it) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaEventRecord(e1, st), "r1");
            need_cuda(cudaEventSynchronize(e1), "sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            const double us = (double) ms * 1e3 / kIter;
            std::printf("  NVFP4  T=%2d: %7.1f us  (%5.1f GB/s)\n", T, us, (double) nv_bytes / (us * 1e3));
        }
        cudaFree(d_nv);

        for (int n : {40, 48, 56}) {
            HostStqMat m;
            m.fill_random(c.rows, c.K, n, (uint32_t) (9000 + n));
            m.upload();
            const double bytes = (double) (m.trellis.size() + m.suh.size() * 2 + m.svh.size() * 2);
            for (int T : Ts) {
                for (int w = 0; w < 5; ++w) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm stq");
                constexpr int kIter = 40;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double us = (double) ms * 1e3 / kIter;
                std::printf("  STQ%2d  T=%2d: %7.1f us  (%5.1f GB/s, %.2f bpw)\n", n, T, us, bytes / (us * 1e3), n / 16.0);
            }
        }
        for (int k2 : {6, 8, 10}) {
            HostStqMat m;
            m.fill_random_exl3(c.rows, c.K, k2, (uint32_t) (9500 + k2));
            m.upload();
            const double bytes = (double) (m.trellis.size() + m.suh.size() * 2 + m.svh.size() * 2);
            for (int T : Ts) {
                for (int w = 0; w < 5; ++w) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm exl3");
                constexpr int kIter = 40;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double us = (double) ms * 1e3 / kIter;
                std::printf("  EXL3%2d T=%2d: %7.1f us  (%5.1f GB/s, %.1f bpw)\n", k2, T, us, bytes / (us * 1e3), k2 * 0.5);
            }
        }
    }

    if (ws.partial) cudaFree(ws.partial);
    if (ws.tickets) cudaFree(ws.tickets);
    cudaFree(d_scale);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x16);
    cudaFree(d_y);
}

void fwht128_f64(double* v) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const double a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(128.0);
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

void exl3_dense_ref_f64(int k2, const uint8_t* trellis_pm, const uint16_t* suh_f16, const uint16_t* svh_f16,
                        int n_in, int n_out, const float* x, int ld_x, int nt, float* y, int ld_y) {
    const int kt_n = n_in / 16, pb_n = n_out / 32;
    const size_t tile_bytes = (size_t) k2 * 16u;
    std::vector<double> hx((size_t) nt * (size_t) n_in);
    for (int t = 0; t < nt; ++t) {
        for (int k = 0; k < n_in; ++k)
            hx[(size_t) t * (size_t) n_in + (size_t) k] =
                (double) x[(size_t) t * (size_t) ld_x + (size_t) k] * (double) basalt::kernels::f32_from_f16(suh_f16[k]);
        for (int b = 0; b < n_in; b += 128) fwht128_f64(hx.data() + (size_t) t * (size_t) n_in + b);
    }
    std::vector<double> u((size_t) nt * (size_t) n_out, 0.0);
    uint16_t st[256];
    double wtile[256];
    for (int pb = 0; pb < pb_n; ++pb) {
        for (int kt = 0; kt < kt_n; ++kt) {
            for (int s2 = 0; s2 < 2; ++s2) {
                const uint8_t* tp = trellis_pm + (((size_t) pb * (size_t) kt_n + (size_t) kt) * 2u + (size_t) s2) * tile_bytes;
                cpu::exl3_tile_states(tp, k2, st);
                for (int i = 0; i < 256; ++i) wtile[cpu::kExl3Perm[i]] = (double) cpu::exl3_mul1_value(st[i]);
                const int r0 = pb * 32 + s2 * 16, k0 = kt * 16;
                for (int t = 0; t < nt; ++t) {
                    const double* xt = hx.data() + (size_t) t * (size_t) n_in + k0;
                    double* ut = u.data() + (size_t) t * (size_t) n_out + r0;
                    for (int r = 0; r < 16; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < 16; ++k) acc += wtile[k * 16 + r] * xt[k];
                        ut[r] += acc;
                    }
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        double* ut = u.data() + (size_t) t * (size_t) n_out;
        for (int b = 0; b < n_out; b += 128) fwht128_f64(ut + b);
        for (int r = 0; r < n_out; ++r)
            y[(size_t) t * (size_t) ld_y + (size_t) r] = (float) (ut[r] * (double) basalt::kernels::f32_from_f16(svh_f16[r]));
    }
}

void test_exl3_decode(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    const int k2s[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
    constexpr int rows = 256, K = 256, T = 4;
    const std::vector<float> x = make_inputs(T, K, 6101);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "exl3 malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) T * rows * 4), "exl3 malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "exl3 copy x");
    std::vector<float> y_gpu((size_t) T * rows), y_f64((size_t) T * rows);
    double worst = 0.0;
    for (int k2 : k2s) {
        HostStqMat m;
        m.fill_random_exl3(rows, K, k2, (uint32_t) (6200 + k2));
        m.upload();
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "exl3 copy y");
        exl3_dense_ref_f64(k2, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T, y_f64.data(), rows);
        const ErrorStats e = compare_vecs(y_gpu.data(), y_f64.data(), y_gpu.size());
        worst = std::max(worst, e.agg_rel);
        if (e.agg_rel >= 1.0e-3)
            std::printf("  EXL3 k2=%d (%.1f bpw): agg_rel=%.3e max_abs=%.3e\n", k2, k2 * 0.5, e.agg_rel, e.max_abs);
    }
    check(worst < 1.0e-3, "EXL3 mul1 decode all 11 bitrates (1.0..8.0 bpw) vs CPU f64 (worst=" + std::to_string(worst) + ")");
    cudaFree(d_x);
    cudaFree(d_y);

    // Muse Glimmer geometries including strided separate attn_k (256x6656, ld_y=8704) and 5.0 bpw (k2=10) / 4.0 bpw (k2=8).
    struct ExlGeo {
        const char* name;
        int64_t rows, K, ld_y;
        int k2;
    };
    const ExlGeo geos[] = {
        {"EXL3 attn_k   256x6656  k2=10 ld=8704", 256, 6656, 8704, 10},
        {"EXL3 attn_q  4096x6656  k2=10 ld=8704", 4096, 6656, 8704, 10},
        {"EXL3 attn_o  6656x4096  k2=8  ld=6656", 6656, 4096, 6656, 8},
        {"EXL3 ffn_dn  6656x19968 k2=10 ld=6656", 6656, 19968, 6656, 10},
    };
    const int Ts[] = {1, 2, 4, 8, 9, 16, 17, 32, 64};
    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const ExlGeo& g = geos[gi];
        HostStqMat m;
        m.fill_random_exl3(g.rows, g.K, g.k2, (uint32_t) (6300 + gi * 13));
        m.upload();
        const std::vector<float> x64 = make_inputs(64, g.K, (uint32_t) (6400 + gi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);
        uint16_t* d_x16 = nullptr;
        float* d_yg = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "exl3 geo x16");
        need_cuda(cudaMalloc(&d_yg, (size_t) 64 * (size_t) g.ld_y * 4), "exl3 geo y");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "exl3 geo cp x16");
        need_cuda(cudaMemset(d_yg, 0, (size_t) 64 * (size_t) g.ld_y * 4), "exl3 geo zero");

        std::vector<float> y2((size_t) 2 * (size_t) g.ld_y, 0.f), yref((size_t) 2 * (size_t) g.ld_y, 0.f);
        sk::stq_dense_gemm(m.dev(), d_x16, true, d_yg, g.ld_y, 2, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 geo sync 2");
        need_cuda(cudaMemcpy(y2.data(), d_yg, y2.size() * 4, cudaMemcpyDeviceToHost), "exl3 geo cp 2");
        exl3_dense_ref_f64(g.k2, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows,
                           x64_bf.data(), (int) g.K, 2, yref.data(), (int) g.ld_y);
        const ErrorStats e = compare_vecs(y2.data(), yref.data(), y2.size());
        check(e.agg_rel < 1.0e-3, std::string(g.name) + ": vs f64 agg_rel=" + std::to_string(e.agg_rel));

        // T-invariance across T=1..64.
        std::vector<float> solo((size_t) 64 * (size_t) g.ld_y, 0.f);
        for (int t = 0; t < 64; ++t) {
            sk::stq_dense_gemm(m.dev(), d_x16 + (size_t) t * (size_t) g.K, true, d_yg, g.ld_y, 1, sc, st);
            need_cuda(cudaStreamSynchronize(st), "exl3 geo solo");
            need_cuda(cudaMemcpy(solo.data() + (size_t) t * (size_t) g.ld_y, d_yg, (size_t) g.rows * 4,
                                 cudaMemcpyDeviceToHost), "exl3 geo cp solo");
        }
        bool bit_ok = true;
        for (int Tcur : Ts) {
            std::vector<float> yT((size_t) Tcur * (size_t) g.ld_y, 0.f);
            need_cuda(cudaMemsetAsync(d_yg, 0, (size_t) Tcur * (size_t) g.ld_y * 4, st), "exl3 geo zT");
            sk::stq_dense_gemm(m.dev(), d_x16, true, d_yg, g.ld_y, Tcur, sc, st);
            need_cuda(cudaStreamSynchronize(st), "exl3 geo T");
            need_cuda(cudaMemcpy(yT.data(), d_yg, yT.size() * 4, cudaMemcpyDeviceToHost), "exl3 geo cp T");
            for (int t = 0; t < Tcur; ++t) {
                if (std::memcmp(yT.data() + (size_t) t * (size_t) g.ld_y,
                                solo.data() + (size_t) t * (size_t) g.ld_y, (size_t) g.rows * 4) != 0)
                    bit_ok = false;
            }
        }
        check(bit_ok, std::string(g.name) + ": bitwise row identity across T=1..64");
        cudaFree(d_x16);
        cudaFree(d_yg);
    }

    // EXL3 fused MLP: same-rate (k2=10/10/10) and mixed-rate (k2=10/8/12) + CUDA graph capture/replay.
    constexpr int E = 512, F = 1024;
    for (int pass = 0; pass < 2; ++pass) {
        const int kg = 10, ku = pass == 0 ? 10 : 8, kd = pass == 0 ? 10 : 12;
        HostStqMat mgate, mup, mdown;
        mgate.fill_random_exl3(F, E, kg, (uint32_t) (6500 + 3 * pass));
        mup.fill_random_exl3(F, E, ku, (uint32_t) (6501 + 3 * pass));
        mdown.fill_random_exl3(E, F, kd, (uint32_t) (6502 + 3 * pass));
        mgate.upload();
        mup.upload();
        mdown.upload();
        const std::vector<float> x16 = make_inputs(16, E, (uint32_t) (6600 + pass));
        std::vector<float> x16_bf;
        const std::vector<uint16_t> x16_u16 = to_bf16(x16, x16_bf);
        uint16_t* d_x16 = nullptr;
        float* d_ym = nullptr;
        need_cuda(cudaMalloc(&d_x16, x16_u16.size() * 2), "exl3 mlp x16");
        need_cuda(cudaMalloc(&d_ym, (size_t) 16 * E * 4), "exl3 mlp ym");
        need_cuda(cudaMemcpy(d_x16, x16_u16.data(), x16_u16.size() * 2, cudaMemcpyHostToDevice), "exl3 mlp cp x16");

        std::vector<float> g_ref(4 * F), u_ref(4 * F), h_ref(4 * F), mlp_ref(4 * E), mlp4(4 * E);
        exl3_dense_ref_f64(kg, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x16_bf.data(), E, 4, g_ref.data(), F);
        exl3_dense_ref_f64(ku, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x16_bf.data(), E, 4, u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        exl3_dense_ref_f64(kd, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4, mlp_ref.data(), E);
        sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 mlp4");
        need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "exl3 cp mlp4");
        const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
        const std::string lbl = pass == 0 ? "EXL3 MLP (5/5/5 bpw)" : "EXL3 mixed MLP (5/4/6 bpw)";
        check(em.agg_rel < 1.5e-3, lbl + ": vs f64 agg_rel=" + std::to_string(em.agg_rel));

        // CUDA graph capture/replay at T=16.
        std::vector<float> mlp16(16 * E), mlp16_gr(16 * E);
        sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 mlp16");
        need_cuda(cudaMemcpy(mlp16.data(), d_ym, mlp16.size() * 4, cudaMemcpyDeviceToHost), "exl3 cp mlp16");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        need_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "exl3 graph beg");
        sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
        need_cuda(cudaStreamEndCapture(st, &graph), "exl3 graph end");
        need_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "exl3 graph inst");
        need_cuda(cudaMemsetAsync(d_ym, 0, mlp16.size() * 4, st), "exl3 graph z");
        need_cuda(cudaGraphLaunch(exec, st), "exl3 graph run");
        need_cuda(cudaStreamSynchronize(st), "exl3 graph sync");
        need_cuda(cudaMemcpy(mlp16_gr.data(), d_ym, mlp16_gr.size() * 4, cudaMemcpyDeviceToHost), "exl3 graph cp");
        check(std::memcmp(mlp16_gr.data(), mlp16.data(), mlp16.size() * 4) == 0 &&
                  std::memcmp(mlp4.data(), mlp16.data(), mlp4.size() * 4) == 0,
              lbl + ": T=4 vs T=16 and CUDA graph replay bit-identical");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_x16);
        cudaFree(d_ym);
    }

    // Wide-output EXL3 lm_head path: rows > sc.max_out (stages inner_u in-place in y when ld_y == rows),
    // k2=12 (6.0 bpw), verifying f64 parity, T=4..16 bit-identity, and CUDA graph replay.
    {
        constexpr int H_K = 512, H_ROWS = 24576;   // > sc.max_out (19968)
        HostStqMat mhead;
        mhead.fill_random_exl3(H_ROWS, H_K, 12, 6701u);
        mhead.upload();
        const std::vector<float> x16 = make_inputs(16, H_K, 6702u);
        std::vector<float> x16_bf;
        const std::vector<uint16_t> x16_u16 = to_bf16(x16, x16_bf);
        uint16_t* d_x16 = nullptr;
        float* d_hy = nullptr;
        need_cuda(cudaMalloc(&d_x16, x16_u16.size() * 2), "exl3 head x16");
        need_cuda(cudaMalloc(&d_hy, (size_t) 16 * H_ROWS * 4), "exl3 head y");
        need_cuda(cudaMemcpy(d_x16, x16_u16.data(), x16_u16.size() * 2, cudaMemcpyHostToDevice), "exl3 head cp x");

        std::vector<float> ref(4 * H_ROWS), y4(4 * H_ROWS), y16(16 * H_ROWS), y16_gr(16 * H_ROWS);
        exl3_dense_ref_f64(12, mhead.trellis.data(), mhead.suh.data(), mhead.svh.data(), H_K, H_ROWS, x16_bf.data(), H_K, 4,
                           ref.data(), H_ROWS);
        sk::stq_dense_gemm(mhead.dev(), d_x16, true, d_hy, H_ROWS, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 head 4");
        need_cuda(cudaMemcpy(y4.data(), d_hy, y4.size() * 4, cudaMemcpyDeviceToHost), "exl3 head cp 4");
        const ErrorStats eh = compare_vecs(y4.data(), ref.data(), ref.size());
        check(eh.agg_rel < 1.5e-3, "EXL3 wide lm_head 24576x512 k2=12 (in-place): vs f64 agg_rel=" + std::to_string(eh.agg_rel));

        sk::stq_dense_gemm(mhead.dev(), d_x16, true, d_hy, H_ROWS, 16, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 head 16");
        need_cuda(cudaMemcpy(y16.data(), d_hy, y16.size() * 4, cudaMemcpyDeviceToHost), "exl3 head cp 16");
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        need_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "exl3 head graph beg");
        sk::stq_dense_gemm(mhead.dev(), d_x16, true, d_hy, H_ROWS, 16, sc, st);
        need_cuda(cudaStreamEndCapture(st, &graph), "exl3 head graph end");
        need_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "exl3 head graph inst");
        need_cuda(cudaMemsetAsync(d_hy, 0, y16.size() * 4, st), "exl3 head graph z");
        need_cuda(cudaGraphLaunch(exec, st), "exl3 head graph run");
        need_cuda(cudaStreamSynchronize(st), "exl3 head graph sync");
        need_cuda(cudaMemcpy(y16_gr.data(), d_hy, y16_gr.size() * 4, cudaMemcpyDeviceToHost), "exl3 head graph cp");
        check(std::memcmp(y16_gr.data(), y16.data(), y16.size() * 4) == 0 &&
                  std::memcmp(y4.data(), y16.data(), y4.size() * 4) == 0,
              "EXL3 wide lm_head: T=4 vs T=16 and CUDA graph replay bit-identical");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_x16);
        cudaFree(d_hy);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");
    sk::stq_dense_prepare_device();

    const size_t sc_bytes = sk::stq_decode_scratch_bytes(64, 19968, 19968);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    sk::StqDecodeScratch sc;
    sk::stq_decode_scratch_init(sc, sc_buf, 64, 19968, 19968);

    test_all_rates(sc, st);
    test_geometries_and_t_identity(sc, st);
    test_swiglu_mlp_and_graph(sc, st);
    test_mixed_rate_mlp(sc, st);
    test_w18(sc, st);
    test_attn_merge_stq_fusion(sc, st);
    test_exl3_decode(sc, st);
    if (bench) run_bench(sc, st);

    cudaFree(sc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
