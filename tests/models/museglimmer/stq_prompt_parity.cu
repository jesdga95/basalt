// tests/models/museglimmer/stq_prompt_parity.cu - GPU parity, chunk/row invariance gate, and microbenchmark for
// Muse Glimmer's dense STQ-Trellis (PAIR1) prompt kernels:
//   - all 21 even rates n = 24..64 against double-precision CPU reference
//   - all 5 Muse Glimmer geometries at n = 40, 48, 56, 64
//   - blocking row-invariance & chunk-split gate: exact 32-bit identity across M = 1, 16, 17, 64, 128, 129, 513, 2048
//     and across 2048 vs (500 + 1548) chunk splits
//   - fused stripped gate+up+SwiGLU+down prompt MLP parity and M-invariance
//   - W18 (18-bit codeword window, rates 44..64): prompt GEMM in all three modes and a W16/W18 dual MLP
//   - untied mixed-rate gate/up MLP (one fused n_mat = 2 GEMM across strips) at both GEMM tile paths,
//     and a small-pool run exercising the n_mat = 2 -> 1 fallback
//   - optional --bench microbenchmark (M = 64, 512, 2048, TFLOP/s)
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/stq_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace sk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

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
        for (int64_t i = 0; i < K; ++i)
            suh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int64_t i = 0; i < rows; ++i)
            svh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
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

double agg_rel_err(const float* got, const float* ref, size_t n) {
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - (double) ref[i];
        e2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
    }
    return r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
}

std::vector<float> make_inputs(int M, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) M * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

void test_all_rates(const sk::StqPromptScratch& sc, cudaStream_t st, sk::StqPromptMode mode, const char* tag, double tol) {
    sk::stq_set_prompt_mode(mode);
    constexpr int rows = 256, K = 256, M = 17;
    const std::vector<float> x = make_inputs(M, K, 401);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::vector<float> y_gpu((size_t) M * rows), y_f64((size_t) M * rows);
    double worst = 0.0;
    for (int n = 24; n <= 64; n += 2) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (500 + n));
        m.upload();
        sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");
        const int tid = cpu::kStqPairTypeBase + (n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, M, y_f64.data(), rows);
        worst = std::max(worst, agg_rel_err(y_gpu.data(), y_f64.data(), y_gpu.size()));
    }
    check(worst < tol, std::string("prompt [") + tag + "] all 21 PAIR1 rates (24..64) vs CPU f64 (worst agg_rel=" +
                           std::to_string(worst) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_row_and_chunk_invariance(const sk::StqPromptScratch& sc, cudaStream_t st, sk::StqPromptMode mode,
                                   const char* tag, double tol) {
    sk::stq_set_prompt_mode(mode);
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
        {"half tile 2176x4096 n=48", 2176, 4096, 48},   // its last 128 rows fill half a weight tile
    };
    const int Ms[] = {1, 16, 17, 64, 128, 129, 513};

    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (6000 + gi * 19));
        m.upload();

        constexpr int kFull = 2048;
        const std::vector<float> x = make_inputs(kFull, g.K, (uint32_t) (7000 + gi));
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
        need_cuda(cudaMalloc(&d_y, (size_t) kFull * (size_t) g.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

        // Full 2048-row run.
        sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync full");
        std::vector<float> y_full((size_t) kFull * (size_t) g.rows);
        need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy full");

        // FP64 parity on first 2 rows.
        std::vector<float> y_f64((size_t) 2 * (size_t) g.rows);
        const int tid = cpu::kStqPairTypeBase + (g.rate_n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows, x.data(),
                               (int) g.K, 2, y_f64.data(), (int) g.rows);
        const double rel = agg_rel_err(y_full.data(), y_f64.data(), y_f64.size());
        check(rel < tol, std::string("[") + tag + "] " + g.name + ": prompt vs CPU f64 (agg_rel=" + std::to_string(rel) + ")");

        // Row invariance across M = 1, 16, 17, 64, 128, 129, 513.
        bool inv_ok = true;
        int bad_M = 0;
        for (int M : Ms) {
            std::vector<float> yM((size_t) M * (size_t) g.rows);
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync M");
            need_cuda(cudaMemcpy(yM.data(), d_y, yM.size() * 4, cudaMemcpyDeviceToHost), "copy M");
            if (std::memcmp(yM.data(), y_full.data(), yM.size() * 4) != 0) {
                inv_ok = false;
                if (!bad_M) bad_M = M;
            }
        }

        // Chunk-split invariance: 2048 vs (500 + 1548).
        constexpr int kSplit = 500;
        std::vector<float> y_split((size_t) kFull * (size_t) g.rows);
        sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync s0");
        need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) kSplit * (size_t) g.rows * 4, cudaMemcpyDeviceToHost), "copy s0");
        sk::stq_prompt_gemm(m.dev(), d_x + (size_t) kSplit * (size_t) g.K, false, d_y, g.rows, kFull - kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync s1");
        need_cuda(cudaMemcpy(y_split.data() + (size_t) kSplit * (size_t) g.rows, d_y,
                             (size_t) (kFull - kSplit) * (size_t) g.rows * 4, cudaMemcpyDeviceToHost),
                  "copy s1");
        const bool split_ok = std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0;
        check(inv_ok && split_ok, std::string("[") + tag + "] " + g.name +
                                      ": bitwise row & chunk-split (2048 vs 500+1548) invariance" +
                                      (bad_M ? " (bad M=" + std::to_string(bad_M) + ")" : ""));

        cudaFree(d_x);
        cudaFree(d_y);
    }
}

void test_prompt_mlp(const sk::StqPromptScratch& sc, cudaStream_t st, sk::StqPromptMode mode, const char* tag,
                     double tol) {
    sk::stq_set_prompt_mode(mode);
    // Use F > kStripRows (4608 = 2048 + 2048 + 512) so multi-strip + partial tail strip are both exercised!
    constexpr int E = 512, F = 4608, kFull = 1300;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 8001);
    mup.fill_random(F, E, 48, 8002);
    mdown.fill_random(E, F, 40, 8003);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x = make_inputs(kFull, E, 8100);
    const std::vector<float> nw = make_inputs(1, E, 8105);
    float *d_x = nullptr, *d_nw = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_nw, nw.size() * 4), "malloc nw");
    need_cuda(cudaMalloc(&d_y, (size_t) kFull * E * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    need_cuda(cudaMemcpy(d_nw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice), "copy nw");

    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp full");
    std::vector<float> y_full((size_t) kFull * E);
    need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy mlp full");

    // CPU f64 reference on first 2 rows.
    const int tid48 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tid40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
    cpu::stq_dense_ref_f64(tid48, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2, g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid48, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2, u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(tid40, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2, y_ref.data(), E);
    const double rel = agg_rel_err(y_full.data(), y_ref.data(), y_ref.size());
    check(rel < tol, std::string("[") + tag + "] stq_prompt_mlp multi-strip (F=4608) parity vs f64 (agg_rel=" +
                         std::to_string(rel) + ")");

    // Chunk split invariance: 1300 vs (77 + 1223).
    std::vector<float> y_split((size_t) kFull * E);
    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, 77, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp s0");
    need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) 77 * E * 4, cudaMemcpyDeviceToHost), "copy mlp s0");
    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) 77 * E, false, d_y, E, kFull - 77, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp s1");
    need_cuda(cudaMemcpy(y_split.data() + (size_t) 77 * E, d_y, (size_t) (kFull - 77) * E * 4, cudaMemcpyDeviceToHost), "copy mlp s1");
    check(std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0,
          std::string("[") + tag + "] stq_prompt_mlp bitwise chunk-split (1300 vs 77+1223) invariance");

    // Stage-3 fused RMS norm + MLP parity against separate stq_rms_norm_f32 + stq_prompt_mlp.
    float* d_xn = nullptr;
    need_cuda(cudaMalloc(&d_xn, x.size() * 4), "malloc xn");
    sk::stq_rms_norm_f32(d_x, d_nw, 1e-6f, kFull, E, d_xn, st);
    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_xn, false, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync sep norm mlp");
    std::vector<float> y_sep((size_t) kFull * E), y_fus((size_t) kFull * E);
    need_cuda(cudaMemcpy(y_sep.data(), d_y, y_sep.size() * 4, cudaMemcpyDeviceToHost), "copy sep");
    sk::stq_prompt_norm_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, d_nw, 1e-6f, d_y, E, kFull, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync fused norm mlp");
    need_cuda(cudaMemcpy(y_fus.data(), d_y, y_fus.size() * 4, cudaMemcpyDeviceToHost), "copy fus");
    const double rel_fus = agg_rel_err(y_fus.data(), y_sep.data(), y_sep.size());
    check(rel_fus < 1e-4, std::string("[") + tag + "] stq_prompt_norm_mlp fused vs separate (agg_rel=" +
                              std::to_string(rel_fus) + ")");

    cudaFree(d_xn);
    cudaFree(d_x);
    cudaFree(d_nw);
    cudaFree(d_y);
}

// W18 (18-bit codeword window, rates 44..64): prompt GEMM parity in all three modes, and a fused MLP whose gate+up
// pair shares rate n = 48 but differs in window (W16 gate, W18 up), with a W18 down (n = 44).
void test_w18_prompt(const sk::StqPromptScratch& sc, cudaStream_t st) {
    struct ModeCase {
        sk::StqPromptMode mode;
        const char* tag;
        double tol;
    };
    const ModeCase gemm_modes[] = {
        {sk::StqPromptMode::Fp16, "fp16->f32", 1e-3},
        {sk::StqPromptMode::Hybrid, "fp16->f16", 2e-3},
        {sk::StqPromptMode::Mxfp8All, "mxfp8", 0.06},
    };
    constexpr int rows = 256, K = 256, M = 17;
    const std::vector<float> x = make_inputs(M, K, 4010);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "w18 prompt malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * rows * 4), "w18 prompt malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "w18 prompt copy x");
    for (const ModeCase& mc : gemm_modes) {
        sk::stq_set_prompt_mode(mc.mode);
        double worst = 0.0;
        for (int n : {44, 48, 56, 64}) {
            HostStqMat m;
            m.fill_random(rows, K, n, (uint32_t) (4020 + n), 18);
            m.upload();
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "w18 prompt sync");
            std::vector<float> y((size_t) M * rows), y_f64((size_t) M * rows);
            need_cuda(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "w18 prompt copy y");
            const int tid = cpu::kStqPairW18TypeBase + (n - 44) / 2;
            cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, M,
                                   y_f64.data(), rows);
            worst = std::max(worst, agg_rel_err(y.data(), y_f64.data(), y.size()));
        }
        check(worst < mc.tol, std::string("prompt [") + mc.tag + " W18] rates 44..64 vs CPU f64 (worst agg_rel=" +
                                  std::to_string(worst) + ")");
    }
    cudaFree(d_x);
    cudaFree(d_y);

    const ModeCase mlp_modes[] = {
        {sk::StqPromptMode::Fp16, "fp16", 1.5e-3},
        {sk::StqPromptMode::Mxfp8All, "mxfp8", 0.08},
    };
    constexpr int E = 512, F = 1024, kFull = 64;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 4101, 16);
    mup.fill_random(F, E, 48, 4102, 18);
    mdown.fill_random(E, F, 44, 4103, 18);
    mgate.upload();
    mup.upload();
    mdown.upload();
    const std::vector<float> xm = make_inputs(kFull, E, 4110);
    float *d_xm = nullptr, *d_ym = nullptr;
    need_cuda(cudaMalloc(&d_xm, xm.size() * 4), "w18 mlp malloc x");
    need_cuda(cudaMalloc(&d_ym, (size_t) kFull * E * 4), "w18 mlp malloc y");
    need_cuda(cudaMemcpy(d_xm, xm.data(), xm.size() * 4, cudaMemcpyHostToDevice), "w18 mlp copy x");
    for (const ModeCase& mc : mlp_modes) {
        sk::stq_set_prompt_mode(mc.mode);
        sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_xm, false, d_ym, E, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "w18 mlp sync");
        std::vector<float> y((size_t) kFull * E), y_ref(2 * E);
        need_cuda(cudaMemcpy(y.data(), d_ym, y.size() * 4, cudaMemcpyDeviceToHost), "w18 mlp copy y");
        const int tg16 = cpu::kStqPairTypeBase + (48 - 24) / 2;
        const int tu18 = cpu::kStqPairW18TypeBase + (48 - 44) / 2;
        const int td18 = cpu::kStqPairW18TypeBase + (44 - 44) / 2;
        std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F);
        cpu::stq_dense_ref_f64(tg16, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, xm.data(), E, 2,
                               g_ref.data(), F);
        cpu::stq_dense_ref_f64(tu18, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, xm.data(), E, 2,
                               u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        cpu::stq_dense_ref_f64(td18, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2,
                               y_ref.data(), E);
        const double rel = agg_rel_err(y.data(), y_ref.data(), y_ref.size());
        check(rel < mc.tol, std::string("[") + mc.tag + " W16/W18 dual] stq_prompt_mlp parity vs f64 (agg_rel=" +
                                std::to_string(rel) + ")");
    }
    cudaFree(d_xm);
    cudaFree(d_ym);
}

// Untied mixed-rate gate/up (gate.rate_n != up.rate_n): the two dequantizations fill the two halves of one
// n_mat = 2 strip and a single fused GEMM follows across strips at both GEMM tile paths: M <= kTmMinRows takes
// the 128x128 tiles, M > kTmMinRows the TMA 128x256 tiles.
void test_mixed_rate_mlp(const sk::StqPromptScratch& sc, cudaStream_t st, const char* tag, double tol) {
    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    constexpr int E = 512, F = 4608;   // F > kStripRows: exercises multiple strips across both GEMM paths
    struct Case {
        const char* name;
        int gate_n, up_n, down_n;
        int up_window = 16;
    };
    const Case cases[] = {
        {"gate 36 / up 44 / down 48", 36, 44, 48},
        {"gate 30 / up 38 / down 40", 30, 38, 40},
        {"W16 gate 36 / W18 up 48 / down 40", 36, 48, 40, 18},
    };
    for (const Case& c : cases) {
        HostStqMat mgate, mup, mdown;
        mgate.fill_random(F, E, c.gate_n, (uint32_t) (8200 + c.gate_n));
        mup.fill_random(F, E, c.up_n, (uint32_t) (8300 + c.up_n), c.up_window);
        mdown.fill_random(E, F, c.down_n, (uint32_t) (8400 + c.down_n));
        mgate.upload();
        mup.upload();
        mdown.upload();
        const int tid_g = cpu::kStqPairTypeBase + (c.gate_n - 24) / 2;
        const int tid_u = c.up_window == 18 ? cpu::kStqPairW18TypeBase + (c.up_n - 44) / 2
                                           : cpu::kStqPairTypeBase + (c.up_n - 24) / 2;
        const int tid_d = cpu::kStqPairTypeBase + (c.down_n - 24) / 2;
        for (int M : {128, 256, 640}) {
            const std::vector<float> x = make_inputs(M, E, (uint32_t) (8500 + M));
            float *d_x = nullptr, *d_y = nullptr;
            need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
            need_cuda(cudaMalloc(&d_y, (size_t) M * E * 4), "malloc y");
            need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed mlp");
            std::vector<float> y_full((size_t) M * E);
            need_cuda(cudaMemcpy(y_full.data(), d_y, y_full.size() * 4, cudaMemcpyDeviceToHost), "copy mixed mlp");

            // CPU f64 reference on the first 2 rows.
            std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
            cpu::stq_dense_ref_f64(tid_g, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2,
                                   g_ref.data(), F);
            cpu::stq_dense_ref_f64(tid_u, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2,
                                   u_ref.data(), F);
            for (size_t i = 0; i < h_ref.size(); ++i)
                h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
            cpu::stq_dense_ref_f64(tid_d, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(),
                                   F, 2, y_ref.data(), E);
            const double rel = agg_rel_err(y_full.data(), y_ref.data(), y_ref.size());
            check(rel < tol, std::string("[") + tag + "] " + c.name + " M=" + std::to_string(M) +
                                 ": parity vs f64 (agg_rel=" + std::to_string(rel) + ")");

            // Chunk-split bitwise invariance: M vs 77 + (M - 77).
            const int s0 = std::min(77, M);
            std::vector<float> y_split((size_t) M * E);
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, s0, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed s0");
            need_cuda(cudaMemcpy(y_split.data(), d_y, (size_t) s0 * E * 4, cudaMemcpyDeviceToHost), "copy mixed s0");
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) s0 * E, false, d_y, E, M - s0, sc,
                               st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed s1");
            need_cuda(cudaMemcpy(y_split.data() + (size_t) s0 * E, d_y, (size_t) (M - s0) * E * 4,
                                 cudaMemcpyDeviceToHost),
                      "copy mixed s1");
            check(std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0,
                  std::string("[") + tag + "] " + c.name + " M=" + std::to_string(M) +
                      ": bitwise chunk-split invariance");

            cudaFree(d_x);
            cudaFree(d_y);
        }
    }
}

// A small gate/up weight pool (128-row strip of two matrices) stays valid and matches the f64 reference.
void test_small_pool_mlp(cudaStream_t st, const char* tag, double tol) {
    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    constexpr int E = 512, F = 512, M = 128;
    const size_t sc_bytes = sk::stq_prompt_scratch_bytes(M, E, F);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc small scratch");
    sk::StqPromptScratch sc;
    sk::stq_prompt_scratch_init(sc, sc_buf, M, E, F);

    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 36, 8601);
    mup.fill_random(F, E, 44, 8602);
    mdown.fill_random(E, F, 48, 8603);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x = make_inputs(M, E, 8604);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * E * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");

    sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, M, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync small pool mlp");
    std::vector<float> y_gpu((size_t) M * E);
    need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy small pool mlp");

    const int tid_g = cpu::kStqPairTypeBase + (36 - 24) / 2;
    const int tid_u = cpu::kStqPairTypeBase + (44 - 24) / 2;
    const int tid_d = cpu::kStqPairTypeBase + (48 - 24) / 2;
    std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
    cpu::stq_dense_ref_f64(tid_g, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x.data(), E, 2,
                           g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid_u, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x.data(), E, 2,
                           u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i)
        h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(tid_d, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 2,
                           y_ref.data(), E);
    const double rel = agg_rel_err(y_gpu.data(), y_ref.data(), y_ref.size());
    check(rel < tol, std::string("[") + tag + "] small-pool single-buffered strips parity vs f64 (agg_rel=" +
                         std::to_string(rel) + ")");

    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(sc_buf);
}

void run_bench(const sk::StqPromptScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Prompt GEMM Microbenchmark (FP16->FP32 vs FP16->FP16 vs MXFP8 mxf8f6f4) ===\n");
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
    const int Ms[] = {64, 512, 2048};
    const sk::StqPromptMode modes[] = {sk::StqPromptMode::Fp16, sk::StqPromptMode::Hybrid, sk::StqPromptMode::Mxfp8All};
    const char* mnames[] = {"fp16->f32", "fp16->f16", "mxfp8    "};
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, (size_t) 2048 * 19968 * 4), "bench x");
    need_cuda(cudaMalloc(&d_y, (size_t) 2048 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x, 0x3f, (size_t) 2048 * 19968 * 4), "init x");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    const sk::StqPromptMode prev_mode = sk::stq_prompt_mode();
    for (const Case& c : cases) {
        HostStqMat m;
        m.fill_random(c.rows, c.K, 48, 9900);
        m.upload();
        std::printf("\n%s (n=48 / 3.0 bpw):\n", c.name);
        for (int M : Ms) {
            std::printf("  M=%4d:", M);
            for (int mi = 0; mi < 3; ++mi) {
                sk::stq_set_prompt_mode(modes[mi]);
                for (int w = 0; w < 3; ++w) sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm");
                constexpr int kIter = 10;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double avg_ms = (double) ms / kIter;
                const double tflops = 2.0 * (double) M * (double) c.rows * (double) c.K / (avg_ms * 1e9);
                std::printf("  [%s %6.3f ms (%5.1f TF/s)]", mnames[mi], avg_ms, tflops);
            }
            std::printf("\n");
        }
        HostStqMat me;
        me.fill_random_exl3(c.rows, c.K, 6, 9950);
        me.upload();
        std::printf("\n%s (EXL3 k2=6 / 3.0 bpw):\n", c.name);
        for (int M : Ms) {
            std::printf("  M=%4d:", M);
            for (int mi = 0; mi < 3; ++mi) {
                sk::stq_set_prompt_mode(modes[mi]);
                for (int w = 0; w < 3; ++w) sk::stq_prompt_gemm(me.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm");
                constexpr int kIter = 10;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_prompt_gemm(me.dev(), d_x, false, d_y, c.rows, M, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double avg_ms = (double) ms / kIter;
                const double tflops = 2.0 * (double) M * (double) c.rows * (double) c.K / (avg_ms * 1e9);
                std::printf("  [%s %6.3f ms (%5.1f TF/s)]", mnames[mi], avg_ms, tflops);
            }
            std::printf("\n");
        }
    }
    sk::stq_set_prompt_mode(prev_mode);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x);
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

void test_exl3_prompt(const sk::StqPromptScratch& sc, cudaStream_t st) {
    const int k2s[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};
    const sk::StqPromptMode modes[] = {sk::StqPromptMode::Fp16, sk::StqPromptMode::Hybrid, sk::StqPromptMode::Mxfp8All};
    const char* mtags[] = {"fp16->f32", "fp16->f16", "mxfp8"};
    const double mtols[] = {1e-3, 2e-3, 0.06};

    constexpr int rows = 256, K = 256, M = 17;
    const std::vector<float> x = make_inputs(M, K, 9101);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "exl3 pr x");
    need_cuda(cudaMalloc(&d_y, (size_t) M * rows * 4), "exl3 pr y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "exl3 pr cp x");
    std::vector<float> y_gpu((size_t) M * rows), y_f64((size_t) M * rows);

    for (int mi = 0; mi < 3; ++mi) {
        sk::stq_set_prompt_mode(modes[mi]);
        double worst = 0.0;
        for (int k2 : k2s) {
            HostStqMat m;
            m.fill_random_exl3(rows, K, k2, (uint32_t) (9200 + k2));
            m.upload();
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "exl3 pr sync");
            need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "exl3 pr cp y");
            exl3_dense_ref_f64(k2, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, M, y_f64.data(), rows);
            worst = std::max(worst, agg_rel_err(y_gpu.data(), y_f64.data(), y_gpu.size()));
        }
        check(worst < mtols[mi], std::string("EXL3 prompt [") + mtags[mi] +
                                     "] all 11 bitrates (1.0..8.0 bpw) vs CPU f64 (worst=" + std::to_string(worst) + ")");
    }
    cudaFree(d_x);
    cudaFree(d_y);

    // Strided separate attn_k (256x6656, ld_y=8704, k2=10) + chunk-split invariance & mixed-rate EXL3 norm+MLP.
    for (int mi = 1; mi < 3; ++mi) {
        sk::stq_set_prompt_mode(modes[mi]);
        constexpr int r = 256, k = 6656, ld = 8704, kFull = 512, kSplit = 177;
        HostStqMat mk;
        mk.fill_random_exl3(r, k, 10, (uint32_t) (9300 + mi));
        mk.upload();
        const std::vector<float> xk = make_inputs(kFull, k, (uint32_t) (9310 + mi));
        float *dx = nullptr, *dy = nullptr;
        need_cuda(cudaMalloc(&dx, xk.size() * 4), "exl3 strided x");
        need_cuda(cudaMalloc(&dy, (size_t) kFull * ld * 4), "exl3 strided y");
        need_cuda(cudaMemcpy(dx, xk.data(), xk.size() * 4, cudaMemcpyHostToDevice), "exl3 strided cp x");
        need_cuda(cudaMemset(dy, 0, (size_t) kFull * ld * 4), "exl3 strided z");

        sk::stq_prompt_gemm(mk.dev(), dx, false, dy, ld, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 strided full");
        std::vector<float> y_full((size_t) kFull * ld, 0.f), y_ref((size_t) 2 * ld, 0.f);
        need_cuda(cudaMemcpy(y_full.data(), dy, y_full.size() * 4, cudaMemcpyDeviceToHost), "exl3 strided cp full");
        exl3_dense_ref_f64(10, mk.trellis.data(), mk.suh.data(), mk.svh.data(), k, r, xk.data(), k, 2, y_ref.data(), ld);
        const double rel = agg_rel_err(y_full.data(), y_ref.data(), y_ref.size());

        std::vector<float> y_split((size_t) kFull * ld, 0.f);
        need_cuda(cudaMemset(dy, 0, (size_t) kFull * ld * 4), "exl3 strided z2");
        sk::stq_prompt_gemm(mk.dev(), dx, false, dy, ld, kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 strided s0");
        need_cuda(cudaMemcpy(y_split.data(), dy, (size_t) kSplit * ld * 4, cudaMemcpyDeviceToHost), "exl3 strided cp s0");
        need_cuda(cudaMemset(dy, 0, (size_t) kFull * ld * 4), "exl3 strided z3");
        sk::stq_prompt_gemm(mk.dev(), dx + (size_t) kSplit * k, false, dy, ld, kFull - kSplit, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 strided s1");
        need_cuda(cudaMemcpy(y_split.data() + (size_t) kSplit * ld, dy, (size_t) (kFull - kSplit) * ld * 4,
                             cudaMemcpyDeviceToHost), "exl3 strided cp s1");
        const bool split_ok = std::memcmp(y_split.data(), y_full.data(), y_full.size() * 4) == 0;
        check(rel < mtols[mi] && split_ok, std::string("EXL3 [") + mtags[mi] +
                                               "] strided attn_k (256x6656 ld=8704 k2=10) parity (agg_rel=" +
                                               std::to_string(rel) + ") & chunk-split invariance");
        cudaFree(dx);
        cudaFree(dy);
    }

    // EXL3 mixed-rate multi-strip norm+MLP (k2 = 10 / 8 / 10, F = 4608) in Fp16 and Hybrid (MXFP8 untied dual-half strip).
    for (int mi = 0; mi < 2; ++mi) {
        sk::stq_set_prompt_mode(mi == 0 ? sk::StqPromptMode::Fp16 : sk::StqPromptMode::Hybrid);
        constexpr int E = 512, F = 4608, kFull = 200;
        HostStqMat mgate, mup, mdown;
        mgate.fill_random_exl3(F, E, 10, 9401);
        mup.fill_random_exl3(F, E, 8, 9402);
        mdown.fill_random_exl3(E, F, 10, 9403);
        mgate.upload();
        mup.upload();
        mdown.upload();
        const std::vector<float> xm = make_inputs(kFull, E, 9410);
        const std::vector<float> nw = make_inputs(1, E, 9411);
        float *dx = nullptr, *dnw = nullptr, *dxn = nullptr, *dy = nullptr;
        need_cuda(cudaMalloc(&dx, xm.size() * 4), "exl3 mlp x");
        need_cuda(cudaMalloc(&dnw, nw.size() * 4), "exl3 mlp nw");
        need_cuda(cudaMalloc(&dxn, xm.size() * 4), "exl3 mlp xn");
        need_cuda(cudaMalloc(&dy, (size_t) kFull * E * 4), "exl3 mlp y");
        need_cuda(cudaMemcpy(dx, xm.data(), xm.size() * 4, cudaMemcpyHostToDevice), "exl3 mlp cp x");
        need_cuda(cudaMemcpy(dnw, nw.data(), nw.size() * 4, cudaMemcpyHostToDevice), "exl3 mlp cp nw");

        sk::stq_rms_norm_f32(dx, dnw, 1e-6f, kFull, E, dxn, st);
        sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), dxn, false, dy, E, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 mlp sep");
        std::vector<float> y_sep((size_t) kFull * E), y_fus((size_t) kFull * E);
        need_cuda(cudaMemcpy(y_sep.data(), dy, y_sep.size() * 4, cudaMemcpyDeviceToHost), "exl3 mlp cp sep");

        sk::stq_prompt_norm_mlp(mgate.dev(), mup.dev(), mdown.dev(), dx, dnw, 1e-6f, dy, E, kFull, sc, st);
        need_cuda(cudaStreamSynchronize(st), "exl3 mlp fus");
        need_cuda(cudaMemcpy(y_fus.data(), dy, y_fus.size() * 4, cudaMemcpyDeviceToHost), "exl3 mlp cp fus");
        const double rel_fus = agg_rel_err(y_fus.data(), y_sep.data(), y_sep.size());
        check(rel_fus < 1e-4, std::string("EXL3 [") + (mi == 0 ? "fp16" : "hybrid-mxfp8") +
                                  "] mixed-rate (5/4/5 bpw) norm+MLP fused vs separate (agg_rel=" +
                                  std::to_string(rel_fus) + ")");
        cudaFree(dx);
        cudaFree(dnw);
        cudaFree(dxn);
        cudaFree(dy);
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

    sk::stq_dense_prepare_device();
    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");

    const size_t sc_bytes = sk::stq_prompt_scratch_bytes(2048, 6656, 19968);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    sk::StqPromptScratch sc;
    sk::stq_prompt_scratch_init(sc, sc_buf, 2048, 6656, 19968);

    test_all_rates(sc, st, sk::StqPromptMode::Fp16, "fp16->f32", 1e-3);
    test_all_rates(sc, st, sk::StqPromptMode::Hybrid, "fp16->f16", 2e-3);
    test_all_rates(sc, st, sk::StqPromptMode::Mxfp8All, "mxfp8", 0.06);
    test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Hybrid, "fp16->f16", 2e-3);
    test_row_and_chunk_invariance(sc, st, sk::StqPromptMode::Mxfp8All, "mxfp8", 0.06);
    {   // the weight strips in the spare memory, wider than the pool's
        sk::StqPromptScratch wide = sc;
        void* spare = nullptr;
        wide.spare_bytes = (size_t) 2048 * 19968 * 4;
        need_cuda(cudaMalloc(&spare, wide.spare_bytes), "malloc spare");
        wide.spare = static_cast<uint8_t*>(spare);
        test_row_and_chunk_invariance(wide, st, sk::StqPromptMode::Mxfp8All, "mxfp8, spare strips", 0.06);
        cudaFree(spare);
    }
    test_prompt_mlp(sc, st, sk::StqPromptMode::Fp16, "fp16", 1.5e-3);
    test_prompt_mlp(sc, st, sk::StqPromptMode::Hybrid, "hybrid-mxfp8", 0.08);
    test_w18_prompt(sc, st);
    test_mixed_rate_mlp(sc, st, "mxfp8 mixed-rate", 0.08);
    test_small_pool_mlp(st, "mxfp8 small pool", 0.08);
    test_exl3_prompt(sc, st);
    if (bench) run_bench(sc, st);

    cudaFree(sc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
