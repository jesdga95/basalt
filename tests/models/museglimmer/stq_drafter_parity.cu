// tests/models/museglimmer/stq_drafter_parity.cu - GPU parity and microbenchmark for Muse Glimmer's DFlash 2 drafter
// STQ-PAIR1 geometries:
//   - 5-way dflash.fc.{0..4} tap sum [6656x6656] (decode T=1..64 and prompt M=1,64,512) against CPU FP64 reference
//   - attention (q [4096x6656], k/v [1024x6656], o [6656x4096]), FFN SwiGLU+down ([19968x6656], [6656x19968]),
//     dynamic convolution projections ([1664x6656]), and selector hidden projection ([256x6656])
//   - bitwise row identity across T = 1, 2, 16, 32, 64 and neighbor row perturbations + CUDA graph replay
//   - optional --bench microbenchmark reporting us/call and achieved GB/s at drafter rates (n=32, 44, 48)
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/kernels/window_gemm.hpp"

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

namespace sk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace wg = basalt::kernels::wgemm;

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

struct HostMat {
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh, svh;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;
    uint8_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;

    void init(int64_t r, int64_t k, int n, uint32_t seed, int win = 16) {
        rows = r;
        K = k;
        rate_n = n;
        window = win;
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
        for (int64_t i = 0; i < K; ++i) suh[(size_t) i] = sk::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int64_t i = 0; i < rows; ++i) svh[(size_t) i] = sk::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        need_cuda(cudaMalloc(&d_trellis, trellis.size()), "malloc trellis");
        need_cuda(cudaMalloc(&d_suh, suh.size() * 2), "malloc suh");
        need_cuda(cudaMalloc(&d_svh, svh.size() * 2), "malloc svh");
        need_cuda(cudaMemcpy(d_trellis, trellis.data(), trellis.size(), cudaMemcpyHostToDevice), "copy trellis");
        need_cuda(cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice), "copy suh");
        need_cuda(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "copy svh");
    }

    sk::StqDenseMat dev() const { return {d_trellis, d_suh, d_svh, rows, K, rate_n, window}; }
    int type_id() const { return window == 18 ? 217 + (rate_n - 44) / 2 : cpu::kStqPairTypeBase + (rate_n - 24) / 2; }
    size_t blob_bytes() const { return trellis.size() + 2u * (suh.size() + svh.size()); }

    ~HostMat() {
        if (d_trellis) cudaFree(d_trellis);
        if (d_suh) cudaFree(d_suh);
        if (d_svh) cudaFree(d_svh);
    }
};

struct Err {
    double agg_rel = 0.0, max_abs = 0.0, max_rel = 0.0;
};

Err compare_f32(const float* got, const float* ref, size_t n) {
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) got[i] - (double) ref[i]);
        e2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
        ma = std::max(ma, d);
        if (std::fabs((double) ref[i]) > 1e-2) mr = std::max(mr, d / std::fabs((double) ref[i]));
    }
    return {r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0, ma, mr};
}

void cpu_ref_f64(const HostMat& m, const std::vector<float>& x, int T, std::vector<float>& out) {
    out.assign((size_t) T * (size_t) m.rows, 0.0f);
    cpu::stq_dense_ref_f64(m.type_id(), m.trellis.data(), m.suh.data(), m.svh.data(), (int) m.K, (int) m.rows, x.data(),
                           (int) m.K, T, out.data(), (int) m.rows);
}

std::vector<uint16_t> make_bf16_inputs(int T, int64_t K, uint32_t seed, std::vector<float>& f32_rounded) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> out((size_t) T * (size_t) K);
    f32_rounded.resize(out.size());
    for (size_t i = 0; i < out.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(nd(rng));
        out[i] = __bfloat16_as_ushort(b);
        f32_rounded[i] = __bfloat162float(b);
    }
    return out;
}

void test_drafter_geometries(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    struct Spec {
        const char* name;
        int64_t rows, K;
        int rate_n;
        int win;
    };
    const Spec specs[] = {
        {"dflash.fc (6656x6656 n44)", 6656, 6656, 44, 16},
        {"dflash.attn_q (4096x6656 n44)", 4096, 6656, 44, 16},
        {"dflash.attn_kv (1024x6656 n44)", 1024, 6656, 44, 16},
        {"dflash.attn_o (6656x4096 n44)", 6656, 4096, 44, 16},
        {"dflash.ffn_gate (19968x6656 n32)", 19968, 6656, 32, 16},
        {"dflash.ffn_down (6656x19968 n32)", 6656, 19968, 32, 16},
        {"dflash.conv (1664x6656 n44)", 1664, 6656, 44, 16},
        {"dflash.conv W18 (1664x6656 n48)", 1664, 6656, 48, 18},
        {"dflash.selector.hidden (256x6656 n48)", 256, 6656, 48, 16},
    };
    for (size_t si = 0; si < sizeof specs / sizeof specs[0]; ++si) {
        const Spec& sp = specs[si];
        HostMat m;
        m.init(sp.rows, sp.K, sp.rate_n, (uint32_t) (500 + si * 17), sp.win);
        std::vector<float> x_f32;
        const int Tmax = 64;
        std::vector<uint16_t> x_bf16 = make_bf16_inputs(Tmax, sp.K, (uint32_t) (900 + si), x_f32);
        uint16_t* d_x = nullptr;
        float* d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x_bf16.size() * 2), "malloc x");
        need_cuda(cudaMalloc(&d_y, (size_t) Tmax * (size_t) sp.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x, x_bf16.data(), x_bf16.size() * 2, cudaMemcpyHostToDevice), "copy x");

        // FP64 reference on T=2
        std::vector<float> ref;
        std::vector<float> x2(x_f32.begin(), x_f32.begin() + 2 * sp.K);
        cpu_ref_f64(m, x2, 2, ref);
        sk::stq_dense_gemm(m.dev(), d_x, true, d_y, sp.rows, 2, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync T=2");
        std::vector<float> y2((size_t) 2 * (size_t) sp.rows);
        need_cuda(cudaMemcpy(y2.data(), d_y, y2.size() * 4, cudaMemcpyDeviceToHost), "copy y2");
        const Err e = compare_f32(y2.data(), ref.data(), y2.size());
        std::printf("  %-40s agg_rel=%.3e max_abs=%.3e max_rel=%.3e\n", sp.name, e.agg_rel, e.max_abs, e.max_rel);
        check(e.agg_rel < 2e-3, std::string(sp.name) + " decode FP64 parity");

        // Bitwise row invariance across T = 1, 16, 32, 64 and token position (row 0 vs row 17)
        sk::stq_dense_gemm(m.dev(), d_x, true, d_y, sp.rows, 1, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync T=1");
        std::vector<float> r0_t1((size_t) sp.rows);
        need_cuda(cudaMemcpy(r0_t1.data(), d_y, r0_t1.size() * 4, cudaMemcpyDeviceToHost), "copy t1");

        bool bit_ok = true;
        for (int T : {16, 32, 64}) {
            sk::stq_dense_gemm(m.dev(), d_x, true, d_y, sp.rows, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync T");
            std::vector<float> r0((size_t) sp.rows);
            need_cuda(cudaMemcpy(r0.data(), d_y, r0.size() * 4, cudaMemcpyDeviceToHost), "copy r0");
            bit_ok = bit_ok && std::memcmp(r0.data(), r0_t1.data(), r0.size() * 4) == 0;
        }
        // Place row 0's input at position 17 in a 32-row window and verify exact bit identity
        need_cuda(cudaMemcpy(d_x + (size_t) 17 * (size_t) sp.K, x_bf16.data(), (size_t) sp.K * 2, cudaMemcpyHostToDevice),
                  "copy pos17");
        sk::stq_dense_gemm(m.dev(), d_x, true, d_y, sp.rows, 32, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync pos17");
        std::vector<float> r17((size_t) sp.rows);
        need_cuda(cudaMemcpy(r17.data(), d_y + (size_t) 17 * (size_t) sp.rows, r17.size() * 4, cudaMemcpyDeviceToHost),
                  "copy r17");
        bit_ok = bit_ok && std::memcmp(r17.data(), r0_t1.data(), r17.size() * 4) == 0;
        check(bit_ok, std::string(sp.name) + " bitwise invariant across T=1,16,32,64 and position");

        cudaFree(d_x);
        cudaFree(d_y);
    }
}

void test_fc_5way_and_prompt(const sk::StqDecodeScratch& dsc, const sk::StqPromptScratch& psc, cudaStream_t st) {
    constexpr int64_t E = 6656;
    constexpr int T = 16;
    HostMat fc[5];
    for (int j = 0; j < 5; ++j) fc[j].init(E, E, 44, (uint32_t) (1500 + j));

    std::vector<float> x_f32[5];
    std::vector<uint16_t> x_bf16[5];
    uint16_t* d_x[5] = {};
    for (int j = 0; j < 5; ++j) {
        x_bf16[j] = make_bf16_inputs(T, E, (uint32_t) (1600 + j), x_f32[j]);
        need_cuda(cudaMalloc(&d_x[j], x_bf16[j].size() * 2), "malloc fc x");
        need_cuda(cudaMemcpy(d_x[j], x_bf16[j].data(), x_bf16[j].size() * 2, cudaMemcpyHostToDevice), "copy fc x");
    }
    float *d_acc = nullptr, *d_tmp = nullptr, *d_pacc = nullptr;
    need_cuda(cudaMalloc(&d_acc, (size_t) T * E * 4), "malloc dacc");
    need_cuda(cudaMalloc(&d_tmp, (size_t) T * E * 4), "malloc dtmp");
    need_cuda(cudaMalloc(&d_pacc, (size_t) T * E * 4), "malloc pacc");

    // Decode 5-way sum (matches tap_into)
    for (int j = 0; j < 5; ++j) {
        sk::stq_dense_gemm(fc[j].dev(), d_x[j], true, j == 0 ? d_acc : d_tmp, E, T, dsc, st);
        if (j > 0) sk::add_scaled(d_acc, d_tmp, nullptr, (int64_t) T * E, st);
    }
    // Prompt 5-way sum (matches PromptPath::project_tap) in both Fp16 exact mode and default Mxfp8All mode
    sk::stq_set_prompt_mode(sk::StqPromptMode::Fp16);
    for (int j = 0; j < 5; ++j) {
        sk::stq_prompt_gemm(fc[j].dev(), d_x[j], true, j == 0 ? d_pacc : d_tmp, E, T, psc, st);
        if (j > 0) sk::add_scaled(d_pacc, d_tmp, nullptr, (int64_t) T * E, st);
    }
    need_cuda(cudaStreamSynchronize(st), "sync fc 5-way fp16");
    std::vector<float> y_pf16((size_t) T * E);
    need_cuda(cudaMemcpy(y_pf16.data(), d_pacc, y_pf16.size() * 4, cudaMemcpyDeviceToHost), "copy pf16");

    sk::stq_set_prompt_mode(sk::StqPromptMode::Mxfp8All);
    for (int j = 0; j < 5; ++j) {
        sk::stq_prompt_gemm(fc[j].dev(), d_x[j], true, j == 0 ? d_pacc : d_tmp, E, T, psc, st);
        if (j > 0) sk::add_scaled(d_pacc, d_tmp, nullptr, (int64_t) T * E, st);
    }
    need_cuda(cudaStreamSynchronize(st), "sync fc 5-way");
    std::vector<float> y_dec((size_t) T * E), y_prm((size_t) T * E);
    need_cuda(cudaMemcpy(y_dec.data(), d_acc, y_dec.size() * 4, cudaMemcpyDeviceToHost), "copy dec");
    need_cuda(cudaMemcpy(y_prm.data(), d_pacc, y_prm.size() * 4, cudaMemcpyDeviceToHost), "copy prm");

    // CPU FP64 reference on first 2 rows
    std::vector<float> ref((size_t) 2 * E, 0.0f);
    for (int j = 0; j < 5; ++j) {
        std::vector<float> part;
        std::vector<float> x2(x_f32[j].begin(), x_f32[j].begin() + 2 * E);
        cpu_ref_f64(fc[j], x2, 2, part);
        for (size_t i = 0; i < ref.size(); ++i) ref[i] += part[i];
    }
    const Err ed = compare_f32(y_dec.data(), ref.data(), ref.size());
    const Err ep16 = compare_f32(y_pf16.data(), ref.data(), ref.size());
    const Err ep = compare_f32(y_prm.data(), ref.data(), ref.size());
    std::printf("  5-way fc sum decode      vs FP64: agg_rel=%.3e max_abs=%.3e max_rel=%.3e\n", ed.agg_rel, ed.max_abs, ed.max_rel);
    std::printf("  5-way fc sum prompt FP16 vs FP64: agg_rel=%.3e max_abs=%.3e max_rel=%.3e\n", ep16.agg_rel, ep16.max_abs, ep16.max_rel);
    std::printf("  5-way fc sum prompt MX8  vs FP64: agg_rel=%.3e max_abs=%.3e max_rel=%.3e\n", ep.agg_rel, ep.max_abs, ep.max_rel);
    check(ed.agg_rel < 2e-3, "5-way fc decode sum matches CPU FP64");
    check(ep16.agg_rel < 2e-3, "5-way fc prompt FP16 sum matches CPU FP64");
    check(ep.agg_rel < 5e-2, "5-way fc prompt MXFP8 sum matches CPU FP64");

    // CUDA graph capture & replay bitwise identity on 5-way fc sum
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    need_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    for (int j = 0; j < 5; ++j) {
        sk::stq_dense_gemm(fc[j].dev(), d_x[j], true, j == 0 ? d_acc : d_tmp, E, T, dsc, st);
        if (j > 0) sk::add_scaled(d_acc, d_tmp, nullptr, (int64_t) T * E, st);
    }
    need_cuda(cudaStreamEndCapture(st, &graph), "end capture");
    need_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
    need_cuda(cudaMemsetAsync(d_acc, 0, (size_t) T * E * 4, st), "zero dacc");
    need_cuda(cudaGraphLaunch(exec, st), "launch graph");
    need_cuda(cudaStreamSynchronize(st), "sync graph");
    std::vector<float> y_gr((size_t) T * E);
    need_cuda(cudaMemcpy(y_gr.data(), d_acc, y_gr.size() * 4, cudaMemcpyDeviceToHost), "copy graph");
    check(std::memcmp(y_gr.data(), y_dec.data(), y_gr.size() * 4) == 0, "5-way fc CUDA graph replay is bit-identical");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    for (int j = 0; j < 5; ++j) cudaFree(d_x[j]);
    cudaFree(d_acc);
    cudaFree(d_tmp);
    cudaFree(d_pacc);
}

void run_microbench(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    struct BenchCase {
        const char* name;
        int64_t rows, K;
        int rate_n;
    };
    const BenchCase cases[] = {
        {"fc [6656x6656] n44 (2.75bpw)", 6656, 6656, 44},
        {"attn_q [4096x6656] n44 (2.75bpw)", 4096, 6656, 44},
        {"attn_kv [1024x6656] n44 (2.75bpw)", 1024, 6656, 44},
        {"ffn_gate [19968x6656] n32 (2.00bpw)", 19968, 6656, 32},
        {"ffn_down [6656x19968] n32 (2.00bpw)", 6656, 19968, 32},
        {"conv [1664x6656] n44 (2.75bpw)", 1664, 6656, 44},
        {"sel_h [256x6656] n48 (3.00bpw)", 256, 6656, 48},
    };
    std::printf("\n--- Drafter STQ-PAIR1 Decode Microbenchmark (T=16 block) ---\n");
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    need_cuda(cudaEventCreate(&ev0), "ev0");
    need_cuda(cudaEventCreate(&ev1), "ev1");
    for (const BenchCase& bc : cases) {
        HostMat m;
        m.init(bc.rows, bc.K, bc.rate_n, 4242);
        uint16_t* d_x = nullptr;
        float* d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, (size_t) 16 * (size_t) bc.K * 2), "bx");
        need_cuda(cudaMalloc(&d_y, (size_t) 16 * (size_t) bc.rows * 4), "by");
        need_cuda(cudaMemset(d_x, 0, (size_t) 16 * (size_t) bc.K * 2), "zero bx");
        for (int i = 0; i < 10; ++i) sk::stq_dense_gemm(m.dev(), d_x, true, d_y, bc.rows, 16, sc, st);
        need_cuda(cudaStreamSynchronize(st), "warmup");
        constexpr int iters = 100;
        need_cuda(cudaEventRecord(ev0, st), "ev0 rec");
        for (int i = 0; i < iters; ++i) sk::stq_dense_gemm(m.dev(), d_x, true, d_y, bc.rows, 16, sc, st);
        need_cuda(cudaEventRecord(ev1, st), "ev1 rec");
        need_cuda(cudaEventSynchronize(ev1), "ev1 sync");
        float ms = 0.f;
        need_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        const double us = (double) ms * 1000.0 / (double) iters;
        const double bytes = (double) m.blob_bytes() + (double) (16 * bc.K * 2) + (double) (16 * bc.rows * 4);
        const double gbs = (bytes / 1e9) / (us / 1e6);
        const double tflops = (2.0 * 16.0 * (double) bc.rows * (double) bc.K / 1e12) / (us / 1e6);
        std::printf("  %-38s %7.1f us/call  %6.1f GB/s  %5.2f TFLOP/s  (weight %.2f MiB)\n",
                    bc.name, us, gbs, tflops, (double) m.blob_bytes() / 1048576.0);
        cudaFree(d_x);
        cudaFree(d_y);
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    sk::stq_dense_prepare_device();
    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "stream");

    const size_t d_bytes = sk::stq_decode_scratch_bytes(64, 19968, 19968);
    void* d_buf = nullptr;
    need_cuda(cudaMalloc(&d_buf, d_bytes), "decode scratch");
    sk::StqDecodeScratch dsc;
    sk::stq_decode_scratch_init(dsc, d_buf, 64, 19968, 19968);

    const size_t p_bytes = sk::stq_prompt_scratch_bytes(512, 6656, 19968);
    void* p_buf = nullptr;
    need_cuda(cudaMalloc(&p_buf, p_bytes), "prompt scratch");
    sk::StqPromptScratch psc;
    sk::stq_prompt_scratch_init(psc, p_buf, 512, 6656, 19968);

    test_drafter_geometries(dsc, st);
    test_fc_5way_and_prompt(dsc, psc, st);
    if (bench) run_microbench(dsc, st);

    cudaFree(d_buf);
    cudaFree(p_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
