// src/models/mistral5/engram_graft_parity.cpp - GPU parity, CUDA graph capture/replay, and microbench for Mistral 5
// sidecar Engram graft (`engram_graft_apply`, Q8_0 MMVQ vs prefill::q8::gemm projection).
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "models/mistral5/engram_graft.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt::models::mistral5;
namespace bk = basalt::kernels;
namespace pq8 = basalt::prefill::q8;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

float det_val(uint64_t seed) {
    seed += 0x9E3779B97F4A7C15ull;
    seed = (seed ^ (seed >> 30)) * 0xBF58476D1CE4E5B9ull;
    seed = (seed ^ (seed >> 27)) * 0x94D049BB133111EBull;
    seed ^= seed >> 31;
    return (float) ((int64_t) (seed & 0xFFFFu) - 32768) / 32768.0f;
}

// Double-precision CPU oracle for engram_graft_apply.
void cpu_engram_graft_apply(const float* kv, const float* gate_w, const float* keep, int rows, int width, float rms_eps,
                            float tau, float alpha, float s0, float s1, float s2, float* streams) {
    const float sm[3] = {s0, s1, s2};
    for (int r = 0; r < rows; ++r) {
        const float kp = keep ? keep[r] : 1.f;
        const float* kvt = kv + (size_t) r * (kStreams + 1) * width;
        const float* val = kvt + (size_t) kStreams * width;
        for (int c = 0; c < kStreams; ++c) {
            if (sm[c] == 0.f || alpha == 0.f || kp == 0.f) continue;
            const float* key = kvt + (size_t) c * width;
            const float* gw = gate_w + (size_t) c * width;
            float* x = streams + ((size_t) r * kStreams + c) * width;
            double xx = 0.0, kk = 0.0, xkg = 0.0;
            for (int i = 0; i < width; ++i) {
                xx += (double) x[i] * x[i];
                kk += (double) key[i] * key[i];
                xkg += (double) x[i] * key[i] * gw[i];
            }
            const double rx = 1.0 / std::sqrt(xx / (double) width + (double) rms_eps);
            const double rk = 1.0 / std::sqrt(kk / (double) width + (double) rms_eps);
            const double dot = xkg * rx * rk / std::sqrt((double) width);
            const double mag = std::sqrt(std::max(std::fabs(dot), 1e-6));
            const double signed_mag = dot < 0.0 ? -mag : mag;
            double g = 1.0 / (1.0 + std::exp(-signed_mag));
            if (tau > 0.f) g = std::max(0.0, g - (double) tau);
            const double scale = g * (double) sm[c] * (double) kp * (double) alpha;
            if (scale == 0.0) continue;
            for (int i = 0; i < width; ++i) x[i] = (float) ((double) x[i] + (double) val[i] * scale);
        }
    }
}

void test_kernel_parity() {
    constexpr int E = 3072;
    constexpr float eps = 1e-5f;
    const int row_cases[] = {1, 4, 16, 128, 256};

    std::vector<float> h_gw(kStreams * E);
    for (int i = 0; i < kStreams * E; ++i) h_gw[(size_t) i] = det_val(1000 + (uint64_t) i) * 0.5f;
    float* d_gw = nullptr;
    cudaMalloc(&d_gw, h_gw.size() * 4);
    cudaMemcpy(d_gw, h_gw.data(), h_gw.size() * 4, cudaMemcpyHostToDevice);

    std::vector<float> solo_row0;
    for (int rows : row_cases) {
        std::vector<float> h_kv((size_t) rows * (kStreams + 1) * E);
        std::vector<float> h_s_in((size_t) rows * kStreams * E);
        std::vector<float> h_keep((size_t) rows);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = det_val(50000 + i);
        for (size_t i = 0; i < h_s_in.size(); ++i) h_s_in[i] = det_val(900000 + i) * 2.f;
        for (int r = 0; r < rows; ++r) h_keep[(size_t) r] = (r % 5 == 3) ? 0.f : 1.f;

        float *d_kv = nullptr, *d_s = nullptr, *d_k = nullptr;
        cudaMalloc(&d_kv, h_kv.size() * 4);
        cudaMalloc(&d_s, h_s_in.size() * 4);
        cudaMalloc(&d_k, h_keep.size() * 4);
        cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_k, h_keep.data(), h_keep.size() * 4, cudaMemcpyHostToDevice);

        // Case 1: M4-Sparse mask {0, 0, 1}, tau=0.05, alpha=0.80
        cudaMemcpy(d_s, h_s_in.data(), h_s_in.size() * 4, cudaMemcpyHostToDevice);
        engram_graft_apply(d_kv, d_gw, d_k, rows, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f, d_s, nullptr);
        std::vector<float> h_gpu(h_s_in.size());
        cudaMemcpy(h_gpu.data(), d_s, h_s_in.size() * 4, cudaMemcpyDeviceToHost);

        std::vector<float> h_ref = h_s_in;
        cpu_engram_graft_apply(h_kv.data(), h_gw.data(), h_keep.data(), rows, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f,
                               h_ref.data());

        float max_abs = 0.f, max_s01 = 0.f, max_dead = 0.f;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < kStreams; ++c) {
                for (int i = 0; i < E; ++i) {
                    const size_t idx = ((size_t) r * kStreams + (size_t) c) * E + (size_t) i;
                    max_abs = std::max(max_abs, std::fabs(h_gpu[idx] - h_ref[idx]));
                    if (c < 2) max_s01 = std::max(max_s01, std::fabs(h_gpu[idx] - h_s_in[idx]));
                    if (h_keep[(size_t) r] == 0.f) max_dead = std::max(max_dead, std::fabs(h_gpu[idx] - h_s_in[idx]));
                }
            }
        }
        std::printf("parity rows=%3d smask=(0,0,1) tau=0.05: max_abs=%.3e s01_delta=%.1e dead_delta=%.1e\n", rows,
                    max_abs, max_s01, max_dead);
        check(max_abs < 1e-5f, "engram_graft_apply max_abs < 1e-5");
        check(max_s01 == 0.f, "masked streams 0 and 1 bitwise untouched");
        check(max_dead == 0.f, "keep=0 rows bitwise untouched");

        if (rows == 1) {
            solo_row0.assign(h_gpu.begin(), h_gpu.begin() + kStreams * E);
        } else {
            check(std::memcmp(solo_row0.data(), h_gpu.data(), (size_t) kStreams * E * 4) == 0,
                  "row 0 bitwise identical across batch sizes");
        }

        // Case 2: alpha=0 bit-exact identity
        cudaMemcpy(d_s, h_s_in.data(), h_s_in.size() * 4, cudaMemcpyHostToDevice);
        engram_graft_apply(d_kv, d_gw, d_k, rows, E, eps, 0.05f, 0.0f, 1.f, 1.f, 1.f, d_s, nullptr);
        cudaMemcpy(h_gpu.data(), d_s, h_s_in.size() * 4, cudaMemcpyDeviceToHost);
        check(std::memcmp(h_gpu.data(), h_s_in.data(), h_s_in.size() * 4) == 0, "alpha=0 bit-exact identity");

        cudaFree(d_kv);
        cudaFree(d_s);
        cudaFree(d_k);
    }
    cudaFree(d_gw);
}

void test_projection_and_cuda_graph() {
    constexpr int E = 3072;
    constexpr int row_dim = 6144;
    constexpr int kv_rows = (kStreams + 1) * E;
    constexpr float eps = 1e-5f;

    // Build deterministic Q8_0 adapter weights and gate weights.
    std::vector<uint16_t> h_w_f16((size_t) kv_rows * row_dim);
    for (size_t i = 0; i < h_w_f16.size(); ++i) h_w_f16[i] = bk::f16_from_f32(det_val(300000 + i) * 0.05f);
    std::vector<uint8_t> h_w_q8((size_t) kv_rows * (row_dim / 32) * 34);
    quantize_f16_to_q8_0(h_w_f16.data(), h_w_q8.data(), h_w_f16.size());

    std::vector<float> h_gw(kStreams * E);
    for (int i = 0; i < kStreams * E; ++i) h_gw[(size_t) i] = det_val(7000 + (uint64_t) i) * 0.5f;

    void* d_w_q8 = nullptr;
    int8_t* d_w_codes = nullptr;
    uint16_t* d_w_scales = nullptr;
    float* d_gw = nullptr;
    cudaMalloc(&d_w_q8, h_w_q8.size());
    cudaMalloc(&d_w_codes, (size_t) kv_rows * row_dim);
    cudaMalloc(&d_w_scales, pq8::scale_plane_bytes(kv_rows, row_dim));
    cudaMalloc(&d_gw, h_gw.size() * 4);
    cudaMemcpy(d_w_q8, h_w_q8.data(), h_w_q8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gw, h_gw.data(), h_gw.size() * 4, cudaMemcpyHostToDevice);
    pq8::from_q8_0(d_w_q8, 0, kv_rows, row_dim, d_w_codes, d_w_scales, nullptr);
    cudaDeviceSynchronize();

    // Compare decode MMVQ vs prefill::q8::gemm on rows=4, and test CUDA Graph capture/replay.
    constexpr int R = 4;
    std::vector<float> h_in((size_t) R * row_dim);
    std::vector<float> h_s0((size_t) R * kStreams * E);
    std::vector<float> h_keep(R, 1.f);
    for (size_t i = 0; i < h_in.size(); ++i) h_in[i] = det_val(11000 + i);
    for (size_t i = 0; i < h_s0.size(); ++i) h_s0[i] = det_val(22000 + i);

    float *d_in = nullptr, *d_kv_mmvq = nullptr, *d_kv_gemm = nullptr, *d_s_direct = nullptr, *d_s_graph = nullptr, *d_k = nullptr;
    void* d_q81 = nullptr;
    void* d_act = nullptr;
    cudaMalloc(&d_in, h_in.size() * 4);
    cudaMalloc(&d_kv_mmvq, (size_t) R * kv_rows * 4);
    cudaMalloc(&d_kv_gemm, (size_t) R * kv_rows * 4);
    cudaMalloc(&d_s_direct, h_s0.size() * 4);
    cudaMalloc(&d_s_graph, h_s0.size() * 4);
    cudaMalloc(&d_k, R * 4);
    cudaMalloc(&d_q81, (size_t) R * (row_dim / 32) * 36);
    cudaMalloc(&d_act, pq8::act_bytes(R, row_dim));

    cudaMemcpy(d_in, h_in.data(), h_in.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_keep.data(), R * 4, cudaMemcpyHostToDevice);

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    // Direct MMVQ + apply
    cudaMemcpyAsync(d_s_direct, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice, st);
    bk::native_quantize_q8_1(d_in, d_q81, row_dim, R, st);
    bk::native_q8_0_mmvq(d_w_q8, d_q81, d_kv_mmvq, row_dim, kv_rows, R, st);
    engram_graft_apply(d_kv_mmvq, d_gw, d_k, R, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f, d_s_direct, st);

    // Prefill Q8 GEMM parity against MMVQ
    pq8::quantize(d_in, R, row_dim, row_dim, d_act, st);
    pq8::gemm(d_w_codes, d_w_scales, kv_rows, row_dim, d_act, R, d_kv_gemm, kv_rows, pq8::Epilogue::Store, st);
    cudaStreamSynchronize(st);

    std::vector<float> kv_a((size_t) R * kv_rows), kv_b((size_t) R * kv_rows);
    cudaMemcpy(kv_a.data(), d_kv_mmvq, kv_a.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(kv_b.data(), d_kv_gemm, kv_b.size() * 4, cudaMemcpyDeviceToHost);
    float max_kv_diff = 0.f, max_kv_mag = 0.f;
    for (size_t i = 0; i < kv_a.size(); ++i) {
        max_kv_diff = std::max(max_kv_diff, std::fabs(kv_a[i] - kv_b[i]));
        max_kv_mag = std::max(max_kv_mag, std::fabs(kv_a[i]));
    }
    std::printf("projection MMVQ vs prefill::q8::gemm (R=%d): max_abs=%.3e (max_mag=%.3e)\n", R, max_kv_diff, max_kv_mag);
    check(max_kv_diff < 1e-2f * std::max(1.f, max_kv_mag), "MMVQ and prefill::q8::gemm agree");

    // Capture inside CUDA Graph and replay with updated inputs
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    bk::native_quantize_q8_1(d_in, d_q81, row_dim, R, st);
    bk::native_q8_0_mmvq(d_w_q8, d_q81, d_kv_mmvq, row_dim, kv_rows, R, st);
    engram_graft_apply(d_kv_mmvq, d_gw, d_k, R, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f, d_s_graph, st);
    check(cudaStreamEndCapture(st, &graph) == cudaSuccess, "CUDA graph end capture");
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "CUDA graph instantiate");

    cudaMemcpyAsync(d_s_graph, h_s0.data(), h_s0.size() * 4, cudaMemcpyHostToDevice, st);
    check(cudaGraphLaunch(exec, st) == cudaSuccess, "CUDA graph launch");
    cudaStreamSynchronize(st);

    std::vector<float> out_dir(h_s0.size()), out_gr(h_s0.size());
    cudaMemcpy(out_dir.data(), d_s_direct, out_dir.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(out_gr.data(), d_s_graph, out_gr.size() * 4, cudaMemcpyDeviceToHost);
    check(std::memcmp(out_dir.data(), out_gr.data(), out_dir.size() * 4) == 0, "CUDA graph replay bitwise identical");

    // Microbenchmark: engram_graft_apply + full projection+apply
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int bench_rows[] = {1, 4, 16, 256};
    for (int br : bench_rows) {
        float *b_in = nullptr, *b_kv = nullptr, *b_s = nullptr, *b_k = nullptr;
        void* b_act = nullptr;
        cudaMalloc(&b_in, (size_t) br * row_dim * 4);
        cudaMalloc(&b_kv, (size_t) br * kv_rows * 4);
        cudaMalloc(&b_s, (size_t) br * kStreams * E * 4);
        cudaMalloc(&b_k, (size_t) br * 4);
        cudaMalloc(&b_act, std::max((size_t) br * (row_dim / 32) * 36, pq8::act_bytes(br, row_dim)));
        cudaMemset(b_in, 0, (size_t) br * row_dim * 4);
        cudaMemset(b_kv, 0, (size_t) br * kv_rows * 4);
        cudaMemset(b_s, 0, (size_t) br * kStreams * E * 4);
        std::vector<float> ones((size_t) br, 1.f);
        cudaMemcpy(b_k, ones.data(), (size_t) br * 4, cudaMemcpyHostToDevice);

        constexpr int kWarm = 20, kIters = 200;
        for (int i = 0; i < kWarm; ++i)
            engram_graft_apply(b_kv, d_gw, b_k, br, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f, b_s, st);
        cudaEventRecord(e0, st);
        for (int i = 0; i < kIters; ++i)
            engram_graft_apply(b_kv, d_gw, b_k, br, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f, b_s, st);
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_apply = 0.f;
        cudaEventElapsedTime(&ms_apply, e0, e1);
        const double us_apply = (double) ms_apply * 1000.0 / kIters;

        auto run_full = [&]() {
            if (br <= 8) {
                bk::native_quantize_q8_1(b_in, b_act, row_dim, br, st);
                bk::native_q8_0_mmvq(d_w_q8, b_act, b_kv, row_dim, kv_rows, br, st);
            } else {
                pq8::quantize(b_in, br, row_dim, row_dim, b_act, st);
                pq8::gemm(d_w_codes, d_w_scales, kv_rows, row_dim, b_act, br, b_kv, kv_rows, pq8::Epilogue::Store, st);
            }
            engram_graft_apply(b_kv, d_gw, b_k, br, E, eps, 0.05f, 0.80f, 0.f, 0.f, 1.f, b_s, st);
        };
        for (int i = 0; i < kWarm; ++i) run_full();
        cudaEventRecord(e0, st);
        for (int i = 0; i < kIters; ++i) run_full();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms_full = 0.f;
        cudaEventElapsedTime(&ms_full, e0, e1);
        const double us_full = (double) ms_full * 1000.0 / kIters;
        const double gbps = (double) h_w_q8.size() / (us_full * 1e3);
        std::printf("microbench rows=%3d: apply=%.1f us  proj+apply=%.1f us (eff %.0f GB/s weights)\n", br, us_apply,
                    us_full, gbps);

        cudaFree(b_in);
        cudaFree(b_kv);
        cudaFree(b_s);
        cudaFree(b_k);
        cudaFree(b_act);
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    cudaFree(d_in);
    cudaFree(d_kv_mmvq);
    cudaFree(d_kv_gemm);
    cudaFree(d_s_direct);
    cudaFree(d_s_graph);
    cudaFree(d_k);
    cudaFree(d_q81);
    cudaFree(d_act);
    cudaFree(d_w_q8);
    cudaFree(d_w_codes);
    cudaFree(d_w_scales);
    cudaFree(d_gw);
}

}  // namespace

int main() {
    test_kernel_parity();
    test_projection_and_cuda_graph();
    if (g_fail == 0) {
        std::printf("mistral5_engram_graft_parity: ALL PASS\n");
        return 0;
    }
    std::printf("mistral5_engram_graft_parity: %d FAILED\n", g_fail);
    return 1;
}
