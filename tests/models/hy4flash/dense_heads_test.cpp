// Batched heads against the prior single-head calls and an independent CPU reference.
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/hy4flash/dense_heads.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
static void cu(cudaError_t status) {
    if (status != cudaSuccess) { std::puts(cudaGetErrorString(status)); std::exit(20); }
}
static void legacy(int type, const void* w, const float* x, int hs, int ts, int H, int N, int K, int R,
                   float* y, void* q, void* stream) {
    const size_t mat = bk::native_mmvq_weight_bytes(type, K, N);
    for (int t = 0; t < R; ++t) for (int h = 0; h < H; ++h) {
        bk::native_quantize_q8_1(x + (size_t) t * ts + (size_t) h * hs, q, K, 1, stream);
        bk::native_mmvq(type, (const uint8_t*) w + (size_t) h * mat, q,
                        y + ((size_t) t * H + h) * N, K, N, 1, stream);
    }
}
static double timed(cudaGraphExec_t graph, cudaStream_t stream) {
    cudaEvent_t begin, end;
    cu(cudaEventCreate(&begin)); cu(cudaEventCreate(&end));
    for (int i = 0; i < 10; ++i) cu(cudaGraphLaunch(graph, stream));
    cu(cudaEventRecord(begin, stream));
    constexpr int repeats = 100;
    for (int i = 0; i < repeats; ++i) cu(cudaGraphLaunch(graph, stream));
    cu(cudaEventRecord(end, stream)); cu(cudaEventSynchronize(end));
    float ms = 0; cu(cudaEventElapsedTime(&ms, begin, end));
    cu(cudaEventDestroy(begin)); cu(cudaEventDestroy(end));
    return ms * 1000.0 / repeats;
}
static void run(int type, int K, int N, int H, int R, int padding, bool bench) {
    using basalt::models::hy4flash::dense::heads_mmvq;
    const int hs = K + padding, ts = H * hs + 16;
    const auto* tr = ggml_get_type_traits((ggml_type) type);
    const size_t rb = ggml_row_size((ggml_type) type, K), mat = rb * N;
    std::vector<float> raw((size_t) H * N * K), x((size_t) R * ts), out((size_t) R * H * N), old(out.size()), one(H * N), row(K);
    std::mt19937 rng(127 + type + R);
    std::uniform_real_distribution<float> random(-1.0f, 1.0f);
    for (float& v : raw) v = random(rng) * 0.125f;
    for (float& v : x) v = random(rng);
    std::fill_n(x.begin(), 32, 0.f);
    for (int i = 32; i < 64; ++i) x[i] = float(i - 32) * 0.5f / 127.f;
    std::vector<uint8_t> w(mat * H);
    tr->from_float_ref(raw.data(), w.data(), raw.size());
    cudaStream_t stream = nullptr; cu(cudaStreamCreate(&stream));
    void *dw = nullptr, *dx = nullptr, *dy = nullptr, *dq = nullptr, *dold = nullptr, *d1 = nullptr;
    const size_t qb = bk::native_q8_1_bytes(K) * H * R;
    cu(cudaMalloc(&dw, w.size())); cu(cudaMalloc(&dx, x.size() * 4)); cu(cudaMalloc(&dy, out.size() * 4));
    cu(cudaMalloc(&dq, qb + 64)); cu(cudaMalloc(&dold, out.size() * 4)); cu(cudaMalloc(&d1, one.size() * 4));
    cu(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    cu(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    cu(cudaMemset(dq, 0xA5, qb + 64));
    const auto old_call = [&] { legacy(type, dw, (const float*) dx, hs, ts, H, N, K, R, (float*) dold, dq, stream); };
    const auto new_call = [&] { heads_mmvq(type, dw, (const float*) dx, hs, ts, H, N, K, R, (float*) dy, dq, stream); };
    old_call(); new_call(); cu(cudaStreamSynchronize(stream));
    cu(cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost));
    cu(cudaMemcpy(old.data(), dold, old.size() * 4, cudaMemcpyDeviceToHost));
    if (std::memcmp(out.data(), old.data(), out.size() * 4)) {
        double max = 0; for (size_t i = 0; i < out.size(); ++i) max = std::max(max, double(std::fabs(out[i] - old[i])));
        std::printf("FAIL old bits type=%d K=%d N=%d H=%d R=%d max_abs=%g\n", type, K, N, H, R, max); std::exit(21);
    }
    std::vector<uint8_t> guard(64); cu(cudaMemcpy(guard.data(), (uint8_t*) dq + qb, 64, cudaMemcpyDeviceToHost));
    if (!std::all_of(guard.begin(), guard.end(), [](uint8_t v) { return v == 0xA5; })) std::exit(22);
    double abs_max = 0, ref_max = 0;
    for (int t = 0; t < R; ++t) for (int h = 0; h < H; ++h) for (int n = 0; n < N; ++n) {
        const auto* p = w.data() + h * mat + n * rb;
        if (type == 7) for (int b = 0; b < K / 32; ++b) basalt::dequantize_q5_1(p + b * 24, row.data() + b * 32);
        else for (int b = 0; b < K / 256; ++b) basalt::dequantize_q6_K(p + b * 210, row.data() + b * 256);
        double ref = 0; for (int k = 0; k < K; ++k) ref += double(row[k]) * x[(size_t) t * ts + h * hs + k];
        const float got = out[((size_t) t * H + h) * N + n];
        const double error = std::abs(got - ref);
        abs_max = std::max(abs_max, error); ref_max = std::max(ref_max, std::fabs(ref));
        if (!std::isfinite(got) || error > 0.025 + 0.015 * std::abs(ref)) std::exit(23);
    }
    for (int t = 0; t < R; ++t) {
        heads_mmvq(type, dw, (const float*) dx + (size_t) t * ts, hs, ts, H, N, K, 1, (float*) d1, dq, stream);
        cu(cudaStreamSynchronize(stream)); cu(cudaMemcpy(one.data(), d1, one.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(one.data(), out.data() + (size_t) t * one.size(), one.size() * 4)) std::exit(24);
    }
    // Graph replay must track new inputs, not the activations present during capture.
    cudaGraph_t graph; cudaGraphExec_t exec;
    cu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); new_call();
    cu(cudaStreamEndCapture(stream, &graph)); cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
        std::rotate(x.begin(), x.begin() + ts, x.end());
        cu(cudaMemcpyAsync(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice, stream)); old_call();
        cu(cudaGraphLaunch(exec, stream)); cu(cudaStreamSynchronize(stream));
        cu(cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost));
        cu(cudaMemcpy(old.data(), dold, old.size() * 4, cudaMemcpyDeviceToHost));
        if (std::memcmp(out.data(), old.data(), out.size() * 4)) std::exit(25);
    }
    std::printf("PASS type=%d K=%d N=%d H=%d R=%d padding=%d old=bit-exact CPU max_abs=%.9g peak_rel=%.9g split=exact graph=exact guard=ok\n",
                type, K, N, H, R, padding, abs_max, abs_max / std::max(ref_max, 1e-30));
    if (bench) {
        cudaGraph_t old_graph; cudaGraphExec_t old_exec;
        cu(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)); old_call();
        cu(cudaStreamEndCapture(stream, &old_graph)); cu(cudaGraphInstantiate(&old_exec, old_graph, nullptr, nullptr, 0));
        const double a1 = timed(old_exec, stream), b1 = timed(exec, stream), b2 = timed(exec, stream), a2 = timed(old_exec, stream);
        const double bytes = double(w.size()) * R + double(R) * H * (K + N) * 4;
        const double candidate = (b1 + b2) / 2;
        std::printf("BENCH type=%d K=%d N=%d H=%d R=%d graph ABBA_us=%.3f,%.3f,%.3f,%.3f speedup=%.2fx candidate_logical_GBs=%.3f\n",
                    type, K, N, H, R, a1, b1, b2, a2, (a1 + a2) / (b1 + b2), bytes / (candidate * 1000));
        cu(cudaGraphExecDestroy(old_exec)); cu(cudaGraphDestroy(old_graph));
    }
    cu(cudaGraphExecDestroy(exec)); cu(cudaGraphDestroy(graph));
    cu(cudaFree(dw)); cu(cudaFree(dx)); cu(cudaFree(dy)); cu(cudaFree(dq)); cu(cudaFree(dold)); cu(cudaFree(d1));
    cu(cudaStreamDestroy(stream));
}
int main(int argc, char** argv) {
    int n = 0; if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    if (bk::native_heads_mmvq(8, nullptr, nullptr, 0, 0, 0, 0, 0, 0, nullptr, nullptr, nullptr)) return 1;
    for (int heads : {32, 64}) for (int rows : {1, 2, 3, 8, 9}) {
        const bool time = bench && (rows == 1 || rows == 8);
        run(7, 192, 512, heads, rows, 64, time);
        run(14, 512, 256, heads, rows, 0, time);
    }
    run(7, 192, 5, 3, 9, 64, false);
    run(14, 512, 5, 3, 9, 0, false);
    run(14, 1024, 5, 3, 3, 32, false);
    return 0;
}
