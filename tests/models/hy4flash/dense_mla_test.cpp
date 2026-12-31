// Q5_1 absorbed queries with graph-replayed positions and separate session caches.
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/models/hy4flash/kernels.hpp"
#include "models/hy4flash/dense_heads.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

using namespace basalt::models::hy4flash;
namespace {
void cu(cudaError_t e) {
    if (e != cudaSuccess) { std::printf("CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
template<class T> T* alloc(size_t n) {
    T* p = nullptr;
    cu(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
template<class T> T* upload(const std::vector<T>& v) {
    T* p = alloc<T>(v.size());
    cu(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template<class T> std::vector<T> read(const T* p, size_t n) {
    std::vector<T> v(n);
    cu(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
// Before the device-position API exists this exercises the captured host-position bug.
template<class C> void prepare_positions(const float* q, const float* qa, const float* kv, const float* norm,
                                         const MlaArgs& a, const int32_t* pos, int n, int ring,
                                         float* out, C* cache, cudaStream_t st) {
    if constexpr (requires { mla_prepare(q, qa, kv, norm, a, pos, n, ring, out, cache, st); })
        mla_prepare(q, qa, kv, norm, a, pos, n, ring, out, cache, st);
    else
        mla_prepare(q, qa, kv, norm, a, n == 2 ? 2 : 7, n, ring, out, cache, st);
}
struct Error {
    double abs = 0, rel = 0;
    void add(double got, double ref, double atol, double rtol) {
        const double e = std::abs(got - ref);
        abs = std::max(abs, e);
        rel = std::max(rel, e / std::max(1e-3, std::abs(ref)));
        if (!std::isfinite(got) || e > atol + rtol * std::abs(ref)) {
            std::printf("FAIL CPU reference got=%.9g ref=%.9g error=%.9g\n", got, ref, e);
            std::exit(2);
        }
    }
};
template<class C> void run(KvRow format, int ring, bool mrope) {
    constexpr int H = 32, T = 3, K = 192, N = 512, Q = 256, W = 576, cap = 64;
    MlaArgs a;
    a.heads = H;
    a.row = format;
    a.sec_h = 4;
    a.sec_w = 3;
    std::mt19937 rng(273);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> weights(H * N * K), q(T * H * Q), kv(T * W), norm(N);
    for (float& v : weights) v = random(rng) * 0.125f;
    for (float& v : q) v = random(rng);
    for (float& v : kv) v = random(rng);
    for (float& v : norm) v = 1 + random(rng) * 0.1f;
    const size_t rb = K / 32 * 24;
    std::vector<uint8_t> quant(H * N * rb);
    ggml_get_type_traits(GGML_TYPE_Q5_1)->from_float_ref(weights.data(), quant.data(), weights.size());
    for (int r = 0; r < H * N; ++r)
        for (int b = 0; b < K / 32; ++b)
            basalt::dequantize_q5_1(quant.data() + r * rb + b * 24, weights.data() + r * K + b * 32);
    std::vector<int32_t> axes(cap * 3);
    for (int p = 0; p < cap; ++p) { axes[p * 3] = p + 1; axes[p * 3 + 1] = p * 2 + 3; axes[p * 3 + 2] = p / 2 + 5; }
    auto* da = upload(axes);
    if (mrope) a.cell_rope = da;
    auto* dw = upload(quant);
    auto* dq = upload(q);
    auto* dk = upload(kv);
    auto* dn = upload(norm);
    auto* dp = alloc<int32_t>(T);
    auto* dxq = alloc<uint8_t>(basalt::kernels::native_q8_1_bytes(K) * H * T);
    auto* dqa = alloc<float>(T * H * N);
    auto* out = alloc<float>(T * H * W);
    auto* ref = alloc<float>(T * H * W);
    const size_t cache_bytes = cap * kv_row_bytes(format);
    C *c0 = alloc<C>(cache_bytes / sizeof(C)), *c1 = alloc<C>(cache_bytes / sizeof(C));
    C *r0 = alloc<C>(cache_bytes / sizeof(C)), *r1 = alloc<C>(cache_bytes / sizeof(C));
    cudaStream_t st = nullptr;
    cu(cudaStreamCreate(&st));
    auto launch = [&] {
        dense::heads_mmvq(7, dw, dq, Q, H * Q, H, N, K, T, dqa, dxq, st);
        // Two sessions: token rows [0,2) and [2,3), each with its own cache and device positions.
        prepare_positions(dq, dqa, dk, dn, a, dp, 2, ring, out, c0, st);
        prepare_positions(dq + 2 * H * Q, dqa + 2 * H * N, dk + 2 * W, dn, a, dp + 2, 1, ring,
                          out + 2 * H * W, c1, st);
    };
    std::vector<int32_t> pos{2, 3, 7};
    cu(cudaMemcpy(dp, pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    launch(); // Load native modules before graph capture.
    cu(cudaStreamSynchronize(st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cu(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    launch();
    cu(cudaStreamEndCapture(st, &graph));
    cu(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    Error product, rotation, cache;
    for (int replay = 0; replay < 2; ++replay) {
        if (replay) pos = {10, 11, 20}; // Wrap the ring; positions change without recapturing.
        cu(cudaMemcpyAsync(dp, pos.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        for (C* p : {c0, c1, r0, r1}) cu(cudaMemsetAsync(p, 0xa5, cache_bytes, st));
        cu(cudaGraphLaunch(exec, st));
        for (int t = 0; t < T; ++t)
            mla_prepare(dq + t * H * Q, dqa + t * H * N, dk + t * W, dn, a, pos[t], 1, ring,
                        ref + t * H * W, t < 2 ? r0 : r1, st);
        cu(cudaStreamSynchronize(st));
        const auto got = read(out, T * H * W), expected = read(ref, T * H * W);
        if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(float)) ||
            read(reinterpret_cast<uint8_t*>(c0), cache_bytes) != read(reinterpret_cast<uint8_t*>(r0), cache_bytes) ||
            read(reinterpret_cast<uint8_t*>(c1), cache_bytes) != read(reinterpret_cast<uint8_t*>(r1), cache_bytes)) {
            std::printf("FAIL graph positions/segmented cache format=%s ring=%d mrope=%d replay=%d\n", kv_row_name(format), ring, mrope, replay);
            std::exit(3);
        }
        auto rotate = [&](const float* p, int position, int i) {
            const int axis = !mrope ? position : axes[position * 3 +
                (i % 3 == 1 && i < 3 * a.sec_h ? 1 : i % 3 == 2 && i < 3 * a.sec_w ? 2 : 0)];
            const double theta = axis * std::pow(double(a.rope_base), -2.0 * i / a.rope);
            return std::pair<double, double>{p[2 * i] * std::cos(theta) - p[2 * i + 1] * std::sin(theta),
                                            p[2 * i] * std::sin(theta) + p[2 * i + 1] * std::cos(theta)};
        };
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                for (int n = 0; n < N; ++n) {
                    double dot = 0;
                    for (int k = 0; k < K; ++k) dot += double(weights[(h * N + n) * K + k]) * q[(t * H + h) * Q + k];
                    product.add(got[(t * H + h) * W + n], dot, 0.025, 0.015);
                }
                for (int i = 0; i < a.rope / 2; ++i) {
                    const auto [v0, v1] = rotate(q.data() + (t * H + h) * Q + K, pos[t], i);
                    rotation.add(got[(t * H + h) * W + N + 2 * i], v0, 3e-5, 3e-5);
                    rotation.add(got[(t * H + h) * W + N + 2 * i + 1], v1, 3e-5, 3e-5);
                }
            }
            // Independently check uncompressed cache values; packed bytes match the existing int-position kernel above.
            if constexpr (!std::is_same_v<C, uint8_t>) {
                const auto cells = read(t < 2 ? c0 : c1, cache_bytes / sizeof(C));
                const int cell = ring ? pos[t] % ring : pos[t];
                double ss = 0;
                for (int n = 0; n < N; ++n) ss += double(kv[t * W + n]) * kv[t * W + n];
                const double inv = 1 / std::sqrt(ss / N + a.rms_eps);
                auto check_cache = [&](int n, double value) {
                    double v;
                    if constexpr (std::is_same_v<C, float>) v = cells[cell * W + n];
                    else v = basalt::fp16_to_fp32(cells[cell * W + n]);
                    cache.add(v, value, 6e-5, std::is_same_v<C, float> ? 3e-5 : 1e-3);
                };
                for (int n = 0; n < N; ++n) check_cache(n, kv[t * W + n] * inv * norm[n]);
                for (int i = 0; i < a.rope / 2; ++i) {
                    const auto [v0, v1] = rotate(kv.data() + t * W + N, pos[t], i);
                    check_cache(N + 2 * i, v0); check_cache(N + 2 * i + 1, v1);
                }
            }
        }
    }
    std::printf("PASS Q5_1 MLA %s ring=%d mrope=%d graph_replays=2 segments=2 legacy_exact=1 "
                "product_abs=%.9g product_rel=%.9g rope_abs=%.9g cache_abs=%.9g\n",
                kv_row_name(format), ring, mrope, product.abs, product.rel, rotation.abs, cache.abs);
    cu(cudaGraphExecDestroy(exec)); cu(cudaGraphDestroy(graph)); cu(cudaStreamDestroy(st));
    void* allocations[] = {da, dw, dq, dk, dn, dp, dxq, dqa, out, ref, c0, c1, r0, r1};
    for (void* p : allocations) cu(cudaFree(p));
}
} // namespace
int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || !n) return 77;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (int ring : {0, 11}) for (bool mrope : {false, true}) {
        run<float>(KvRow::F32, ring, mrope);
        run<uint16_t>(KvRow::Fp16, ring, mrope);
        for (KvRow row : {KvRow::Fp8, KvRow::Int8, KvRow::Nvfp4}) run<uint8_t>(row, ring, mrope);
    }
    return 0;
}
