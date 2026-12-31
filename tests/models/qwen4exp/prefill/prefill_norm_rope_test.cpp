// Prompt query/key normalization and rotation, including the split query projection and in-place keys.
#include "basalt/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

float widen(float x) { return x; }
float widen(uint16_t x) {
    const uint32_t u = (uint32_t) x << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T> bool check(int heads, int dim, bool split) {
    constexpr int rows = 37, pos = 5;
    const int stride = split ? dim * 2 : dim;
    std::mt19937 rng(17);
    std::vector<T> src(rows * heads * stride), dst(rows * heads * dim), single(heads * dim);
    std::vector<float> weight(dim);
    for (auto& w : weight) w = (int(rng() % 253) - 126) / 64.f;
    for (auto& x : src) {
        const float v = (int(rng() % 255) - 127) / 64.f;   // exact in BF16
        if constexpr (sizeof(T) == 2) {
            uint32_t u;
            std::memcpy(&u, &v, 4);
            x = (uint16_t) (u >> 16);
        } else x = v;
    }
    T *a, *b;
    float* w;
    ck(cudaMalloc(&a, src.size() * sizeof(T)));
    ck(cudaMalloc(&b, dst.size() * sizeof(T)));
    ck(cudaMalloc(&w, weight.size() * sizeof(float)));
    ck(cudaMemcpy(a, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(w, weight.data(), weight.size() * sizeof(float), cudaMemcpyHostToDevice));
    const basalt::kernels::RopeScaling scaling{};
    auto run = [&](int t, int n, T* out) {
        basalt::prefill::norm_rope(a + t * heads * stride, heads * stride, stride, out, heads * dim, dim, w, n,
                                    heads, dim, 1e-6f, pos + t, scaling, nullptr);
    };
    // Compare the row alone with its place in a chunk, including the final partial block of warps.
    const int t = rows - 1;
    run(t, 1, b);
    ck(cudaMemcpy(single.data(), b, single.size() * sizeof(T), cudaMemcpyDeviceToHost));
    run(0, rows, split ? b : a);
    ck(cudaMemcpy(dst.data(), split ? b : a, dst.size() * sizeof(T), cudaMemcpyDeviceToHost));
    ck(cudaFree(w));
    ck(cudaFree(b));
    ck(cudaFree(a));
    if (std::memcmp(single.data(), dst.data() + t * heads * dim, single.size() * sizeof(T))) return false;

    double max_abs = 0, max_rel = 0;
    for (int r = 0; r < rows * heads; ++r) {
        const T* x = src.data() + r * stride;
        double ss = 0;
        for (int c = 0; c < dim; ++c) ss += (double) widen(x[c]) * widen(x[c]);
        const double s = 1. / std::sqrt(ss / dim + 1e-6);
        for (int c = 0; c < dim; ++c) {
            double y = s * widen(x[c]) * weight[c];
            if (c < 64) {
                const int pair = c % 32;
                const double angle = (pos + r / heads) * std::pow(scaling.freq_base, -pair / 32.);
                const double other = s * widen(x[c ^ 32]) * weight[c ^ 32];
                y = y * std::cos(angle) + (c < 32 ? -other : other) * std::sin(angle);
            }
            const double err = std::abs(widen(dst[r * dim + c]) - y);
            const double tol = sizeof(T) == 2 ? 4e-3 : 0.;
            if (!(err <= 2e-4 + tol * std::abs(y))) return false;
            max_abs = std::max(max_abs, err);
            max_rel = std::max(max_rel, err / std::max(1e-3, std::abs(y)));
        }
    }
    uint64_t hash = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(dst.data());
    for (size_t i = 0; i < dst.size() * sizeof(T); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    std::printf("%zu-bit heads %d dim %d split %d CPU max abs %.4g rel (floor 1e-3) %.4g hash %016llx\n",
                8 * sizeof(T), heads, dim, split, max_abs, max_rel, (unsigned long long) hash);
    return true;
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
    for (int dim = 64; dim <= 256; dim += 32)
        if (!check<float>(5, dim, false) || !check<uint16_t>(5, dim, true)) return 1;
    const bool ok = check<uint16_t>(16, 256, true) && check<uint16_t>(2, 256, false) && check<float>(4, 128, false) &&
                    check<float>(24, 256, true);
    if (!ok) return 1;
    // Regression check: hand-off buffers pin when possible, fall back to 4 KiB-aligned pageable memory only on
    // known pin refusals, and propagate non-pin CUDA runtime errors with their diagnostic.
    {
        constexpr size_t kFloats = 16384;
        constexpr size_t kBytes = kFloats * sizeof(float);
        std::vector<float> src(kFloats), dst(kFloats, 0.0f);
        for (size_t i = 0; i < kFloats; ++i) src[i] = (float) ((int) (i % 97) - 48) * 0.125f;
        float *d_in = nullptr, *d_out = nullptr;
        ck(cudaMalloc((void**) &d_in, kBytes));
        ck(cudaMalloc((void**) &d_out, kBytes));
        ck(cudaMemcpy(d_in, src.data(), kBytes, cudaMemcpyHostToDevice));
        int bad = 0;
        for (const int sim : {(int) cudaSuccess, (int) cudaErrorMemoryAllocation, (int) cudaErrorOperatingSystem}) {
            float* hand = nullptr;
            bool pinned = false;
            std::string err;
            if (!basalt::prefill::alloc_hand_off_buffer(hand, pinned, kBytes, sim != 0 ? 1 : 0, err, sim) ||
                hand == nullptr) {
                std::fprintf(stderr, "hand-off buffer alloc failed (sim=%d): %s\n", sim, err.c_str());
                return 1;
            }
            if (sim != 0 && (pinned || ((uintptr_t) hand % 4096) != 0)) {
                std::fprintf(stderr, "pageable fallback hand-off buffer invalid (sim=%d pinned=%d)\n", sim, (int) pinned);
                return 1;
            }
            ck(cudaMemcpyAsync(hand, d_in, kBytes, cudaMemcpyDeviceToHost, nullptr));
            ck(cudaStreamSynchronize(nullptr));
            ck(cudaMemcpyAsync(d_out, hand, kBytes, cudaMemcpyHostToDevice, nullptr));
            ck(cudaStreamSynchronize(nullptr));
            ck(cudaMemcpy(dst.data(), d_out, kBytes, cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < kFloats; ++i) bad += dst[i] != src[i];
            basalt::prefill::free_hand_off_buffer(hand, pinned);
            if (hand != nullptr || pinned) {
                std::fprintf(stderr, "hand-off buffer free did not clear state\n");
                return 1;
            }
        }
        for (const int sim : {(int) cudaErrorInvalidValue, (int) cudaErrorNoDevice}) {
            float* hand = nullptr;
            bool pinned = false;
            std::string err;
            if (basalt::prefill::alloc_hand_off_buffer(hand, pinned, kBytes, 0, err, sim) || hand != nullptr || pinned ||
                err.empty()) {
                std::fprintf(stderr, "hand-off buffer unexpectedly recovered from non-pin error %d (err='%s')\n", sim,
                             err.c_str());
                return 1;
            }
        }
        ck(cudaFree(d_in));
        ck(cudaFree(d_out));
        std::printf("hand-off buffer pinned + pageable fallback + non-pin error guard: %d differences\n", bad);
        if (bad != 0) return 1;
    }
    return 0;
}
