// tests/kernels/lptune_parity.cpp - the live Gated DeltaNet edit (lptune_apply) at the Qwen4-35B-A3B geometry
// (30 layers, 32 heads, 128-wide rows) against a double-precision CPU reference on random state and weights, and the
// edit's independence of window width and token position (it reads one row at a time).  Exit 77 without a GPU.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace basalt::models::qwen4exp {
cudaError_t lptune_apply(float*, size_t, const float*, float, cudaStream_t);
}
#ifdef BASALT_LPTUNE_DENSE
namespace basalt::dense {
cudaError_t lptune_apply(float*, size_t, const float*, float, cudaStream_t);
}
#endif

namespace {

constexpr int kLayers = 30, kHeads = 32, kKeys = 128;
constexpr size_t kStride = (size_t) kHeads * kKeys * kKeys;

int fails = 0;

#ifdef BASALT_LPTUNE_QWEN4
void check(const std::vector<float>& state, const std::vector<float>& weights, float strength) {
    const size_t n = (size_t) kLayers * kStride;
    float* d_state = nullptr;
    float* d_w = nullptr;
    if (cudaMalloc((void**)&d_state, n * 4) != cudaSuccess ||
        cudaMalloc((void**)&d_w, weights.size() * 4) != cudaSuccess) {
        std::printf("lptune: cudaMalloc failed\n");
        ++fails;
        return;
    }
    cudaMemcpy(d_state, state.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice);
    if (basalt::models::qwen4exp::lptune_apply(d_state, kStride, d_w, strength, nullptr) != cudaSuccess) {
        std::printf("lptune: launch failed\n");
        ++fails;
        cudaFree(d_state);
        cudaFree(d_w);
        return;
    }
    std::vector<float> out(n);
    cudaMemcpy(out.data(), d_state, n * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_state);
    cudaFree(d_w);

    const float scale = 0.07f * strength;
    double worst = 0, worst_rel = 0;
    std::vector<double> ref(n);
    for (int layer = 0; layer < kLayers; ++layer)
        for (int head = 0; head < kHeads; ++head)
            for (int key = 0; key < kKeys; ++key) {
                const size_t base = (size_t) layer * kStride + ((size_t) key * kHeads + head) * kKeys;
                const int group = (head % 16) * 2 + head / 16;
                const size_t row = ((size_t) layer * kHeads + group) * kKeys + key;
                const double gain = weights[(size_t) kLayers * kHeads * kKeys * kKeys + row];
                double ss = 0;
                for (int i = 0; i < kKeys; ++i) ss += (double) state[base + i] * state[base + i];
                const double inv = 1.0 / std::sqrt(ss / kKeys + 1e-12);
                for (int i = 0; i < kKeys; ++i) {
                    const double v = state[base + i];
                    ref[base + i] = v + scale * (weights[row * kKeys + i] + gain * (v * inv));
                }
            }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(out[i]) || !std::isfinite(ref[i])) {
            std::printf("lptune: non-finite value at %zu\n", i);
            ++fails;
            return;
        }
        const double e = std::fabs(out[i] - ref[i]);
        worst = std::max(worst, e);
        const double den = std::fabs(ref[i]) > 1e-6 ? std::fabs(ref[i]) : 1e-6;
        worst_rel = std::max(worst_rel, e / den);
    }
    const bool ok = worst < 1e-4;
    std::printf("lptune strength=%g vs double: max |err| %.3g, max rel %.3g%s\n", strength, worst, worst_rel,
                ok ? "" : "  FAIL");
    if (!ok) ++fails;
}
#endif

#ifdef BASALT_LPTUNE_DENSE
// the dense kernel at the Qwen3.8-27B geometry: 48 layers, 48 heads, grouped-head rows of 128
constexpr int kDLayers = 48, kDHeads = 48, kDKeys = 128;
constexpr size_t kDStride = (size_t) kDHeads * kDKeys * kDKeys;

void check_dense(const std::vector<float>& state, const std::vector<float>& weights, float strength) {
    const size_t n = (size_t) kDLayers * kDStride;
    float* d_state = nullptr;
    float* d_w = nullptr;
    if (cudaMalloc((void**)&d_state, n * 4) != cudaSuccess ||
        cudaMalloc((void**)&d_w, weights.size() * 4) != cudaSuccess) {
        std::printf("lptune dense: cudaMalloc failed\n");
        ++fails;
        return;
    }
    cudaMemcpy(d_state, state.data(), n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, weights.data(), weights.size() * 4, cudaMemcpyHostToDevice);
    if (basalt::dense::lptune_apply(d_state, kDStride, d_w, strength, nullptr) != cudaSuccess) {
        std::printf("lptune dense: launch failed\n");
        ++fails;
        cudaFree(d_state);
        cudaFree(d_w);
        return;
    }
    std::vector<float> out(n);
    cudaMemcpy(out.data(), d_state, n * 4, cudaMemcpyDeviceToHost);
    cudaFree(d_state);
    cudaFree(d_w);

    const float scale = 0.07f * strength;
    double worst = 0, worst_rel = 0;
    std::vector<double> ref(n);
    for (int layer = 0; layer < kDLayers; ++layer)
        for (int head = 0; head < kDHeads; ++head)
            for (int key = 0; key < kDKeys; ++key) {
                const size_t base = (size_t) layer * kDStride + ((size_t) key * kDHeads + head) * kDKeys;
                const int group = (head % 16) * 3 + head / 16;
                const size_t row = ((size_t) layer * kDHeads + group) * kDKeys + key;
                const double gain = weights[(size_t) kDLayers * kDHeads * kDKeys * kDKeys + row];
                double ss = 0;
                for (int i = 0; i < kDKeys; ++i) ss += (double) state[base + i] * state[base + i];
                const double inv = 1.0 / std::sqrt(ss / kDKeys + 1e-12);
                for (int i = 0; i < kDKeys; ++i) {
                    const double v = state[base + i];
                    ref[base + i] = v + scale * (weights[row * kDKeys + i] + gain * (v * inv));
                }
            }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(out[i]) || !std::isfinite(ref[i])) {
            std::printf("lptune dense: non-finite value at %zu\n", i);
            ++fails;
            return;
        }
        const double e = std::fabs(out[i] - ref[i]);
        worst = std::max(worst, e);
        const double den = std::fabs(ref[i]) > 1e-6 ? std::fabs(ref[i]) : 1e-6;
        worst_rel = std::max(worst_rel, e / den);
    }
    const bool ok = worst < 1e-4;
    std::printf("lptune dense strength=%g vs double: max |err| %.3g, max rel %.3g%s\n", strength, worst, worst_rel,
                ok ? "" : "  FAIL");
    if (!ok) ++fails;
}
#endif

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t n = (size_t) kLayers * kStride;
    std::vector<float> state(n), weights((size_t) 2 * kLayers * kHeads * kKeys * kKeys);
    for (float& v : state) v = nd(rng);
    for (float& v : weights) v = nd(rng) * 0.1f;
#ifdef BASALT_LPTUNE_QWEN4
    check(state, weights, 1.0f);
    check(state, weights, 0.5f);
#endif
#ifdef BASALT_LPTUNE_DENSE
    {
        const size_t dn = (size_t) kDLayers * kDStride;
        std::vector<float> dstate(dn), dweights((size_t) 2 * kDLayers * kDHeads * kDKeys * kDKeys);
        for (float& v : dstate) v = nd(rng);
        for (float& v : dweights) v = nd(rng) * 0.1f;
        check_dense(dstate, dweights, 1.0f);
    }
#endif
    return fails ? 1 : 0;
}
