// tests/models/qwen4exp/kernels/dflash2_tap_parity.cpp - the block drafter's taps (dflash2_tap.hpp) against host references,
// at Qwen4-35B-A3B's width (2048, four streams, five target slots side by side):
//   1. hc_mean: each row's stream mean, BITWISE the float sum in stream order times 1/hc, and against double precision.
//   2. hc_block_input: each row's mixed row copied BITWISE into its slot.
//   3. both write only their slot's columns of the rows asked for; a row's tap does not depend on the rows beside it
//      (one row at a time equals a whole window).

#include "basalt/models/qwen4exp/kernels/dflash2_tap.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    constexpr int N = 2048, HC = 4, SLOTS = 5, SLOT = 3;
    constexpr int64_t LD = (int64_t) SLOTS * N, kSentinel = 0x7fc00bad;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float sentinel;
    std::memcpy(&sentinel, &kSentinel, 4);

    for (const int T : {1, 7, 9, 64, 2048}) {
        std::printf("rows %d\n", T);
        std::vector<float> R((size_t) T * HC * N), mixed((size_t) T * N);
        for (auto& x : R) x = nd(rng) * 4.0f;
        for (auto& x : mixed) x = nd(rng);
        float *dR = dalloc<float>(R.size()), *dm = dalloc<float>(mixed.size());
        float *dout = dalloc<float>((size_t) T * LD), *drow = dalloc<float>((size_t) T * LD);
        ck(cudaMemcpy(dR, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "up R");
        ck(cudaMemcpy(dm, mixed.data(), mixed.size() * 4, cudaMemcpyHostToDevice), "up mixed");
        std::vector<float> fill((size_t) T * LD, sentinel), out((size_t) T * LD), row((size_t) T * LD);

        for (int mode = 0; mode < 2; ++mode) {
            ck(cudaMemcpy(dout, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice), "fill");
            ck(cudaMemcpy(drow, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice), "fill");
            if (mode == 0) {
                k::dflash2_tap(dR, T, HC, N, dout + SLOT * N, LD, nullptr);
                for (int r = 0; r < T; ++r)
                    k::dflash2_tap(dR + (size_t) r * HC * N, 1, HC, N, drow + r * LD + SLOT * N, LD, nullptr);
            } else {
                k::dflash2_tap_rows(dm, T, N, N, dout + SLOT * N, LD, nullptr);
                for (int r = 0; r < T; ++r)
                    k::dflash2_tap_rows(dm + (size_t) r * N, 1, N, N, drow + r * LD + SLOT * N, LD, nullptr);
            }
            ck(cudaDeviceSynchronize(), "tap");
            ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "down");
            ck(cudaMemcpy(row.data(), drow, row.size() * 4, cudaMemcpyDeviceToHost), "down");

            size_t bit_bad = 0, outside_bad = 0;
            double max_abs = 0.0, max_rel = 0.0;
            for (int r = 0; r < T; ++r)
                for (int64_t c = 0; c < LD; ++c) {
                    const float got = out[(size_t) (r * LD + c)];
                    if (c < SLOT * N || c >= (SLOT + 1) * N) {
                        if (std::memcmp(&got, &sentinel, 4) != 0) ++outside_bad;
                        continue;
                    }
                    const int64_t j = c - SLOT * N;
                    float want;
                    double ref;
                    if (mode == 0) {
                        const float* x = R.data() + (size_t) r * HC * N + j;
                        float s = x[0];
                        double sd = x[0];
                        for (int h = 1; h < HC; ++h) { s += x[(size_t) h * N]; sd += x[(size_t) h * N]; }
                        want = s * (1.0f / (float) HC);
                        ref = sd / HC;
                    } else {
                        want = mixed[(size_t) r * N + j];
                        ref = want;
                    }
                    if (std::memcmp(&got, &want, 4) != 0) ++bit_bad;
                    const double e = std::fabs((double) got - ref);
                    max_abs = std::fmax(max_abs, e);
                    max_rel = std::fmax(max_rel, e / std::fmax(std::fabs(ref), 1e-6));
                }
            const char* name = mode == 0 ? "hc_mean" : "hc_block_input";
            char what[128];
            std::snprintf(what, sizeof what, "%s: bitwise the host reference (%zu differ)", name, bit_bad);
            check(bit_bad == 0, what);
            std::snprintf(what, sizeof what, "%s: vs double max abs %.3g, max rel %.3g", name, max_abs, max_rel);
            check(max_abs < 1e-5, what);
            std::snprintf(what, sizeof what, "%s: other slots' columns untouched", name);
            check(outside_bad == 0, what);
            std::snprintf(what, sizeof what, "%s: one row at a time == the whole window, bitwise", name);
            check(std::memcmp(out.data(), row.data(), out.size() * 4) == 0, what);
        }
        cudaFree(dR); cudaFree(dm); cudaFree(dout); cudaFree(drow);
    }
    if (g_fail == 0) std::printf("PASS\n");
    else std::printf("FAIL (%d)\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
