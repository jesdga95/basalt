// tests/kernels/q8_gemm_fixture.hpp - the Q8_0 weights of the prefill::q8 tests: ggml blocks from floats and their
// planes and column-major scales on the GPU.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/q8_gemm.hpp"

namespace q8_fixture {

struct alignas(2) block_q8_0 { uint16_t d; int8_t qs[32]; };
static_assert(sizeof(block_q8_0) == 34);

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void make_q8_0(const std::vector<float>& w_f32, int64_t rows, int64_t cols, std::vector<block_q8_0>& out) {
    const int64_t nb = cols / 32;
    out.resize((size_t) (rows * nb));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < nb; ++b) {
            const float* p = &w_f32[(size_t) (r * cols + b * 32)];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
            const float d = amax / 127.0f;
            const __half dh = __float2half(d);
            const float d_eff = __half2float(dh);
            const float id = d_eff > 0.0f ? (1.0f / d_eff) : 0.0f;
            block_q8_0 blk{};
            std::memcpy(&blk.d, &dh, sizeof(blk.d));
            for (int i = 0; i < 32; ++i) {
                int q = (int) std::lrintf(p[i] * id);
                q = std::max(-127, std::min(127, q));
                blk.qs[i] = (int8_t) q;
            }
            out[(size_t) (r * nb + b)] = blk;
        }
    }
}

// One row of activations as q8::quantize rounds it: int8 codes and one scale a block of 32.
inline void quantize_row_q8(const float* x, int64_t cols, int8_t* q, float* d) {
    for (int64_t b = 0; b < cols / 32; ++b) {
        const float* p = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(p[i]));
        d[b] = amax * (1.0f / 127.0f);
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        for (int i = 0; i < 32; ++i) q[b * 32 + i] = (int8_t) std::lrintf(p[i] * id);
    }
}

// The CPU reference of one output: a quantized activation row (quantize_row_q8) against one weight row of `nb` Q8_0
// blocks, each block's integer dot scaled and summed in double.
inline double dot_q8_double(const int8_t* q, const float* d, const block_q8_0* w, int64_t nb) {
    double s = 0.0;
    for (int64_t b = 0; b < nb; ++b) {
        int idot = 0;
        for (int i = 0; i < 32; ++i) idot += (int) q[b * 32 + i] * (int) w[b].qs[i];
        s += (double) idot * ((double) d[b] * (double) __half2float(__ushort_as_half(w[b].d)));
    }
    return s;
}

struct GpuWeight {
    void* planes = nullptr;
    uint16_t* scales_t = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;

    void init(const std::vector<block_q8_0>& blocks, int64_t r, int64_t c) {
        rows = r;
        cols = c;
        void* d_raw = nullptr;
        ck(cudaMalloc(&d_raw, blocks.size() * sizeof(block_q8_0)), "malloc raw");
        ck(cudaMemcpy(d_raw, blocks.data(), blocks.size() * sizeof(block_q8_0), cudaMemcpyHostToDevice), "cpy raw");
        ck(cudaMalloc(&planes, (size_t)(r * (c / 32) * 34)), "malloc planes");
        basalt::kernels::wgemm::q8_planes(d_raw, r, c, planes, nullptr);
        ck(cudaFree(d_raw), "free raw");
        ck(cudaMalloc(&scales_t, basalt::prefill::q8::scale_plane_bytes(r, c)), "malloc scales_t");
        const uint16_t* row_sc = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(planes) + r * c);
        basalt::prefill::q8::transpose_scales(row_sc, r, c, scales_t, nullptr);
        ck(cudaDeviceSynchronize(), "sync init");
    }

    const int8_t* codes() const { return static_cast<const int8_t*>(planes); }

    void destroy() {
        if (planes) cudaFree(planes);
        if (scales_t) cudaFree(scales_t);
        planes = nullptr;
        scales_t = nullptr;
    }
};

}  // namespace q8_fixture
