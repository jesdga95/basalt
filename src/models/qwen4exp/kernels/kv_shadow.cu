// src/models/qwen4exp/kernels/kv_shadow.cu - dual-write FP16 shadow KV append and prefill commit kernels.
#include "basalt/models/qwen4exp/kernels/kv_shadow.hpp"
#include "kv_shadow.cuh"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_shadow: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__global__ void kv_shadow_append_f32_kernel(QsaShadowKv sh, int64_t pos0, int64_t T, const float* __restrict__ K,
                                            const float* __restrict__ V, int kv_heads, int head_dim,
                                            uint16_t* __restrict__ dst_chunk_k, uint16_t* __restrict__ dst_chunk_v) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= T * kv_heads) return;
    const int64_t t = row / kv_heads;
    const int h = (int) (row % kv_heads);
    const int64_t pos = pos0 + t;
    const size_t src_off = (size_t) row * (size_t) head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        if (K != nullptr) {
            const uint16_t kh = f16_from_f32(q8_1_finite(K[src_off + d]));
            shadow_write_side_elem(sh, false, pos, t, h, d, kv_heads, head_dim, kh, dst_chunk_k);
        }
        if (V != nullptr) {
            const uint16_t vh = f16_from_f32(q8_1_finite(V[src_off + d]));
            shadow_write_side_elem(sh, true, pos, t, h, d, kv_heads, head_dim, vh, dst_chunk_v);
        }
    }
}

__global__ void kv_shadow_append_bf16_kernel(QsaShadowKv sh, int64_t pos0, int64_t T, const uint16_t* __restrict__ K,
                                             const uint16_t* __restrict__ V, int kv_heads, int head_dim,
                                             uint16_t* __restrict__ dst_chunk_k, uint16_t* __restrict__ dst_chunk_v) {
    const int64_t row = (int64_t) blockIdx.x;
    if (row >= T * kv_heads) return;
    const int64_t t = row / kv_heads;
    const int h = (int) (row % kv_heads);
    const int64_t pos = pos0 + t;
    const size_t src_off = (size_t) row * (size_t) head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        if (K != nullptr) {
            const float kf = __uint_as_float((uint32_t) K[src_off + d] << 16);
            const uint16_t kh = f16_from_f32(q8_1_finite(kf));
            shadow_write_side_elem(sh, false, pos, t, h, d, kv_heads, head_dim, kh, dst_chunk_k);
        }
        if (V != nullptr) {
            const float vf = __uint_as_float((uint32_t) V[src_off + d] << 16);
            const uint16_t vh = f16_from_f32(q8_1_finite(vf));
            shadow_write_side_elem(sh, true, pos, t, h, d, kv_heads, head_dim, vh, dst_chunk_v);
        }
    }
}

__global__ void kv_shadow_append_step_kernel(QsaShadowKv sh, const int32_t* __restrict__ step,
                                             const float* __restrict__ kcur, const float* __restrict__ vcur,
                                             int kv_heads, int head_dim) {
    const int h = blockIdx.x;
    if (h >= kv_heads) return;
    const long long pos = (long long) __ldg(step + kStepPos);
    const size_t off = (size_t) h * (size_t) head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        shadow_write_elem(sh, pos, h, d, kv_heads, head_dim, kcur[off + d], vcur[off + d]);
    }
}

}  // namespace

void kv_shadow_append_f32(const QsaShadowKv& sh, int64_t p0, int64_t T, const float* k, const float* v,
                          const QsaShapes& s, void* stream, uint16_t* dst_chunk_k, uint16_t* dst_chunk_v) {
    if (!sh.enabled() || T <= 0 || (k == nullptr && v == nullptr)) return;
    const int threads = (int) std::min<int64_t>(s.head_dim, 256);
    kv_shadow_append_f32_kernel<<<(unsigned) (T * s.n_head_kv), (unsigned) threads, 0, (cudaStream_t) stream>>>(
        sh, p0, T, k, v, (int) s.n_head_kv, (int) s.head_dim, dst_chunk_k, dst_chunk_v);
    check("kv_shadow_append_f32");
}

void kv_shadow_append_bf16(const QsaShadowKv& sh, int64_t p0, int64_t T, const uint16_t* k, const uint16_t* v,
                           const QsaShapes& s, void* stream, uint16_t* dst_chunk_k, uint16_t* dst_chunk_v) {
    if (!sh.enabled() || T <= 0 || (k == nullptr && v == nullptr)) return;
    const int threads = (int) std::min<int64_t>(s.head_dim, 256);
    kv_shadow_append_bf16_kernel<<<(unsigned) (T * s.n_head_kv), (unsigned) threads, 0, (cudaStream_t) stream>>>(
        sh, p0, T, k, v, (int) s.n_head_kv, (int) s.head_dim, dst_chunk_k, dst_chunk_v);
    check("kv_shadow_append_bf16");
}

void kv_shadow_append_step(const QsaShadowKv& sh, const int32_t* step, const float* kcur, const float* vcur,
                           const QsaShapes& s, void* stream) {
    if (!sh.enabled()) return;
    const int threads = (int) std::min<int64_t>(s.head_dim, 256);
    kv_shadow_append_step_kernel<<<(unsigned) s.n_head_kv, (unsigned) threads, 0, (cudaStream_t) stream>>>(
        sh, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim);
    check("kv_shadow_append_step");
}

void kv_shadow_commit(const QsaShadowKv& sh, const uint16_t* chunk_k, const uint16_t* chunk_v, int64_t p0, int64_t T,
                      const QsaShapes& s, void* stream) {
    if (!sh.enabled() || sh.tail_len <= 0 || T <= 0 || chunk_k == nullptr || chunk_v == nullptr) return;
    const int64_t cap = (int64_t) sh.tail_cap();
    if (cap <= 0) return;
    const int64_t keep = std::min<int64_t>(T, cap);
    const int64_t first_t = T - keep;
    const int64_t first_pos = p0 + first_t;
    const int64_t ring_at = first_pos & (int64_t) sh.tail_mask;
    const int64_t part1 = std::min<int64_t>(keep, cap - ring_at);
    const int64_t part2 = keep - part1;
    const size_t row_elems = (size_t) s.n_head_kv * (size_t) s.head_dim;
    const size_t row_bytes = row_elems * sizeof(uint16_t);
    cudaStream_t cs = (cudaStream_t) stream;

    const auto copy_side = [&](uint16_t* ring_base, const uint16_t* src_base) {
        uint16_t* dst1 = ring_base + ((size_t) sh.sink_len + (size_t) ring_at) * row_elems;
        const uint16_t* src1 = src_base + (size_t) first_t * row_elems;
        if (cudaMemcpyAsync(dst1, src1, (size_t) part1 * row_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
            check("kv_shadow_commit part1");
        if (part2 > 0) {
            uint16_t* dst2 = ring_base + (size_t) sh.sink_len * row_elems;
            const uint16_t* src2 = src1 + (size_t) part1 * row_elems;
            if (cudaMemcpyAsync(dst2, src2, (size_t) part2 * row_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess)
                check("kv_shadow_commit part2");
        }
    };
    copy_side(sh.k, chunk_k);
    copy_side(sh.v, chunk_v);
}

}  // namespace basalt::kernels
