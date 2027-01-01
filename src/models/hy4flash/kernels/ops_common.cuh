// src/models/hy4flash/kernels/ops_common.cuh - warp/block sum and output/gemv kernels extracted from ops.cu.
#pragma once

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// Block sum in a fixed order; every thread gets the result.
template <int N>
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < N / 32; ++i) r += red[i];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float sigmoidf(float v) { return 1.f / (1.f + expf(-v)); }

__global__ void mul_sigmoid_kernel(const float* __restrict__ g, float* __restrict__ x, int n) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= sigmoidf(g[i]);
}

// The projection only needs the Q8_1 codes and scales. Keep them separate so
// each lane can read 16 contiguous bytes of both the weights and the input.
__device__ __forceinline__ void output_gate_q8(const float* gate, const float* x, int8_t* codes, half* scales, int i) {
    const float v = x[i] * sigmoidf(gate[i]);
    float amax = fabsf(v);
#pragma unroll
    for (int d = 16; d; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, d));
    // native_mmvq.cu uses --use_fast_math, whereas the gate sigmoid here must
    // keep its precise arithmetic. Match the native divisions at half steps.
    const float scale = bk::q8_1_finite(amax * (1.f / 127.f));
    const float q = amax == 0.f ? 0.f : roundf(__fdividef(v, scale));
    codes[i] = int8_t(q > 127.f ? 127.f : q < -127.f ? -127.f : q);
    if ((i & 31) == 0) scales[i >> 5] = __float2half(scale);
}

__global__ void output_gate_q8_kernel(const float* gate, const float* x, int8_t* codes, half* scales) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    output_gate_q8(gate, x, codes, scales, int(blockIdx.x * blockDim.x + threadIdx.x));
}

// One warp per output row. Each pair of lanes covers one 32-value
// block. Preserve the four ordered FMA chains of native_q8_planes_mmvq:
// lanes 0, 2, 4, 6 accumulate blocks i, i+4, i+8, i+12 at each step.
template<int N>
__device__ __forceinline__ void output_dot(const int8_t* w, const half* ws, const int8_t* x, const half* xs,
                                          float* y, int cols, int row, int lane) {
    const int nb = cols / 32;
    const int8_t* wr = w + size_t(row) * cols + lane * 16;
    const half* sr = ws + size_t(row) * nb;
    float sums[N] = {};
    bk::pdl_launch_dependents();
    bk::pdl_wait();
#pragma unroll 4
    for (int k = 0; k < nb; k += 16) {
        const int j = k + (lane >> 1);
        const float dw = __half2float(__ldg(sr + j));
        const int4 a = __ldg(reinterpret_cast<const int4*>(wr + k * 32));
#pragma unroll
        for (int t = 0; t < N; ++t) {
            const int4 z = *reinterpret_cast<const int4*>(x + t * cols + k * 32 + lane * 16);
            int v = DP4A(a.x, z.x, DP4A(a.y, z.y, 0));
            v = DP4A(a.z, z.z, DP4A(a.w, z.w, v));
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float sc = __fmul_rn(dw, __half2float(xs[t * nb + j]));
            sums[t] = fmaf(sc, float(v), sums[t]);
#pragma unroll
            for (int i = 8; i < 32; i += 8) {
                const int vi = __shfl_down_sync(0xffffffffu, v, i);
                const float si = __shfl_down_sync(0xffffffffu, sc, i);
                sums[t] = fmaf(si, float(vi), sums[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float s01 = __fadd_rn(sums[t], __shfl_down_sync(0xffffffffu, sums[t], 2));
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 4);
        if (lane == 0) y[t * 3072 + row] = __fadd_rn(s01, s23);
    }
}

template<int N>
__global__ void __launch_bounds__(128) output_dot_kernel(const int8_t* w, const half* ws, const int8_t* x,
                                                        const half* xs, float* y, int cols) {
    output_dot<N>(w, ws, x, xs, y, cols, int(blockIdx.x) * 4 + int(threadIdx.x >> 5), int(threadIdx.x & 31));
}

template <bool SwiGlu>
__global__ void gated_q8_planes_vec4_kernel(const float* __restrict__ g, const float* __restrict__ x,
                                            int64_t rows, int64_t cols, int64_t sc_ld,
                                            int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const int64_t off = r * cols + (k << 5) + idx;
    const float4 gv = *reinterpret_cast<const float4*>(g + off);
    const float4 xv = *reinterpret_cast<const float4*>(x + off);
    float4 v;
    if constexpr (SwiGlu) {
        v = make_float4((gv.x / (1.f + expf(-gv.x))) * xv.x,
                        (gv.y / (1.f + expf(-gv.y))) * xv.y,
                        (gv.z / (1.f + expf(-gv.z))) * xv.z,
                        (gv.w / (1.f + expf(-gv.w))) * xv.w);
    } else {
        v = make_float4(xv.x * sigmoidf(gv.x), xv.y * sigmoidf(gv.y),
                        xv.z * sigmoidf(gv.z), xv.w * sigmoidf(gv.w));
    }
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + off) = q;
    basalt::prefill::q8::store_act_scale<8>(scales + k * sc_ld, r, rows, sc_ld, d);
}

// A warp per row.
__global__ void rows_gemv_kernel(const float* __restrict__ x, const float* __restrict__ gate, int n_expert, int n_embd,
                                 float scale, float* __restrict__ logits) {
    const int e = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = blockIdx.y;
    if (e >= n_expert) return;
    const float4* w = reinterpret_cast<const float4*>(gate + (size_t) e * n_embd);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t) t * n_embd);
    float acc = 0.f;
    for (int i = lane; i < n_embd / 4; i += 32) {
        const float4 a = xv[i], b = w[i];
        acc = fmaf(a.x, b.x, acc); acc = fmaf(a.y, b.y, acc); acc = fmaf(a.z, b.z, acc); acc = fmaf(a.w, b.w, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[(size_t) t * n_expert + e] = acc * scale;
}

__global__ void wsum_kernel(const float* const* __restrict__ rows, const float* __restrict__ w, int k, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float acc = 0.f;
    for (int e = 0; e < k; ++e) acc += w[t * k + e] * rows[t * k + e][i];
    out[(size_t) t * n + i] = acc;
}

template <int N>
struct PutWords {
    int w[N];
};

