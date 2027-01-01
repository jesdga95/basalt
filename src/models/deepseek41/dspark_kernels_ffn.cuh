// src/models/deepseek41/dspark_kernels_ffn.cuh - FFN, RoPE, and HC-mean kernels for dspark_kernels.cu.
// Included inside dspark_kernels.cu anonymous namespace.
#pragma once


constexpr int kRowsPerBlock = 8;        // one warp per output row
constexpr int kRowGroups = 4;           // rows per warp in k_down (32 output rows per block)
constexpr int kGateUpRowGroups = 8;     // rows per warp in k_gate_up (32 output rows = one q8_1 block per block)
constexpr int kLatentW = 512;
constexpr int kRopeW = 64;
constexpr int kMarkovRank = 256;

// q8_1 activations as the native quantizer writes them: per 32 values an fp16 scale (and sum), then 32 int8.
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

// One q8_1 block in shared memory with its bytes in the order an MXFP4 block's nibbles come (x[0], x[16], x[1],
// x[17], ...) and its scale; 48 bytes, so the lanes' 16-byte reads (one block each) do not share a bank.
struct XBlock {
    int4 lo, hi;
    float d;
    float pad[3];
};

// Stages `nb` q8_1 blocks into `xs` in nibble order.
__device__ __forceinline__ void stage_q8(const Q81* __restrict__ x, int nb, XBlock* xs) {
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const int* q = reinterpret_cast<const int*>(x[b].qs);
        int w[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int a = q[i], c = q[i + 4];   // x[4i..4i+3], x[4i+16..4i+19]
            w[2 * i] = (int) __byte_perm(a, c, 0x5140);
            w[2 * i + 1] = (int) __byte_perm(a, c, 0x7362);
        }
        xs[b].lo = make_int4(w[0], w[1], w[2], w[3]);
        xs[b].hi = make_int4(w[4], w[5], w[6], w[7]);
        xs[b].d = __low2float(x[b].ds);
    }
}

// The E2M1 values doubled as int8 (the block scale supplies the other factor of two), by magnitude code.
constexpr uint32_t kPos0 = 0x03020100u, kPos1 = 0x0c080604u;   //  0  1  2  3 |  4  6  8  12
constexpr uint32_t kNeg0 = 0xfdfeff00u, kNeg1 = 0xf4f8fafcu;   //  0 -1 -2 -3 | -4 -6 -8 -12

// The four nibbles in the low 16 bits of `q` as int8 values, in nibble order (the sign select is ggml's
// get_int_from_table_16; MIT, Copyright (c) 2023-2026 The ggml authors).
__device__ __forceinline__ int e2m1x4(uint32_t q) {
    const uint32_t pos = __byte_perm(kPos0, kPos1, q), neg = __byte_perm(kNeg0, kNeg1, q);
    return (int) __byte_perm(pos, neg, 0x3210 | ((q & 0x8888u) >> 1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// The words of one MXFP4 row in global memory (4-byte aligned, `nb` blocks of 17 bytes) a lane needs: blocks lane,
// lane + 32, ... A block starts at byte 17 * b, so its misalignment is b & 3. The caller pads the matrix by 16 bytes:
// the last block reads up to three bytes past its end.
template <int ITERS>
__device__ __forceinline__ void row_load(const unsigned char* row, int nb, int lane, uint32_t (&w)[ITERS][5]) {
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b < nb) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(row + ((size_t) b * kMxfp4BlockBytes & ~(size_t) 3));
#pragma unroll
            for (int k = 0; k < 5; ++k) w[it][k] = __ldg(p + k);
        }
    }
}

// Dot of a row row_load fetched with staged q8_1 activations; every lane gets the sum. A funnel shift lines each
// block's 16 nibble bytes up; their int8 values meet the activations in dp4a, the block's sum takes both scales.
template <int ITERS>
__device__ __forceinline__ float row_dot(const uint32_t (&w)[ITERS][5], const XBlock* xs, int nb, int lane) {
    float acc = 0.f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int b = lane + 32 * it;
        if (b >= nb) continue;
        const int sh = (b & 3) * 8;
        const float scale = mxfp4_scale((uint8_t) ((w[it][0] >> sh) & 0xff));
        const int4 lo = xs[b].lo, hi = xs[b].hi;
        const int xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        int s = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n = __funnelshift_rc(w[it][k], w[it][k + 1], sh + 8);   // nibble bytes 4k..4k+3
            s = __dp4a(e2m1x4(n), xw[2 * k], s);
            s = __dp4a(e2m1x4(n >> 16), xw[2 * k + 1], s);
        }
        acc += scale * (xs[b].d * (float) s);
    }
    return warp_sum(acc);
}

// Grid (n_ff / 32, pairs): the block's 8 warps are 4 rows x (gate, up), kGateUpRowGroups (8) times over the activation
// row it staged once; the next group's weights load while this one's dots run, and warp 0 quantizes the 32 outputs
// directly into one q8_1 block.
template <int ITERS>
__global__ void __launch_bounds__(256) k_gate_up(const unsigned char* __restrict__ gw,
                                                 const unsigned char* __restrict__ uw, int n_in, int n_ff,
                                                 const Q81* __restrict__ x, const int32_t* __restrict__ ids, int k,
                                                 float clamp, const int32_t* __restrict__ live, int live_stride,
                                                 kernels::Q81Fm* __restrict__ h_q8) {
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ float res[kGateUpRowGroups][8];
    const int nb = n_in / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y, t = pair / k, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (live) {
        const int lim = live_stride > 0 ? live[t / live_stride] : *live;
        const int loc = live_stride > 0 ? (t % live_stride) : t;
        if (loc >= lim) return;   // a row nothing reads
    }
    const int e = ids[pair];
    const int r0 = blockIdx.x * kGateUpRowGroups * (kRowsPerBlock / 2);
    const unsigned char* w0 = ((warp & 1) ? uw : gw) + ((size_t) e * n_ff + r0 + (warp >> 1)) * row_bytes;
    const size_t step = (size_t) (kRowsPerBlock / 2) * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8(x + (size_t) t * nb, nb, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kGateUpRowGroups; ++q) {
        if (q + 1 < kGateUpRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        const float v = row_dot<ITERS>(w[q & 1], xs, nb, lane);
        if (lane == 0) res[q][warp] = v;
    }
    __syncthreads();
    if (threadIdx.x < kGateUpRowGroups * (kRowsPerBlock / 2)) {
        const int q = threadIdx.x / (kRowsPerBlock / 2), i = threadIdx.x % (kRowsPerBlock / 2);
        const float g = fminf(res[q][2 * i], clamp);
        const float u = fminf(fmaxf(res[q][2 * i + 1], -clamp), clamp);
        const float hi = g / (1.f + __expf(-g)) * u;
        kernels::q8_1_store_fm(hi, h_q8, (size_t) pair * (size_t) (n_ff / 32) + (size_t) blockIdx.x, threadIdx.x);
    }
}

// Grid (n_out / (8 * kRowGroups), pairs): one warp per output row, kRowGroups rows per warp.
template <int ITERS>
__global__ void __launch_bounds__(256) k_down(const unsigned char* __restrict__ dw, int n_ff, int n_out,
                                              const Q81* __restrict__ h, const int32_t* __restrict__ ids, int k,
                                              const int32_t* __restrict__ live, int live_stride, float* __restrict__ d) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int nb = n_ff / kMxfp4BlockElems;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    XBlock* xs = reinterpret_cast<XBlock*>(smem);
    const int pair = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * kRowGroups * kRowsPerBlock + warp;
    if (live) {
        const int t = pair / k;
        const int lim = live_stride > 0 ? live[t / live_stride] : *live;
        const int loc = live_stride > 0 ? (t % live_stride) : t;
        if (loc >= lim) {   // a row nothing reads: zeros, so the sums after it stay finite
            if (lane == 0)
                for (int q = 0; q < kRowGroups; ++q) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = 0.f;
            return;
        }
    }
    const int e = ids[pair];
    const unsigned char* w0 = dw + ((size_t) e * n_out + r0) * row_bytes;
    const size_t step = (size_t) kRowsPerBlock * row_bytes;   // the warp's row of the next group
    uint32_t w[2][ITERS][5];
    row_load<ITERS>(w0, nb, lane, w[0]);
    stage_q8(h + (size_t) pair * nb, nb, xs);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kRowGroups; ++q) {
        if (q + 1 < kRowGroups) row_load<ITERS>(w0 + (q + 1) * step, nb, lane, w[(q + 1) & 1]);
        const float v = row_dot<ITERS>(w[q & 1], xs, nb, lane);
        if (lane == 0) d[(size_t) pair * n_out + r0 + q * kRowsPerBlock] = v;
    }
}

__global__ void k_combine(const float* d, const float* w, const float* shared,
                          int k, int n, float* __restrict__ out) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= n) return;
    float s = 0.f;
    for (int j = 0; j < k; ++j) s += w[t * k + j] * d[((size_t) t * k + j) * n + i];
    out[(size_t) t * n + i] = s + shared[(size_t) t * n + i];
}

__device__ float block_sum(float v, float* scratch) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += scratch[i];
    return t;
}

__global__ void k_kv_rope(const float* raw, const float* __restrict__ norm_w,
                          const int32_t* __restrict__ pos, float eps, const float* __restrict__ freq,
                          float* __restrict__ kv_out, __half* __restrict__ ring, int ring_slots) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ float sh[kLatentW];
    __shared__ float red[32];
    const int t = blockIdx.x, c = threadIdx.x;
    const float v = raw[(size_t) t * kLatentW + c];
    const float ss = block_sum(v * v, red);
    const float y = v * (1.0f / sqrtf(ss / kLatentW + eps)) * norm_w[c];
    sh[c] = y;
    __syncthreads();
    float o = y;
    if (c >= kLatentW - kRopeW) {
        const int p = (c - (kLatentW - kRopeW)) >> 1;
        const float x0 = sh[kLatentW - kRopeW + 2 * p], x1 = sh[kLatentW - kRopeW + 2 * p + 1];
        float s, co;
        sincosf((float) pos[t] * freq[p], &s, &co);
        o = (c & 1) ? x0 * s + x1 * co : x0 * co - x1 * s;
    }
    if (kv_out) kv_out[(size_t) t * kLatentW + c] = o;
    if (ring) ring[(size_t) (pos[t] % ring_slots) * kLatentW + c] = __float2half(o);
}

__global__ void k_hc_mean(const float* __restrict__ x, int n, float* __restrict__ out, int out_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t r = blockIdx.y;
    if (i >= n) return;
    const float* row = x + r * 4 * n;
    out[r * out_stride + i] = (row[i] + row[n + i] + row[2 * n + i] + row[3 * n + i]) * 0.25f;
}

