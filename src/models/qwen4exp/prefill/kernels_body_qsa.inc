// src/models/qwen4exp/prefill/kernels_body_qsa.inc - the QSA helper kernels of kernels_body.inc: included by it
// once per shape (Q4_NS, Q4_SHAPE), after the constants and helpers at its head.
namespace Q4_NS {
namespace {

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
// TAB: the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel does not contain the table read (merely skipping it at run time
// would change the compiled default path's results).
template <bool TAB>
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            basalt::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB && basalt::kernels::rope_tab_cs(rt, basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        basalt::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
// RMS normalization and RoPE, reading the query half of each row for a split projection.
// one element of a row held as FP32 or BF16
__device__ __forceinline__ float ld_el(const float* p) { return *p; }
__device__ __forceinline__ float ld_el(const uint16_t* p) { return bfv(*p); }
__device__ __forceinline__ void st_el(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_el(uint16_t* p, float v) { *p = bf(v); }
template <bool TAB, class ST, class DT>
__global__ void norm_rope_kernel(const ST* src, int64_t s_ld, int64_t s_hs, DT* dst, int64_t d_ld,
                                 int64_t d_hs, const float* __restrict__ w, int64_t heads, float eps, int64_t pos0,
                                 float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                                 float mscale, const int32_t* __restrict__ mtab, basalt::kernels::RopeTab rt, int cols, unsigned rows) {
    // Each warp keeps one head in registers. Reduce each group of 32 columns as in the block
    // reduction, then combine the eight partials in the same XOR order, padding with zero.
    const unsigned r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int c = threadIdx.x & 31;
    const int64_t t = r / heads, h = r % heads;
    const ST* x = src + t * s_ld + h * s_hs;
    DT* o = dst + t * d_ld + h * d_hs;
    float v[8], partial[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 32 + c;
        v[i] = col < cols ? ld_el(x + col) : 0.f;
        partial[i] = warp_sum(v[i] * v[i]);
    }
#pragma unroll
    for (int stride = 4; stride; stride >>= 1)
#pragma unroll
        for (int i = 0; i < stride; ++i) partial[i] += partial[i + stride];
    const float s = rsqrtf(partial[0] / (float) cols + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = i * 32 + c;
        if (col < cols) v[i] = s * v[i] * w[col];
    }
    const int pair = c;
    float cs, sn;
    if (!(TAB && basalt::kernels::rope_tab_cs(rt, basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, cs,
                                              sn))) {
        const float theta_extrap =
            (float) basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        basalt::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, cs, sn);
    }
    st_el(o + c, v[0] * cs - v[1] * sn);
    st_el(o + c + 32, v[0] * sn + v[1] * cs);
#pragma unroll
    for (int i = 2; i < 8; ++i) if (i * 32 + c < cols) st_el(o + i * 32 + c, v[i]);
}
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T, int64_t nh) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * nh * 256) return;
    const int64_t t = i / (nh * 256), h = (i / 256) % nh, d = i % 256;
    q[i] = qf[t * nh * 512 + h * 512 + d];
}
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T, int64_t nh) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * nh * 256) return;
    const int64_t t = i / (nh * 256), h = (i / 256) % nh, d = i % 256;
    o16[i] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * nh * 512 + h * 512 + 256 + d]))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
template <class KT>
__global__ void kv_append_kernel(const KT* __restrict__ K, const KT* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 basalt::kernels::KvHostPools host, basalt::kernels::KvHostPools stage, int n_head_kv) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = ld_el((is_v ? V : K) + t * (int64_t) (n_head_kv * 256) + kvh * 256 + d);
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * n_head_kv + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * n_head_kv + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(basalt::kernels::q8_1_finite(x));   // past fp16's max it would store inf
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    // as kv_q8's append: the value held to the finite half range, so no stored scale or dequantized value is inf
    const float xq = basalt::kernels::q8_1_finite(x);
    float a = fabsf(xq);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    // the shared finite-scale quantization, as kv_q8's append
    const basalt::kernels::q8_group gs = basalt::kernels::q8_group_quant(amax);
    int q = 0;
    if (gs.sf > 0.0f) { q = __float2int_rn(xq / gs.sf); q = q < -gs.qcap ? -gs.qcap : (q > gs.qcap ? gs.qcap : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = gs.sbits;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = gs.sbits;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = gs.sbits;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = hf(x[i]);
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = bf(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

}  // namespace
}  // namespace Q4_NS
