// src/models/qwen4exp/prefill/kernels_shared.inc - the prompt-chunk kernels and helpers that name no shape: compiled once, for
// the copies of kernels_body.inc of every shape.
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
// the residual rows R: BF16 in the prompt path (FP32 in the drafter's own pass)
__device__ __forceinline__ float bfv(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ float rv(float x) { return x; }
__device__ __forceinline__ float rv(uint16_t x) { return bfv(x); }
__device__ __forceinline__ float4 rv4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ float4 rv4(const uint16_t* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(bfv((uint16_t) u.x), bfv((uint16_t) (u.x >> 16)), bfv((uint16_t) u.y), bfv((uint16_t) (u.y >> 16)));
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
__device__ __forceinline__ uint16_t hf_sat(float f) { return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "prefill %s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// one element of a row held as FP32 or BF16
__device__ __forceinline__ float ld_el(const float* p) { return *p; }
__device__ __forceinline__ float ld_el(const uint16_t* p) { return bfv(*p); }
__device__ __forceinline__ void st_el(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_el(uint16_t* p, float v) { *p = bf(v); }

// The rows between their BF16 form (the first half of the FP32 allocation) and FP32, in place: elements [a, b) with
// b <= 2a read and write disjoint bytes, so widening runs the ranges from the top down and narrowing from the bottom up.
__global__ void r_widen_kernel(uint16_t* R, int64_t a, int64_t b) {
    const int64_t i = a + (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    const float x = bfv(R[i]);
    reinterpret_cast<float*>(R)[i] = x;
}

__global__ void r_narrow_kernel(uint16_t* R, int64_t a, int64_t b) {
    const int64_t i = a + (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    const uint16_t h = bf(reinterpret_cast<const float*>(R)[i]);
    R[i] = h;
}

// ---------------------------------------------------------------- MoE
template <int REG, int KT, bool NORM>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < KT; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * KT + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < KT) wout[t * KT + lane] = NORM ? selected / selected_sum : selected;
}

// fp16(silu(g) * u), saturated (hf_sat), of one row (a block of 128 threads), straight into the row of an int8 plane
// (prefill/i8_rows.cuh), as i8::quantize of those FP16 rows would write it
__global__ void __launch_bounds__(128) swiglu_pair_i8_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                                             int8_t* __restrict__ codes, float* __restrict__ scales,
                                                             int64_t width, float* __restrict__ amax_out = nullptr,
                                                             const float* __restrict__ amax_in = nullptr) {
    __shared__ float red[4];
    const int64_t r = blockIdx.x;
    const uint16_t* gr = g + r * width;
    const uint16_t* ur = u + r * width;
    auto four = [&](int64_t c, float (&v)[4]) {
        const uint2 a = *reinterpret_cast<const uint2*>(gr + c), b = *reinterpret_cast<const uint2*>(ur + c);
        const float ga[4] = {bfv((uint16_t) a.x), bfv((uint16_t) (a.x >> 16)), bfv((uint16_t) a.y), bfv((uint16_t) (a.y >> 16))};
        const float ub[4] = {bfv((uint16_t) b.x), bfv((uint16_t) (b.x >> 16)), bfv((uint16_t) b.y), bfv((uint16_t) (b.y >> 16))};
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(__ushort_as_half(hf_sat(ga[j] / (1.0f + __expf(-ga[j])) * ub[j])));
    };
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < width; c += 128 * 4) {
        float v[4];
        four(c, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    amax = i8::block_amax<128>(amax, red);
    if (amax_out != nullptr) {   // TP: this rank's half-row amax only
        if (threadIdx.x == 0) amax_out[r] = amax;
        return;
    }
    if (amax_in != nullptr) amax = fmaxf(amax_in[r], amax_in[gridDim.x + r]);   // the full row's (both ranks)
    const float inv = i8::row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < width; c += 128 * 4) {
        float v[4];
        four(c, v);
        i8::codes4(codes + r * width + c, v[0], v[1], v[2], v[3], inv);
    }
    if (threadIdx.x == 0) scales[r] = i8::row_scale(amax);
}

__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}

// TP: the int8 rows of FP16 values (the o-projection's plane, the attention epilogue's bits) with the full row's amax
__global__ void __launch_bounds__(256) tp_quant_rows_f16_kernel(const uint16_t* __restrict__ x16, int64_t width,
                                                                int8_t* __restrict__ codes, float* __restrict__ scales,
                                                                float* __restrict__ amax_out,
                                                                const float* __restrict__ amax_in) {
    __shared__ float red[8];
    const int64_t r = blockIdx.x;
    const uint16_t* row = x16 + r * width;
    float m = 0.0f;
    for (int64_t c = threadIdx.x; c < width; c += 256) m = fmaxf(m, fabsf(__half2float(__ushort_as_half(row[c]))));
    float amax = i8::block_amax<256>(m, red);
    if (amax_out != nullptr) {
        if (threadIdx.x == 0) amax_out[r] = amax;
        return;
    }
    amax = fmaxf(amax_in[r], amax_in[gridDim.x + r]);
    const float inv = i8::row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < width; c += 256 * 4) {
        float v[4];
        for (int j = 0; j < 4; ++j) v[j] = __half2float(__ushort_as_half(row[c + j]));
        i8::codes4(codes + r * width + c, v[0], v[1], v[2], v[3], inv);
    }
    if (threadIdx.x == 0) scales[r] = i8::row_scale(amax);
}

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

__global__ void route_count_kernel(const int32_t* __restrict__ ids, int64_t n, uint32_t* __restrict__ hist, int n_expert) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int32_t e = ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(hist + e, 1u);
    }
}

__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

}  // namespace
