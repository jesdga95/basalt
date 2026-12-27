// src/models/qwen4exp/prefill/kernels_body_moe.inc - the MoE kernels of kernels_body.inc: included by it
// once per shape (Q4_NS, Q4_SHAPE), after the constants and helpers at its head.
namespace Q4_NS {
namespace {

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
// Pack blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales [2560][10] f16
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) 2 * FF * (N / 4), O_GU_SC = O_D_CODES + (size_t) N * (FF / 4),
                     O_D_SC = O_GU_SC + (size_t) 2 * FF * (N / 64) * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = 2LL * FF * (N / 4), n_d = 1LL * N * (FF / 4);
    if (i < n_gu) {
        const int64_t row = i / (N / 4), byte = i % (N / 4);
        const uint8_t c = blob[row * (N / 4) + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * (N / 64) + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * N + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / (FF / 4), byte = j % (FF / 4);
        const uint8_t c = blob[O_D_CODES + row * (FF / 4) + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * (FF / 64) + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * FF + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * 2 * FF + 2 * k], u = gu[r * 2 * FF + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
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
template <int KT, bool PEER_ACC>
__device__ __forceinline__ void moe_combine_stage(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                                  const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                                  const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t i,
                                                  int k_dyn, const float* __restrict__ peer_acc, int32_t peer_lo,
                                                  int32_t peer_hi) {
    const int64_t t = i / N, d = i % N;
    float s = PEER_ACC ? peer_acc[i] : 0.0f;
    if constexpr (KT > 0) {
#pragma unroll
        for (int k = 0; k < KT; ++k) {
            const int32_t sl = slot[t * KT + k];
            if constexpr (PEER_ACC) {
                if (sl >= peer_lo && sl < peer_hi) continue;
            }
            s = fmaf(w[t * KT + k], Dm[(int64_t) sl * N + d], s);
        }
    } else {
        for (int j = 0; j < k_dyn; ++j) {
            const int32_t sl = slot[t * k_dyn + j];
            if constexpr (PEER_ACC) {
                if (sl >= peer_lo && sl < peer_hi) continue;
            }
            s = fmaf(w[t * k_dyn + j], Dm[(int64_t) sl * N + d], s);
        }
    }
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}
template <int KT>
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                   const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    moe_combine_stage<KT, false>(Dm, slot, w, shared, sg, bo, i, KT, nullptr, 0, 0);
}
// moe_combine_kernel for a pick count it is not built for
__global__ void moe_combine_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                       const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                       const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T, int k) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    moe_combine_stage<0, false>(Dm, slot, w, shared, sg, bo, i, k, nullptr, 0, 0);
}
template <int KT>
__global__ void moe_combine_peer_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                        const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                        const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T,
                                        const float* __restrict__ peer_acc, int32_t peer_lo, int32_t peer_hi) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    moe_combine_stage<KT, true>(Dm, slot, w, shared, sg, bo, i, KT, peer_acc, peer_lo, peer_hi);
}
__global__ void moe_combine_peer_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                            const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                            const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T, int k,
                                            const float* __restrict__ peer_acc, int32_t peer_lo, int32_t peer_hi) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    moe_combine_stage<0, true>(Dm, slot, w, shared, sg, bo, i, k, peer_acc, peer_lo, peer_hi);
}

// moe_combine_kernel over BF16 slot rows
template <int KT>
__global__ void moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot,
                                     const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                     const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KT; ++k)
        s = fmaf(w[t * KT + k], __uint_as_float((uint32_t) Dm[(int64_t) slot[t * KT + k] * N + d] << 16), s);
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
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
// TP: one rank's MoE half in FP32 (its experts' FP32 or BF16 slot rows in moe_combine's order, plus its shared
// expert's FP32 rows), left unrounded for the all-reduce
// eight columns a thread (BF16 slot rows: one 16-byte load a slot) or four (FP32 rows); each column's sum in the order
// of the one-column form
__global__ void tp_moe_combine32_kernel(const float* __restrict__ Dm, const uint16_t* __restrict__ Dm16,
                                        const int32_t* __restrict__ slot, const float* __restrict__ w,
                                        const float* __restrict__ sg,
                                        float* __restrict__ inout, int64_t T, int k) {
    constexpr int V = 8;
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * V;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s[V];
#pragma unroll
    for (int c = 0; c < V; ++c) s[c] = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int32_t sl = slot[t * k + j];
        if (sl < 0) continue;
        const float wj = w[t * k + j];
        float v[V];
        if (Dm16 != nullptr) {
            const uint4 q = *reinterpret_cast<const uint4*>(Dm16 + (int64_t) sl * N + d);
            const uint32_t u[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                v[2 * c] = __uint_as_float(u[c] << 16);
                v[2 * c + 1] = __uint_as_float(u[c] & 0xffff0000u);
            }
        } else {
            const float4 a = *reinterpret_cast<const float4*>(Dm + (int64_t) sl * N + d);
            const float4 b = *reinterpret_cast<const float4*>(Dm + (int64_t) sl * N + d + 4);
            v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
        }
#pragma unroll
        for (int c = 0; c < V; ++c) s[c] = fmaf(wj, v[c], s[c]);
    }
    const float g = sigm(sg[t]);
    const float4 h0 = *reinterpret_cast<const float4*>(inout + i);
    const float4 h1 = *reinterpret_cast<const float4*>(inout + i + 4);
    *reinterpret_cast<float4*>(inout + i) = make_float4(s[0] + h0.x * g, s[1] + h0.y * g, s[2] + h0.z * g, s[3] + h0.w * g);
    *reinterpret_cast<float4*>(inout + i + 4) = make_float4(s[4] + h1.x * g, s[5] + h1.y * g, s[6] + h1.z * g, s[7] + h1.w * g);
}

}  // namespace
}  // namespace Q4_NS
