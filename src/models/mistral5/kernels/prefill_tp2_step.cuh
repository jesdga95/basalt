// src/models/mistral5/kernels/prefill_tp2_step.cuh - fused MXFP8 output, hoisted mHC gate sigmoids, and
// sequence-parallel FP32 residual steps for TP=2 prefill (included only by prefill_tp2_ops.cu).
#pragma once

#include "basalt/throw.hpp"
#include "models/mistral5/kernels/prefill_tp2_ops.hpp"

namespace basalt::models::mistral5 {
namespace {

// F32Q8 (sequence-parallel own rows): update (+ update2) exact FP32 plus the peer's row-contiguous Q8_0 partial in
// lo_codes [rows][width] / lo_scales [rows][width / 32] (BF16), one rounding total.
enum class PfUpdateKind : int { None = 0, Fp8Halves = 1, Bf16Halves = 2, F32 = 3, F32Q8 = 4 };

struct PfStepArgs {
    float* streams;
    const uint8_t *lo_codes, *lo_scales, *hi_codes, *hi_scales;
    const uint16_t *u_lo, *u_hi;
    const float *update, *update2;
    const float *write, *retain;
    float max_forget, eps;
    int rows, width, reads;
    PfStreamRead read[2];
};

// Matches basalt::prefill::mxfp8::store_mxfp8_4 bit-for-bit: 8 consecutive lanes hold one 32-element MXFP8 block.
__device__ __forceinline__ void store_mxfp8_4_pf(float4 v, int64_t r, int64_t cols, int tid,
                                                 uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int g = tid >> 5, lane = tid & 31;
    const int col = tid << 2;
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }

    const uint16_t p0 =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Scalar 1-elem-per-lane MXFP8 store for fallback kernel (warp == 1 exact 32-element block).
__device__ __forceinline__ void store_mxfp8_1_pf(float v, int64_t r, int64_t cols, int col,
                                                 uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    float amax = fabsf(v);
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    uint8_t sb = 0u;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
    const __nv_fp8_storage_t q = __nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    codes[r * cols + col] = (uint8_t) q;
    if ((threadIdx.x & 31) == 0) scales[r * (cols >> 5) + (col >> 5)] = sb;
}

__device__ __forceinline__ float4 bf16x4_to_f32x4(uint2 p) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&p.y));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    return make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
}

// Vectorized 4-wide prefill step kernel:
// - Hoists constant mHC gate sigmoids to tid < kStreams + __shared__ (hidden behind HBM loads of u and streams)
// - Supports fused out_mxfp8 plane writes matching mxfp8::quantize_tokens bit-for-bit
template <PfUpdateKind kUpd>
__global__ void __launch_bounds__(1024) step_pf_v4_kernel(const PfStepArgs a) {
    __shared__ float s_wr[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_f[2][kStreams];
    __shared__ float2 part[32];
    __shared__ float2 tot;
    bk::pdl_wait();
    const int tid = threadIdx.x;
    if (tid < kStreams) {
        if constexpr (kUpd != PfUpdateKind::None) {
            if (a.write) {
                s_wr[tid] = 2.0f * sigmoidf(a.write[tid]);
                s_ret[tid] = 1.0f - a.max_forget * sigmoidf(-a.retain[tid]);
            }
        }
        s_f[0][tid] = (0 < a.reads) ? sigmoidf(a.read[0].logit[tid]) : 0.f;
        s_f[1][tid] = (1 < a.reads) ? sigmoidf(a.read[1].logit[tid]) : 0.f;
    }
    const int r = blockIdx.x, W = a.width, nv = W >> 2;
    const int i = tid << 2, h = W >> 1, hs = h >> 5;
    float4 u = make_float4(0.f, 0.f, 0.f, 0.f);
    if constexpr (kUpd == PfUpdateKind::Fp8Halves) {
        if (a.write) {
            const bool is_lo = (i < h);
            const int li = is_lo ? i : (i - h);
            const uint8_t* cp = is_lo ? (a.lo_codes + (size_t) r * h + li) : (a.hi_codes + (size_t) r * h + li);
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(is_lo ? a.lo_scales : a.hi_scales);
            const uint16_t sb = sp[(size_t) r * hs + (li >> 5)];
            u = q8x4_to_f32x4(*reinterpret_cast<const uint32_t*>(cp), bf16_scale_to_f32(sb));
        }
    } else if constexpr (kUpd == PfUpdateKind::Bf16Halves) {
        if (a.write) {
            const int hv = h >> 2;
            const bool is_lo = (tid < hv);
            const uint2* p = is_lo ? (reinterpret_cast<const uint2*>(a.u_lo + (size_t) r * h) + tid)
                                   : (reinterpret_cast<const uint2*>(a.u_hi + (size_t) r * h) + (tid - hv));
            u = bf16x4_to_f32x4(*p);
        }
    } else if constexpr (kUpd == PfUpdateKind::F32 || kUpd == PfUpdateKind::F32Q8) {
        if (a.write) {
            u = reinterpret_cast<const float4*>(a.update + (size_t) r * W)[tid];
            if (a.update2) {
                const float4 u2 = reinterpret_cast<const float4*>(a.update2 + (size_t) r * W)[tid];
                u.x += u2.x;
                u.y += u2.y;
                u.z += u2.z;
                u.w += u2.w;
            }
            if constexpr (kUpd == PfUpdateKind::F32Q8) {
                const uint16_t sb = reinterpret_cast<const uint16_t*>(a.lo_scales)[(size_t) r * (W >> 5) + (i >> 5)];
                const float4 q = q8x4_to_f32x4(*reinterpret_cast<const uint32_t*>(a.lo_codes + (size_t) r * W + i),
                                               bf16_scale_to_f32(sb));
                u.x += q.x;
                u.y += q.y;
                u.z += q.z;
                u.w += q.w;
            }
        }
    }
    float4 xv[kStreams];
    float4* x = reinterpret_cast<float4*>(a.streams + (size_t) r * kStreams * W);
#pragma unroll
    for (int s = 0; s < kStreams; ++s) xv[s] = x[(size_t) s * nv + tid];
    __syncthreads();
    if constexpr (kUpd != PfUpdateKind::None) {
        if (a.write) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                xv[s].x = xv[s].x * s_ret[s] + u.x * s_wr[s];
                xv[s].y = xv[s].y * s_ret[s] + u.y * s_wr[s];
                xv[s].z = xv[s].z * s_ret[s] + u.z * s_wr[s];
                xv[s].w = xv[s].w * s_ret[s] + u.w * s_wr[s];
                x[(size_t) s * nv + tid] = xv[s];
            }
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float4 ov[2];
    float ss[2] = {0.f, 0.f};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j < a.reads) {
            float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                const float fj = s_f[j][s];
                t.x += fj * xv[s].x;
                t.y += fj * xv[s].y;
                t.z += fj * xv[s].z;
                t.w += fj * xv[s].w;
            }
            ov[j] = t;
            ss[j] = t.x * t.x + t.y * t.y + t.z * t.z + t.w * t.w;
        } else {
            ov[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
    }
    if ((tid & 31) == 0) part[tid >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tid == 0) {
        float2 t = make_float2(0.f, 0.f);
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t.x += part[w].x, t.y += part[w].y;
        tot = t;
    }
    __syncthreads();
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
    const size_t sc_off = ((size_t) a.rows * (size_t) W + 15) & ~(size_t) 15;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const PfStreamRead& rd = a.read[j];
        const float4 nrm = reinterpret_cast<const float4*>(rd.norm)[tid];
        const float4 y = make_float4(ov[j].x * inv[j] * nrm.x, ov[j].y * inv[j] * nrm.y, ov[j].z * inv[j] * nrm.z,
                                     ov[j].w * inv[j] * nrm.w);
        if (rd.out) reinterpret_cast<float4*>(rd.out + (size_t) r * W)[tid] = y;
        if (rd.out_bf16) {
            const uint2 p2 = f32x4_to_bf16x4(y);
            reinterpret_cast<uint2*>(rd.out_bf16 + (size_t) r * W)[tid] = p2;
        }
        if (rd.out_mxfp8) {
            uint8_t* codes = static_cast<uint8_t*>(rd.out_mxfp8);
            store_mxfp8_4_pf(y, r, W, tid, codes, codes + sc_off);
        }
    }
}

// Fallback scalar kernel for widths not divisible by 128, wider than the vector kernel's or when out_q is requested: kP
// values a thread, rows of up to 8 * 128 * kP.
template <PfUpdateKind kUpd, int kP>
__global__ void __launch_bounds__(1024) step_pf_rows_kernel(const PfStepArgs a) {
    constexpr int kSp = 8, kSt = 128;
    __shared__ float s_wr[kStreams];
    __shared__ float s_ret[kStreams];
    __shared__ float s_f[2][kStreams];
    __shared__ float2 part[kSp][kSt / 32];
    __shared__ float2 slice_sum[kSp];
    bk::pdl_wait();
    if (threadIdx.x < kStreams) {
        if constexpr (kUpd != PfUpdateKind::None) {
            if (a.write) {
                s_wr[threadIdx.x] = 2.0f * sigmoidf(a.write[threadIdx.x]);
                s_ret[threadIdx.x] = 1.0f - a.max_forget * sigmoidf(-a.retain[threadIdx.x]);
            }
        }
        s_f[0][threadIdx.x] = (0 < a.reads) ? sigmoidf(a.read[0].logit[threadIdx.x]) : 0.f;
        s_f[1][threadIdx.x] = (1 < a.reads) ? sigmoidf(a.read[1].logit[threadIdx.x]) : 0.f;
    }
    __syncthreads();
    const int r = blockIdx.x, W = a.width, n = W / kSp;
    const int sl = threadIdx.x / kSt, tt = threadIdx.x % kSt;
    const int base = sl * n, h = W >> 1, hs = h >> 5;
    float v[kStreams][kP];
#pragma unroll
    for (int k = 0; k < kP; ++k) {
        const int i = base + tt + k * kSt;
        if (tt + k * kSt >= n) break;
        float u = 0.f;
        if constexpr (kUpd == PfUpdateKind::Fp8Halves) {
            if (a.write) {
                const int hi_i = i - h;
                const uint8_t code = (i < h) ? a.lo_codes[(size_t) r * h + i] : a.hi_codes[(size_t) r * h + hi_i];
                const uint16_t* sp = reinterpret_cast<const uint16_t*>(i < h ? a.lo_scales : a.hi_scales);
                const uint16_t sb = sp[(size_t) r * hs + ((i < h ? i : hi_i) >> 5)];
                u = q8_to_f32(code, bf16_scale_to_f32(sb));
            }
        } else if constexpr (kUpd == PfUpdateKind::Bf16Halves) {
            if (a.write) {
                const uint16_t bits = (i < h) ? a.u_lo[(size_t) r * h + i] : a.u_hi[(size_t) r * h + (i - h)];
                u = __uint_as_float((uint32_t) bits << 16);
            }
        } else if constexpr (kUpd == PfUpdateKind::F32 || kUpd == PfUpdateKind::F32Q8) {
            if (a.write) {
                u = a.update[(size_t) r * W + i];
                if (a.update2) u += a.update2[(size_t) r * W + i];
                if constexpr (kUpd == PfUpdateKind::F32Q8) {
                    const uint16_t sb = reinterpret_cast<const uint16_t*>(a.lo_scales)[(size_t) r * (W >> 5) + (i >> 5)];
                    u += q8_to_f32(a.lo_codes[(size_t) r * W + i], bf16_scale_to_f32(sb));
                }
            }
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float* x = a.streams + (size_t) r * kStreams * W;
            float xs = x[(size_t) s * W + i];
            if constexpr (kUpd != PfUpdateKind::None) {
                if (a.write) {
                    xs = xs * s_ret[s] + u * s_wr[s];
                    x[(size_t) s * W + i] = xs;
                }
            }
            v[s][k] = xs;
        }
    }
    bk::pdl_launch_dependents();
    if (a.reads == 0) return;
    float o[2][kP], ss[2] = {0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kP; ++k) {
        const bool in = tt + k * kSt < n;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float t = 0.f;
            if (in)
#pragma unroll
                for (int s = 0; s < kStreams; ++s) t += s_f[j][s] * v[s][k];
            o[j][k] = t;
            ss[j] += t * t;
        }
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
        ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o2);
        ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o2);
    }
    if ((tt & 31) == 0) part[sl][tt >> 5] = make_float2(ss[0], ss[1]);
    __syncthreads();
    if (tt == 0) {
        float2 t = make_float2(0.f, 0.f);
        for (int w = 0; w < kSt / 32; ++w) t.x += part[sl][w].x, t.y += part[sl][w].y;
        slice_sum[sl] = t;
    }
    __syncthreads();
    float2 tot = make_float2(0.f, 0.f);
    for (int b = 0; b < kSp; ++b) tot.x += slice_sum[b].x, tot.y += slice_sum[b].y;
    const float inv[2] = {1.0f / sqrtf(tot.x / (float) W + a.eps), 1.0f / sqrtf(tot.y / (float) W + a.eps)};
    const size_t sc_off = ((size_t) a.rows * (size_t) W + 15) & ~(size_t) 15;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        if (j >= a.reads) break;
        const PfStreamRead& rd = a.read[j];
#pragma unroll
        for (int k = 0; k < kP; ++k) {
            if (tt + k * kSt >= n) break;
            const int i = base + tt + k * kSt;
            const float y = o[j][k] * inv[j] * rd.norm[i];
            if (rd.out) rd.out[(size_t) r * W + i] = y;
            if (rd.out_q) q8_1_put(y, static_cast<Q81*>(rd.out_q) + (size_t) r * (W / 32), i);
            if (rd.out_bf16) rd.out_bf16[(size_t) r * W + i] = __bfloat16_as_ushort(__float2bfloat16_rn(y));
            if (rd.out_mxfp8) {
                uint8_t* codes = static_cast<uint8_t*>(rd.out_mxfp8);
                store_mxfp8_1_pf(y, r, W, i, codes, codes + sc_off);
            }
        }
    }
}

template <PfUpdateKind kUpd>
void launch_pf_step(const PfStepArgs& a, cudaStream_t st, const char* what) {
    bool any_q = false;
    for (int j = 0; j < a.reads; ++j) any_q = any_q || (a.read[j].out_q != nullptr);
    if (!any_q && a.width <= 4096 && (a.width % 128) == 0) {
        bk::launch_pdl(step_pf_v4_kernel<kUpd>, dim3((unsigned) a.rows), dim3((unsigned) (a.width / 4)),
                       0, st, a);
    } else {
        const auto kernel = a.width <= 4096 ? step_pf_rows_kernel<kUpd, 4> : step_pf_rows_kernel<kUpd, 6>;
        bk::launch_pdl(kernel, dim3((unsigned) a.rows), dim3(1024), 0, st, a);
    }
    check(what);
}

inline PfStepArgs make_pf_args(float* streams, const uint8_t* lc, const uint8_t* ls, const uint8_t* hc,
                               const uint8_t* hs, const uint16_t* u_lo, const uint16_t* u_hi, const float* upd,
                               const float* upd2, const float* write, const float* retain, float max_forget,
                               const PfStreamRead* reads, int n_reads, float eps, int rows, int width) {
    PfStepArgs a{streams, lc, ls, hc, hs, u_lo, u_hi, upd, upd2, write, retain, max_forget, eps, rows, width, n_reads, {}};
    for (int j = 0; j < n_reads; ++j) a.read[j] = reads[j];
    return a;
}
}  // namespace

void stream_step_pf(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                    float max_forget, const PfStreamRead* reads, int n_reads, float eps, int rows, int width,
                    void* stream) {
    if (rows <= 0) return;
    if (width % (8 * 32) != 0 || width > 6144 || n_reads < 0 || n_reads > 2 || (write && !update))
        basalt::throw_runtime("mistral5 stream_step_pf: invalid arguments");
    const PfStepArgs a = make_pf_args(streams, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, update, update2,
                                      write, retain, max_forget, reads, n_reads, eps, rows, width);
    if (write) launch_pf_step<PfUpdateKind::F32>(a, (cudaStream_t) stream, "stream_step_pf");
    else launch_pf_step<PfUpdateKind::None>(a, (cudaStream_t) stream, "stream_step_pf/read");
}

void stream_step_fp8_halves_pf(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales,
                               const uint8_t* hi_codes, const uint8_t* hi_scales, const float* write,
                               const float* retain, float max_forget, const PfStreamRead* reads, int n_reads, float eps,
                               int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (8 * 32) != 0 || width > 6144 || n_reads < 0 || n_reads > 2 || !write || !lo_codes || !lo_scales ||
        !hi_codes || !hi_scales)
        basalt::throw_runtime("mistral5 stream_step_fp8_halves_pf: invalid arguments");
    const PfStepArgs a = make_pf_args(streams, lo_codes, lo_scales, hi_codes, hi_scales, nullptr, nullptr, nullptr,
                                      nullptr, write, retain, max_forget, reads, n_reads, eps, rows, width);
    launch_pf_step<PfUpdateKind::Fp8Halves>(a, (cudaStream_t) stream, "stream_step_fp8_halves_pf");
}

void stream_step_bf16_halves_pf(float* streams, const uint16_t* u_lo, const uint16_t* u_hi, const float* write,
                                const float* retain, float max_forget, const PfStreamRead* reads, int n_reads,
                                float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (8 * 32) != 0 || width > 6144 || n_reads < 0 || n_reads > 2 || !write || !u_lo || !u_hi)
        basalt::throw_runtime("mistral5 stream_step_bf16_halves_pf: invalid arguments");
    const PfStepArgs a = make_pf_args(streams, nullptr, nullptr, nullptr, nullptr, u_lo, u_hi, nullptr, nullptr, write,
                                      retain, max_forget, reads, n_reads, eps, rows, width);
    launch_pf_step<PfUpdateKind::Bf16Halves>(a, (cudaStream_t) stream, "stream_step_bf16_halves_pf");
}

void stream_step_sp_pf(float* streams, const float* update, const float* update2, const uint8_t* peer_codes,
                       const uint8_t* peer_scales, const float* write, const float* retain, float max_forget,
                       const PfStreamRead* reads, int n_reads, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % (8 * 32) != 0 || width > 6144 || n_reads < 0 || n_reads > 2 ||
        (write && (!update || !retain || !peer_codes || !peer_scales)))
        basalt::throw_runtime("mistral5 stream_step_sp_pf: invalid arguments");
    const PfStepArgs a = make_pf_args(streams, peer_codes, peer_scales, nullptr, nullptr, nullptr, nullptr, update,
                                      update2, write, retain, max_forget, reads, n_reads, eps, rows, width);
    if (write) launch_pf_step<PfUpdateKind::F32Q8>(a, (cudaStream_t) stream, "stream_step_sp_pf");
    else launch_pf_step<PfUpdateKind::None>(a, (cudaStream_t) stream, "stream_step_sp_pf/read");
}

}  // namespace basalt::models::mistral5
