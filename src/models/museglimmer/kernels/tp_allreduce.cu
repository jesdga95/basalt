// src/models/museglimmer/kernels/tp_allreduce.cu - two-card tensor-parallel exchange over mapped page-locked memory,
// fused with the post-sublayer norms and residual adds (basalt/models/museglimmer/kernels.hpp).
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;

constexpr int kTpThreads = 512;
constexpr int kTpHeld4 = 4;   // float4s per thread: rows up to 512 * 4 * 4 = 8192 floats
constexpr uint64_t kSpinTimeoutCycles = 15000000000ULL;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(v) : "memory");
#else
    (void) ptr;
    (void) v;
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t v = 0;
#if defined(__CUDA_ARCH__)
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
#else
    (void) ptr;
#endif
    return v;
}

__device__ __forceinline__ void st_cs_v4(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#else
    (void) ptr;
    (void) v;
#endif
}

__device__ __forceinline__ uint4 ld_cv_v4(const void* ptr) {
    uint4 v{0, 0, 0, 0};
#if defined(__CUDA_ARCH__)
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
#else
    (void) ptr;
#endif
    return v;
}

__device__ __forceinline__ float4 u4_to_f4(uint4 u) {
    return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
}

__device__ __forceinline__ uint4 f4_to_u4(float4 f) {
    return make_uint4(__float_as_uint(f.x), __float_as_uint(f.y), __float_as_uint(f.z), __float_as_uint(f.w));
}

__device__ __forceinline__ uint4 pack_bf16x8(float4 a, float4 b) {
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(a.x, a.y);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(a.z, a.w);
    const __nv_bfloat162 p2 = __floats2bfloat162_rn(b.x, b.y);
    const __nv_bfloat162 p3 = __floats2bfloat162_rn(b.z, b.w);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1),
                      *reinterpret_cast<const uint32_t*>(&p2), *reinterpret_cast<const uint32_t*>(&p3));
}

__device__ __forceinline__ void unpack_bf16x8(uint4 u, float4& a, float4& b) {
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.w));
    a = make_float4(f0.x, f0.y, f1.x, f1.y);
    b = make_float4(f2.x, f2.y, f3.x, f3.y);
}

__device__ __forceinline__ float tp_block_sum(float v) {
    __shared__ float part[kTpThreads / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kTpThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ void store_bf16x4(uint16_t* dst, int idx4, float a, float b, float c, float d) {
    uint2 u;
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    u.x = *reinterpret_cast<const uint32_t*>(&lo);
    u.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(dst)[idx4] = u;
}

__device__ __forceinline__ bool wait_peer(const TpFlag* peer_flag, uint64_t gen, uint32_t* err_flag) {
    uint64_t t0 = clock64();
    while (ld_acquire_sys_u64(&peer_flag->val) < gen) {
        if (clock64() - t0 > kSpinTimeoutCycles) {
            if (err_flag) atomicExch(err_flag, 1u);
            return false;
        }
    }
    return true;
}

// Rank 0 broadcasts the embedded residual x (fp32) and layer 0 attention input act (bf16) to rank 1.
__global__ void __launch_bounds__(kTpThreads) tp_broadcast_send_kernel(const float* __restrict__ x, const uint16_t* __restrict__ act,
                                                                       int rows, int width, TpLink link) {
    bk::pdl_wait();
    const int slot_r = blockIdx.x;
    const int tile = link.tile_rows;
    const int tid = threadIdx.x;
    const int n4 = width / 4;
    const int n8 = width / 8;
    uint64_t gen = link.gen[slot_r];
    for (int r = slot_r; r < rows; r += tile) {
        ++gen;
        const int buf = (int) (gen & 1ULL);
        const size_t off = ((size_t) buf * tile + slot_r) * (size_t) width;
        const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t) r * width);
        uint4* bx = reinterpret_cast<uint4*>(link.bcast_x + off);
        for (int i = tid; i < n4; i += kTpThreads) st_cs_v4(&bx[i], xv[i]);
        if (act) {
            const uint4* av = reinterpret_cast<const uint4*>(act + (size_t) r * width);
            uint4* ba = reinterpret_cast<uint4*>(link.bcast_act + off);
            for (int i = tid; i < n8; i += kTpThreads) st_cs_v4(&ba[i], av[i]);
        }
        __syncthreads();
        if (tid == 0) st_release_sys_u64(&link.my_flags[slot_r].val, gen);
        __syncthreads();
    }
    if (tid == 0) link.gen[slot_r] = gen;
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kTpThreads) tp_broadcast_recv_kernel(float* __restrict__ x, uint16_t* __restrict__ act, int rows,
                                                                       int width, TpLink link) {
    bk::pdl_wait();
    __shared__ int s_abort;
    const int slot_r = blockIdx.x;
    const int tile = link.tile_rows;
    const int tid = threadIdx.x;
    const int n4 = width / 4;
    const int n8 = width / 8;
    uint64_t gen = link.gen[slot_r];
    for (int r = slot_r; r < rows; r += tile) {
        ++gen;
        if (tid == 0) s_abort = wait_peer(&link.peer_flags[slot_r], gen, link.err_flag) ? 0 : 1;
        __syncthreads();
        if (s_abort) return;
        const int buf = (int) (gen & 1ULL);
        const size_t off = ((size_t) buf * tile + slot_r) * (size_t) width;
        const uint4* bx = reinterpret_cast<const uint4*>(link.bcast_x + off);
        uint4* xv = reinterpret_cast<uint4*>(x + (size_t) r * width);
        for (int i = tid; i < n4; i += kTpThreads) xv[i] = ld_cv_v4(&bx[i]);
        if (act) {
            const uint4* ba = reinterpret_cast<const uint4*>(link.bcast_act + off);
            uint4* av = reinterpret_cast<uint4*>(act + (size_t) r * width);
            for (int i = tid; i < n8; i += kTpThreads) av[i] = ld_cv_v4(&ba[i]);
        }
        __syncthreads();
    }
    if (tid == 0) link.gen[slot_r] = gen;
    bk::pdl_launch_dependents();
}

// Fused AllReduce (FP32 decode or BF16 prompt exchange) + post-attention RMSNorm + residual add + optional BF16 pack.
template <bool kPack, bool kBf16>
__global__ void __launch_bounds__(kTpThreads) tp_allreduce_add_norm_kernel(float* __restrict__ x, const float* __restrict__ y_local,
                                                                           const float* __restrict__ w, float eps,
                                                                           const float* __restrict__ w_next, float eps_next,
                                                                           uint16_t* __restrict__ act, int rows, int width,
                                                                           TpLink link) {
    __shared__ int s_abort;
    const int slot_r = blockIdx.x;
    const int tile = link.tile_rows;
    const int tid = threadIdx.x;
    const int n4 = width / 4;
    const int n8 = width / 8;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* nw4 = kPack ? reinterpret_cast<const float4*>(w_next) : nullptr;
    float4 wv[kTpHeld4], nv[kTpHeld4];
    if constexpr (kBf16) {
#pragma unroll
        for (int j = 0; j < kTpHeld4 / 2; ++j) {
            const int idx8 = tid + j * kTpThreads;
            const bool ok = idx8 < n8;
            wv[2 * j] = ok ? w4[2 * idx8] : make_float4(0.f, 0.f, 0.f, 0.f);
            wv[2 * j + 1] = ok ? w4[2 * idx8 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (kPack) {
                nv[2 * j] = ok ? nw4[2 * idx8] : make_float4(0.f, 0.f, 0.f, 0.f);
                nv[2 * j + 1] = ok ? nw4[2 * idx8 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < kTpHeld4; ++j) {
            const int idx = tid + j * kTpThreads;
            wv[j] = idx < n4 ? w4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            if constexpr (kPack) nv[j] = idx < n4 ? nw4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    bk::pdl_wait();
    uint64_t gen = link.gen[slot_r];
    for (int r = slot_r; r < rows; r += tile) {
        ++gen;
        const int buf = (int) (gen & 1ULL);
        const size_t off = ((size_t) buf * tile + slot_r) * (size_t) width;
        const float4* yl4 = reinterpret_cast<const float4*>(y_local + (size_t) r * width);
        float4* xr4 = reinterpret_cast<float4*>(x + (size_t) r * width);

        float4 yl[kTpHeld4], xv[kTpHeld4];
        if constexpr (kBf16) {
            uint4* tx8 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(link.tx) + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4 / 2; ++j) {
                const int idx8 = tid + j * kTpThreads;
                if (idx8 < n8) {
                    const float4 a = yl4[2 * idx8];
                    const float4 b = yl4[2 * idx8 + 1];
                    const uint4 pk = pack_bf16x8(a, b);
                    st_cs_v4(&tx8[idx8], pk);
                    unpack_bf16x8(pk, yl[2 * j], yl[2 * j + 1]);
                    xv[2 * j] = xr4[2 * idx8];
                    xv[2 * j + 1] = xr4[2 * idx8 + 1];
                }
            }
        } else {
            uint4* tx4 = reinterpret_cast<uint4*>(link.tx + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4; ++j) {
                const int idx = tid + j * kTpThreads;
                if (idx < n4) {
                    yl[j] = yl4[idx];
                    st_cs_v4(&tx4[idx], f4_to_u4(yl[j]));
                    xv[j] = xr4[idx];
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u64(&link.my_flags[slot_r].val, gen);
            s_abort = wait_peer(&link.peer_flags[slot_r], gen, link.err_flag) ? 0 : 1;
        }
        __syncthreads();
        if (s_abort) return;
        if (r + tile >= rows) bk::pdl_launch_dependents();

        float4 yv[kTpHeld4];
        float ss = 0.f;
        if constexpr (kBf16) {
            const uint4* rx8 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(link.rx) + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4 / 2; ++j) {
                const int idx8 = tid + j * kTpThreads;
                if (idx8 < n8) {
                    float4 pa, pb;
                    unpack_bf16x8(ld_cv_v4(&rx8[idx8]), pa, pb);
                    const float4 a = make_float4(yl[2 * j].x + pa.x, yl[2 * j].y + pa.y, yl[2 * j].z + pa.z, yl[2 * j].w + pa.w);
                    const float4 b = make_float4(yl[2 * j + 1].x + pb.x, yl[2 * j + 1].y + pb.y, yl[2 * j + 1].z + pb.z,
                                                 yl[2 * j + 1].w + pb.w);
                    yv[2 * j] = a;
                    yv[2 * j + 1] = b;
                    ss = __fmaf_rn(a.x, a.x, ss);
                    ss = __fmaf_rn(a.y, a.y, ss);
                    ss = __fmaf_rn(a.z, a.z, ss);
                    ss = __fmaf_rn(a.w, a.w, ss);
                    ss = __fmaf_rn(b.x, b.x, ss);
                    ss = __fmaf_rn(b.y, b.y, ss);
                    ss = __fmaf_rn(b.z, b.z, ss);
                    ss = __fmaf_rn(b.w, b.w, ss);
                }
            }
        } else {
            const uint4* rx4 = reinterpret_cast<const uint4*>(link.rx + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4; ++j) {
                const int idx = tid + j * kTpThreads;
                if (idx < n4) {
                    const float4 yp = u4_to_f4(ld_cv_v4(&rx4[idx]));
                    const float y0 = yl[j].x + yp.x;
                    const float y1 = yl[j].y + yp.y;
                    const float y2 = yl[j].z + yp.z;
                    const float y3 = yl[j].w + yp.w;
                    yv[j] = make_float4(y0, y1, y2, y3);
                    ss = __fmaf_rn(y0, y0, ss);
                    ss = __fmaf_rn(y1, y1, ss);
                    ss = __fmaf_rn(y2, y2, ss);
                    ss = __fmaf_rn(y3, y3, ss);
                }
            }
        }
        const float inv = 1.0f / sqrtf(tp_block_sum(ss) / (float) width + eps);
        float s2 = 0.f;
        if constexpr (kBf16) {
#pragma unroll
            for (int j = 0; j < kTpHeld4 / 2; ++j) {
                const int idx8 = tid + j * kTpThreads;
                if (idx8 < n8) {
                    const int i0 = 2 * j, i1 = 2 * j + 1;
                    xv[i0] = make_float4(__fmaf_rn(__fmul_rn(yv[i0].x, inv), wv[i0].x, xv[i0].x),
                                         __fmaf_rn(__fmul_rn(yv[i0].y, inv), wv[i0].y, xv[i0].y),
                                         __fmaf_rn(__fmul_rn(yv[i0].z, inv), wv[i0].z, xv[i0].z),
                                         __fmaf_rn(__fmul_rn(yv[i0].w, inv), wv[i0].w, xv[i0].w));
                    xv[i1] = make_float4(__fmaf_rn(__fmul_rn(yv[i1].x, inv), wv[i1].x, xv[i1].x),
                                         __fmaf_rn(__fmul_rn(yv[i1].y, inv), wv[i1].y, xv[i1].y),
                                         __fmaf_rn(__fmul_rn(yv[i1].z, inv), wv[i1].z, xv[i1].z),
                                         __fmaf_rn(__fmul_rn(yv[i1].w, inv), wv[i1].w, xv[i1].w));
                    xr4[2 * idx8] = xv[i0];
                    xr4[2 * idx8 + 1] = xv[i1];
                    if constexpr (kPack) {
                        s2 = fmaf(xv[i0].x, xv[i0].x, s2);
                        s2 = fmaf(xv[i0].y, xv[i0].y, s2);
                        s2 = fmaf(xv[i0].z, xv[i0].z, s2);
                        s2 = fmaf(xv[i0].w, xv[i0].w, s2);
                        s2 = fmaf(xv[i1].x, xv[i1].x, s2);
                        s2 = fmaf(xv[i1].y, xv[i1].y, s2);
                        s2 = fmaf(xv[i1].z, xv[i1].z, s2);
                        s2 = fmaf(xv[i1].w, xv[i1].w, s2);
                    }
                }
            }
            if constexpr (kPack) {
                const float in = rsqrtf(tp_block_sum(s2) / (float) width + eps_next);
                uint16_t* out = act + (size_t) r * width;
#pragma unroll
                for (int j = 0; j < kTpHeld4 / 2; ++j) {
                    const int idx8 = tid + j * kTpThreads;
                    if (idx8 < n8) {
                        const int i0 = 2 * j, i1 = 2 * j + 1;
                        store_bf16x4(out, 2 * idx8, xv[i0].x * in * nv[i0].x, xv[i0].y * in * nv[i0].y,
                                     xv[i0].z * in * nv[i0].z, xv[i0].w * in * nv[i0].w);
                        store_bf16x4(out, 2 * idx8 + 1, xv[i1].x * in * nv[i1].x, xv[i1].y * in * nv[i1].y,
                                     xv[i1].z * in * nv[i1].z, xv[i1].w * in * nv[i1].w);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kTpHeld4; ++j) {
                const int idx = tid + j * kTpThreads;
                if (idx < n4) {
                    const float x0 = __fmaf_rn(__fmul_rn(yv[j].x, inv), wv[j].x, xv[j].x);
                    const float x1 = __fmaf_rn(__fmul_rn(yv[j].y, inv), wv[j].y, xv[j].y);
                    const float x2 = __fmaf_rn(__fmul_rn(yv[j].z, inv), wv[j].z, xv[j].z);
                    const float x3 = __fmaf_rn(__fmul_rn(yv[j].w, inv), wv[j].w, xv[j].w);
                    xv[j] = make_float4(x0, x1, x2, x3);
                    xr4[idx] = xv[j];
                    if constexpr (kPack) {
                        s2 = fmaf(x0, x0, s2);
                        s2 = fmaf(x1, x1, s2);
                        s2 = fmaf(x2, x2, s2);
                        s2 = fmaf(x3, x3, s2);
                    }
                }
            }
            if constexpr (kPack) {
                const float in = rsqrtf(tp_block_sum(s2) / (float) width + eps_next);
                uint16_t* out = act + (size_t) r * width;
#pragma unroll
                for (int j = 0; j < kTpHeld4; ++j) {
                    const int idx = tid + j * kTpThreads;
                    if (idx < n4) {
                        store_bf16x4(out, idx, xv[j].x * in * nv[j].x, xv[j].y * in * nv[j].y, xv[j].z * in * nv[j].z,
                                     xv[j].w * in * nv[j].w);
                    }
                }
            }
        }
    }
    if (tid == 0) link.gen[slot_r] = gen;
}

// Fused AllReduce (FP32 decode or BF16 prompt exchange) + post-MLP RMSNorm + residual add + optional next-layer / final norm.
template <bool kBf16>
__global__ void __launch_bounds__(kTpThreads) tp_allreduce_ffn_end_kernel(FfnEnd f, int rows, int width, TpLink link) {
    __shared__ int s_abort;
    const int slot_r = blockIdx.x;
    const int tile = link.tile_rows;
    const int tid = threadIdx.x;
    const int n4 = width / 4;
    const int n8 = width / 8;
    const float4* p4 = reinterpret_cast<const float4*>(f.n_post);
    const float4* nw4 = f.next_w ? reinterpret_cast<const float4*>(f.next_w) : nullptr;
    float4 pv[kTpHeld4], nw[kTpHeld4];
    if constexpr (kBf16) {
#pragma unroll
        for (int j = 0; j < kTpHeld4 / 2; ++j) {
            const int idx8 = tid + j * kTpThreads;
            const bool ok = idx8 < n8;
            pv[2 * j] = ok ? p4[2 * idx8] : make_float4(0.f, 0.f, 0.f, 0.f);
            pv[2 * j + 1] = ok ? p4[2 * idx8 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            nw[2 * j] = ok && nw4 ? nw4[2 * idx8] : make_float4(0.f, 0.f, 0.f, 0.f);
            nw[2 * j + 1] = ok && nw4 ? nw4[2 * idx8 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    } else {
#pragma unroll
        for (int j = 0; j < kTpHeld4; ++j) {
            const int idx = tid + j * kTpThreads;
            pv[j] = idx < n4 ? p4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
            nw[j] = idx < n4 && nw4 ? nw4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    bk::pdl_wait();
    uint64_t gen = link.gen[slot_r];
    for (int r = slot_r; r < rows; r += tile) {
        ++gen;
        const int buf = (int) (gen & 1ULL);
        const size_t off = ((size_t) buf * tile + slot_r) * (size_t) width;
        const float4* ml4 = reinterpret_cast<const float4*>(f.mlp + (size_t) r * width);
        float4* xr4 = reinterpret_cast<float4*>(f.x + (size_t) r * width);

        float4 ml[kTpHeld4], xv[kTpHeld4];
        if constexpr (kBf16) {
            uint4* tx8 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(link.tx) + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4 / 2; ++j) {
                const int idx8 = tid + j * kTpThreads;
                if (idx8 < n8) {
                    const float4 a = ml4[2 * idx8];
                    const float4 b = ml4[2 * idx8 + 1];
                    const uint4 pk = pack_bf16x8(a, b);
                    st_cs_v4(&tx8[idx8], pk);
                    unpack_bf16x8(pk, ml[2 * j], ml[2 * j + 1]);
                    xv[2 * j] = xr4[2 * idx8];
                    xv[2 * j + 1] = xr4[2 * idx8 + 1];
                }
            }
        } else {
            uint4* tx4 = reinterpret_cast<uint4*>(link.tx + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4; ++j) {
                const int idx = tid + j * kTpThreads;
                if (idx < n4) {
                    ml[j] = ml4[idx];
                    st_cs_v4(&tx4[idx], f4_to_u4(ml[j]));
                    xv[j] = xr4[idx];
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            st_release_sys_u64(&link.my_flags[slot_r].val, gen);
            s_abort = wait_peer(&link.peer_flags[slot_r], gen, link.err_flag) ? 0 : 1;
        }
        __syncthreads();
        if (s_abort) return;
        if (r + tile >= rows) bk::pdl_launch_dependents();

        float4 mv[kTpHeld4];
        float ss = 0.f;
        if constexpr (kBf16) {
            const uint4* rx8 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(link.rx) + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4 / 2; ++j) {
                const int idx8 = tid + j * kTpThreads;
                if (idx8 < n8) {
                    float4 pa, pb;
                    unpack_bf16x8(ld_cv_v4(&rx8[idx8]), pa, pb);
                    const float4 a = make_float4(ml[2 * j].x + pa.x, ml[2 * j].y + pa.y, ml[2 * j].z + pa.z, ml[2 * j].w + pa.w);
                    const float4 b = make_float4(ml[2 * j + 1].x + pb.x, ml[2 * j + 1].y + pb.y, ml[2 * j + 1].z + pb.z,
                                                 ml[2 * j + 1].w + pb.w);
                    mv[2 * j] = a;
                    mv[2 * j + 1] = b;
                    ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
                }
            }
        } else {
            const uint4* rx4 = reinterpret_cast<const uint4*>(link.rx + off);
#pragma unroll
            for (int j = 0; j < kTpHeld4; ++j) {
                const int idx = tid + j * kTpThreads;
                if (idx < n4) {
                    const float4 mp = u4_to_f4(ld_cv_v4(&rx4[idx]));
                    const float m0 = ml[j].x + mp.x;
                    const float m1 = ml[j].y + mp.y;
                    const float m2 = ml[j].z + mp.z;
                    const float m3 = ml[j].w + mp.w;
                    mv[j] = make_float4(m0, m1, m2, m3);
                    ss += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
                }
            }
        }
        const float ip = 1.0f / sqrtf(tp_block_sum(ss) / (float) width + f.eps_post);
        float s2 = 0.f;
        if constexpr (kBf16) {
#pragma unroll
            for (int j = 0; j < kTpHeld4 / 2; ++j) {
                const int idx8 = tid + j * kTpThreads;
                if (idx8 < n8) {
                    const int i0 = 2 * j, i1 = 2 * j + 1;
                    xv[i0] = make_float4(xv[i0].x + mv[i0].x * ip * pv[i0].x, xv[i0].y + mv[i0].y * ip * pv[i0].y,
                                         xv[i0].z + mv[i0].z * ip * pv[i0].z, xv[i0].w + mv[i0].w * ip * pv[i0].w);
                    xv[i1] = make_float4(xv[i1].x + mv[i1].x * ip * pv[i1].x, xv[i1].y + mv[i1].y * ip * pv[i1].y,
                                         xv[i1].z + mv[i1].z * ip * pv[i1].z, xv[i1].w + mv[i1].w * ip * pv[i1].w);
                    xr4[2 * idx8] = xv[i0];
                    xr4[2 * idx8 + 1] = xv[i1];
                    s2 += xv[i0].x * xv[i0].x + xv[i0].y * xv[i0].y + xv[i0].z * xv[i0].z + xv[i0].w * xv[i0].w +
                          xv[i1].x * xv[i1].x + xv[i1].y * xv[i1].y + xv[i1].z * xv[i1].z + xv[i1].w * xv[i1].w;
                }
            }
            if (f.next_w) {
                const float in = 1.0f / sqrtf(tp_block_sum(s2) / (float) width + f.eps);
                uint16_t* act_r = f.act ? static_cast<uint16_t*>(f.act) + (size_t) r * width : nullptr;
                float4* xn4 = f.xn ? reinterpret_cast<float4*>(f.xn + (size_t) r * width) : nullptr;
#pragma unroll
                for (int j = 0; j < kTpHeld4 / 2; ++j) {
                    const int idx8 = tid + j * kTpThreads;
                    if (idx8 < n8) {
                        const int i0 = 2 * j, i1 = 2 * j + 1;
                        const float4 v0 = make_float4(xv[i0].x * in * nw[i0].x, xv[i0].y * in * nw[i0].y,
                                                      xv[i0].z * in * nw[i0].z, xv[i0].w * in * nw[i0].w);
                        const float4 v1 = make_float4(xv[i1].x * in * nw[i1].x, xv[i1].y * in * nw[i1].y,
                                                      xv[i1].z * in * nw[i1].z, xv[i1].w * in * nw[i1].w);
                        if (act_r) {
                            store_bf16x4(act_r, 2 * idx8, v0.x, v0.y, v0.z, v0.w);
                            store_bf16x4(act_r, 2 * idx8 + 1, v1.x, v1.y, v1.z, v1.w);
                        }
                        if (xn4) {
                            xn4[2 * idx8] = v0;
                            xn4[2 * idx8 + 1] = v1;
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < kTpHeld4; ++j) {
                const int idx = tid + j * kTpThreads;
                if (idx < n4) {
                    const float x0 = xv[j].x + mv[j].x * ip * pv[j].x;
                    const float x1 = xv[j].y + mv[j].y * ip * pv[j].y;
                    const float x2 = xv[j].z + mv[j].z * ip * pv[j].z;
                    const float x3 = xv[j].w + mv[j].w * ip * pv[j].w;
                    xv[j] = make_float4(x0, x1, x2, x3);
                    xr4[idx] = xv[j];
                    s2 += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                }
            }
            if (f.next_w) {
                const float in = 1.0f / sqrtf(tp_block_sum(s2) / (float) width + f.eps);
                uint16_t* act_r = f.act ? static_cast<uint16_t*>(f.act) + (size_t) r * width : nullptr;
                float4* xn4 = f.xn ? reinterpret_cast<float4*>(f.xn + (size_t) r * width) : nullptr;
#pragma unroll
                for (int j = 0; j < kTpHeld4; ++j) {
                    const int idx = tid + j * kTpThreads;
                    if (idx < n4) {
                        const float v0 = xv[j].x * in * nw[j].x;
                        const float v1 = xv[j].y * in * nw[j].y;
                        const float v2 = xv[j].z * in * nw[j].z;
                        const float v3 = xv[j].w * in * nw[j].w;
                        if (act_r) store_bf16x4(act_r, idx, v0, v1, v2, v3);
                        if (xn4) xn4[idx] = make_float4(v0, v1, v2, v3);
                    }
                }
            }
        }
    }
    if (tid == 0) link.gen[slot_r] = gen;
}

// A prompt chunk's exchange, done by the copy engines: a partial's row as int8 codes, a BF16 scale per 32 values after them.
// A block a row; four neighbouring threads hold a group.
constexpr int kHeld8 = kTpHeld4 / 2;

__global__ void __launch_bounds__(kTpThreads) tp_pack_rows_kernel(const float* __restrict__ y, uint8_t* __restrict__ out, int width) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int n8 = width / 8;
    const float4* y4 = reinterpret_cast<const float4*>(y + (size_t) blockIdx.x * width);
    uint8_t* row = out + (size_t) blockIdx.x * tp_row_bytes(width);
    uint16_t* scales = reinterpret_cast<uint16_t*>(row + width);
#pragma unroll
    for (int j = 0; j < kHeld8; ++j) {
        const int i = threadIdx.x + j * kTpThreads;   // n8 is a multiple of 4 and so is a warp: a group is whole
        const bool in = i < n8;
        const float4 a = in ? y4[2 * i] : make_float4(0.f, 0.f, 0.f, 0.f), b = in ? y4[2 * i + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
        float m = fmaxf(fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))),
                        fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        if (!in) continue;
        const __nv_bfloat16 sb = __float2bfloat16_ru(m * (1.0f / 127.0f));   // rounded up: no code passes 127
        const float s = __bfloat162float(sb), inv = s > 0.f ? 1.0f / s : 0.f;
        const auto code = [inv](float v) { return (uint32_t) (__float2int_rn(v * inv) & 0xff); };
        reinterpret_cast<uint2*>(row)[i] = make_uint2(code(a.x) | code(a.y) << 8 | code(a.z) << 16 | code(a.w) << 24,
                                                      code(b.x) | code(b.y) << 8 | code(b.z) << 16 | code(b.w) << 24);
        if ((i & 3) == 0) scales[i >> 2] = *reinterpret_cast<const uint16_t*>(&sb);
    }
}

__device__ __forceinline__ float4 tp_codes(uint32_t c, float s) {
    return make_float4((float) (int8_t) c * s, (float) (int8_t) (c >> 8) * s, (float) (int8_t) (c >> 16) * s,
                       (float) (int8_t) (c >> 24) * s);
}

// The two cards' packed partials of the rows, both in this card's VRAM (y0 card 0's): their sum's RMSNorm and the residual
// add. Both cards sum in the same order, so both hold the same rows. One block a row.
__global__ void __launch_bounds__(kTpThreads) tp_sum_add_norm_kernel(float* __restrict__ x, const uint8_t* __restrict__ y0,
                                                                     const uint8_t* __restrict__ y1, const float* __restrict__ w,
                                                                     float eps, int width) {
    const int n8 = width / 8;
    const size_t off = (size_t) blockIdx.x * tp_row_bytes(width);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4 wv[2 * kHeld8], yv[2 * kHeld8];
#pragma unroll
    for (int j = 0; j < kHeld8; ++j) {
        const int i = threadIdx.x + j * kTpThreads;
        if (i < n8) wv[2 * j] = w4[2 * i], wv[2 * j + 1] = w4[2 * i + 1];
    }
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    float ss = 0.f;
#pragma unroll
    for (int j = 0; j < kHeld8; ++j) {
        const int i = threadIdx.x + j * kTpThreads;
        if (i >= n8) continue;
        const uint2 c0 = reinterpret_cast<const uint2*>(y0 + off)[i], c1 = reinterpret_cast<const uint2*>(y1 + off)[i];
        const float s0 = bk::f32_from_bf16(reinterpret_cast<const uint16_t*>(y0 + off + width)[i >> 2]);
        const float s1 = bk::f32_from_bf16(reinterpret_cast<const uint16_t*>(y1 + off + width)[i >> 2]);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 a = tp_codes(h ? c0.y : c0.x, s0), b = tp_codes(h ? c1.y : c1.x, s1);
            const float4 v = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            yv[2 * j + h] = v;
            ss = __fmaf_rn(v.x, v.x, ss);
            ss = __fmaf_rn(v.y, v.y, ss);
            ss = __fmaf_rn(v.z, v.z, ss);
            ss = __fmaf_rn(v.w, v.w, ss);
        }
    }
    const float inv = 1.0f / sqrtf(tp_block_sum(ss) / (float) width + eps);
    float4* x4 = reinterpret_cast<float4*>(x + (size_t) blockIdx.x * width);
#pragma unroll
    for (int j = 0; j < 2 * kHeld8; ++j) {
        const int i = threadIdx.x + (j / 2) * kTpThreads;
        if (i >= n8) continue;
        const float4 v = yv[j], u = wv[j];
        float4 r = x4[2 * i + (j & 1)];
        r.x = __fmaf_rn(__fmul_rn(v.x, inv), u.x, r.x);
        r.y = __fmaf_rn(__fmul_rn(v.y, inv), u.y, r.y);
        r.z = __fmaf_rn(__fmul_rn(v.z, inv), u.z, r.z);
        r.w = __fmaf_rn(__fmul_rn(v.w, inv), u.w, r.w);
        x4[2 * i + (j & 1)] = r;
    }
}

void check_dims(const char* what, int width, const TpLink& link) {
    if (width % 8 != 0 || width > kTpHeld4 * kTpThreads * 4)
        throw std::invalid_argument(std::string("museglimmer ") + what + ": unsupported width");
    if (link.tile_rows < 1) throw std::invalid_argument(std::string("museglimmer ") + what + ": empty link");
}

}  // namespace

void tp_broadcast_send(const float* x, const void* act, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_dims("tp_broadcast_send", width, link);
    const int grid = std::min(rows, link.tile_rows);
    bk::launch_pdl(tp_broadcast_send_kernel, dim3((unsigned) grid), dim3(kTpThreads), 0, (cudaStream_t) stream, x,
                   static_cast<const uint16_t*>(act), rows, width, link);
    check("tp_broadcast_send");
}

void tp_broadcast_recv(float* x, void* act, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_dims("tp_broadcast_recv", width, link);
    const int grid = std::min(rows, link.tile_rows);
    bk::launch_pdl(tp_broadcast_recv_kernel, dim3((unsigned) grid), dim3(kTpThreads), 0, (cudaStream_t) stream, x,
                   static_cast<uint16_t*>(act), rows, width, link);
    check("tp_broadcast_recv");
}

void tp_allreduce_add_norm_pack(float* x, const float* y_local, const float* w, float eps, const float* w_next, float eps_next,
                                void* act, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_dims("tp_allreduce_add_norm_pack", width, link);
    const int grid = std::min(rows, link.tile_rows);
    if (link.bf16_exchange) {
        bk::launch_pdl(tp_allreduce_add_norm_kernel<true, true>, dim3((unsigned) grid), dim3(kTpThreads), 0,
                       (cudaStream_t) stream, x, y_local, w, eps, w_next, eps_next, static_cast<uint16_t*>(act), rows, width, link);
    } else {
        bk::launch_pdl(tp_allreduce_add_norm_kernel<true, false>, dim3((unsigned) grid), dim3(kTpThreads), 0,
                       (cudaStream_t) stream, x, y_local, w, eps, w_next, eps_next, static_cast<uint16_t*>(act), rows, width, link);
    }
    check("tp_allreduce_add_norm_pack");
}

void tp_allreduce_add_norm(float* x, const float* y_local, const float* w, float eps, int rows, int width, const TpLink& link,
                           void* stream) {
    if (rows <= 0) return;
    check_dims("tp_allreduce_add_norm", width, link);
    const int grid = std::min(rows, link.tile_rows);
    if (link.bf16_exchange) {
        bk::launch_pdl(tp_allreduce_add_norm_kernel<false, true>, dim3((unsigned) grid), dim3(kTpThreads), 0,
                       (cudaStream_t) stream, x, y_local, w, eps, nullptr, 0.f, nullptr, rows, width, link);
    } else {
        bk::launch_pdl(tp_allreduce_add_norm_kernel<false, false>, dim3((unsigned) grid), dim3(kTpThreads), 0,
                       (cudaStream_t) stream, x, y_local, w, eps, nullptr, 0.f, nullptr, rows, width, link);
    }
    check("tp_allreduce_add_norm");
}

void tp_pack_rows(const float* y, uint8_t* out, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % 32 != 0 || width > kTpHeld4 * kTpThreads * 4) throw std::invalid_argument("museglimmer tp_pack_rows: unsupported width");
    bk::launch_pdl(tp_pack_rows_kernel, dim3((unsigned) rows), dim3(kTpThreads), 0, (cudaStream_t) stream, y, out, width);
    check("tp_pack_rows");
}

void tp_sum_add_norm(float* x, const uint8_t* y0, const uint8_t* y1, const float* w, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % 32 != 0 || width > kTpHeld4 * kTpThreads * 4) throw std::invalid_argument("museglimmer tp_sum_add_norm: unsupported width");
    bk::launch_pdl(tp_sum_add_norm_kernel, dim3((unsigned) rows), dim3(kTpThreads), 0, (cudaStream_t) stream, x, y0, y1, w, eps, width);
    check("tp_sum_add_norm");
}

void tp_allreduce_ffn_end(const FfnEnd& f, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_dims("tp_allreduce_ffn_end", width, link);
    const int grid = std::min(rows, link.tile_rows);
    if (link.bf16_exchange) {
        bk::launch_pdl(tp_allreduce_ffn_end_kernel<true>, dim3((unsigned) grid), dim3(kTpThreads), 0, (cudaStream_t) stream, f,
                       rows, width, link);
    } else {
        bk::launch_pdl(tp_allreduce_ffn_end_kernel<false>, dim3((unsigned) grid), dim3(kTpThreads), 0, (cudaStream_t) stream, f,
                       rows, width, link);
    }
    check("tp_allreduce_ffn_end");
}

}  // namespace basalt::models::museglimmer
