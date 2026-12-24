// src/models/museglimmer/kernels/tp_allreduce.cu - two-card tensor-parallel exchange over mapped page-locked memory,
// fused with the post-sublayer norms and residual adds (basalt/models/museglimmer/kernels.hpp).
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_rows.cuh"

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




// Between the threads of a block, on a __shared__ word.
__device__ __forceinline__ void st_release_block_u32(uint32_t* ptr, uint32_t v) {
#if defined(__CUDA_ARCH__)
    asm volatile("st.release.cta.u32 [%0], %1;" : : "l"(ptr), "r"(v) : "memory");
#else
    (void) ptr;
    (void) v;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_block_u32(const uint32_t* ptr) {
    uint32_t v = 0;
#if defined(__CUDA_ARCH__)
    asm volatile("ld.acquire.cta.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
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
        if (x) {
            const uint4* xv = reinterpret_cast<const uint4*>(x + (size_t) r * width);
            uint4* bx = reinterpret_cast<uint4*>(link.bcast_x + off);
            for (int i = tid; i < n4; i += kTpThreads) st_cs_v4(&bx[i], xv[i]);
        }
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
        if (x) {
            const uint4* bx = reinterpret_cast<const uint4*>(link.bcast_x + off);
            uint4* xv = reinterpret_cast<uint4*>(x + (size_t) r * width);
            for (int i = tid; i < n4; i += kTpThreads) xv[i] = ld_cv_v4(&bx[i]);
        }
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

// A row of partial sums one way, packed (tp_rows.hpp): 16 values a thread, in 16-byte accesses over the link. The packed row lies at
// the start of its FP32 slot.
__global__ void __launch_bounds__(kTpThreads) tp_partial_send_kernel(const float* __restrict__ y, int width, TpLink link) {
    __shared__ __align__(16) uint16_t s_scale[kTpThreads];
    bk::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, n16 = width / 16;
    const uint64_t gen = link.gen[r] + 1;
    uint8_t* to = reinterpret_cast<uint8_t*>(link.tx + ((size_t) (gen & 1ULL) * link.tile_rows + r) * (size_t) width);
    const float4* y4 = reinterpret_cast<const float4*>(y + (size_t) r * width);
    float4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = tid < n16 ? y4[4 * tid + j] : make_float4(0.f, 0.f, 0.f, 0.f);
    float scale;
    uint32_t low;
    const uint4 codes = bk::tp_row_codes16(v, low, scale);
    if (tid < n16) st_cs_v4(to + (size_t) tid * 16, codes);
    const uint4 low4 = bk::tp_gather4(low);
    if (tid < n16 && (tid & 3) == 0) st_cs_v4(to + width + (size_t) tid * 4, low4);
    if ((tid & 1) == 0) {
        const __nv_bfloat16 b = __float2bfloat16(scale);
        s_scale[tid >> 1] = *reinterpret_cast<const uint16_t*>(&b);
    }
    __syncthreads();
    if (tid * 8 < width / 32) st_cs_v4(to + width + width / 4 + (size_t) tid * 16, reinterpret_cast<const uint4*>(s_scale)[tid]);
    __syncthreads();
    if (tid == 0) {
        st_release_sys_u64(&link.my_flags[r].val, gen);
        link.gen[r] = gen;
    }
    bk::pdl_launch_dependents();
}

__global__ void __launch_bounds__(kTpThreads) tp_partial_add_kernel(float* __restrict__ y, int width, TpLink link) {
    __shared__ int s_abort;
    __shared__ __align__(16) uint16_t s_scale[kTpThreads];
    bk::pdl_wait();
    const int r = blockIdx.x, tid = threadIdx.x, n16 = width / 16;
    const uint64_t gen = link.gen[r] + 1;
    const uint8_t* from = reinterpret_cast<const uint8_t*>(link.rx + ((size_t) (gen & 1ULL) * link.tile_rows + r) * (size_t) width);
    float4* y4 = reinterpret_cast<float4*>(y + (size_t) r * width);
    if (tid == 0) s_abort = wait_peer(&link.peer_flags[r], gen, link.err_flag) ? 0 : 1;
    __syncthreads();
    if (s_abort) return;
    if (tid * 8 < width / 32) reinterpret_cast<uint4*>(s_scale)[tid] = ld_cv_v4(from + width + width / 4 + (size_t) tid * 16);
    const uint4 c = tid < n16 ? ld_cv_v4(from + (size_t) tid * 16) : make_uint4(0, 0, 0, 0);
    const uint32_t low = bk::tp_spread4(tid < n16 && (tid & 3) == 0 ? ld_cv_v4(from + width + (size_t) tid * 4) : make_uint4(0, 0, 0, 0));
    __syncthreads();
    if (tid < n16) {
        const float scale = bk::f32_from_bf16(s_scale[tid >> 1]);
        const uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 p = bk::tp_row_values(w[j], low >> 8 * j, scale);
            float4 v = y4[4 * tid + j];
            v.x += p.x, v.y += p.y, v.z += p.z, v.w += p.w;
            y4[4 * tid + j] = v;
        }
    }
    if (tid == 0) link.gen[r] = gen;
}

// ---- packed rows, both directions at once

constexpr int kRowWarps = 14, kSendWarp = 14, kRecvWarp = 15;   // the warps that hold a row's values, then one for each direction
constexpr int kRowWidth = kRowWarps * 32 * 16;                  // a thread holds 16 values
constexpr int kRowScales = kRowWidth / 32;

/// x += rms_norm(y0 + y1, eps) * w over the two cards' partials y; with `next_w`, x's own norm times it into act (BF16) and
/// xn (FP32), each when given.
struct RowSum {
    float* x = nullptr;
    const float* y = nullptr;
    const float* w = nullptr;
    float eps = 0.f, next_eps = 0.f;
    const float* next_w = nullptr;
    uint16_t* act = nullptr;
    float* xn = nullptr;
    TpEarly early;   // y's product may still run
};

// Tile t of 128 values of every row of y is written. False when it never comes. The product still runs on this SM: the looks are
// far apart, and relaxed (an acquire drops the SM's L1, where the product keeps its activations).
__device__ __forceinline__ bool wait_ready(const TpEarly& e, int t, uint32_t* err_flag) {
    const uint64_t t0 = clock64();
    while (__nv_atomic_load_n(const_cast<uint32_t*>(e.ready) + t, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE) != e.seq) {
        if (clock64() - t0 > kSpinTimeoutCycles) {
            if (err_flag) atomicExch(err_flag, 1u);
            return false;
        }
        __nanosleep(400);
    }
    return true;
}

// The other card's flag, as wait_peer, beside a running product.
__device__ __forceinline__ bool wait_peer_beside(const TpFlag* peer_flag, uint64_t gen, uint32_t* err_flag) {
    const uint64_t t0 = clock64();
    while (__nv_atomic_load_n(const_cast<uint64_t*>(&peer_flag->val), __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_SYSTEM) < gen) {
        if (clock64() - t0 > kSpinTimeoutCycles) {
            if (err_flag) atomicExch(err_flag, 1u);
            return false;
        }
        __nanosleep(200);
    }
    return ld_acquire_sys_u64(&peer_flag->val) >= gen;
}

// Every warp of the block but kSendWarp, whose flag's store may take as long as a row's way over PCIe.
__device__ __forceinline__ void sync_but_sender() { asm volatile("barrier.cta.sync.aligned 1, %0;" ::"n"(kTpThreads - 32) : "memory"); }

constexpr int kSumRegs = 64;   // a thread's registers: a block leaves half an SM's to the product it runs beside

// One block a row slot. The flag's store waits until the row has landed, so a warp of its own makes it, and another waits for the
// other card's flag; the rest read as soon as that one is up. Over PCIe an access costs a packet however small it is, so a thread
// moves the high bits of 16 codes at once, one of four the low bits of 64, and one warp a row's scales. A card sums its own partial as the other card reads it, so both hold the
// same rows. Beside a running product (TpEarly) the row crosses in two parts, each as its values come: the kernel is then up before
// the product ends, takes y by the product's marks, and waits for the kernels before it only ahead of what they do not mark.
template <bool kNext>
__global__ void __maxnreg__(kSumRegs) tp_sum_rows_kernel(RowSum f, int rows, int width, TpLink link) {
    __shared__ uint32_t s_abort;
    __shared__ uint4 s_mine[kRowScales / 8], s_peer[kRowScales / 8];   // the two partials' scales, BF16
    const int slot = blockIdx.x, tile = link.tile_rows, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const bool holds = tid < width / 16, beside = f.early.ready != nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(f.w) + 4 * tid;
    const float4* n4 = reinterpret_cast<const float4*>(f.next_w) + 4 * tid;
    if (!beside) bk::pdl_wait();
    uint64_t gen = __nv_atomic_load_n(link.gen + slot, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
    if (tid == 0) s_abort = 0;
    const int cut = beside ? f.early.values / 16 : 0;   // the threads of the early values
    for (int r = slot; r < rows; r += tile) {
        ++gen;
        const size_t off = ((size_t) (gen & 1) * tile + slot) * bk::tp_row_bytes(width);
        const int lows = width / 16, scales_at = lows + width / 64;   // where a row's low bits and its scales begin, in 16 bytes
        uint4* tx = reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(link.tx) + off);
        const uint4* rx = reinterpret_cast<const uint4*>(reinterpret_cast<const uint8_t*>(link.rx) + off);
        const float4* y4 = reinterpret_cast<const float4*>(f.y + (size_t) r * width) + 4 * tid;
        float4* x4 = reinterpret_cast<float4*>(f.x + (size_t) r * width) + 4 * tid;
        float4 yv[4], xv[4], wv[4];
        float ss = 0.f;
        __syncthreads();
        for (int part = cut > 0 ? 0 : 1; part < 2; ++part) {
            const int t0 = part ? cut : 0, t1 = part ? width / 16 : cut;   // the part's threads, 8 a tile of the product
            const int q = t0 / 16 + lane;                                  // a flag warp's 8 scales, of 16 threads
            const bool in = tid >= t0 && tid < t1, scales = q < t1 / 16;
            if (beside) {   // one warp polls; then every thread's own acquire makes its tile's values safe to read
                if (warp == kRecvWarp) {
                    for (int t = t0 / 8 + lane; t < t1 / 8; t += 32)
                        if (!wait_ready(f.early, t, link.err_flag)) s_abort = 1;
                    // More at once than a link takes backs up into the card's memory traffic, the running product's too: the
                    // rows go one after the other, until the product is done.
                    if (part == 0 && lane == 0)
                        for (const uint64_t c = clock64(); clock64() - c < (uint64_t) slot * f.early.pace;) {
                            if (__nv_atomic_load_n(const_cast<uint32_t*>(f.early.ready) + width / 128 - 1, __NV_ATOMIC_RELAXED,
                                                   __NV_THREAD_SCOPE_DEVICE) == f.early.seq)
                                break;
                            __nanosleep(100);
                        }
                }
                __syncthreads();
                if (s_abort) return;
                if (in) (void) __nv_atomic_load_n(const_cast<uint32_t*>(f.early.ready) + tid / 8, __NV_ATOMIC_ACQUIRE, __NV_THREAD_SCOPE_DEVICE);
            }
            if (in) {
                const float4 v[4] = {y4[0], y4[1], y4[2], y4[3]};
                float s = 0.f;
                uint32_t low = 0;
                const uint4 c = bk::tp_row_codes16(v, low, s);
                st_cs_v4(tx + tid, c);
                const uint4 low4 = bk::tp_gather4(low);
                if ((tid & 3) == 0) st_cs_v4(tx + lows + (tid >> 2), low4);
                if ((tid & 1) == 0) reinterpret_cast<uint16_t*>(s_mine)[tid >> 1] = bk::bf16_from_f32(s);
                const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) yv[j] = bk::tp_row_values(cw[j], low >> 8 * j, s);
            }
            __syncthreads();
            if (warp == kSendWarp && scales) st_cs_v4(tx + scales_at + q, s_mine[q]);
            __syncthreads();
            if (tid == kSendWarp * 32) st_release_sys_u64(&link.my_flags[part ? slot : tile + slot].val, gen);
            if (part) {
                if (beside && r == slot) bk::pdl_wait();   // before the rows the kernels before this one wrote are read or written
                if (holds)
#pragma unroll
                    for (int j = 0; j < 4; ++j) xv[j] = x4[j], wv[j] = w4[j];
            }
            if (tid == kRecvWarp * 32) {
                const TpFlag* const flag = &link.peer_flags[part ? slot : tile + slot];
                if (!(part ? wait_peer(flag, gen, link.err_flag) : wait_peer_beside(flag, gen, link.err_flag))) s_abort = 1;
            }
            if (warp != kSendWarp) sync_but_sender();   // parked, not spinning: the product may still run beside them
            if (part && r + tile >= rows) bk::pdl_launch_dependents();
            uint4 pc{0, 0, 0, 0}, pl{0, 0, 0, 0};
            if (in) {
                pc = ld_cv_v4(rx + tid);
                if ((tid & 3) == 0) pl = ld_cv_v4(rx + lows + (tid >> 2));
            } else if (warp == kRecvWarp && scales) {
                s_peer[q] = ld_cv_v4(rx + scales_at + q);
            }
            __syncthreads();
            if (in) {
                const float s = bk::f32_from_bf16(reinterpret_cast<const uint16_t*>(s_peer)[tid >> 1]);
                const uint32_t cw[4] = {pc.x, pc.y, pc.z, pc.w}, low = bk::tp_spread4(pl);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 p = bk::tp_row_values(cw[j], low >> 8 * j, s);
                    float4& v = yv[j];
                    v = make_float4(v.x + p.x, v.y + p.y, v.z + p.z, v.w + p.w);
                    ss = __fmaf_rn(v.x, v.x, ss);
                    ss = __fmaf_rn(v.y, v.y, ss);
                    ss = __fmaf_rn(v.z, v.z, ss);
                    ss = __fmaf_rn(v.w, v.w, ss);
                }
            }
        }
        const float inv = 1.0f / sqrtf(tp_block_sum(ss) / (float) width + f.eps);
        if (s_abort) return;
        float s2 = 0.f;
        float4 nv[4];
        if (holds) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 v = yv[j], u = wv[j];
                float4& o = xv[j];
                o.x = __fmaf_rn(__fmul_rn(v.x, inv), u.x, o.x);
                o.y = __fmaf_rn(__fmul_rn(v.y, inv), u.y, o.y);
                o.z = __fmaf_rn(__fmul_rn(v.z, inv), u.z, o.z);
                o.w = __fmaf_rn(__fmul_rn(v.w, inv), u.w, o.w);
                x4[j] = o;
                if constexpr (kNext) {
                    s2 = __fmaf_rn(o.x, o.x, s2);
                    s2 = __fmaf_rn(o.y, o.y, s2);
                    s2 = __fmaf_rn(o.z, o.z, s2);
                    s2 = __fmaf_rn(o.w, o.w, s2);
                }
            }
            if constexpr (kNext)   // on their way while the block sums
#pragma unroll
                for (int j = 0; j < 4; ++j) nv[j] = n4[j];
        }
        if constexpr (kNext) {
            const float in = 1.0f / sqrtf(tp_block_sum(s2) / (float) width + f.next_eps);
            if (holds) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 v = xv[j], u = nv[j];
                    const float4 n = make_float4(v.x * in * u.x, v.y * in * u.y, v.z * in * u.z, v.w * in * u.w);
                    if (f.act) store_bf16x4(f.act + (size_t) r * width, 4 * tid + j, n.x, n.y, n.z, n.w);
                    if (f.xn) reinterpret_cast<float4*>(f.xn + (size_t) r * width)[4 * tid + j] = n;
                }
            }
        }
    }
    if (tid == 0) link.gen[slot] = gen;
}

constexpr int kHeld8 = kTpHeld4 / 2;

// The two cards' packed partials of the rows, both in this card's VRAM (y0 card 0's): their sum's RMSNorm and the residual
// add. Both cards sum in the same order, so both hold the same rows. One block a row.
__global__ void __launch_bounds__(kTpThreads) tp_sum_add_norm_kernel(float* __restrict__ x, const uint8_t* __restrict__ y0,
                                                                     const uint8_t* __restrict__ y1, const float* __restrict__ w,
                                                                     float eps, int width) {
    const int n8 = width / 8;
    const size_t off = (size_t) blockIdx.x * bk::tp_row_bytes(width);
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
        const float s0 = bk::tp_row_scale(y0 + off, width, i), s1 = bk::tp_row_scale(y1 + off, width, i);
        const uint32_t l0 = bk::tp_row_low(y0 + off, width, i), l1 = bk::tp_row_low(y1 + off, width, i);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float4 a = bk::tp_row_values(h ? c0.y : c0.x, l0 >> 8 * h, s0), b = bk::tp_row_values(h ? c1.y : c1.x, l1 >> 8 * h, s1);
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

void sum_rows(const char* what, const RowSum& f, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_dims(what, width, link);
    if (width % 256 != 0 || width > kRowWidth) throw std::invalid_argument(std::string("museglimmer ") + what + ": unsupported packed width");
    if (f.early.ready && (f.early.values % 256 != 0 || f.early.values >= width || rows > link.tile_rows))
        throw std::invalid_argument(std::string("museglimmer ") + what + ": unsupported early values");
    const dim3 grid((unsigned) std::min(rows, link.tile_rows)), block(kTpThreads);
    if (f.next_w) bk::launch_pdl(tp_sum_rows_kernel<true>, grid, block, 0, (cudaStream_t) stream, f, rows, width, link);
    else bk::launch_pdl(tp_sum_rows_kernel<false>, grid, block, 0, (cudaStream_t) stream, f, rows, width, link);
    check(what);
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

void check_partial(const char* what, int rows, int width, const TpLink& link) {
    check_dims(what, width, link);
    if (width % 256 != 0 || rows > link.tile_rows) throw std::invalid_argument(std::string("museglimmer ") + what + ": unsupported rows");
}

void tp_partial_send(const float* y, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_partial("tp_partial_send", rows, width, link);
    bk::launch_pdl(tp_partial_send_kernel, dim3((unsigned) rows), dim3(kTpThreads), 0, (cudaStream_t) stream, y, width, link);
    check("tp_partial_send");
}

void tp_partial_add(float* y, int rows, int width, const TpLink& link, void* stream) {
    if (rows <= 0) return;
    check_partial("tp_partial_add", rows, width, link);
    bk::launch_pdl(tp_partial_add_kernel, dim3((unsigned) rows), dim3(kTpThreads), 0, (cudaStream_t) stream, y, width, link);
    check("tp_partial_add");
}

void tp_allreduce_add_norm_pack(float* x, const float* y_local, const float* w, float eps, const float* w_next, float eps_next,
                                void* act, int rows, int width, const TpLink& link, void* stream, const TpEarly& early) {
    sum_rows("tp_allreduce_add_norm_pack", {x, y_local, w, eps, eps_next, w_next, static_cast<uint16_t*>(act), nullptr, early}, rows, width,
             link, stream);
}

void tp_sum_add_norm(float* x, const uint8_t* y0, const uint8_t* y1, const float* w, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    if (width % 256 != 0 || width > kTpHeld4 * kTpThreads * 4) throw std::invalid_argument("museglimmer tp_sum_add_norm: unsupported width");
    bk::launch_pdl(tp_sum_add_norm_kernel, dim3((unsigned) rows), dim3(kTpThreads), 0, (cudaStream_t) stream, x, y0, y1, w, eps, width);
    check("tp_sum_add_norm");
}

void tp_allreduce_ffn_end(const FfnEnd& f, int rows, int width, const TpLink& link, void* stream, const TpEarly& early) {
    sum_rows("tp_allreduce_ffn_end", {f.x, f.mlp, f.n_post, f.eps_post, f.eps, f.next_w, static_cast<uint16_t*>(f.act), f.xn, early}, rows,
             width, link, stream);
}

}  // namespace basalt::models::museglimmer
