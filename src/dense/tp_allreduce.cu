// src/dense/tp_allreduce.cu - Two-card tensor parallel All-Reduce kernels and overlapped prefill DMA exchange.
//   - Decode: CUDA-graph-safe 128-bit coalesced FP8 E4M3 transport with __shared__ coalesced scales and acquire/release
//     system fences over mapped pinned host memory.
//   - Prefill: 4-phase compute/DMA overlap (mixer projection <-> AR1 <-> FFN <-> AR2 <-> next layer QKV/Z) over 2-slot
//     ping-pong pinned host buffers with NVFP4 E2M1 peer transport while keeping local partials in BF16/FP32.
#include "basalt/dense/tp_allreduce.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>

namespace basalt::kernels {

struct TpChunkBarrier {
    std::atomic<uint64_t> count{0};
    std::atomic<uint64_t> phase{0};

    void arrive_and_wait() {
        const uint64_t p = phase.load(std::memory_order_relaxed);
        if (count.fetch_add(1, std::memory_order_acq_rel) == 1) {
            count.store(0, std::memory_order_relaxed);
            phase.store(p + 1, std::memory_order_release);
        } else {
            int spins = 0;
            while (phase.load(std::memory_order_acquire) == p) {
                if ((++spins & 4095) == 0) std::this_thread::yield();
            }
        }
    }
};

namespace {

constexpr uint64_t kTimeoutCycles = 30000000000ULL;

__device__ __forceinline__ void fence_acq_rel_sys() {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_wt_v4_u32(uint4* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ uint4 ld_cg_v4_u32(const uint4* ptr) {
    uint4 val;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void give_up(const uint32_t* abort_flag, uint32_t* timeout_flag) {
    *reinterpret_cast<volatile uint32_t*>(timeout_flag) = 1u;
    atomicExch(const_cast<uint32_t*>(abort_flag), 1u);
    __threadfence_system();
}

__device__ __forceinline__ void spin_wait_sig(const uint64_t* sig, uint64_t target,
                                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    while (ld_acquire_sys_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u ||
                (clock64() - t0) > kTimeoutCycles) {
                give_up(abort_flag, timeout_flag);
                break;
            }
        }
    }
}

__device__ __forceinline__ void spin_wait_gpu_sig(const uint64_t* sig, uint64_t target,
                                                  const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    while (ld_acquire_gpu_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u ||
                (clock64() - t0) > kTimeoutCycles) {
                give_up(abort_flag, timeout_flag);
                break;
            }
        }
    }
}

__device__ __forceinline__ float halfwarp_max_f32(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ uint32_t pack_f32x2_bf16(float a, float b) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "r"(__float_as_uint(b)), "r"(__float_as_uint(a)));
    return out;
}

__device__ __forceinline__ uint32_t pack_f32x4_fp8(float a, float b, float c, float d, float inv_s) {
    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a * inv_s, b * inv_s), __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c * inv_s, d * inv_s), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t) lo | ((uint32_t) hi << 16);
}

__device__ __forceinline__ float4 unpack_fp8x4_f32(uint32_t packed, float scale) {
    const __half2_raw hlo = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu), __NV_E4M3);
    const __half2_raw hhi = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    const float2 flo = __half22float2(*reinterpret_cast<const __half2*>(&hlo));
    const float2 fhi = __half22float2(*reinterpret_cast<const __half2*>(&hhi));
    return make_float4(flo.x * scale, flo.y * scale, fhi.x * scale, fhi.y * scale);
}

__device__ __forceinline__ uint32_t pack_f32x8_fp4(float4 a0, float4 a1, float inv_s) {
    const __nv_fp4x2_storage_t b0 = __nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_s, a0.y * inv_s), __NV_E2M1, cudaRoundNearest);
    const __nv_fp4x2_storage_t b1 = __nv_cvt_float2_to_fp4x2(make_float2(a0.z * inv_s, a0.w * inv_s), __NV_E2M1, cudaRoundNearest);
    const __nv_fp4x2_storage_t b2 = __nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_s, a1.y * inv_s), __NV_E2M1, cudaRoundNearest);
    const __nv_fp4x2_storage_t b3 = __nv_cvt_float2_to_fp4x2(make_float2(a1.z * inv_s, a1.w * inv_s), __NV_E2M1, cudaRoundNearest);
    return (uint32_t) b0 | ((uint32_t) b1 << 8) | ((uint32_t) b2 << 16) | ((uint32_t) b3 << 24);
}

__device__ __forceinline__ void unpack_fp4x8_f32(uint32_t packed, float scale, float4& o0, float4& o1) {
    const __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(packed & 0xffu), __NV_E2M1);
    const __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((packed >> 8) & 0xffu), __NV_E2M1);
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((packed >> 16) & 0xffu), __NV_E2M1);
    const __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>((packed >> 24) & 0xffu), __NV_E2M1);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    o0 = make_float4(f0.x * scale, f0.y * scale, f1.x * scale, f1.y * scale);
    o1 = make_float4(f2.x * scale, f2.y * scale, f3.x * scale, f3.y * scale);
}

__device__ __forceinline__ uint4 add_f32x8_into_bf16x8(float4 a0, float4 a1, float4 b0, float4 b1, uint4 r, int rank) {
    const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.x));
    const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.y));
    const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.z));
    const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r.w));
    if (rank == 0) {
        return make_uint4(
            pack_f32x2_bf16(r0.x + (a0.x + b0.x), r0.y + (a0.y + b0.y)),
            pack_f32x2_bf16(r1.x + (a0.z + b0.z), r1.y + (a0.w + b0.w)),
            pack_f32x2_bf16(r2.x + (a1.x + b1.x), r2.y + (a1.y + b1.y)),
            pack_f32x2_bf16(r3.x + (a1.z + b1.z), r3.y + (a1.w + b1.w)));
    } else {
        return make_uint4(
            pack_f32x2_bf16(r0.x + (b0.x + a0.x), r0.y + (b0.y + a0.y)),
            pack_f32x2_bf16(r1.x + (b0.z + a0.z), r1.y + (b0.w + a0.w)),
            pack_f32x2_bf16(r2.x + (b1.x + a1.x), r2.y + (b1.y + a1.y)),
            pack_f32x2_bf16(r3.x + (b1.z + a1.z), r3.y + (b1.w + a1.w)));
    }
}

// Single-block or multi-block FP8 E4M3 decode All-Reduce with coalesced 128-bit __shared__ scales.
// Each block owns a contiguous 4-group-aligned slice [g0, g1) of up to 256 groups.
template <int kThreads>
__device__ __forceinline__ void tp_allreduce_fp8_stage(
    int blk, int n_blks, const float* __restrict__ in_local, uint16_t* __restrict__ resid,
    uint8_t* __restrict__ my_recv_base, uint8_t* __restrict__ peer_recv_base,
    int n_elems, int groups_per_blk, size_t slot_stride, size_t scale_off, int rank,
    uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
    uint32_t* arrive_cnt, uint64_t* local_ready,
    const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    __shared__ uint64_t s_ep;
    __shared__ __align__(16) float s_scales[256];
    const int tid = threadIdx.x;
    const int hwarp = tid >> 4;
    const int hlane = tid & 15;
    constexpr int kHWarps = kThreads >> 4;

    if (tid == 0) {
        const uint64_t ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
        if (n_blks == 1) *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_groups = n_elems >> 8;
    const int g0 = blk * groups_per_blk;
    const int g1 = min(n_groups, g0 + groups_per_blk);
    const int my_ng = max(0, g1 - g0);
    const int my_nv4 = (my_ng + 3) >> 2;

    uint8_t* peer_slot = peer_recv_base + (size_t) slot * slot_stride;
    const uint8_t* my_slot = my_recv_base + (size_t) slot * slot_stride;
    uint4* peer_codes = reinterpret_cast<uint4*>(peer_slot);
    uint4* peer_scales_v4 = reinterpret_cast<uint4*>(peer_slot + scale_off);
    const uint4* my_codes = reinterpret_cast<const uint4*>(my_slot);
    const uint4* my_scales_v4 = reinterpret_cast<const uint4*>(my_slot + scale_off);
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    uint4* res_v = reinterpret_cast<uint4*>(resid);

    float4 reg[4][4];
    int r_idx = 0;
    for (int lg = hwarp; lg < my_ng; lg += kHWarps) {
        const int g = g0 + lg;
        const int idx16 = g * 16 + hlane;
        const float4 a0 = in_v[4 * idx16 + 0];
        const float4 a1 = in_v[4 * idx16 + 1];
        const float4 a2 = in_v[4 * idx16 + 2];
        const float4 a3 = in_v[4 * idx16 + 3];
        if (r_idx < 4) { reg[r_idx][0] = a0; reg[r_idx][1] = a1; reg[r_idx][2] = a2; reg[r_idx][3] = a3; ++r_idx; }
        float amax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a2.z), fabsf(a2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a3.x), fabsf(a3.y)), fmaxf(fabsf(a3.z), fabsf(a3.w))));
        amax = halfwarp_max_f32(amax);
        const float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        const float inv_s = 1.0f / sc;
        const uint4 q = make_uint4(
            pack_f32x4_fp8(a0.x, a0.y, a0.z, a0.w, inv_s),
            pack_f32x4_fp8(a1.x, a1.y, a1.z, a1.w, inv_s),
            pack_f32x4_fp8(a2.x, a2.y, a2.z, a2.w, inv_s),
            pack_f32x4_fp8(a3.x, a3.y, a3.z, a3.w, inv_s));
        st_wt_v4_u32(peer_codes + idx16, q);
        if (hlane == 0) s_scales[lg] = sc;
    }

    __syncthreads();
    if (tid < my_nv4) {
        st_wt_v4_u32(peer_scales_v4 + (g0 >> 2) + tid, reinterpret_cast<const uint4*>(s_scales)[tid]);
    }
    __syncthreads();

    if (tid == 0) {
        fence_acq_rel_sys();
        if (n_blks == 1) {
            st_release_sys_u64(peer_sig, ep);
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
        } else {
            const uint32_t prev = atomicAdd(arrive_cnt, 1u);
            if (prev == (uint32_t) (n_blks - 1)) {
                *arrive_cnt = 0u;
                *my_epoch = ep;
                st_release_sys_u64(peer_sig, ep);
                spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
                st_release_gpu_u64(local_ready, ep);
            } else {
                spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < my_nv4) {
        reinterpret_cast<uint4*>(s_scales)[tid] = ld_cg_v4_u32(my_scales_v4 + (g0 >> 2) + tid);
    }
    __syncthreads();

    r_idx = 0;
    for (int lg = hwarp; lg < my_ng; lg += kHWarps) {
        const int g = g0 + lg;
        const int idx16 = g * 16 + hlane;
        const float4 a0 = (r_idx < 4) ? reg[r_idx][0] : in_v[4 * idx16 + 0];
        const float4 a1 = (r_idx < 4) ? reg[r_idx][1] : in_v[4 * idx16 + 1];
        const float4 a2 = (r_idx < 4) ? reg[r_idx][2] : in_v[4 * idx16 + 2];
        const float4 a3 = (r_idx < 4) ? reg[r_idx][3] : in_v[4 * idx16 + 3];
        if (r_idx < 4) ++r_idx;
        const float p_scale = s_scales[lg];
        const uint4 pq = ld_cg_v4_u32(my_codes + idx16);
        const float4 b0 = unpack_fp8x4_f32(pq.x, p_scale);
        const float4 b1 = unpack_fp8x4_f32(pq.y, p_scale);
        const float4 b2 = unpack_fp8x4_f32(pq.z, p_scale);
        const float4 b3 = unpack_fp8x4_f32(pq.w, p_scale);
        res_v[2 * idx16 + 0] = add_f32x8_into_bf16x8(a0, a1, b0, b1, res_v[2 * idx16 + 0], rank);
        res_v[2 * idx16 + 1] = add_f32x8_into_bf16x8(a2, a3, b2, b3, res_v[2 * idx16 + 1], rank);
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_fp8_kernel(const float* __restrict__ in_local, uint16_t* __restrict__ resid,
                        uint8_t* __restrict__ my_recv_base, uint8_t* __restrict__ peer_recv_base,
                        int n_elems, int groups_per_blk, size_t slot_stride, size_t scale_off, int rank,
                        uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                        uint32_t* arrive_cnt, uint64_t* local_ready,
                        const uint32_t* abort_flag, uint32_t* timeout_flag) {
    tp_allreduce_fp8_stage<kThreads>(
        (int) blockIdx.x, (int) gridDim.x, in_local, resid, my_recv_base, peer_recv_base,
        n_elems, groups_per_blk, slot_stride, scale_off, rank,
        my_epoch, my_sig, peer_sig, arrive_cnt, local_ready, abort_flag, timeout_flag);
}

__host__ __device__ __forceinline__ size_t fp4_row_stride(int H) {
    const size_t sc_b = (((size_t) (H / 32) * 2) + 63) & ~(size_t) 63;
    return (size_t) (H / 2) + sc_b;
}

__device__ __forceinline__ void bf16_to_fp4_rows_stage(int gwarp, int gstride, int lane,
                                                       const uint16_t* __restrict__ in_bf16,
                                                       uint8_t* __restrict__ out_packed,
                                                       int nr, int H, size_t row_stride) {
    const int B256 = H >> 8;
    const size_t code_bytes_row = (size_t) (H >> 1);
    const int total_b256 = nr * B256;
    const int grp4 = lane >> 2;
    const int sub4 = lane & 3;
    for (int bb = gwarp; bb < total_b256; bb += gstride) {
        const int r = bb / B256;
        const int b = bb % B256;
        const uint4 v = reinterpret_cast<const uint4*>(in_bf16 + (size_t) r * (size_t) H + (size_t) b * 256)[lane];
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const __half sh = __float2half_rn(fmaxf(amax * (1.0f / 6.0f), 1e-5f));
        const float inv_s = 1.0f / __half2float(sh);
        uint8_t* dst_row = out_packed + (size_t) r * row_stride;
        reinterpret_cast<uint32_t*>(dst_row + (size_t) b * 128)[lane] =
            pack_f32x8_fp4(make_float4(f0.x, f0.y, f1.x, f1.y), make_float4(f2.x, f2.y, f3.x, f3.y), inv_s);
        if (sub4 == 0) {
            reinterpret_cast<uint16_t*>(dst_row + code_bytes_row)[b * 8 + grp4] = __half_as_ushort(sh);
        }
    }
}

__global__ void bf16_to_fp4_rows_kernel(const uint16_t* __restrict__ in_bf16, uint8_t* __restrict__ out_packed,
                                        int nr, int H, size_t row_stride) {
    bf16_to_fp4_rows_stage((int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5),
                           (int) ((gridDim.x * blockDim.x) >> 5),
                           (int) (threadIdx.x & 31),
                           in_bf16, out_packed, nr, H, row_stride);
}

__device__ __forceinline__ void fp4_chunk_add_pair_stage(int gwarp, int gstride, int lane,
                                                         const uint16_t* __restrict__ in_local_bf16,
                                                         const uint8_t* __restrict__ peer_packed,
                                                         uint16_t* __restrict__ resid_bf16,
                                                         int nr, int H, size_t row_stride, int rank) {
    const int B256 = H >> 8;
    const size_t code_bytes_row = (size_t) (H >> 1);
    const int total_b256 = nr * B256;
    const int grp4 = lane >> 2;
    const int sub4 = lane & 3;
    for (int bb = gwarp; bb < total_b256; bb += gstride) {
        const int r = bb / B256;
        const int b = bb % B256;
        const size_t elem_off = (size_t) r * (size_t) H + (size_t) b * 256;
        const uint8_t* peer_row = peer_packed + (size_t) r * row_stride;
        uint16_t raw_s = 0;
        if (sub4 == 0) raw_s = reinterpret_cast<const uint16_t*>(peer_row + code_bytes_row)[b * 8 + grp4];
        raw_s = __shfl_sync(0xffffffffu, raw_s, grp4 << 2);
        const float p_scale = __half2float(__ushort_as_half(raw_s));
        const uint32_t pq = reinterpret_cast<const uint32_t*>(peer_row + (size_t) b * 128)[lane];
        float4 b0, b1;
        unpack_fp4x8_f32(pq, p_scale, b0, b1);
        const uint4 lv = reinterpret_cast<const uint4*>(in_local_bf16 + elem_off)[lane];
        const float2 l0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lv.x));
        const float2 l1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lv.y));
        const float2 l2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lv.z));
        const float2 l3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&lv.w));
        uint4* rv = reinterpret_cast<uint4*>(resid_bf16 + elem_off);
        rv[lane] = add_f32x8_into_bf16x8(make_float4(l0.x, l0.y, l1.x, l1.y),
                                         make_float4(l2.x, l2.y, l3.x, l3.y), b0, b1, rv[lane], rank);
    }
}

__global__ void fp4_chunk_add_pair_kernel(const uint16_t* __restrict__ in_local_bf16,
                                          const uint8_t* __restrict__ peer_packed,
                                          uint16_t* __restrict__ resid_bf16,
                                          int nr, int H, size_t row_stride, int rank) {
    fp4_chunk_add_pair_stage((int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5),
                             (int) ((gridDim.x * blockDim.x) >> 5),
                             (int) (threadIdx.x & 31),
                             in_local_bf16, peer_packed, resid_bf16, nr, H, row_stride, rank);
}

void launch_wire_encode(const uint16_t* in_bf16, uint8_t* out_packed, int nr, int H, size_t rstride, cudaStream_t s) {
    const int blocks = std::min(256, (nr * (H >> 8) + 7) / 8);
    bf16_to_fp4_rows_kernel<<<blocks, 256, 0, s>>>(in_bf16, out_packed, nr, H, rstride);
}

void launch_wire_decode_add(const uint16_t* in_local_bf16, const uint8_t* peer_packed, uint16_t* resid_bf16,
                            int nr, int H, size_t rstride, int rank, cudaStream_t s) {
    const int blocks = std::min(256, (nr * (H >> 8) + 7) / 8);
    fp4_chunk_add_pair_kernel<<<blocks, 256, 0, s>>>(in_local_bf16, peer_packed, resid_bf16, nr, H, rstride, rank);
}

int compute_slices(int T, int max_slices, int* r0s, int* nrs, bool align256) {
    max_slices = std::clamp(max_slices, 1, TpSync::kChunkMaxSlices);
    if (align256) {
        if (T <= 256 || max_slices == 1) { r0s[0] = 0; nrs[0] = T; return 1; }
        int step = 256;
        while ((T + step - 1) / step > max_slices) step += 256;
        int ns = 0;
        for (int r = 0; r < T; r += step) {
            r0s[ns] = r;
            nrs[ns] = std::min(step, T - r);
            ++ns;
        }
        return ns;
    }
    const int ns = std::min(max_slices, T >= 1024 ? 8 : (T >= 256 ? 4 : (T >= 64 ? 2 : 1)));
    for (int i = 0; i < ns; ++i) {
        r0s[i] = (T * i) / ns;
        nrs[i] = (T * (i + 1)) / ns - r0s[i];
    }
    return ns;
}

void run_chunk_sub(const uint16_t* in_local_bf16, uint16_t* resid_bf16, int T, int H, const TpSync& sync,
                   cudaStream_t s) {
    const cudaStream_t sd = static_cast<cudaStream_t>(sync.copy_d2h);
    const cudaStream_t sh = static_cast<cudaStream_t>(sync.copy_h2d);

    const int sl = static_cast<int>(sync.chunk_epoch & (TpSync::kChunkSlots - 1));
    ++sync.chunk_epoch;

    if (sync.slot_used[sl]) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sync.ev_slot_done[sl]));
        sync.barrier->arrive_and_wait();
    }
    sync.slot_used[sl] = true;

    const size_t rstride = fp4_row_stride(H);
    int r0s[TpSync::kChunkMaxSlices], nrs[TpSync::kChunkMaxSlices];
    const int ns = compute_slices(T, sync.target_slices, r0s, nrs, false);

    for (int i = 0; i < ns; ++i) {
        const size_t elem_off = (size_t) r0s[i] * (size_t) H;
        const size_t byte_off = (size_t) r0s[i] * rstride;
        const size_t bytes = (size_t) nrs[i] * rstride;
        launch_wire_encode(in_local_bf16 + elem_off, sync.d_chunk_out + byte_off, nrs[i], H, rstride, s);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_quant[i]), s);
        cudaStreamWaitEvent(sd, static_cast<cudaEvent_t>(sync.ev_quant[i]), 0);
        cudaMemcpyAsync(sync.peer_chunk_in[sl] + byte_off, sync.d_chunk_out + byte_off, bytes,
                        cudaMemcpyDeviceToHost, sd);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_d2h[i]), sd);
    }

    for (int i = 0; i < ns; ++i) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sync.ev_d2h[i]));
        sync.barrier->arrive_and_wait();
        const size_t elem_off = (size_t) r0s[i] * (size_t) H;
        const size_t byte_off = (size_t) r0s[i] * rstride;
        const size_t bytes = (size_t) nrs[i] * rstride;
        cudaMemcpyAsync(sync.d_chunk_in + byte_off, sync.my_chunk_in[sl] + byte_off, bytes,
                        cudaMemcpyHostToDevice, sh);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_h2d[i]), sh);
        cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(sync.ev_h2d[i]), 0);
        launch_wire_decode_add(in_local_bf16 + elem_off, sync.d_chunk_in + byte_off, resid_bf16 + elem_off,
                               nrs[i], H, rstride, sync.rank, s);
    }

    cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_slot_done[sl]), sh);
}

}  // namespace

bool tp_sync_init(int dev0, int dev1, int max_dec_elems, int max_chunk_elems, TpSync& s0, TpSync& s1, std::string& err) {
    s0 = {};
    s1 = {};
    max_dec_elems = (max_dec_elems + 255) & ~255;
    max_chunk_elems = (max_chunk_elems + 255) & ~255;
    const int max_dec_groups = max_dec_elems / TpSync::kGroup;
    const int max_chunk_groups = max_chunk_elems / TpSync::kGroup;

    // Decode slot: FP8 E4M3 codes (1 B/elem) + per-256 FP32 scales (4 B/group), 256-byte aligned
    const size_t dec_scale_off = ((size_t) max_dec_elems + 255) & ~(size_t) 255;
    const size_t dec_scale_bytes = (size_t) max_dec_groups * 4;
    const size_t dec_slot_stride = (dec_scale_off + dec_scale_bytes + 255) & ~(size_t) 255;
    const size_t dec_ring_bytes = (size_t) TpSync::kSlots * dec_slot_stride;
    const size_t dec_region_bytes = 256 + 2 * dec_ring_bytes;

    uint8_t* h_dec = nullptr;
    if (cudaHostAlloc((void**) &h_dec, dec_region_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "tp_sync_init: out of page-locked host memory for decode ring";
        return false;
    }
    std::memset(h_dec, 0, dec_region_bytes);

    const size_t chunk_slot_bytes = ((size_t) max_chunk_elems + (size_t) max_chunk_groups * 8 + 4095) & ~(size_t) 4095;
    const size_t chunk_region_bytes = (size_t) (2 * TpSync::kChunkSlots) * chunk_slot_bytes;
    uint8_t* h_chunk = nullptr;
    if (cudaHostAlloc((void**) &h_chunk, chunk_region_bytes, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFreeHost(h_dec);
        err = "tp_sync_init: out of page-locked host memory for chunk exchange";
        return false;
    }

    auto* bar = new TpChunkBarrier();

    auto setup_rank = [&](TpSync& s, int dev, int peer_dev, int rank) -> bool {
        const core::OnDevice on(dev);
        s.dev = dev;
        s.peer_dev = peer_dev;
        s.rank = rank;
        s.max_dec_elems = max_dec_elems;
        s.max_dec_groups = max_dec_groups;
        s.max_chunk_elems = max_chunk_elems;
        s.max_chunk_groups = max_chunk_groups;
        s.target_slices = TpSync::kDefaultSlices;
        s.dec_slot_stride = dec_slot_stride;
        s.dec_scale_off = dec_scale_off;
        s.chunk_slot_bytes = chunk_slot_bytes;
        s.barrier = bar;
        if (rank == 0) {
            s.h_dec_region = h_dec;
            s.h_chunk_region = h_chunk;
        }

        void* d_dec = nullptr;
        if (cudaHostGetDevicePointer(&d_dec, h_dec, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tp_sync_init: cudaHostGetDevicePointer failed";
            return false;
        }
        uint8_t* base = static_cast<uint8_t*>(d_dec);
        s.my_sig = reinterpret_cast<uint64_t*>(base + (rank == 0 ? 0 : 64));
        s.peer_sig = reinterpret_cast<uint64_t*>(base + (rank == 0 ? 64 : 0));
        s.h_abort = reinterpret_cast<uint32_t*>(h_dec + 128);
        s.h_timeout = reinterpret_cast<uint32_t*>(h_dec + 132);
        s.d_abort = reinterpret_cast<uint32_t*>(base + 128);
        s.d_timeout = reinterpret_cast<uint32_t*>(base + 132);
        s.my_recv_fp8 = base + 256 + (rank == 0 ? 0 : dec_ring_bytes);
        s.peer_recv_fp8 = base + 256 + (rank == 0 ? dec_ring_bytes : 0);

        uint8_t* d_meta = nullptr;
        if (cudaMalloc(&d_meta, 256) != cudaSuccess || cudaMemset(d_meta, 0, 256) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tp_sync_init: out of VRAM for local sync counters";
            return false;
        }
        s.my_epoch = reinterpret_cast<uint64_t*>(d_meta);
        s.arrive_cnt = reinterpret_cast<uint32_t*>(d_meta + 64);
        s.local_ready = reinterpret_cast<uint64_t*>(d_meta + 128);

        for (int sl = 0; sl < TpSync::kChunkSlots; ++sl) {
            const size_t my_idx = (size_t) (rank * TpSync::kChunkSlots + sl);
            const size_t peer_idx = (size_t) ((1 - rank) * TpSync::kChunkSlots + sl);
            s.my_chunk_in[sl] = h_chunk + my_idx * chunk_slot_bytes;
            s.peer_chunk_in[sl] = h_chunk + peer_idx * chunk_slot_bytes;
        }
        if (cudaMalloc(&s.d_chunk_out, chunk_slot_bytes) != cudaSuccess ||
            cudaMalloc(&s.d_chunk_in, chunk_slot_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "tp_sync_init: out of VRAM for chunk exchange staging";
            return false;
        }
        cudaStream_t sd = nullptr, sh = nullptr;
        if (cudaStreamCreateWithFlags(&sd, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&sh, cudaStreamNonBlocking) != cudaSuccess) {
            err = "tp_sync_init: failed creating DMA streams";
            return false;
        }
        s.copy_d2h = sd;
        s.copy_h2d = sh;
        for (int i = 0; i < TpSync::kChunkMaxSlices; ++i) {
            cudaEvent_t eq = nullptr, ed = nullptr, eh = nullptr;
            cudaEvent_t eq2 = nullptr, ed2 = nullptr, eh2 = nullptr;
            if (cudaEventCreateWithFlags(&eq, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ed, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&eh, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&eq2, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ed2, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&eh2, cudaEventDisableTiming) != cudaSuccess) {
                err = "tp_sync_init: failed creating slice events";
                return false;
            }
            s.ev_quant[i] = eq;  s.ev_d2h[i] = ed;   s.ev_h2d[i] = eh;
            s.ev_quant2[i] = eq2; s.ev_d2h2[i] = ed2; s.ev_h2d2[i] = eh2;
        }
        for (int sl = 0; sl < TpSync::kChunkSlots; ++sl) {
            cudaEvent_t es = nullptr;
            if (cudaEventCreateWithFlags(&es, cudaEventDisableTiming) != cudaSuccess) {
                err = "tp_sync_init: failed creating slot events";
                return false;
            }
            s.ev_slot_done[sl] = es;
        }
        return true;
    };

    if (!setup_rank(s0, dev0, dev1, 0) || !setup_rank(s1, dev1, dev0, 1)) {
        tp_sync_free(s0, s1);
        return false;
    }

    basalt::log::info("basalt dense", "tensor parallel: CUDA%d (rank 0) <-> CUDA%d (rank 1), dec_ring=%.2f MiB, chunk_dma=%.1f MiB",
                      dev0, dev1,
                      (double) dec_region_bytes / (1024.0 * 1024.0),
                      (double) chunk_region_bytes / (1024.0 * 1024.0));
    return true;
}

void tp_sync_free(TpSync& s0, TpSync& s1) {
    auto free_rank = [](TpSync& s) {
        if (s.dev < 0) return;
        const core::OnDevice on(s.dev);
        if (s.copy_d2h) { cudaStreamDestroy(static_cast<cudaStream_t>(s.copy_d2h)); s.copy_d2h = nullptr; }
        if (s.copy_h2d) { cudaStreamDestroy(static_cast<cudaStream_t>(s.copy_h2d)); s.copy_h2d = nullptr; }
        for (int i = 0; i < TpSync::kChunkMaxSlices; ++i) {
            if (s.ev_quant[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_quant[i])); s.ev_quant[i] = nullptr; }
            if (s.ev_d2h[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_d2h[i])); s.ev_d2h[i] = nullptr; }
            if (s.ev_h2d[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_h2d[i])); s.ev_h2d[i] = nullptr; }
            if (s.ev_quant2[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_quant2[i])); s.ev_quant2[i] = nullptr; }
            if (s.ev_d2h2[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_d2h2[i])); s.ev_d2h2[i] = nullptr; }
            if (s.ev_h2d2[i]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_h2d2[i])); s.ev_h2d2[i] = nullptr; }
        }
        for (int sl = 0; sl < TpSync::kChunkSlots; ++sl) {
            if (s.ev_slot_done[sl]) { cudaEventDestroy(static_cast<cudaEvent_t>(s.ev_slot_done[sl])); s.ev_slot_done[sl] = nullptr; }
        }
        if (s.d_chunk_out) { cudaFree(s.d_chunk_out); s.d_chunk_out = nullptr; }
        if (s.d_chunk_in) { cudaFree(s.d_chunk_in); s.d_chunk_in = nullptr; }
        if (s.my_epoch) { cudaFree(s.my_epoch); s.my_epoch = nullptr; }
        s.dev = -1;
    };
    TpChunkBarrier* bar = s0.barrier ? s0.barrier : s1.barrier;
    uint8_t* h_dec = s0.h_dec_region;
    uint8_t* h_chunk = s0.h_chunk_region;
    free_rank(s0);
    free_rank(s1);
    if (h_dec) cudaFreeHost(h_dec);
    if (h_chunk) cudaFreeHost(h_chunk);
    delete bar;
    s0 = {};
    s1 = {};
}

void tp_sync_reset_errors(TpSync& s0, TpSync& s1) {
    if (s0.h_abort) *reinterpret_cast<volatile uint32_t*>(s0.h_abort) = 0u;
    if (s0.h_timeout) *reinterpret_cast<volatile uint32_t*>(s0.h_timeout) = 0u;
    (void) s1;
}

bool tp_sync_has_error(const TpSync& s) {
    if (!s.h_abort || !s.h_timeout) return false;
    return *reinterpret_cast<const volatile uint32_t*>(s.h_abort) != 0u ||
           *reinterpret_cast<const volatile uint32_t*>(s.h_timeout) != 0u;
}

int tp_sync_max_chunk_rows(const TpSync& s, int H) {
    if (H <= 0) return 0;
    return (int) (s.chunk_slot_bytes / fp4_row_stride(H));
}

void tp_allreduce_add_bf16(const float* in_local_f32, uint16_t* resid_bf16, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int n_groups = n_elems >> 8;
    int blocks = (n_groups <= 64) ? 1 : std::min(8, std::max(1, (n_groups + 31) / 32));
    int gpb = ((n_groups + blocks - 1) / blocks + 3) & ~3;
    while (gpb > 256 && blocks < 32) { ++blocks; gpb = ((n_groups + blocks - 1) / blocks + 3) & ~3; }
    blocks = (n_groups + gpb - 1) / gpb;
    launch_pdl(tp_allreduce_fp8_kernel<256>, dim3(blocks), dim3(256), 0, s,
               in_local_f32, resid_bf16, sync.my_recv_fp8, sync.peer_recv_fp8,
               n_elems, gpb, sync.dec_slot_stride, sync.dec_scale_off, sync.rank,
               sync.my_epoch, sync.my_sig, sync.peer_sig,
               sync.arrive_cnt, sync.local_ready,
               sync.d_abort, sync.d_timeout);
}

void tp_chunk_allreduce_add_bf16(const uint16_t* in_local_bf16, uint16_t* resid_bf16, int T, int H, const TpSync& sync,
                                 void* stream) {
    if (T <= 0 || H <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int max_rows = std::max(1, tp_sync_max_chunk_rows(sync, H));
    for (int r = 0; r < T; r += max_rows) {
        const int nr = std::min(max_rows, T - r);
        const size_t off = (size_t) r * (size_t) H;
        run_chunk_sub(in_local_bf16 + off, resid_bf16 + off, nr, H, sync, s);
    }
}

void tp_chunk_fused_pair(uint16_t* tmp_bf16, uint16_t* resid_bf16, int T, int H, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& proj1_slice,
                         const std::function<void(int r0, int nr)>& ffn_proj2_slice,
                         const std::function<void(int r0, int nr)>& next_qkv_slice) {
    if (T <= 0 || H <= 0) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const cudaStream_t sd = static_cast<cudaStream_t>(sync.copy_d2h);
    const cudaStream_t sh = static_cast<cudaStream_t>(sync.copy_h2d);

    const int sl0 = static_cast<int>(sync.chunk_epoch & (TpSync::kChunkSlots - 1));
    ++sync.chunk_epoch;
    const int sl1 = static_cast<int>(sync.chunk_epoch & (TpSync::kChunkSlots - 1));
    ++sync.chunk_epoch;

    if (sync.slot_used[sl0]) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sync.ev_slot_done[sl0]));
        sync.barrier->arrive_and_wait();
    }
    sync.slot_used[sl0] = true;

    const size_t rstride = fp4_row_stride(H);
    int r0s[TpSync::kChunkMaxSlices], nrs[TpSync::kChunkMaxSlices];
    const int ns = compute_slices(T, sync.target_slices, r0s, nrs, true);

    for (int i = 0; i < ns; ++i) {
        const size_t elem_off = (size_t) r0s[i] * (size_t) H;
        const size_t byte_off = (size_t) r0s[i] * rstride;
        const size_t bytes = (size_t) nrs[i] * rstride;
        proj1_slice(r0s[i], nrs[i]);
        launch_wire_encode(tmp_bf16 + elem_off, sync.d_chunk_out + byte_off, nrs[i], H, rstride, s);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_quant[i]), s);
        cudaStreamWaitEvent(sd, static_cast<cudaEvent_t>(sync.ev_quant[i]), 0);
        cudaMemcpyAsync(sync.peer_chunk_in[sl0] + byte_off, sync.d_chunk_out + byte_off, bytes,
                        cudaMemcpyDeviceToHost, sd);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_d2h[i]), sd);
    }

    if (sync.slot_used[sl1]) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sync.ev_slot_done[sl1]));
        sync.barrier->arrive_and_wait();
    }
    sync.slot_used[sl1] = true;

    for (int i = 0; i < ns; ++i) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sync.ev_d2h[i]));
        sync.barrier->arrive_and_wait();
        const size_t elem_off = (size_t) r0s[i] * (size_t) H;
        const size_t byte_off = (size_t) r0s[i] * rstride;
        const size_t bytes = (size_t) nrs[i] * rstride;
        cudaMemcpyAsync(sync.d_chunk_in + byte_off, sync.my_chunk_in[sl0] + byte_off, bytes,
                        cudaMemcpyHostToDevice, sh);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_h2d[i]), sh);
        cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(sync.ev_h2d[i]), 0);
        launch_wire_decode_add(tmp_bf16 + elem_off, sync.d_chunk_in + byte_off, resid_bf16 + elem_off,
                               nrs[i], H, rstride, sync.rank, s);
        ffn_proj2_slice(r0s[i], nrs[i]);
        launch_wire_encode(tmp_bf16 + elem_off, sync.d_chunk_out + byte_off, nrs[i], H, rstride, s);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_quant2[i]), s);
        cudaStreamWaitEvent(sd, static_cast<cudaEvent_t>(sync.ev_quant2[i]), 0);
        cudaMemcpyAsync(sync.peer_chunk_in[sl1] + byte_off, sync.d_chunk_out + byte_off, bytes,
                        cudaMemcpyDeviceToHost, sd);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_d2h2[i]), sd);
    }
    cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_slot_done[sl0]), sh);

    for (int i = 0; i < ns; ++i) {
        cudaEventSynchronize(static_cast<cudaEvent_t>(sync.ev_d2h2[i]));
        sync.barrier->arrive_and_wait();
        const size_t elem_off = (size_t) r0s[i] * (size_t) H;
        const size_t byte_off = (size_t) r0s[i] * rstride;
        const size_t bytes = (size_t) nrs[i] * rstride;
        cudaMemcpyAsync(sync.d_chunk_in + byte_off, sync.my_chunk_in[sl1] + byte_off, bytes,
                        cudaMemcpyHostToDevice, sh);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_h2d2[i]), sh);
        cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(sync.ev_h2d2[i]), 0);
        launch_wire_decode_add(tmp_bf16 + elem_off, sync.d_chunk_in + byte_off, resid_bf16 + elem_off,
                               nrs[i], H, rstride, sync.rank, s);
        if (next_qkv_slice) next_qkv_slice(r0s[i], nrs[i]);
    }
    cudaEventRecord(static_cast<cudaEvent_t>(sync.ev_slot_done[sl1]), sh);
}

}  // namespace basalt::kernels
