// src/models/qwen4exp/kernels/tp_allreduce.cu - 2-GPU direct-P2P All-Reduce and logit gather (see tp_allreduce.hpp).
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <thread>

namespace basalt::kernels {
namespace {

constexpr uint64_t kTimeoutCycles = 15000000000ULL;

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

__device__ __forceinline__ void spin_wait_gpu_sig(const uint64_t* sig, uint64_t target,
                                                  const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    while (ld_acquire_gpu_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u ||
                (clock64() - t0) > kTimeoutCycles) {
                *timeout_flag = 1u;
                break;
            }
        }
    }
}

__device__ __forceinline__ void st_wt_v4_f32(float4* ptr, float4 val) {
    asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
}

__device__ __forceinline__ void st_wt_v4_u32(uint4* ptr, uint4 val) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
}

__device__ __forceinline__ float4 ld_cg_v4_f32(const float4* ptr) {
    float4 val;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ uint4 ld_cg_v4_u32(const uint4* ptr) {
    uint4 val;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void st_wt_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}

__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

// Strict total order matching sampler.cu: larger finite value wins, lower token id wins ties, -inf/NaN -> 0.
__device__ __forceinline__ uint64_t tp_head_order_key(float v, int32_t id) {
    if (isnan(v) || v == -INFINITY) return 0ull;
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    const uint32_t ord = (b & 0x80000000u) != 0u ? ~b : (b ^ 0x80000000u);
    return ((uint64_t) ord << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}

__device__ __forceinline__ float tp_head_key_val(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0u ? (o ^ 0x80000000u) : ~o);
}

__device__ __forceinline__ int32_t tp_head_key_id(uint64_t key) {
    return (int32_t) (0xffffffffu - (uint32_t) key);
}

struct TpHeadKeyDesc {
    __device__ __forceinline__ bool operator()(uint64_t a, uint64_t b) const { return a > b; }
};

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, v, o);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ void spin_wait_sig(const uint64_t* sig, uint64_t target,
                                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = clock64();
    uint32_t spins = 0;
    while (ld_acquire_sys_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u ||
                (clock64() - t0) > kTimeoutCycles) {
                *timeout_flag = 1u;
                break;
            }
        }
    }
}

__device__ __forceinline__ uint32_t add_bf162_det(uint32_t ua, uint32_t ub, int rank) {
    __nv_bfloat162 ba = *reinterpret_cast<__nv_bfloat162*>(&ua);
    __nv_bfloat162 bb = *reinterpret_cast<__nv_bfloat162*>(&ub);
    __nv_bfloat162 br = (rank == 0) ? __hadd2(ba, bb) : __hadd2(bb, ba);
    return *reinterpret_cast<uint32_t*>(&br);
}

// Single-block PUSH FP32 All-Reduce (keeps up to 8 float4 per thread in registers for decode T<=8, N=2048).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_1blk_kernel(const float* __restrict__ in_local, float* __restrict__ out,
                             float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                             int n_elems, int stride, int rank,
                             uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                             const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[8];
    int r_idx = 0;
    pdl_wait();
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 v = in_v[i];
        if (r_idx < 8) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();
    pdl_launch_dependents();

    r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const float4 a = (r_idx < 8) ? reg[r_idx++] : in_v[i];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 res;
        if (rank == 0) {
            res.x = a.x + b.x; res.y = a.y + b.y; res.z = a.z + b.z; res.w = a.w + b.w;
        } else {
            res.x = b.x + a.x; res.y = b.y + a.y; res.z = b.z + a.z; res.w = b.w + a.w;
        }
        out_v[i] = res;
    }
}

// Multi-block PUSH FP32 All-Reduce for larger payloads (and PDL-enabled small payloads with register caching).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_f32_multi_kernel(const float* __restrict__ in_local, float* __restrict__ out,
                              float* __restrict__ my_recv_base, float* __restrict__ peer_recv_base,
                              int n_elems, int stride, int rank,
                              uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                              uint32_t* arrive_cnt, uint64_t* local_ready,
                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    pdl_wait();
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 2;
    const float4* in_v = reinterpret_cast<const float4*>(in_local);
    float4* peer_v = reinterpret_cast<float4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const float4* my_v = reinterpret_cast<const float4*>(my_recv_base + (size_t) slot * (size_t) stride);
    float4* out_v = reinterpret_cast<float4*>(out);

    float4 reg[4];
    int r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 v = in_v[i];
        if (r_idx < 4) reg[r_idx++] = v;
        st_wt_v4_f32(peer_v + i, v);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(arrive_cnt, 1u) + 1u;
        if (arrived == (uint32_t) gridDim.x) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    r_idx = 0;
    for (int i = gtid; i < n_vec; i += gstride) {
        const float4 a = (r_idx < 4) ? reg[r_idx++] : in_v[i];
        const float4 b = ld_cg_v4_f32(my_v + i);
        float4 res;
        if (rank == 0) {
            res.x = a.x + b.x; res.y = a.y + b.y; res.z = a.z + b.z; res.w = a.w + b.w;
        } else {
            res.x = b.x + a.x; res.y = b.y + a.y; res.z = b.z + a.z; res.w = b.w + a.w;
        }
        out_v[i] = res;
    }
}

// Single-block PUSH BF16 All-Reduce (8 bf16 per uint4).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_bf16_1blk_kernel(const uint16_t* __restrict__ in_local, uint16_t* __restrict__ out,
                              uint16_t* __restrict__ my_recv_base, uint16_t* __restrict__ peer_recv_base,
                              int n_elems, int stride, int rank,
                              uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint64_t ep = *my_epoch + 1;
        *my_epoch = ep;
        s_ep = ep;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 3;
    const uint4* in_v = reinterpret_cast<const uint4*>(in_local);
    uint4* peer_v = reinterpret_cast<uint4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const uint4* my_v = reinterpret_cast<const uint4*>(my_recv_base + (size_t) slot * (size_t) stride);
    uint4* out_v = reinterpret_cast<uint4*>(out);

    uint4 reg[8];
    int r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const uint4 v = in_v[i];
        if (r_idx < 8) reg[r_idx++] = v;
        st_wt_v4_u32(peer_v + i, v);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        st_release_sys_u64(peer_sig, ep);
        spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();

    r_idx = 0;
    for (int i = tid; i < n_vec; i += kThreads) {
        const uint4 a = (r_idx < 8) ? reg[r_idx++] : in_v[i];
        const uint4 b = ld_cg_v4_u32(my_v + i);
        uint4 res;
        res.x = add_bf162_det(a.x, b.x, rank);
        res.y = add_bf162_det(a.y, b.y, rank);
        res.z = add_bf162_det(a.z, b.z, rank);
        res.w = add_bf162_det(a.w, b.w, rank);
        out_v[i] = res;
    }
}

// Multi-block PUSH BF16 All-Reduce for prefill chunks (T * 2048).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_bf16_multi_kernel(const uint16_t* __restrict__ in_local, uint16_t* __restrict__ out,
                               uint16_t* __restrict__ my_recv_base, uint16_t* __restrict__ peer_recv_base,
                               int n_elems, int stride, int rank,
                               uint64_t* my_epoch, uint64_t* my_sig, uint64_t* peer_sig,
                               uint32_t* arrive_cnt, uint64_t* local_ready,
                               const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(my_epoch) + 1;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));

    const int n_vec = n_elems >> 3;
    const uint4* in_v = reinterpret_cast<const uint4*>(in_local);
    uint4* peer_v = reinterpret_cast<uint4*>(peer_recv_base + (size_t) slot * (size_t) stride);
    const uint4* my_v = reinterpret_cast<const uint4*>(my_recv_base + (size_t) slot * (size_t) stride);
    uint4* out_v = reinterpret_cast<uint4*>(out);

    for (int i = gtid; i < n_vec; i += gstride) {
        st_wt_v4_u32(peer_v + i, in_v[i]);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(arrive_cnt, 1u) + 1u;
        if (arrived == (uint32_t) gridDim.x) {
            *arrive_cnt = 0u;
            *my_epoch = ep;
            st_release_sys_u64(peer_sig, ep);
            spin_wait_sig(my_sig, ep, abort_flag, timeout_flag);
            st_release_gpu_u64(local_ready, ep);
        } else {
            spin_wait_gpu_sig(local_ready, ep, abort_flag, timeout_flag);
        }
    }
    __syncthreads();

    for (int i = gtid; i < n_vec; i += gstride) {
        const uint4 a = in_v[i];
        const uint4 b = ld_cg_v4_u32(my_v + i);
        uint4 res;
        res.x = add_bf162_det(a.x, b.x, rank);
        res.y = add_bf162_det(a.y, b.y, rank);
        res.z = add_bf162_det(a.z, b.z, rank);
        res.w = add_bf162_det(a.w, b.w, rank);
        out_v[i] = res;
    }
}

struct TpDmaBarrier {
    std::atomic<uint64_t> ready[2] = {0, 0};
    // the sliced all-reduce's two rendezvous per epoch: `sent` (each rank recorded its sl_used_ev of the epoch before)
    // and `posted` (each rank recorded this epoch's sl_sent_ev)
    std::atomic<uint64_t> sent[2] = {0, 0};
    std::atomic<uint64_t> posted[2] = {0, 0};
};

// both ranks' host threads at epoch `ep` of `flag`; false when the sync was aborted
bool rendezvous(std::atomic<uint64_t>* flag, int rank, uint64_t ep, const uint32_t* h_abort) {
    flag[rank].store(ep, std::memory_order_release);
    while (flag[1 - rank].load(std::memory_order_acquire) < ep) {
        if (h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(h_abort) != 0u) return false;
        std::this_thread::yield();
    }
    return true;
}

// HBM-speed BF16 add kernel for DMA cudaMemcpyPeerAsync prefill All-Reduce.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_allreduce_bf16_add_kernel(const uint16_t* __restrict__ in_local, const uint16_t* __restrict__ my_recv_slot,
                             uint16_t* __restrict__ out, int n_elems, int rank) {
    const int n_vec = n_elems >> 3;
    const uint4* in_v = reinterpret_cast<const uint4*>(in_local);
    const uint4* my_v = reinterpret_cast<const uint4*>(my_recv_slot);
    uint4* out_v = reinterpret_cast<uint4*>(out);
    const int gtid = blockIdx.x * kThreads + threadIdx.x;
    const int gstride = gridDim.x * kThreads;
    for (int i = gtid; i < n_vec; i += gstride) {
        const uint4 a = in_v[i];
        const uint4 b = ld_cg_v4_u32(my_v + i);
        uint4 res;
        res.x = add_bf162_det(a.x, b.x, rank);
        res.y = add_bf162_det(a.y, b.y, rank);
        res.z = add_bf162_det(a.z, b.z, rank);
        res.w = add_bf162_det(a.w, b.w, rank);
        out_v[i] = res;
    }
}

// Rank 1 pushes [T x r1] logits to Rank 0's peer_dst[t * ld_dst + 0..r1-1] and signals peer_head_sig.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_push_logits_f32_kernel(const float* __restrict__ local_y, float* __restrict__ peer_dst,
                          int T, int r1_vec, int ld_vec,
                          uint64_t* head_epoch, uint64_t* peer_head_sig, uint32_t* head_arrive) {
    const int tid = threadIdx.x;
    const int gtid = blockIdx.x * kThreads + tid;
    const int gstride = gridDim.x * kThreads;
    const int total = T * r1_vec;
    const float4* src = reinterpret_cast<const float4*>(local_y);
    float4* dst = reinterpret_cast<float4*>(peer_dst);

    for (int idx = gtid; idx < total; idx += gstride) {
        const int t = idx / r1_vec;
        const int c = idx - t * r1_vec;
        st_wt_v4_f32(dst + (size_t) t * (size_t) ld_vec + c, src[idx]);
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(head_arrive, 1u) + 1u;
        if (arrived == (uint32_t) gridDim.x) {
            *head_arrive = 0u;
            const uint64_t ep = *head_epoch + 1;
            *head_epoch = ep;
            st_release_sys_u64(peer_head_sig, ep);
        }
    }
}

__global__ void __launch_bounds__(32)
tp_wait_logits_kernel(uint64_t* head_epoch, const uint64_t* head_sig,
                      const uint32_t* abort_flag, uint32_t* timeout_flag) {
    if (threadIdx.x == 0) {
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
    }
    pdl_launch_dependents();
}

// Rank 1 distributed LM head push: grid = (TpSync::kHeadSub, T), block = 256.
__global__ void __launch_bounds__(256)
tp_head_push_kernel(const float* __restrict__ local_y, float* __restrict__ peer_dst,
                    uint64_t* __restrict__ peer_topk_base, const int32_t* __restrict__ keep_d,
                    int r0, int r1_vec, int ld_vec,
                    uint64_t* head_epoch, uint64_t* peer_head_sig, uint32_t* head_arrive) {
    using Sort1 = cub::BlockMergeSort<uint64_t, 256, 1>;
    using Sort2 = cub::BlockMergeSort<uint64_t, 256, 2>;
    __shared__ uint64_t s_ep;
    __shared__ int s_keep;
    __shared__ uint64_t s_cut;
    __shared__ int s_ncand;
    __shared__ uint64_t s_cand[512];
    __shared__ union {
        typename Sort1::TempStorage sort1;
        typename Sort2::TempStorage sort2;
        uint64_t warp_red[8];
    } smem;

    const int sub = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(head_epoch) + 1;
        s_keep = *keep_d;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int keep = s_keep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    const int v_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
    const int v_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
    const float4* src = reinterpret_cast<const float4*>(local_y) + (size_t) t * (size_t) r1_vec;
    constexpr size_t kSlotElems = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK;
    uint64_t* peer_topk_slot = peer_topk_base + (size_t) slot * kSlotElems;

    if (keep <= 0 || keep > TpSync::kHeadMaxK) {
        float4* dst = reinterpret_cast<float4*>(peer_dst) + (size_t) t * (size_t) ld_vec;
        for (int i = v_lo + tid; i < v_hi; i += 256) st_wt_v4_f32(dst + i, src[i]);
    } else if (keep == 1) {
        uint64_t best = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += 256) {
            const float4 v = src[i];
            const int base = r0 + (i << 2);
            const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 > best) best = k3;
        }
        best = warp_max_u64(best);
        if (lane == 0) smem.warp_red[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t wv = lane < 8 ? smem.warp_red[lane] : 0ull;
            wv = warp_max_u64(wv);
            if (lane == 0) st_wt_u64(peer_topk_slot + (size_t) t * TpSync::kHeadSub + sub, wv);
        }
    } else {
        // Pass 1: per-thread maximum key across the slice (guarantees every top-keep element >= keep-th thread max).
        uint64_t tmax = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += 256) {
            const float4 v = src[i];
            const int base = r0 + (i << 2);
            const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 > tmax) tmax = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 > tmax) tmax = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 > tmax) tmax = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 > tmax) tmax = k3;
        }
        uint64_t item1[1] = {tmax};
        Sort1(smem.sort1).Sort(item1, TpHeadKeyDesc{});
        if (tid == keep - 1) s_cut = item1[0];
        if (tid == 0) s_ncand = 0;
        __syncthreads();
        const uint64_t eff_cut = s_cut == 0ull ? 1ull : s_cut;

        // Pass 2: only the <= keep threads with tmax >= eff_cut scan their L1-cached slice elements.
        if (tmax >= eff_cut) {
            for (int i = v_lo + tid; i < v_hi; i += 256) {
                const float4 v = src[i];
                const int base = r0 + (i << 2);
                const uint64_t ks[4] = {
                    tp_head_order_key(v.x, base),
                    tp_head_order_key(v.y, base + 1),
                    tp_head_order_key(v.z, base + 2),
                    tp_head_order_key(v.w, base + 3),
                };
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (ks[j] >= eff_cut) {
                        const int pos = atomicAdd(&s_ncand, 1);
                        if (pos < 512) s_cand[pos] = ks[j];
                    }
                }
            }
        }
        __syncthreads();
        const int ncand = s_ncand;
        uint64_t* dst_k = peer_topk_slot + ((size_t) t * TpSync::kHeadSub + sub) * TpSync::kHeadMaxK;
        if (ncand <= 512) {
            uint64_t items2[2];
            items2[0] = (2 * tid < ncand) ? s_cand[2 * tid] : 0ull;
            items2[1] = (2 * tid + 1 < ncand) ? s_cand[2 * tid + 1] : 0ull;
            __syncthreads();
            Sort2(smem.sort2).Sort(items2, TpHeadKeyDesc{});
            if (2 * tid < keep) st_wt_u64(dst_k + 2 * tid, items2[0]);
            if (2 * tid + 1 < keep) st_wt_u64(dst_k + 2 * tid + 1, items2[1]);
        } else {
            // Exact fallback for pathological inputs where >512 elements exceed the keep-th thread max.
            uint64_t prev = 0xffffffffffffffffull;
            for (int r = 0; r < keep; ++r) {
                uint64_t best = 0ull;
                for (int i = v_lo + tid; i < v_hi; i += 256) {
                    const float4 v = src[i];
                    const int base = r0 + (i << 2);
                    const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 < prev && k0 > best) best = k0;
                    const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 < prev && k1 > best) best = k1;
                    const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 < prev && k2 > best) best = k2;
                    const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 < prev && k3 > best) best = k3;
                }
                best = warp_max_u64(best);
                if (lane == 0) smem.warp_red[warp] = best;
                __syncthreads();
                if (warp == 0) {
                    uint64_t wv = lane < 8 ? smem.warp_red[lane] : 0ull;
                    wv = warp_max_u64(wv);
                    if (lane == 0) {
                        s_cut = wv;
                        st_wt_u64(dst_k + r, wv);
                    }
                }
                __syncthreads();
                prev = s_cut;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint32_t arrived = atomicAdd(head_arrive, 1u) + 1u;
        if (arrived == (uint32_t) (gridDim.x * gridDim.y)) {
            *head_arrive = 0u;
            *head_epoch = ep;
            st_release_sys_u64(peer_head_sig, ep);
        }
    }
}

// Rank 0 distributed LM head finish/merge: grid = (TpSync::kHeadSub, T), block = 256.
__global__ void __launch_bounds__(256)
tp_head_finish_kernel(float* __restrict__ head_logits, int32_t* __restrict__ m_out,
                      const uint64_t* __restrict__ my_topk_base, uint64_t* __restrict__ head_r0_arg,
                      uint32_t* __restrict__ head_row_arr, const int32_t* __restrict__ keep_d,
                      int r0, int n_vocab,
                      uint64_t* head_epoch, const uint64_t* head_sig, uint32_t* head_arrive,
                      const uint32_t* abort_flag, uint32_t* timeout_flag) {
    __shared__ uint64_t s_ep;
    __shared__ int s_keep;
    __shared__ int s_last_row;
    __shared__ uint64_t s_warp[8];

    const int sub = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
        s_ep = *reinterpret_cast<const volatile uint64_t*>(head_epoch) + 1;
        s_keep = *keep_d;
    }
    __syncthreads();
    const uint64_t ep = s_ep;
    const int keep = s_keep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    constexpr size_t kSlotElems = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK;
    const uint64_t* my_topk_slot = my_topk_base + (size_t) slot * kSlotElems;

    float* row = head_logits + (size_t) t * (size_t) n_vocab;
    const int r0_vec = r0 >> 2;
    const int r1_vec = (n_vocab - r0) >> 2;

    if (keep == 1) {
        const int v_lo = (int) (((int64_t) sub * r0_vec) / TpSync::kHeadSub);
        const int v_hi = (int) (((int64_t) (sub + 1) * r0_vec) / TpSync::kHeadSub);
        const float4* src = reinterpret_cast<const float4*>(row);
        uint64_t best = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += 256) {
            const float4 v = src[i];
            const int base = i << 2;
            const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 > best) best = k3;
        }
        best = warp_max_u64(best);
        if (lane == 0) s_warp[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t wv = lane < 8 ? s_warp[lane] : 0ull;
            wv = warp_max_u64(wv);
            if (lane == 0) {
                head_r0_arg[(size_t) t * TpSync::kHeadSub + sub] = wv;
                __threadfence();
                s_last_row = (atomicAdd(&head_row_arr[t], 1u) + 1u == (uint32_t) TpSync::kHeadSub) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_last_row) {
            if (tid == 0) {
                head_row_arr[t] = 0u;
                spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
            }
            __syncthreads();
            if (warp == 0) {
                uint64_t k = 0ull;
                if (lane < TpSync::kHeadSub) {
                    k = ld_cg_u64(head_r0_arg + (size_t) t * TpSync::kHeadSub + lane);
                } else if (lane < 2 * TpSync::kHeadSub) {
                    k = ld_cg_u64(my_topk_slot + (size_t) t * TpSync::kHeadSub + (lane - TpSync::kHeadSub));
                }
                k = warp_max_u64(k);
                if (lane == 0) m_out[t] = (k != 0ull) ? tp_head_key_id(k) : 0;
            }
        }
    } else if (keep > 1 && keep <= TpSync::kHeadMaxK) {
        const int v_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
        const int v_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
        float4* dst = reinterpret_cast<float4*>(row + r0);
        const float4 ninf = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        for (int i = v_lo + tid; i < v_hi; i += 256) dst[i] = ninf;
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            s_last_row = (atomicAdd(&head_row_arr[t], 1u) + 1u == (uint32_t) TpSync::kHeadSub) ? 1 : 0;
        }
        __syncthreads();
        if (s_last_row) {
            if (tid == 0) {
                head_row_arr[t] = 0u;
                spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
            }
            __syncthreads();
            const int total = TpSync::kHeadSub * keep;
            for (int i = tid; i < total; i += 256) {
                const int s = i / keep;
                const int j = i - s * keep;
                const uint64_t k = ld_cg_u64(my_topk_slot + ((size_t) t * TpSync::kHeadSub + s) * TpSync::kHeadMaxK + j);
                if (k != 0ull) row[tp_head_key_id(k)] = tp_head_key_val(k);
            }
        }
    } else {
        // Full logits mode: scan Rank 0's slice first (overlapped with Rank 1's P2P push), wait, then scan Rank 1's slice.
        const int v0_lo = (int) (((int64_t) sub * r0_vec) / TpSync::kHeadSub);
        const int v0_hi = (int) (((int64_t) (sub + 1) * r0_vec) / TpSync::kHeadSub);
        const float4* src0 = reinterpret_cast<const float4*>(row);
        uint64_t best = 0ull;
        for (int i = v0_lo + tid; i < v0_hi; i += 256) {
            const float4 v = src0[i];
            const int base = i << 2;
            const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 > best) best = k3;
        }
        if (tid == 0) spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
        __syncthreads();
        const int v1_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
        const int v1_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
        const float4* src1 = reinterpret_cast<const float4*>(row + r0);
        for (int i = v1_lo + tid; i < v1_hi; i += 256) {
            const float4 v = ld_cg_v4_f32(src1 + i);
            const int base = r0 + (i << 2);
            const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 > best) best = k3;
        }
        best = warp_max_u64(best);
        if (lane == 0) s_warp[warp] = best;
        __syncthreads();
        if (warp == 0) {
            uint64_t wv = lane < 8 ? s_warp[lane] : 0ull;
            wv = warp_max_u64(wv);
            if (lane == 0) {
                head_r0_arg[(size_t) t * TpSync::kHeadSub + sub] = wv;
                __threadfence();
                s_last_row = (atomicAdd(&head_row_arr[t], 1u) + 1u == (uint32_t) TpSync::kHeadSub) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_last_row) {
            if (tid == 0) head_row_arr[t] = 0u;
            __syncthreads();
            if (warp == 0) {
                uint64_t k = lane < TpSync::kHeadSub ? ld_cg_u64(head_r0_arg + (size_t) t * TpSync::kHeadSub + lane) : 0ull;
                k = warp_max_u64(k);
                if (lane == 0) m_out[t] = (k != 0ull) ? tp_head_key_id(k) : 0;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        const uint32_t done = atomicAdd(head_arrive, 1u) + 1u;
        if (done == (uint32_t) (gridDim.x * gridDim.y)) {
            *head_arrive = 0u;
            *head_epoch = ep;
        }
    }
}

__global__ void __launch_bounds__(256)
tp_mask_nonresident_ids_kernel(int32_t* __restrict__ ids, const int32_t* __restrict__ res_layer,
                               int64_t n, int n_expert) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert || res_layer[e] < 0) ids[i] = -1;
    }
}

__global__ void __launch_bounds__(256)
tp_gather_i8_rows_kernel(const uint8_t* __restrict__ src_planes, const float* __restrict__ src_scales,
                         const int32_t* __restrict__ row_ids, int n_rows, int hidden_vec,
                         uint8_t* __restrict__ dst_planes, float* __restrict__ dst_scales) {
    const int r = (int) blockIdx.x;
    if (r >= n_rows) return;
    const int src_r = row_ids[r];
    if (threadIdx.x == 0) dst_scales[r] = src_r >= 0 ? src_scales[src_r] : 0.0f;
    const uint4* src = reinterpret_cast<const uint4*>(src_planes + (size_t) (src_r >= 0 ? src_r : 0) * ((size_t) hidden_vec << 4));
    uint4* dst = reinterpret_cast<uint4*>(dst_planes + (size_t) r * ((size_t) hidden_vec << 4));
    for (int i = (int) threadIdx.x; i < hidden_vec; i += 256) {
        const uint4 v = src_r >= 0 ? src[i] : make_uint4(0u, 0u, 0u, 0u);
        st_wt_v4_u32(dst + i, v);
    }
}

__device__ __forceinline__ int df2_row_of(int c, int block, int per) {
    return (c / per) * block + (block - per) + (c % per);
}

__global__ void __launch_bounds__(256)
tp_dflash2_push_lp_kernel(const float* __restrict__ local_lp, const int32_t* __restrict__ row_ids,
                          float* __restrict__ peer_lp, int columns, int block, int per, int stride, int top_k,
                          uint64_t* head_epoch, uint64_t* peer_head_sig) {
    const int tid = (int) threadIdx.x;
    const int total = columns * top_k;
    for (int i = tid; i < total; i += 256) {
        const int c = i / top_k;
        const int j = i - c * top_k;
        const int r = df2_row_of(c, block, per);
        const int off = r * stride + 2 + 2 * j;
        const int32_t local_id = __float_as_int(local_lp[off]);
        const float sc = local_lp[off + 1];
        const int32_t gid = local_id >= 0 ? row_ids[local_id] : -1;
        const uint64_t pair = (uint64_t) (uint32_t) gid | ((uint64_t) __float_as_uint(sc) << 32);
        st_wt_u64(reinterpret_cast<uint64_t*>(peer_lp + off), pair);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        st_release_sys_u64(peer_head_sig, ep);
    }
}

__global__ void __launch_bounds__(256)
tp_dflash2_merge_lp_kernel(float* __restrict__ lp, const float* __restrict__ r1_lp,
                           int columns, int block, int per, int stride, int top_k,
                           uint64_t* head_epoch, const uint64_t* head_sig,
                           const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
    }
    __syncthreads();
    for (int c = tid; c < columns; c += 256) {
        const int r = df2_row_of(c, block, per);
        float* a = lp + (size_t) r * stride + 2;
        const uint64_t* b = reinterpret_cast<const uint64_t*>(r1_lp + (size_t) r * stride + 2);
        int32_t aid[16], bid[16], oid[16];
        float asc[16], bsc[16], osc[16];
        for (int j = 0; j < top_k; ++j) {
            aid[j] = __float_as_int(a[2 * j]);
            asc[j] = a[2 * j + 1];
            const uint64_t p = ld_cg_u64(b + j);
            bid[j] = (int32_t) (uint32_t) p;
            bsc[j] = __uint_as_float((uint32_t) (p >> 32));
        }
        int ia = 0, ib = 0;
        for (int j = 0; j < top_k; ++j) {
            const bool va = ia < top_k && aid[ia] >= 0;
            const bool vb = ib < top_k && bid[ib] >= 0;
            bool take_a = true;
            if (!va && !vb) {
                oid[j] = -1; osc[j] = 0.0f;
                continue;
            } else if (!va) {
                take_a = false;
            } else if (!vb) {
                take_a = true;
            } else {
                take_a = (asc[ia] > bsc[ib]) || (asc[ia] == bsc[ib] && aid[ia] < bid[ib]);
            }
            if (take_a) { oid[j] = aid[ia]; osc[j] = asc[ia]; ++ia; }
            else        { oid[j] = bid[ib]; osc[j] = bsc[ib]; ++ib; }
        }
        for (int j = 0; j < top_k; ++j) {
            a[2 * j] = __int_as_float(oid[j]);
            a[2 * j + 1] = osc[j];
        }
    }
}

}  // namespace

bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int max_bf16_elems, std::string& err) {
    pair[0] = TpSync{};
    pair[1] = TpSync{};
    if (dev0 < 0 || dev1 < 0 || dev0 == dev1) {
        err = "tp_sync_alloc: requires two distinct CUDA devices";
        return false;
    }
    int c01 = 0, c10 = 0;
    if (cudaDeviceCanAccessPeer(&c01, dev0, dev1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&c10, dev1, dev0) != cudaSuccess || !c01 || !c10) {
        err = "tp_sync_alloc: bidirectional P2P peer access is unavailable between CUDA" +
              std::to_string(dev0) + " and CUDA" + std::to_string(dev1);
        return false;
    }
    uint32_t* h_abort = nullptr;
    uint32_t* h_timeout = nullptr;
    if (cudaHostAlloc(&h_abort, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc(&h_timeout, sizeof(uint32_t), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        if (h_abort) cudaFreeHost(h_abort);
        if (h_timeout) cudaFreeHost(h_timeout);
        err = "tp_sync_alloc: mapped abort/timeout flag allocation failed";
        return false;
    }
    *h_abort = 0;
    *h_timeout = 0;

    const int devs[2] = {dev0, dev1};
    bool ok = true;
    for (int r = 0; r < 2 && ok; ++r) {
        const basalt::core::OnDevice on(devs[r]);
        const cudaError_t pe = cudaDeviceEnablePeerAccess(devs[1 - r], 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
            err = std::string("tp_sync_alloc: cudaDeviceEnablePeerAccess failed: ") + cudaGetErrorString(pe);
            ok = false;
            break;
        }
        (void) cudaGetLastError();
        TpSync& s = pair[r];
        s.dev = devs[r];
        s.rank = r;
        s.max_f32_elems = max_f32_elems;
        s.max_bf16_elems = max_bf16_elems;
        s.h_abort = h_abort;
        s.h_timeout = h_timeout;
        ok = cudaHostGetDevicePointer(&s.d_abort, h_abort, 0) == cudaSuccess &&
             cudaHostGetDevicePointer(&s.d_timeout, h_timeout, 0) == cudaSuccess &&
             cudaMalloc(&s.my_epoch, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.my_sig, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.arrive_cnt, sizeof(uint32_t)) == cudaSuccess &&
             cudaMalloc(&s.local_ready, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_epoch, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_sig, sizeof(uint64_t)) == cudaSuccess &&
             cudaMalloc(&s.head_arrive, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(s.my_epoch, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.my_sig, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.arrive_cnt, 0, sizeof(uint32_t)) == cudaSuccess &&
             cudaMemset(s.local_ready, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_epoch, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_sig, 0, sizeof(uint64_t)) == cudaSuccess &&
             cudaMemset(s.head_arrive, 0, sizeof(uint32_t)) == cudaSuccess;
        if (ok && max_f32_elems > 0) {
            const size_t bytes = (size_t) TpSync::kSlots * (size_t) max_f32_elems * sizeof(float);
            ok = cudaMalloc(&s.my_recv_f32, bytes) == cudaSuccess && cudaMemset(s.my_recv_f32, 0, bytes) == cudaSuccess;
        }
        if (ok && max_bf16_elems > 0) {
            const size_t bytes = (size_t) TpSync::kSlots * (size_t) max_bf16_elems * sizeof(uint16_t);
            ok = cudaMalloc(&s.my_recv_bf16, bytes) == cudaSuccess && cudaMemset(s.my_recv_bf16, 0, bytes) == cudaSuccess;
            for (int sl = 0; ok && sl < TpSync::kSlots; ++sl) {
                cudaEvent_t ev = nullptr;
                ok = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                s.dma_ev[sl] = ev;
            }
            // the sliced all-reduce: its copy stream and events
            const auto event = [&](void*& slot_ev) {
                cudaEvent_t ev = nullptr;
                ok = ok && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess;
                slot_ev = ev;
            };
            cudaStream_t cs = nullptr;
            ok = ok && cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) == cudaSuccess;
            s.sl_copy = cs;
            event(s.sl_used_ev);
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) {
                event(s.sl_in_ev[sl]);
                event(s.sl_sent_ev[sl]);
            }
        }
        if (ok && r == 0 && max_f32_elems >= 65536) {
            const size_t topk_bytes = (size_t) TpSync::kSlots * TpSync::kHeadMaxT * TpSync::kHeadSub * TpSync::kHeadMaxK * sizeof(uint64_t);
            const size_t r0_bytes = (size_t) TpSync::kHeadMaxT * TpSync::kHeadSub * sizeof(uint64_t);
            const size_t arr_bytes = (size_t) TpSync::kHeadMaxT * sizeof(uint32_t);
            ok = cudaMalloc(&s.my_head_topk, topk_bytes) == cudaSuccess &&
                 cudaMalloc(&s.head_r0_arg, r0_bytes) == cudaSuccess &&
                 cudaMalloc(&s.head_row_arr, arr_bytes) == cudaSuccess &&
                 cudaMemset(s.my_head_topk, 0, topk_bytes) == cudaSuccess &&
                 cudaMemset(s.head_r0_arg, 0, r0_bytes) == cudaSuccess &&
                 cudaMemset(s.head_row_arr, 0, arr_bytes) == cudaSuccess;
        }
        if (ok) ok = cudaDeviceSynchronize() == cudaSuccess;
        if (!ok) err = std::string("tp_sync_alloc: CUDA") + std::to_string(devs[r]) + " allocation failed: " + cudaGetErrorString(cudaGetLastError());
    }
    if (!ok) {
        tp_sync_free(pair);
        return false;
    }
    TpDmaBarrier* bar = max_bf16_elems > 0 ? new TpDmaBarrier() : nullptr;
    for (int r = 0; r < 2; ++r) {
        pair[r].peer_dev = devs[1 - r];
        pair[r].peer_sig = pair[1 - r].my_sig;
        pair[r].peer_recv_f32 = pair[1 - r].my_recv_f32;
        pair[r].peer_recv_bf16 = pair[1 - r].my_recv_bf16;
        pair[r].dma_bar = bar;
        for (int sl = 0; sl < TpSync::kSlots; ++sl) pair[r].peer_dma_ev[sl] = pair[1 - r].dma_ev[sl];
        for (int sl = 0; sl < TpSync::kMaxSlices; ++sl) pair[r].peer_sl_sent_ev[sl] = pair[1 - r].sl_sent_ev[sl];
        pair[r].peer_sl_used_ev = pair[1 - r].sl_used_ev;
        pair[r].peer_head_sig = pair[1 - r].head_sig;
        pair[r].peer_head_topk = pair[1 - r].my_head_topk;
    }
    return true;
}

void tp_sync_free(TpSync pair[2]) {
    uint32_t* h_abort = pair[0].h_abort ? pair[0].h_abort : pair[1].h_abort;
    uint32_t* h_timeout = pair[0].h_timeout ? pair[0].h_timeout : pair[1].h_timeout;
    if (h_abort) *reinterpret_cast<volatile uint32_t*>(h_abort) = 1u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    TpDmaBarrier* bar = static_cast<TpDmaBarrier*>(pair[0].dma_bar ? pair[0].dma_bar : pair[1].dma_bar);
    for (int r = 0; r < 2; ++r) {
        if (pair[r].dev >= 0) {
            const basalt::core::OnDevice on(pair[r].dev);
            for (int sl = 0; sl < TpSync::kSlots; ++sl)
                if (pair[r].dma_ev[sl]) cudaEventDestroy(static_cast<cudaEvent_t>(pair[r].dma_ev[sl]));
            if (pair[r].sl_copy) {
                cudaStreamSynchronize(static_cast<cudaStream_t>(pair[r].sl_copy));
                cudaStreamDestroy(static_cast<cudaStream_t>(pair[r].sl_copy));
            }
            if (pair[r].sl_used_ev) cudaEventDestroy(static_cast<cudaEvent_t>(pair[r].sl_used_ev));
            for (int sl = 0; sl < TpSync::kMaxSlices; ++sl)
                for (void* ev : {pair[r].sl_in_ev[sl], pair[r].sl_sent_ev[sl]})
                    if (ev) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
            if (pair[r].my_epoch) cudaFree(pair[r].my_epoch);
            if (pair[r].my_sig) cudaFree(pair[r].my_sig);
            if (pair[r].arrive_cnt) cudaFree(pair[r].arrive_cnt);
            if (pair[r].local_ready) cudaFree(pair[r].local_ready);
            if (pair[r].my_recv_f32) cudaFree(pair[r].my_recv_f32);
            if (pair[r].my_recv_bf16) cudaFree(pair[r].my_recv_bf16);
            if (pair[r].head_epoch) cudaFree(pair[r].head_epoch);
            if (pair[r].head_sig) cudaFree(pair[r].head_sig);
            if (pair[r].head_arrive) cudaFree(pair[r].head_arrive);
            if (pair[r].my_head_topk) cudaFree(pair[r].my_head_topk);
            if (pair[r].head_r0_arg) cudaFree(pair[r].head_r0_arg);
            if (pair[r].head_row_arr) cudaFree(pair[r].head_row_arr);
        }
        pair[r] = TpSync{};
    }
    if (h_abort) cudaFreeHost(h_abort);
    if (h_timeout) cudaFreeHost(h_timeout);
    delete bar;
}

void tp_sync_abort(const TpSync& sync) {
    if (sync.h_abort != nullptr) {
        *reinterpret_cast<volatile uint32_t*>(sync.h_abort) = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
}

bool tp_sync_timed_out(const TpSync& sync) {
    return sync.h_timeout != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_timeout) != 0u;
}

void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 3) != 0 || n_elems > sync.max_f32_elems || sync.my_recv_f32 == nullptr) {
        basalt::log::error("basalt tp", "tp_allreduce_f32: invalid n_elems=%d (max %d)", n_elems, sync.max_f32_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (n_elems <= 16384) {
        launch_pdl(tp_allreduce_f32_1blk_kernel<512>, dim3(1), dim3(512), 0, cs,
                   in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_elems, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout);
    } else {
        const int blocks = n_elems >= 262144 ? 16 : 8;
        launch_pdl(tp_allreduce_f32_multi_kernel<256>, dim3(blocks), dim3(256), 0, cs,
                   in_local, out, sync.my_recv_f32, sync.peer_recv_f32,
                   n_elems, sync.max_f32_elems, sync.rank,
                   sync.my_epoch, sync.my_sig, sync.peer_sig,
                   sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
    }
}

void tp_allreduce_bf16(const uint16_t* in_local, uint16_t* out, int n_elems, const TpSync& sync, void* stream) {
    if (n_elems <= 0) return;
    if ((n_elems & 7) != 0 || sync.max_bf16_elems <= 0 || sync.my_recv_bf16 == nullptr) {
        basalt::log::error("basalt tp", "tp_allreduce_bf16: invalid n_elems=%d (max %d)", n_elems, sync.max_bf16_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    static const bool use_dma = basalt::core::exp_flag("tp_ar_dma", 1.0) != 0.0;
    const int cap = sync.max_bf16_elems & ~7;
    for (int off = 0; off < n_elems; off += cap) {
        const int cur = (n_elems - off < cap) ? (n_elems - off) : cap;
        const uint64_t ep = ++sync.host_epoch;
        if (use_dma && cur >= 262144 && sync.peer_dev >= 0 && sync.dma_bar != nullptr) {
            const int slot = static_cast<int>(ep & (TpSync::kSlots - 1));
            uint16_t* peer_slot = sync.peer_recv_bf16 + (size_t) slot * (size_t) sync.max_bf16_elems;
            const uint16_t* my_slot = sync.my_recv_bf16 + (size_t) slot * (size_t) sync.max_bf16_elems;
            cudaMemcpyPeerAsync(peer_slot, sync.peer_dev, in_local + off, sync.dev,
                                (size_t) cur * sizeof(uint16_t), cs);
            cudaEventRecord(static_cast<cudaEvent_t>(sync.dma_ev[slot]), cs);
            auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
            bar->ready[sync.rank].store(ep, std::memory_order_release);
            while (bar->ready[1 - sync.rank].load(std::memory_order_acquire) < ep) {
                if (sync.h_abort != nullptr && *reinterpret_cast<const volatile uint32_t*>(sync.h_abort) != 0u) return;
                std::this_thread::yield();
            }
            cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_dma_ev[slot]), 0);
            const int blocks = std::min(256, ((cur >> 3) + 255) / 256);
            tp_allreduce_bf16_add_kernel<256><<<blocks, 256, 0, cs>>>(
                in_local + off, my_slot, out + off, cur, sync.rank);
        } else if (cur <= 32768) {
            tp_allreduce_bf16_1blk_kernel<512><<<1, 512, 0, cs>>>(
                in_local + off, out + off, sync.my_recv_bf16, sync.peer_recv_bf16,
                cur, sync.max_bf16_elems, sync.rank,
                sync.my_epoch, sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout);
        } else {
            static const int big_blocks = std::max(1, (int) basalt::core::exp_flag("tp_ar_bf16_blocks", 32.0));
            const int blocks = cur >= 524288 ? big_blocks : 8;
            tp_allreduce_bf16_multi_kernel<256><<<blocks, 256, 0, cs>>>(
                in_local + off, out + off, sync.my_recv_bf16, sync.peer_recv_bf16,
                cur, sync.max_bf16_elems, sync.rank,
                sync.my_epoch, sync.my_sig, sync.peer_sig,
                sync.arrive_cnt, sync.local_ready, sync.d_abort, sync.d_timeout);
        }
    }
}

// ---- the sliced prompt all-reduce (tp_allreduce.hpp).  Per epoch, on each rank's host thread:
//   begin: record `in` complete; rendezvous `sent` (the peer recorded sl_used_ev of the epoch before, so its receive
//          area is free once that event completes); the copy stream waits for both, then pushes each slice into the
//          peer's area and records sl_sent_ev[s]; rendezvous `posted` (the peer recorded this epoch's sl_sent_ev)
//   slice: the caller's stream waits for the peer's sl_sent_ev[s] and adds the slice in place in the receive area
//   end:   record sl_used_ev after the caller's reads; the caller's stream waits for this rank's last send
// An event is re-recorded only past a rendezvous the other rank reaches after enqueueing its wait on it, so every
// wait sees the record of its own epoch.
bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_bf16 != nullptr &&
           sync.peer_recv_bf16 != nullptr && sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && (row_elems & 7) == 0 &&
           (int64_t) rows * row_elems <= (int64_t) TpSync::kSlots * sync.max_bf16_elems;
}

int tp_sliced_count(int rows) {
    // slices of more than 256 rows: the hc down product (fp8_a8_gemm_f32, fp8_gemm.cu) takes one schedule for every
    // token count above 256, and the token tiling leaves each output's k reduction alone, so its rows come out as an
    // unsliced call's
    static const int forced = (int) basalt::core::exp_flag("tp_ar_slices", 0.0);
    // (2048-row slices by default, at most 4: 6 and 8 measured slower; tp_ar_slices sets the count, up to kMaxSlices)
    const int n = forced > 0 ? forced : rows / 2048;
    return std::max(1, std::min({n, forced > 0 ? TpSync::kMaxSlices : 4, TpSync::kMaxSlices, rows / 257}));
}

void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSliced tp_sliced_begin(const uint16_t* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& produce) {
    TpSliced p;
    p.in = in_local;
    p.rows = rows;
    p.row_elems = row_elems;
    p.slices = tp_sliced_count(rows);
    if (!tp_sliced_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    auto* bar = static_cast<TpDmaBarrier*>(sync.dma_bar);
    const uint64_t ep = ++sync.sl_epoch;
    for (int s = 0; s < p.slices; ++s) {
        if (produce) {
            int r0 = 0, nr = 0;
            tp_sliced_rows(p, s, r0, nr);
            produce(r0, nr);
        }
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!rendezvous(bar->sent, sync.rank, ep, sync.h_abort)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        const size_t off = (size_t) r0 * (size_t) row_elems;
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyPeerAsync(sync.peer_recv_bf16 + off, sync.peer_dev, in_local + off, sync.dev,
                            (size_t) nr * (size_t) row_elems * sizeof(uint16_t), cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
    }
    if (!rendezvous(bar->posted, sync.rank, ep, sync.h_abort)) return p;
    p.live = true;
    return p;
}

const uint16_t* tp_sliced_slice(const TpSliced& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);
    const size_t off = (size_t) r0 * (size_t) p.row_elems;
    if (!p.live) return p.in + off;   // aborted: the run fails at its finish, nothing waits on the link
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
    uint16_t* sum = sync.my_recv_bf16 + off;
    const int n = nr * p.row_elems;
    const int blocks = std::min(256, ((n >> 3) + 255) / 256);
    tp_allreduce_bf16_add_kernel<256><<<blocks, 256, 0, cs>>>(p.in + off, sum, sum, n, sync.rank);
    return sum;
}

void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
}

void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int blocks = 16;
    tp_push_logits_f32_kernel<256><<<blocks, 256, 0, cs>>>(
        local_y, peer_logits_dst, T, r1 >> 2, ld_dst >> 2,
        sync.head_epoch, sync.peer_head_sig, sync.head_arrive);
}

void tp_wait_logits(const TpSync& sync, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(tp_wait_logits_kernel, dim3(1), dim3(32), 0, cs,
               sync.head_epoch, sync.head_sig, sync.d_abort, sync.d_timeout);
}

void tp_head_push(const float* local_y, float* peer_logits_dst, const int32_t* keep_d,
                  int T, int r0, int r1, int ld_dst, const TpSync& sync, void* stream) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_head_push_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), 256, 0, cs>>>(
        local_y, peer_logits_dst, sync.peer_head_topk, keep_d,
        r0, r1 >> 2, ld_dst >> 2,
        sync.head_epoch, sync.peer_head_sig, sync.head_arrive);
}

void tp_head_finish(float* head_logits, int32_t* m_out, const int32_t* keep_d,
                    int T, int r0, int n_vocab, const TpSync& sync, void* stream) {
    if (T <= 0 || n_vocab <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_head_finish_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), 256, 0, cs>>>(
        head_logits, m_out, sync.my_head_topk, sync.head_r0_arg, sync.head_row_arr, keep_d,
        r0, n_vocab,
        sync.head_epoch, sync.head_sig, sync.head_arrive, sync.d_abort, sync.d_timeout);
}

void tp_mask_nonresident_ids(int32_t* ids, const int32_t* res_layer, int64_t n, int n_expert, void* stream) {
    if (n <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int blocks = static_cast<int>((n + 255) / 256);
    tp_mask_nonresident_ids_kernel<<<blocks, 256, 0, cs>>>(ids, res_layer, n, n_expert);
}

void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids,
                       int n_rows, int hidden, uint8_t* dst_planes, float* dst_scales, void* stream) {
    if (n_rows <= 0 || hidden <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_gather_i8_rows_kernel<<<(unsigned) n_rows, 256, 0, cs>>>(
        src_planes, src_scales, row_ids, n_rows, hidden >> 4, dst_planes, dst_scales);
}

void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp,
                        int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_dflash2_push_lp_kernel<<<1, 256, 0, cs>>>(
        local_lp, row_ids, peer_lp, columns, block, per, stride, top_k,
        sync.head_epoch, sync.peer_head_sig);
}

void tp_dflash2_merge_lp(float* lp, const float* r1_lp,
                         int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_dflash2_merge_lp_kernel<<<1, 256, 0, cs>>>(
        lp, r1_lp, columns, block, per, stride, top_k,
        sync.head_epoch, sync.head_sig, sync.d_abort, sync.d_timeout);
}

}  // namespace basalt::kernels
