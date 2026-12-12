// src/models/qwen4exp/kernels/tp_head.cu - two-GPU logit gather, distributed LM head and DFlash2 draft-head merge
// (see tp_allreduce.hpp).
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/kernels/pdl.hpp"
#include "tp_sync.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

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
                      const float* __restrict__ r1_rows,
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
        // over P2P rank 1's slice is already in this row; over host memory it is in mapped rows [T][r1], copied
        // into this row as it is scanned
        float4* dst1 = reinterpret_cast<float4*>(row + r0);
        const float4* src1 = r1_rows != nullptr ? reinterpret_cast<const float4*>(r1_rows + (size_t) t * (size_t) (n_vocab - r0))
                                                : dst1;
        for (int i = v1_lo + tid; i < v1_hi; i += 256) {
            const float4 v = ld_cg_v4_f32(src1 + i);
            if (r1_rows != nullptr) dst1[i] = v;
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

void tp_head_finish(float* head_logits, int32_t* m_out, const float* r1_rows, const int32_t* keep_d,
                    int T, int r0, int n_vocab, const TpSync& sync, void* stream) {
    if (T <= 0 || n_vocab <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_head_finish_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), 256, 0, cs>>>(
        head_logits, m_out, r1_rows, sync.my_head_topk, sync.head_r0_arg, sync.head_row_arr, keep_d,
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
