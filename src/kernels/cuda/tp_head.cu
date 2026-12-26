// src/kernels/cuda/tp_head.cu - model-agnostic two-GPU logit gather and distributed LM head merge
// (see include/basalt/kernels/tp_allreduce.hpp).
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_sync.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

// A rank's local logit column `c` as a vocabulary id: contiguous halves (rank 1's from r0), or striped 128-row blocks
// (each 256 ids split 128 / 128 between rank 0 and rank 1). `c` and the id share their low 7 bits, so a float4 of
// columns (c % 4 == 0) stays one float4 of ids.
__device__ __forceinline__ int tp_head_gid(int c, int rank, int r0, bool striped) {
    return striped ? (((c >> 7) << 8) | (rank << 7) | (c & 127)) : rank * r0 + c;
}

// Rank 1 pushes [T x r1] logits to Rank 0's peer_dst[t * ld_dst + 0..r1-1] and signals peer_head_sig.
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_push_logits_f32_kernel(const float* __restrict__ local_y, float* __restrict__ peer_dst,
                          int T, int r1_vec, int ld_vec, bool striped,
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
        const int col = striped ? (tp_head_gid(c << 2, 1, 0, true) >> 2) : c;
        st_wt_v4_f32(dst + (size_t) t * (size_t) ld_vec + col, src[idx]);
    }

    __syncthreads();
    if (tid == 0) {
        if (last_arrival(head_arrive, gridDim.x)) {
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
                    int r0, int r1_vec, int ld_vec, bool striped,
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
        // striped into the global rows (P2P): each 128-float stripe lands at its ids; a host staging (ld == r1) keeps
        // the rank's own order for tp_head_finish to place
        float4* dst = reinterpret_cast<float4*>(peer_dst) + (size_t) t * (size_t) ld_vec;
        const bool to_ids = striped && ld_vec != r1_vec;
        for (int i = v_lo + tid; i < v_hi; i += 256)
            st_wt_v4_f32(dst + (to_ids ? (tp_head_gid(i << 2, 1, 0, true) >> 2) : i), src[i]);
    } else if (keep == 1) {
        uint64_t best = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += 256) {
            const float4 v = src[i];
            const int base = tp_head_gid(i << 2, 1, r0, striped);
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
            const int base = tp_head_gid(i << 2, 1, r0, striped);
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
                const int base = tp_head_gid(i << 2, 1, r0, striped);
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
                    const int base = tp_head_gid(i << 2, 1, r0, striped);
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
        if (last_arrival(head_arrive, gridDim.x * gridDim.y)) {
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
                      int r0, int n_vocab, bool striped, const float* __restrict__ r0_rows,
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
    float4* row4 = reinterpret_cast<float4*>(row);
    const int r0_vec = r0 >> 2;
    const int r1_vec = (n_vocab - r0) >> 2;
    // rank 0's own logits: in place (contiguous halves), or its contiguous [T][r0] rows (striped: the global row's even
    // 128-float stripes are written from them here)
    const float4* src0 = striped ? reinterpret_cast<const float4*>(r0_rows + (size_t) t * (size_t) r0)
                                 : reinterpret_cast<const float4*>(row);

    if (keep == 1) {
        const int v_lo = (int) (((int64_t) sub * r0_vec) / TpSync::kHeadSub);
        const int v_hi = (int) (((int64_t) (sub + 1) * r0_vec) / TpSync::kHeadSub);
        uint64_t best = 0ull;
        for (int i = v_lo + tid; i < v_hi; i += 256) {
            const float4 v = src0[i];
            const int base = tp_head_gid(i << 2, 0, r0, striped);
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
                s_last_row = last_arrival(&head_row_arr[t], TpSync::kHeadSub) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_last_row) {
            const bool failed = tid == 0 && !spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
            if (__syncthreads_or(failed)) return;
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
        const float4 ninf = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        for (int i = v_lo + tid; i < v_hi; i += 256) {
            row4[tp_head_gid(i << 2, 1, r0, striped) >> 2] = ninf;
            if (striped) row4[tp_head_gid(i << 2, 0, r0, true) >> 2] = src0[i];   // r0 == r1 when striped
        }
        __syncthreads();
        if (tid == 0) {
            s_last_row = last_arrival(&head_row_arr[t], TpSync::kHeadSub) ? 1 : 0;
        }
        __syncthreads();
        if (s_last_row) {
            const bool failed = tid == 0 && !spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
            if (__syncthreads_or(failed)) return;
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
        uint64_t best = 0ull;
        for (int i = v0_lo + tid; i < v0_hi; i += 256) {
            const float4 v = src0[i];
            const int base = tp_head_gid(i << 2, 0, r0, striped);
            if (striped) row4[base >> 2] = v;
            const uint64_t k0 = tp_head_order_key(v.x, base);     if (k0 > best) best = k0;
            const uint64_t k1 = tp_head_order_key(v.y, base + 1); if (k1 > best) best = k1;
            const uint64_t k2 = tp_head_order_key(v.z, base + 2); if (k2 > best) best = k2;
            const uint64_t k3 = tp_head_order_key(v.w, base + 3); if (k3 > best) best = k3;
        }
        const bool failed = tid == 0 && !spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
        if (__syncthreads_or(failed)) return;
        const int v1_lo = (int) (((int64_t) sub * r1_vec) / TpSync::kHeadSub);
        const int v1_hi = (int) (((int64_t) (sub + 1) * r1_vec) / TpSync::kHeadSub);
        // rank 1's: pushed in place over P2P, or (host link) in its own order in r1_rows, placed here
        const float4* src1 = r1_rows != nullptr ? reinterpret_cast<const float4*>(r1_rows + (size_t) t * (size_t) (n_vocab - r0))
                                                : nullptr;
        for (int i = v1_lo + tid; i < v1_hi; i += 256) {
            const int base = tp_head_gid(i << 2, 1, r0, striped);
            const float4 v = ld_cg_v4_f32(src1 != nullptr ? src1 + i : row4 + (base >> 2));
            if (src1 != nullptr) row4[base >> 2] = v;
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
                s_last_row = last_arrival(&head_row_arr[t], TpSync::kHeadSub) ? 1 : 0;
            }
        }
        __syncthreads();
        if (s_last_row) {
            // The winning warp acquired all row partials before the block barrier.
            if (warp == 0) {
                uint64_t k = lane < TpSync::kHeadSub ? ld_cg_u64(head_r0_arg + (size_t) t * TpSync::kHeadSub + lane) : 0ull;
                k = warp_max_u64(k);
                if (lane == 0) m_out[t] = (k != 0ull) ? tp_head_key_id(k) : 0;
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (last_arrival(head_arrive, gridDim.x * gridDim.y)) *head_epoch = ep;
    }
}

}  // namespace

void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream, bool striped_128) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int blocks = 16;
    tp_push_logits_f32_kernel<256><<<blocks, 256, 0, cs>>>(
        local_y, peer_logits_dst, T, r1 >> 2, ld_dst >> 2, striped_128,
        sync.head_epoch, sync.peer_head_sig, sync.head_arrive);
}

// A queued DMA would still read the staging area after a timeout. Keep the
// conditional copy on the device so captured windows need no host round trip.
static __global__ void gather_logits(const uint32_t* timeout, const float4* staged, float4* logits,
                                     int r0, int r1, bool striped) {
    if (__syncthreads_or(threadIdx.x == 0 && doorbell_load_relaxed(timeout))) return;
    const int t = blockIdx.y;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < r1 / 4; i += gridDim.x * blockDim.x)
        logits[t * ((r0 + r1) / 4) + tp_head_gid(4 * i, 1, r0, striped) / 4] = staged[t * (r1 / 4) + i];
}

void tp_wait_logits(const TpSync& sync, void* stream, const float* staged, float* logits,
                    int T, int r0, int r1, bool striped) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    launch_pdl(tp_wait_logits_kernel, dim3(1), dim3(32), 0, cs,
               sync.head_epoch, sync.head_sig, sync.d_abort, sync.d_timeout);
    if (staged && T > 0)
        gather_logits<<<dim3(32, T), 256, 0, cs>>>(sync.d_timeout, reinterpret_cast<const float4*>(staged),
                                                  reinterpret_cast<float4*>(logits), r0, r1, striped);
}

void tp_head_push(const float* local_y, float* peer_logits_dst, const int32_t* keep_d,
                  int T, int r0, int r1, int ld_dst, const TpSync& sync, void* stream, bool striped_128) {
    if (T <= 0 || r1 <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_head_push_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), 256, 0, cs>>>(
        local_y, peer_logits_dst, sync.peer_head_topk, keep_d,
        r0, r1 >> 2, ld_dst >> 2, striped_128,
        sync.head_epoch, sync.peer_head_sig, sync.head_arrive);
}

void tp_head_finish(float* head_logits, int32_t* m_out, const float* r1_rows, const int32_t* keep_d,
                    int T, int r0, int n_vocab, const TpSync& sync, void* stream, bool striped_128,
                    const float* r0_rows) {
    if (T <= 0 || n_vocab <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_head_finish_kernel<<<dim3(TpSync::kHeadSub, (unsigned) T), 256, 0, cs>>>(
        head_logits, m_out, r1_rows, sync.my_head_topk, sync.head_r0_arg, sync.head_row_arr, keep_d,
        r0, n_vocab, striped_128 && r0_rows != nullptr, r0_rows,
        sync.head_epoch, sync.head_sig, sync.head_arrive, sync.d_abort, sync.d_timeout);
}

}  // namespace basalt::kernels
