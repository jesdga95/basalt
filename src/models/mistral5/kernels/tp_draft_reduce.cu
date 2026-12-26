// src/models/mistral5/kernels/tp_draft_reduce.cu - 2-GPU vocab-sharded draft screen reduction
// (greedy 16-byte MxScreenPartial exchange, or lossless stochastic drawn_drafts exchange of 32+32 exact candidates).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_sync.cuh"
#include "../../../kernels/cuda/philox.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;
using bk::TpSync;
using bk::tp_detail::ld_cg_v4_f32;
using bk::tp_detail::spin_wait_sig;
using bk::tp_detail::st_release_sys_u64;
using bk::tp_detail::st_wt_v4_f32;

struct DraftSyncArgs {
    float* my_recv;
    float* peer_recv;
    int stride;
    int rank;
    uint64_t* my_epoch;
    uint64_t* my_sig;
    uint64_t* peer_sig;
    uint32_t* abort_flag;
    uint32_t* timeout_flag;
};

__global__ void __launch_bounds__(32)
tp_draft_screen_reduce_kernel(const float4* local, int32_t* out_id, float* out_prob, DraftSyncArgs sa,
                              const float4* local_cands, const bk::MxScreenDraw* draw, int step,
                              int32_t* out_q_ids, float* out_q_p) {
    bk::pdl_wait();
    const int lane = threadIdx.x;
    const bool stochastic = draw != nullptr && local_cands != nullptr && draw->temperature > 0.0f;
    if (!stochastic) {
        if (lane != 0) return;
        const float4 mine = ld_cg_v4_f32(local);
        const uint64_t ep = ++(*sa.my_epoch);
        const int slot = (int) (ep & (TpSync::kSlots - 1));
        st_wt_v4_f32(reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride), mine);
        __threadfence_system();
        st_release_sys_u64(sa.peer_sig, ep);
        if (!spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag)) return;
        const float4 peer = ld_cg_v4_f32(reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride));
        const float4 p0 = sa.rank == 0 ? mine : peer, p1 = sa.rank == 0 ? peer : mine;
        const bool take1 = p1.y > p0.y;
        const int32_t id = __float_as_int(take1 ? p1.x : p0.x);
        const float best = take1 ? p1.y : p0.y;
        if (!isfinite(best)) {
            *out_id = 0;
            if (out_prob) *out_prob = 1.0f;
            return;
        }
        const float m = fmaxf(p0.z, p1.z);
        const float s = (p0.w > 0.f ? p0.w * expf(p0.z - m) : 0.f) + (p1.w > 0.f ? p1.w * expf(p1.z - m) : 0.f);
        *out_id = id;
        if (out_prob) *out_prob = s > 0.f ? expf(best - m) / s : 1.0f;
        return;
    }

    constexpr int kHalf = bk::kMxScreenShardCands;
    constexpr int kTot = 2 * kHalf;
    static_assert(kTot == bk::kMxScreenQMax, "2 * kMxScreenShardCands must match kMxScreenQMax");
    __shared__ uint64_t s_ep;
    __shared__ float4 s_p0, s_p1;
    __shared__ bk::MxScreenCands s_c0, s_c1;
    __shared__ int32_t in_id[kTot], s_id[kTot];
    __shared__ float in_ex[kTot], s_ex[kTot];
    __shared__ double e2[kTot];

    if (lane == 0) s_ep = ++(*sa.my_epoch);
    __syncwarp();
    const uint64_t ep = s_ep;
    const int slot = (int) (ep & (TpSync::kSlots - 1));
    float4* dst4 = reinterpret_cast<float4*>(sa.peer_recv + (size_t) slot * sa.stride);
    const float4* src4 = reinterpret_cast<const float4*>(sa.my_recv + (size_t) slot * sa.stride);

    float4 mine_p{};
    if (lane == 0) {
        mine_p = ld_cg_v4_f32(local);
        st_wt_v4_f32(dst4, mine_p);
    }
    if (lane < 16) {
        const float4 v = ld_cg_v4_f32(local_cands + lane);
        st_wt_v4_f32(dst4 + 1 + lane, v);
        reinterpret_cast<float4*>(sa.rank == 0 ? &s_c0 : &s_c1)[lane] = v;
    }
    __syncwarp();
    if (lane == 0) {
        __threadfence_system();
        st_release_sys_u64(sa.peer_sig, ep);
        if (!spin_wait_sig(sa.my_sig, ep, sa.abort_flag, sa.timeout_flag)) return;
        const float4 peer_p = ld_cg_v4_f32(src4);
        s_p0 = sa.rank == 0 ? mine_p : peer_p;
        s_p1 = sa.rank == 0 ? peer_p : mine_p;
    }
    __syncwarp();
    if (lane < 16) {
        const float4 pv = ld_cg_v4_f32(src4 + 1 + lane);
        reinterpret_cast<float4*>(sa.rank == 0 ? &s_c1 : &s_c0)[lane] = pv;
    }
    __syncwarp();

    const float ninf = __int_as_float(0xff800000);
    in_id[lane] = s_c0.id[lane];
    in_ex[lane] = isfinite(s_c0.ex[lane]) ? s_c0.ex[lane] : ninf;
    in_id[kHalf + lane] = s_c1.id[lane];
    in_ex[kHalf + lane] = isfinite(s_c1.ex[lane]) ? s_c1.ex[lane] : ninf;
    __syncwarp();

    for (int c = lane; c < kTot; c += 32) {
        const float my_ex = in_ex[c];
        int rk = 0;
        for (int j = 0; j < kTot; ++j) {
            const float oex = in_ex[j];
            if (oex > my_ex || (oex == my_ex && j < c)) ++rk;
        }
        s_id[rk] = in_id[c];
        s_ex[rk] = my_ex;
    }
    __syncwarp();

    if (lane == 0) {
        const float4 p0 = s_p0, p1 = s_p1;
        const bool take1 = p1.y > p0.y;
        const int32_t greedy_id = __float_as_int(take1 ? p1.x : p0.x);
        const float best = take1 ? p1.y : p0.y;
        float p_max_t1 = 1.0f;
        if (isfinite(best)) {
            const float m_lse = fmaxf(p0.z, p1.z);
            const float sum_lse = (p0.w > 0.f ? p0.w * expf(p0.z - m_lse) : 0.f) +
                                  (p1.w > 0.f ? p1.w * expf(p1.z - m_lse) : 0.f);
            p_max_t1 = sum_lse > 0.f ? expf(best - m_lse) / sum_lse : 1.0f;
        }

        int u = 0;
        for (int j = 0; j < kTot; ++j) {
            const int32_t id = s_id[j];
            if (id < 0 || !(s_ex[j] > ninf)) continue;
            bool dup = false;
            for (int k = 0; k < u; ++k)
                if (s_id[k] == id) { dup = true; break; }
            if (dup) continue;
            s_id[u] = id;
            s_ex[u] = s_ex[j];
            ++u;
        }
        if (u == 0) {
            s_id[0] = (isfinite(best) && greedy_id >= 0) ? greedy_id : 0;
            s_ex[0] = 0.0f;
            u = 1;
        }
        int m = u;
        if (draw->top_k > 0 && draw->top_k < m) m = draw->top_k;
        const float mx = s_ex[0];
        if (draw->top_p < 1.0f && m > 1) {
            double z1_sub = 0.0;
            for (int j = 0; j < m; ++j) z1_sub += exp((double) s_ex[j] - (double) mx);
            const double sum_full = p_max_t1 > 0.0f ? (1.0 / (double) p_max_t1) : z1_sub;
            const double z1 = (draw->top_k > 0 && draw->top_k <= u) ? z1_sub : fmax(sum_full, z1_sub);
            const double thr_p = (double) draw->top_p * z1;
            double cum = 0.0;
            int cut = m;
            for (int j = 0; j < m; ++j) {
                cum += exp((double) s_ex[j] - (double) mx);
                if (cum >= thr_p) { cut = j + 1; break; }
            }
            const int mk = draw->min_keep > 1 ? draw->min_keep : 1;
            if (cut < mk) cut = mk < m ? mk : m;
            m = cut;
        }
        if (draw->min_p > 0.0f && m > 1) {
            const float thresh = mx + logf(draw->min_p);
            for (int j = 1; j < m; ++j)
                if (s_ex[j] < thresh) { m = j; break; }
        }
        const float inv_t = 1.0f / draw->temperature;
        const double smx = (double) (mx * inv_t);
        double z2 = 0.0;
        for (int j = 0; j < m; ++j) {
            e2[j] = exp((double) (s_ex[j] * inv_t) - smx);
            z2 += e2[j];
        }
        const float u_rng = bk::philox_uniform(draw->seed, (uint64_t) (draw->pos + 1 + step), bk::kPhiloxDraft);
        double cum = 0.0;
        int pick_idx = m - 1;
        bool found = false;
        for (int j = 0; j < m; ++j) {
            const double qj = z2 > 0.0 ? e2[j] / z2 : (j == 0 ? 1.0 : 0.0);
            if (out_q_ids) out_q_ids[j] = s_id[j];
            if (out_q_p) out_q_p[j] = (float) qj;
            cum += qj;
            if (!found && (double) u_rng < cum) { pick_idx = j; found = true; }
        }
        if (out_q_ids && out_q_p) {
            for (int j = m; j < kTot; ++j) {
                out_q_ids[j] = -1;
                out_q_p[j] = 0.0f;
            }
        }
        *out_id = s_id[pick_idx];
        if (out_prob) *out_prob = p_max_t1;
    }
}

}  // namespace

void tp_draft_screen_reduce(const void* local_partial, int32_t* out_id, float* out_prob,
                            const basalt::kernels::TpSync& sync, void* stream,
                            const void* local_cands, const basalt::kernels::MxScreenDraw* draw, int step,
                            int32_t* out_q_ids, float* out_q_p) {
    if (!sync.my_recv_f32 || !sync.peer_recv_f32 || !sync.my_sig || !sync.peer_sig || !sync.my_epoch ||
        sync.max_f32_elems < 68 || (sync.rank != 0 && sync.rank != 1))
        throw std::runtime_error("mistral5 tp_draft_screen_reduce: TpSync is not initialized");
    if (((uintptr_t) local_partial & 15) != 0)
        throw std::runtime_error("mistral5 tp_draft_screen_reduce: 16-byte partial required");
    if (local_cands && ((uintptr_t) local_cands & 15) != 0)
        throw std::runtime_error("mistral5 tp_draft_screen_reduce: 16-byte cands required");
    const DraftSyncArgs sa{sync.my_recv_f32, sync.peer_recv_f32, sync.max_f32_elems, sync.rank, sync.my_epoch,
                           sync.my_sig, sync.peer_sig, sync.d_abort, sync.d_timeout};
    bk::launch_pdl(tp_draft_screen_reduce_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream,
                   (const float4*) local_partial, out_id, out_prob, sa,
                   (const float4*) local_cands, draw, step, out_q_ids, out_q_p);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 tp_draft_screen_reduce: ") + cudaGetErrorString(err));
}

}  // namespace basalt::models::mistral5
