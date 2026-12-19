// src/models/qwen4exp/kernels/dec_moe_peer.cuh - the peer window kernel, on dec_moe.cuh's device code.  One TU a variant (dec_moe_peer_*.cu): this kernel is by far the slowest to compile.
#pragma once

namespace basalt::kernels {
namespace {

// The peer's shared memory: compact DmTileShared when TILE==true (omitting 19.9 KiB dead grid/hq/out arrays so
// sm_86 fits 2 blocks/SM = 40 blocks even at kDmCap=512), and omitting RecSmem<10> when MIX==false.
template<bool MIX, bool TILE>
union DmPeerShared {
    std::conditional_t<TILE, DmTileShared, DmShared> d;
};
template<bool TILE>
union DmPeerShared<true, TILE> {
    std::conditional_t<TILE, DmTileShared, DmShared> d;
    RecSmem<10> r;
};
__device__ __forceinline__ int dm_tile_warm_smem(std::false_type) { return 0; }

// The peer window.  Per ring: block 0 waits for CUDA0's doorbell and copies the ring's header and q8_1 rows to the
// device (only block 0 reads host memory); a grid barrier; every block groups the peer's entries (the same lists) and
// runs its work items with the rows written straight to mapped memory; the last block to finish raises `done`.
// Every wait inside a ring is bounded: a down wait past kDmWaitLimitNs, a corrupt ring or the host's release aborts
// the window (a record in diag_m, done_m past every ring) and the kernel exits.
// Q2: Q2_0 gate/up rows two a warp as well (a build of its own, so the other formats' kernel stays as it was)
// MIX: the GDN mixer split's item (a build of its own, so the window without the split keeps its kernel)
// TILE: the experts run on the tensor-core tiles (dm_tile_experts) over f16 rows from CUDA0 instead of q8_1 rows (a build
// of its own for the a-variant architecture: every layer the window serves is NVFP4, 2048 wide with 512 rows)
template<bool Q2, bool MIX, bool TILE>
__global__ void __launch_bounds__(kDmThreads, TILE ? 2 : 4) dm_peer_kernel(DmPeerArgs a) {
    __shared__ DmPeerShared<MIX, TILE> su;
    extern __shared__ __align__(128) uint8_t tsmem[];   // TILE: one item's stages
    auto& sm = su.d;
    __shared__ uint32_t s_seq;
    __shared__ int32_t s_ok;
    __shared__ float s_part[MIX ? kDmMixMaxT : 1][kDmThreads / 32];
    const int tid = threadIdx.x;
    const int nb = gridDim.x;
    float* gate = (float*) a.scratch;
    float* up = gate + (size_t) kDmCap * a.n_ff;
    // a ring's rows (q8_1, or f16 for TILE) in a buffer of the f16 rows' size
    const size_t rbytes = (size_t) kVerifyDmMaxRows * a.n_embd * 2;
    uint8_t* xq0 = (uint8_t*) (up + (size_t) kDmCap * a.n_ff);
    DmRing* hdr = (DmRing*) (xq0 + rbytes);
    unsigned int* done = (unsigned int*) (hdr + 1);
    float* wlog = (float*) (done + kDmCap + 4);
    unsigned long long* wlist = (unsigned long long*) (wlog + kVerifyDmMaxRows * kDmPredExperts);
    // with the warm-up the rings alternate two row buffers: the router pass may still read a ring's rows while
    // block 0 fetches the next ring's; after xq2 sits out_dev for peer-side exact FP32 weighted pre-combine
    uint8_t* xq2 = (uint8_t*) (wlist + kDmCap);
    float* out_dev = (float*) (xq2 + rbytes);
    const bool warm = a.rq != nullptr && a.rs != nullptr && nb > 1;
    auto run_warm = [&](const uint8_t* rows, int wt, int wl, uint32_t next_r, unsigned int arr) {
        if constexpr (TILE)
            dm_warm<TILE>(a, sm, tsmem, dm_tile_warm_smem(std::bool_constant<TILE>{}), rows, wt, wl, next_r, wlog, wlist, arr);
        else
            dm_warm<TILE>(a, sm, (uint8_t*) sm.grid, (int) (sizeof(sm.grid) + sizeof(sm.hq) + sizeof(sm.out)),
                          rows, wt, wl, next_r, wlog, wlist, arr);
    };
    // a.arrive (zeroed before every launch): [0] ring arrivals, [1] the grid barrier, [2] the abort word, [3, 8) the
    // warm-up's words
    unsigned int* bar = a.arrive + 1;
    unsigned int* abort = a.arrive + 2;
    unsigned int served = 0, bars = 0;
    if (blockIdx.x == 0) {   // whatever an earlier window left: the group counters start at zero
        for (int i = tid; i <= kDmCap; i += kDmThreads) done[i] = 0u;
        __threadfence();
    }
    DmWatch w;
    w.abort = abort; w.diag_m = a.diag_m; w.seq_m = a.seq_m; w.done_m = a.done_m; w.hdr_ids = hdr->ids;
    w.mdone_m = a.mix != nullptr ? a.mdone_m : nullptr;
    auto stamp = [&](int s, int i) {
        if (a.stamps_m != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
            unsigned long long t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
            a.stamps_m[s * 8 + i] = t;
        }
    };
    for (int s = 0; s < a.steps; ++s) {
        const uint32_t ring = (uint32_t) s + 1u;
        uint8_t* xq = warm && (s & 1) ? xq2 : xq0;
        w.ring = ring; w.layer = -1; w.n_tok = 0; w.n = 0;
        if (a.mix != nullptr && a.mix[s]) {   // the layer's mixer doorbell, ahead of its MoE ring
            if (blockIdx.x == 0) {
                if (tid == 0) {
                    uint32_t v = 0xffffffffu;
                    if (*(volatile unsigned int*) abort == 0u)
                        while (((v = *a.mseq_m) & 0xffffu) < ring) spin_pause();
                    __threadfence_system();
                    s_seq = v;
                    if (warm && s > 0)   // the warm-up stops
                        atomicMax(a.arrive + kDmWarmGo, v == 0xffffffffu ? 0xffffffffu : ring);
                }
                __syncthreads();
                const uint32_t v = s_seq;
                if (v == 0xffffffffu) {
                    if (tid == 0) hdr->n_tok = -1;
                } else {
                    const int nt = min((int) ((v >> 16) & 0xffu), kDmMixMaxT);
                    if (MIX && ((v >> 30) & 1u)) {   // the q8_1 rows and the fp32 rows (the gates' input)
                        const uint4* xs = (const uint4*) (a.mxq_m + (size_t) s * a.xq_stride);
                        const int n16 = nt * (a.n_embd / 32) * (int) sizeof(block_q8_1) / 16;
                        for (int i = tid; i < n16; i += kDmThreads) ((uint4*) a.mxq)[i] = __ldcv(xs + i);
                        const uint4* fs = (const uint4*) (a.mx_m + (size_t) s * (a.xq_stride / sizeof(block_q8_1) * 32));
                        float* xd = (float*) a.mixl[s].rec.x;
                        for (int i = tid; i < nt * a.n_embd / 4; i += kDmThreads) ((uint4*) xd)[i] = __ldcv(fs + i);
                    }
                    if (tid == 0) hdr->n_tok = (v >> 30) & 1u ? nt : 0;
                }
                __threadfence();
            }
            if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
            if (hdr->n_tok < 0) return;          // released
            const int mt = hdr->n_tok;
            if constexpr (MIX) stamp(a.steps + s, 0);   // the mixer's phases: after the doorbell and each phase
            if constexpr (MIX) if (mt > 0) {   // the peer's key heads: qkv + z, the recurrence, the norm, the out partial
                const DmMixLayer& L = a.mixl[s];
                const DecRecArgs& R = L.rec;
                const int lane = tid & 31, gw = blockIdx.x * (kDmThreads / 32) + tid / 32, nw = nb * (kDmThreads / 32);
                const int ZV = R.h_v * 128;
                const block_q8_1* xin = (const block_q8_1*) a.mxq;
                dm_mix_rows(L.tq, L.wqkv, R.C, a.n_embd, xin, mt, (float*) R.qkv, R.C, gw, nw, lane);
                dm_mix_rows(L.tz, L.wz, ZV, a.n_embd, xin, mt, (float*) R.z, ZV, ((gw - R.C) % nw + nw) % nw, nw, lane);
                if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
                stamp(a.steps + s, 1);
                if (tid < 128)   // one 128-thread item per (value head, rank), grid-strided
                    for (int it = blockIdx.x; it < 4 * R.h_v; it += nb) {
                        if (it != (int) blockIdx.x) rec_sync<true>();
                        rec_block<kDmMixMaxT, 10, true, true>(R, mt, it >> 2, it & 3, su.r, nullptr);
                    }
                if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
                stamp(a.steps + s, 2);
                for (int u = gw; u < mt * R.h_v; u += nw) {   // the gated norm and q8_1, one warp per (token, head)
                    const int t = u / R.h_v, head = u % R.h_v;
                    const size_t base = (size_t) t * ZV + head * 128 + lane;
                    float oc[4], q[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) oc[r] = R.o[base + 32 * r];
#pragma unroll
                    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
                    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        norm_q8(R, t, head, R.h_v, r, lane, oc[r], ss, R.gamma[32 * r + lane], R.z[base + 32 * r]);
                }
                if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
                stamp(a.steps + s, 3);
                dm_mix_rows_m(L.to, L.wo, a.n_embd, ZV, (const block_q8_1*) R.yq, mt, a.part_m, a.n_embd, s_part);
                __threadfence_system();
            }
            if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
            if constexpr (MIX) stamp(a.steps + s, 4);
            if (blockIdx.x == 0 && tid == 0) {
                __threadfence_system();
                *(volatile uint32_t*) a.mdone_m = ring;
                __threadfence_system();
                if (*(volatile unsigned int*) abort != 0u) *(volatile uint32_t*) a.mdone_m = 0xffffffffu;
            }
        }
        if (blockIdx.x == 0) {
            if (tid == 0) {
                uint32_t v = 0xffffffffu;   // an aborted window stops here
                if (*(volatile unsigned int*) abort == 0u)
                    while (((v = *a.seq_m) & 0xffffu) < ring) spin_pause();
                __threadfence_system();
                s_seq = v;
                if (warm && s > 0)   // the warm-up stops
                    atomicMax(a.arrive + kDmWarmGo, v == 0xffffffffu ? 0xffffffffu : ring);
            }
            __syncthreads();
            stamp(s, 0);
            const uint32_t v = s_seq;
            if (v == 0xffffffffu) {
                if (tid == 0) hdr->n_tok = -1;
            } else if ((v >> 28) & 3u) {         // the header and the ring's q8_1 rows, in one pass
                const int nt = min((int) ((v >> 16) & 0xffu), kVerifyDmMaxRows);
                const int n_ent = min(nt * a.k, kDmCap);
                const int ent16 = (n_ent + 3) / 4;   // uint4s needed for ids[0..n_ent), kind[0..n_ent), w[0..n_ent)
                const DmRing* rs = a.rings_m + s;
                const uint4* xs = (const uint4*) ((TILE ? a.xh_m + (size_t) s * a.xh_stride : a.xq_m + (size_t) s * a.xq_stride));
                const int row16 = TILE ? a.n_embd * 2 / 16 : (a.n_embd / 32) * (int) sizeof(block_q8_1) / 16;
                const int w_ent16 = (TILE && a.precombine) ? ent16 : 0;
                const int seg0 = 2;                              // header meta (32 B = 2 uint4s)
                const int seg1 = seg0 + ent16;                   // ids
                const int seg2 = seg1 + ent16;                   // kind
                const int seg3 = seg2 + w_ent16;                 // w (only when precombine)
                const int n16 = seg3 + nt * row16;
                // a thread's loads all go out before its first store: one round trip over the link, not one a pass
                constexpr int kLd = 4;
                for (int i0 = tid; i0 < n16; i0 += kLd * kDmThreads) {
                    uint4 t[kLd];
#pragma unroll
                    for (int r = 0; r < kLd; ++r) {
                        const int i = i0 + r * kDmThreads;
                        if (i < n16) {
                            const uint4* p = i < seg0 ? ((const uint4*) rs + i)
                                           : i < seg1 ? ((const uint4*) rs->ids + (i - seg0))
                                           : i < seg2 ? ((const uint4*) rs->kind + (i - seg1))
                                           : i < seg3 ? ((const uint4*) rs->w + (i - seg2))
                                           : (xs + (i - seg3));
                            t[r] = __ldcv(p);
                        }
                    }
#pragma unroll
                    for (int r = 0; r < kLd; ++r) {
                        const int i = i0 + r * kDmThreads;
                        if (i < seg0) ((uint4*) hdr)[i] = t[r];
                        else if (i < seg1) ((uint4*) hdr->ids)[i - seg0] = t[r];
                        else if (i < seg2) ((uint4*) hdr->kind)[i - seg1] = t[r];
                        else if (i < seg3) ((uint4*) hdr->w)[i - seg2] = t[r];
                        else if (i < n16) ((uint4*) xq)[i - seg3] = t[r];
                    }
                }
            } else if (tid == 0) {
                hdr->n_tok = 0;
                hdr->n_peer = 0;
            }
            __threadfence();
        }
        if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
        stamp(s, 1);
        if (hdr->n_tok < 0) return;              // released: the window is being abandoned
        const bool warm_next = warm && s + 1 < a.steps && blockIdx.x != 0;
        const int w_tok = min(hdr->n_tok, kVerifyDmMaxRows), w_layer = hdr->layer;
        if (hdr->n_peer == 0) {                  // block 0 rewrites the header next ring
            if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
            if (warm_next) run_warm(xq, w_tok, w_layer, ring + 1u, 0u);
            continue;
        }
        const int n_tok = min(hdr->n_tok, min(kVerifyDmMaxRows, kDmCap / a.k)), layer = hdr->layer, n = n_tok * a.k;
        w.layer = layer; w.n_tok = n_tok; w.n = n;
        constexpr int kPasses = (kDmCap + kDmThreads - 1) / kDmThreads;
        unsigned long long blob_r[kPasses];   // each peer entry's blob, loaded while the block groups
#pragma unroll
        for (int u = 0; u < kPasses; ++u) {
            blob_r[u] = 0ull;
            const int i = tid + u * kDmThreads;
            if (i < n) {
                const int32_t id = hdr->ids[i], kd = hdr->kind[i];
                sm.ids[i] = id;
                sm.kind[i] = kd;
                if (kd == 2) blob_r[u] = a.ptr[(size_t) layer * a.n_expert + id];
            }
        }
        __syncthreads();
        dm_group(sm.ids, sm.kind, n, 2, tid, sm.first, sm.cnt, sm.gstart, sm.gidx, sm.pos, sm.start, &sm.ng, &sm.ne);
#pragma unroll
        for (int u = 0; u < kPasses; ++u) {
            const int i = tid + u * kDmThreads;
            if (i < n && sm.kind[i] == 2) {
                const int p = (int) sm.pos[i];
                sm.tok[p] = i / a.k;
                sm.dst[p] = i;
                if (sm.first[i]) sm.gptr[(int) sm.gidx[i]] = blob_r[u];
            }
        }
        __syncthreads();
        // a group of more entries than the window has tokens (a ring the route kernel did not write) aborts the window
        bool bad = false, big = false;
        for (int g = 0; g < sm.ng; ++g) {
            bad |= sm.gptr[g] == 0ull;
            big |= sm.start[g + 1] - sm.start[g] > n_tok;
        }
        if (big && tid == 0) dm_abort(w, &sm, 2u, 0u, -1, 0u, 0u);
        stamp(s, 2);
        if constexpr (TILE) {
            if (tid == 0) sm.ntile = dm_tile_count(sm);
            __syncthreads();
        }
        if (!bad && !big) {
            if constexpr (TILE) {
                if (a.precombine) {
                    dm_tile_experts(std::bool_constant<TILE>{}, sm, (const uint16_t*) xq, a.lay[layer], (uint16_t*) gate, out_dev,
                                    done, blockIdx.x, nb, &w, tsmem);
                    if (!dm_grid_sync(w, bar, ++bars * (unsigned int) nb, &s_ok)) return;
                    // Exact FP32 weighted pre-combine per token on peer VRAM -> write <= n_tok rows over PCIe (~2.8x reduction)
                    const int chunks = (a.n_embd + 511) / 512;
                    for (int item = blockIdx.x; item < n_tok * chunks; item += nb) {
                        const int t = item / chunks, ch = item - t * chunks;
                        const int col = ch * 512 + tid * 2;
                        if (col >= a.n_embd) continue;
                        const int base = t * a.k;
                        bool any = false;
                        float2 sum = make_float2(0.0f, 0.0f);
                        for (int j = 0; j < a.k; ++j) {
                            const int idx = base + j;
                            if (sm.kind[idx] == 2) {
                                any = true;
                                const float wt = hdr->w[idx];
                                const float2 v = *reinterpret_cast<const float2*>(out_dev + (size_t) idx * a.n_embd + col);
                                sum.x += v.x * wt;
                                sum.y += v.y * wt;
                            }
                        }
                        if (any) *reinterpret_cast<float2*>(a.rows_m + (size_t) t * a.n_embd + col) = sum;
                    }
                } else {
                    dm_tile_experts(std::bool_constant<TILE>{}, sm, (const uint16_t*) xq, a.lay[layer], (uint16_t*) gate, a.rows_m,
                                    done, blockIdx.x, nb, &w, tsmem);
                }
            } else {
                dm_experts_any<Q2>(sm, (const block_q8_1*) xq, a.lay[layer], gate, up, a.rows_m, done, blockIdx.x, nb, a.gu2 != 0, &w);
            }
        }
        stamp(s, 3);
        __threadfence_system();
        ++served;
        if (dm_arrive(a.arrive, served * (unsigned int) nb, done, TILE ? sm.ntile : sm.ng)) {
            __threadfence_system();
            *(volatile uint32_t*) a.done_m = ring;
            __threadfence_system();
            // an abort raised meanwhile: its own store past every ring may have landed first
            if (*(volatile unsigned int*) abort != 0u) *(volatile uint32_t*) a.done_m = 0xffffffffu;
            if (a.stamps_m != nullptr) {
                unsigned long long t;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                a.stamps_m[s * 8 + 4] = t;
            }
        }
        if (warm_next) run_warm(xq, w_tok, w_layer, ring + 1u, served * (unsigned int) nb);
    }
}

}  // namespace
}  // namespace basalt::kernels
