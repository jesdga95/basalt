// src/models/mistral5/prompt_tp2_helpers.hpp - arena layout, per-rank GEMM/staging helpers, and sliced AR bridge for
// Mistral 5 TP=2 prefill (included only by prompt_tp2.cpp).
#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/kernels/prefill_tp2_ops.hpp"
#include "models/mistral5/kv_stage_plan.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5::tp_pf {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

constexpr uint64_t kBlasWorkspace = 32ull << 20;
constexpr uint64_t kMargin = 64 * kMiB;
constexpr int kTpMaxChunk = 16384;

inline float* stream_row_ptr(void* base, int64_t r0, int64_t E) {
    return static_cast<float*>(base) + (size_t) r0 * (size_t) kStreams * (size_t) E;
}

struct TpStaged {
    int k = 0;
    const uint8_t* host = nullptr;
    uint64_t bytes = 0;
    bool batch = false;
};

struct TpRankPf {
    Work w;
    ExpertBufs eb;
    cudaStream_t copy = nullptr, moe_st = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {}, staged = nullptr, mtp_staged = nullptr, fork_ev = nullptr, moe_done = nullptr;
    void* blas = nullptr;
    void* blas_ws = nullptr;
    std::vector<void*> bufs;
    int32_t *bounds1 = nullptr, *blk1 = nullptr;
    int plan_rows = 0;
    int64_t sl_cap = 0;             // row capacity of 1-slice scratch (w.xr/w.xa/p.xb/p.xb_slice in SP mode; R otherwise)
    void* xq = nullptr;
    uint16_t* xb = nullptr;
    uint16_t* xb_slice = nullptr;   // 1-slice BF16 staging [kSliceMaxRows][E] for fused stream_step -> gdp.ab
    void* xq_lat = nullptr;
    void* gdp_xq_h = nullptr;       // side-stream MoE hidden planes aliased inside dead_pool
    float* gdp_ex_rows = nullptr;   // side-stream MoE outputs aliased inside dead_pool
    void* sp_plane[2] = {};         // sequence-parallel: two slice-compact MXFP8 planes [R][E] (sp_plane_bytes)
    float* sp_ex_gdp = nullptr;     // sequence-parallel: GDP MoE output alias [w.xr .. sp_plane[1]]
    float* sp_ex_sdsa = nullptr;    // sequence-parallel: SDSA deferred MoE output alias [w.routed .. p.xb]
    float* sp_iq = nullptr;         // sequence-parallel: 1-slice indexer query scratch [sl_cap][idx_heads * idx_dim]
    uint8_t* sp_idx_pack = nullptr; // sequence-parallel: gathered 672B/row packed indexer keys/queries/weights [R]
    uint16_t* sp_peer_ab = nullptr; // sequence-parallel: peer rank's head-sharded gdp.ab weights [n_gdp][abw][E]
    float* sp_ab_send = nullptr;    // sequence-parallel: own-row staging for peer rank's gdp.ab [sp_stream_rows][lab]
    const void** up_ptrs = nullptr;
    const void** dn_ptrs = nullptr;
    int32_t *ids_skip = nullptr, *ids_mine = nullptr;
    uint8_t* pf_mask = nullptr;
    int32_t* picks = nullptr;       // [n_moe][n_expert]: prompt pairs this rank computed, by expert
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_src_ready = nullptr, kv_copied = nullptr;
    uint8_t* kv_stage = nullptr;
    const uint8_t* kv_pass_src = nullptr;
    size_t kv_stage_cap = 0;
    int64_t kv_pass_staged = 0;
    int kv_pass_layer = -1;
    bool kv_copy_pending = false;
    bool kv_stage_en = false;
    uint64_t kv_free_floor = 0;
    uint8_t* staging = nullptr;
    int stage_n = 0;
    std::vector<std::vector<TpStaged>> ram;
    std::vector<void*> pass_streams;
    std::vector<int32_t*> pass_io;
    std::vector<void*> batch_dst;
    std::vector<const void*> batch_src;
    std::vector<size_t> batch_len;
    bool batch_ok = true;
};

inline size_t align256(size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; }
inline size_t picks_bytes(const Geometry& g) { return (size_t) g.n_moe * (size_t) g.n_expert * sizeof(int32_t); }

// Sequence-parallel layout: a rank's residual streams hold only its own rows (at most sp_stream_rows(R), and any chunk
// of < 256 rows that runs replicated), and two MXFP8 planes of slice-compact activations alternate between exchanges.
inline int sp_stream_rows(int R) { return std::max(std::min(R, 256), (((R + 1) / 2 + 127) / 128) * 128); }
inline int sp_slice_cap(int rows) {
    return (int) std::min<int64_t>(rows, std::max<int64_t>(2048, ((int64_t) sp_stream_rows(rows) + 3) / 4));
}
inline size_t sp_plane_bytes(int64_t R, int64_t E) {
    return mx::act_bytes(R, E) + (size_t) bk::TpSync::kMaxSlices * 512;
}

// Aliased TP=2 prefill scratch layout: buffers dead during gdp_scan_prompt_tp2 (xr, xa, upd, routed, latn, xq, xb)
// sit contiguously in dead_pool so the side-stream expert_products aliases (gdp_xq_h, gdp_ex_rows) over them with
// zero conflict against w.proj, w.conv, w.ab, w.go, w.gn, w.lat, w.ids, w.rw, or p.xq_lat.
template <class A>
void lay_tp_pf_work(Work& w, const Geometry& g, int R, int64_t context, bool need_xln, A&& a, int stream_rows = 0,
                    bool sp = false) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    const size_t srows = (size_t) (stream_rows > 0 ? stream_rows : R);
    w.streams = (float*) a(srows * (size_t) kStreams * (size_t) E * 4u);
    const int64_t pw_gdp = sp ? (int64_t) g.gdp.conv_cols() : (int64_t) g.gdp.conv_cols() + g.gdp.out_cols();
    const int64_t pw = std::max<int64_t>({pw_gdp, (int64_t) g.n_head * g.head_dim + 2 * g.head_dim, 2 * E});
    const size_t repl_gdp_b = (size_t) std::min<int64_t>(R, 256) * (size_t) (g.gdp.conv_cols() + g.gdp.out_cols()) * 4;
    const size_t proj_b = std::max<size_t>({(size_t) R * (size_t) pw * 4, ExpertBufs::hidden_bytes(g, R),
                                            (size_t) R * (size_t) g.n_expert * 4, repl_gdp_b});
    w.proj = (float*) a(proj_b);
    w.rlog = w.proj;                                            // disjoint: rlog used only in route_pf before experts/mixer
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    const int64_t ex_n = P * g.n_latent;
    const int64_t conv_n = std::max<int64_t>({(int64_t) R * g.gdp.conv_cols(), att, ex_n});
    w.conv = f(conv_n);
    w.att = w.conv;
    w.ex_rows = w.conv;                                         // SDSA path and SP qkv_in_routed: latent_peer_sum finishes before sdsa starts
    w.ab = f((int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n()));
    const int64_t out = std::max<int64_t>((int64_t) R * g.gdp.out_cols(), idx);
    w.go = f(out), w.gn = f(out);
    w.xln = need_xln ? f((int64_t) R * E) : nullptr;            // on P2P, aliased to w.routed in lay_tp_pf_arena
    w.iq = w.go, w.qf = w.gn;
    const int64_t kw_r = sp ? sp_slice_cap(R) : R;
    w.kw = f(kw_r * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qw = f((int64_t) R * kIdxMaxHeads);
    w.rw = f(P), w.lat = f((int64_t) R * g.n_latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.score_cap = std::max<int64_t>((int64_t) kSoloRows * context, (int64_t) 1 << 24);
    w.pass = (int) std::min<int64_t>(R, std::max<int64_t>(kSoloRows, std::min<int64_t>(2048, w.score_cap / g.top_k)));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

template <class A>
void lay_tp_pf_arena(const Mistral5Model& m, TpRankPf& p, int rows, bool need_xln, A&& a, bool sp = false) {
    const Geometry& g = m.local_geo();
    const int64_t R = rows, E = g.n_embd, P = R * g.n_used, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>((int64_t) g.n_head * g.head_dim, 2 * E);
    lay_tp_pf_work(p.w, g, rows, m.context(), need_xln, a, sp ? sp_stream_rows(rows) : 0, sp);
    // In SP mode, w.xr/w.xa/p.xb/p.xb_slice only hold one slice (<= 2048 rows at R<=16384), and w.proj holds experts'
    // xq_h. Expert outputs write into contiguous aliases in dead_pool for deterministic latent_peer_sum:
    // sp_ex_sdsa = [w.routed .. p.xb] for SDSA !qkv_in_routed, and sp_ex_gdp = [w.xr .. sp_plane[1]] for GDP.
    const int64_t sl_cap = sp ? sp_slice_cap(rows) : R;
    p.sl_cap = sl_cap;
    const size_t xq_b = mx::act_bytes(R, wide);
    const size_t sc_b = align256((size_t) p.w.score_cap * 4);
    const size_t sel_b = align256((size_t) p.w.pass * g.top_k * 4);
    const size_t top_b = align256(std::max<size_t>(idx_topk_scratch_bytes(p.w.pass, g.top_k, m.context()), 256));
    const size_t xq_tot = std::max(xq_b, sc_b + sel_b + top_b);
    const size_t routed_b = align256((size_t) R * E * 4);
    const size_t mid_raw = 2 * align256((size_t) sl_cap * E * 4) + align256((size_t) R * E * 4) +
                           align256((size_t) R * LT * 4) + align256(xq_tot) + align256((size_t) sl_cap * E * 2);
    const size_t sp_pl_b = sp ? align256(sp_plane_bytes(R, E)) : 0;
    const size_t sp_ex_b = sp ? align256((size_t) R * g.n_used * LT * 4) : 0;
    const size_t sdsa_pad = sp && sp_ex_b > routed_b + mid_raw ? sp_ex_b - (routed_b + mid_raw) : 0;
    const size_t mid_b = mid_raw + sdsa_pad;
    const size_t gdp_pad = sp && sp_ex_b > mid_b + 2 * sp_pl_b ? sp_ex_b - (mid_b + 2 * sp_pl_b) : 0;
    const size_t dead_sum = routed_b + mid_b + 2 * sp_pl_b + gdp_pad;
    const int64_t gdp_r = sp ? std::min<int64_t>(R, 256) : R;
    const size_t gdp_xh_b = align256(ExpertBufs::hidden_bytes(g, (int) gdp_r));
    const size_t gdp_ex_b = align256((size_t) gdp_r * g.n_used * LT * 4);
    uint8_t* dead_pool = static_cast<uint8_t*>(a(std::max(dead_sum, gdp_xh_b + gdp_ex_b)));
    size_t dcur = 0;
    auto take_d = [&](size_t b) -> uint8_t* { uint8_t* q = dead_pool + dcur; dcur += align256(b); return q; };
    p.w.routed = reinterpret_cast<float*>(take_d((size_t) R * E * 4));
    p.w.hn = p.w.routed;
    if (!need_xln) p.w.xln = p.w.routed;
    p.sp_ex_sdsa = sp ? p.w.routed : nullptr;
    p.w.xr = reinterpret_cast<float*>(take_d((size_t) sl_cap * E * 4));
    p.sp_ex_gdp = sp ? p.w.xr : nullptr;
    p.w.xa = reinterpret_cast<float*>(take_d((size_t) sl_cap * E * 4));
    p.w.xf = p.w.xa;
    p.w.upd = reinterpret_cast<float*>(take_d((size_t) R * E * 4));
    p.w.latn = reinterpret_cast<float*>(take_d((size_t) R * LT * 4));
    uint8_t* xq_base = take_d(xq_tot);
    p.xq = xq_base;
    p.w.scores = reinterpret_cast<float*>(xq_base);
    p.w.sel = reinterpret_cast<int32_t*>(xq_base + sc_b);
    p.w.top_scr = xq_base + sc_b + sel_b;
    p.xb = reinterpret_cast<uint16_t*>(take_d((size_t) sl_cap * E * 2));
    if (sdsa_pad) (void) take_d(sdsa_pad);
    p.gdp_xq_h = dead_pool;
    p.gdp_ex_rows = reinterpret_cast<float*>(dead_pool + gdp_xh_b);
    p.bounds1 = (int32_t*) a(8);
    p.blk1 = (int32_t*) a(8);
    p.eb.sort_scr = a(bk::moe_sort_scratch((int) P, g.n_expert));
    p.eb.bounds = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    p.eb.blk = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    p.eb.tok = (int32_t*) a((size_t) P * 4);
    p.eb.dst = (int32_t*) a((size_t) P * 4);
    p.eb.xq_h = p.w.proj;
    p.xq_lat = a(mx::act_bytes(R, LT));
    p.up_ptrs = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.dn_ptrs = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    p.ids_skip = (int32_t*) a((size_t) P * 4);
    p.ids_mine = (int32_t*) a((size_t) P * 4);
    p.pf_mask = (uint8_t*) a((size_t) g.n_moe * g.n_expert);
    p.picks = (int32_t*) a(picks_bytes(g));
    // 1-slice BF16 buffer (<= 2048 rows in SP mode, <= 4096 in replicated) for fused stream_step -> preab_slice.
    const int64_t xb_sl_cap = sp ? sl_cap : std::min<int64_t>(R, 4096);
    p.xb_slice = (uint16_t*) a((size_t) xb_sl_cap * E * 2);
    p.blas_ws = a(kBlasWorkspace);
    if (sp) {
        p.sp_plane[0] = take_d(sp_pl_b);
        p.sp_plane[1] = take_d(sp_pl_b);
        p.sp_iq = (float*) a((size_t) sl_cap * g.idx_heads * g.idx_dim * 4);
        p.sp_idx_pack = (uint8_t*) a((size_t) R * (size_t) kSpIdxPackBytes);
        int n_gdp = 0;
        for (const BlockWeights& bk_w : m.blocks(0))
            if (bk_w.b.kind == Kind::Gdp) ++n_gdp;
        const int64_t abw = (int64_t) g.gdp.heads * (1 + g.gdp.n);
        const int64_t lab = abw + (int64_t) g.gdp.heads * g.gdp.rec_n();
        p.sp_peer_ab = n_gdp > 0 ? (uint16_t*) a((size_t) n_gdp * (size_t) abw * (size_t) E * 2) : nullptr;
        p.sp_ab_send = n_gdp > 0 ? (float*) a((size_t) sp_stream_rows(rows) * (size_t) lab * 4) : nullptr;
    } else {
        p.sp_plane[0] = p.sp_plane[1] = nullptr;
        p.sp_iq = nullptr;
        p.sp_idx_pack = nullptr;
        p.sp_peer_ab = nullptr;
        p.sp_ab_send = nullptr;
    }
}

inline int64_t tp_pf_sync_elems(int rows, int E, bool sp) {
    return sp ? tp_sp_sync_elems(rows, E) : (int64_t) rows * (int64_t) E;
}

inline uint64_t rank_work_bytes(const Mistral5Model& m, int rows, bool need_xln, bool sp = false) {
    TpRankPf tmp;
    uint64_t off = 0;
    alignas(256) static uint8_t mark[256];
    lay_tp_pf_arena(m, tmp, rows, need_xln, [&](size_t b) -> void* {
        off += align256(b);
        return mark;
    }, sp);
    const uint64_t arena = core::cuda_malloc_bytes(off);
    const uint64_t sl_elems = (uint64_t) tp_pf_sync_elems(rows, m.local_geo().n_embd, sp);
    return arena + (sl_elems / 2) * 8 + 8 * kMiB;
}

inline cudaError_t alloc_rank_pf(const Mistral5Model& m, TpRankPf& p, int rows, int stage_n, bool need_xln,
                                 bool sp = false) {
    uint64_t off = 0;
    alignas(256) static uint8_t mark[256];
    lay_tp_pf_arena(m, p, rows, need_xln, [&](size_t b) -> void* {
        off += align256(b);
        return mark;
    }, sp);
    uint8_t* arena = nullptr;
    if (const cudaError_t e = cudaMalloc((void**) &arena, off); e != cudaSuccess) return e;
    p.bufs.push_back(arena);
    uint64_t cur = 0;
    lay_tp_pf_arena(m, p, rows, need_xln, [&](size_t b) -> void* {
        uint8_t* ptr = arena + cur;
        cur += align256(b);
        return ptr;
    }, sp);
    p.plan_rows = 0, p.stage_n = stage_n;
    if (stage_n > 0) {
        const size_t bytes = 2 * (size_t) stage_n * m.stage_slot() + 4096;
        if (const cudaError_t e = cudaMalloc((void**) &p.staging, bytes); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

inline void free_rank_pf(TpRankPf& p) {
    if (p.blas) cublasSetWorkspace((cublasHandle_t) p.blas, nullptr, 0);
    for (void* ptr : p.bufs) cudaFree(ptr);
    p.bufs.clear();
    if (p.kv_copy) (void) cudaStreamSynchronize(p.kv_copy);
    if (p.kv_stage) { cudaFree(p.kv_stage); p.kv_stage = nullptr; p.kv_stage_cap = 0; }
    if (p.kv_copied) { cudaEventDestroy(p.kv_copied); p.kv_copied = nullptr; }
    if (p.kv_src_ready) { cudaEventDestroy(p.kv_src_ready); p.kv_src_ready = nullptr; }
    if (p.kv_copy) { cudaStreamDestroy(p.kv_copy); p.kv_copy = nullptr; }
    p.kv_pass_src = nullptr; p.kv_pass_staged = 0; p.kv_pass_layer = -1; p.kv_copy_pending = false;
    if (p.staging) cudaFree(p.staging);
    p.staging = nullptr, p.blas_ws = nullptr, p.stage_n = 0, p.w = Work{}, p.eb = ExpertBufs{}, p.plan_rows = 0;
    p.sp_plane[0] = p.sp_plane[1] = nullptr, p.sp_ex_gdp = p.sp_ex_sdsa = nullptr, p.sp_iq = nullptr,
    p.sp_idx_pack = nullptr, p.sp_peer_ab = nullptr, p.sp_ab_send = nullptr;
    p.pass_streams.clear(); p.pass_io.clear(); p.ram.clear();
}

// Mirror of PromptPath::stage_kv_begin/wait for TP=2 host-VMM KV: DMA [from, chunk_rows) sequentially on kv_copy
// behind indexer scoring so sdsa_attend_rows reads VRAM instead of scattered PCIe host-VMM rows.
inline uint8_t* stage_tp_kv_begin(TpRankPf& p, int layer, const uint8_t* src, int64_t chunk_rows,
                                  int64_t pass_rows, size_t row_bytes, cudaStream_t st) {
    p.kv_copy_pending = false;
    if (!p.kv_stage_en || !src || chunk_rows <= 0 || row_bytes == 0) return nullptr;
    if (!p.kv_copy && cudaStreamCreateWithFlags(&p.kv_copy, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (!p.kv_src_ready && cudaEventCreateWithFlags(&p.kv_src_ready, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (!p.kv_copied && cudaEventCreateWithFlags(&p.kv_copied, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const size_t min_bytes = (size_t) chunk_rows * row_bytes;
    const size_t want_bytes = (size_t) std::max(chunk_rows, pass_rows) * row_bytes;
    if (want_bytes > p.kv_stage_cap) {
        const uint64_t keep = p.kv_free_floor + kKvStageMargin;
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return min_bytes <= p.kv_stage_cap ? p.kv_stage : nullptr;
        }
        const bool want_fits = free_b > keep && want_bytes <= free_b - keep;
        if (want_fits || min_bytes > p.kv_stage_cap) {
            if (p.kv_stage) {
                if (cudaStreamSynchronize(st) != cudaSuccess || cudaStreamSynchronize(p.kv_copy) != cudaSuccess)
                    return nullptr;
                cudaFree(p.kv_stage);
                p.kv_stage = nullptr;
                p.kv_stage_cap = 0;
                p.kv_pass_layer = -1;
                p.kv_pass_staged = 0;
                if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
            }
            size_t alloc_bytes = (free_b > keep && want_bytes <= free_b - keep) ? want_bytes : min_bytes;
            if (free_b <= keep || alloc_bytes > free_b - keep) {
                basalt::log::warn("basalt mistral5", "tp2 kv_stage skipped: need %zu MiB, free %zu MiB (keep %llu MiB)",
                                  alloc_bytes >> 20, free_b >> 20, (unsigned long long) (keep >> 20));
                return nullptr;
            }
            if (cudaMalloc(&p.kv_stage, alloc_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                basalt::log::warn("basalt mistral5", "tp2 kv_stage cudaMalloc(%zu MiB) failed", alloc_bytes >> 20);
                return nullptr;
            }
            p.kv_stage_cap = alloc_bytes;
        }
    }
    if (layer < 0 || layer != p.kv_pass_layer || src != p.kv_pass_src || chunk_rows < p.kv_pass_staged) {
        p.kv_pass_staged = 0;
    }
    const int64_t from = std::min(p.kv_pass_staged, chunk_rows);
    if (chunk_rows > from) {
        const size_t off = (size_t) from * row_bytes;
        const size_t len = (size_t) (chunk_rows - from) * row_bytes;
        if (cudaEventRecord(p.kv_src_ready, st) != cudaSuccess ||
            cudaStreamWaitEvent(p.kv_copy, p.kv_src_ready, 0) != cudaSuccess ||
            cudaMemcpyAsync(p.kv_stage + off, src + off, len, cudaMemcpyDefault, p.kv_copy) != cudaSuccess ||
            cudaEventRecord(p.kv_copied, p.kv_copy) != cudaSuccess) {
            (void) cudaGetLastError();
            p.kv_pass_layer = -1;
            p.kv_pass_staged = 0;
            return nullptr;
        }
        p.kv_pass_layer = layer;
        p.kv_pass_src = src;
        p.kv_pass_staged = chunk_rows;
        p.kv_copy_pending = true;
    }
    return p.kv_stage;
}

inline void stage_tp_kv_wait(TpRankPf& p, cudaStream_t st) {
    if (!p.kv_copy_pending) return;
    (void) cudaStreamWaitEvent(st, p.kv_copied, 0);
    p.kv_copy_pending = false;
}

inline void plan_rows_pf(TpRankPf& p, int rows, cudaStream_t st) {
    if (rows == p.plan_rows) return;
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(p.bounds1, b, 8, cudaMemcpyHostToDevice, st);
    mx::plan_blocks(p.bounds1, 1, p.blk1, st);
    p.plan_rows = rows;
}

inline mx::Product one_pf(const TpRankPf& p, const Mx8& m, const void* act, int rows) {
    mx::Product pr;
    pr.base = m.w, pr.w_rows = m.rows, pr.w_cols = m.K, pr.n = 1;
    pr.act = act, pr.act_rows = rows, pr.bounds = p.bounds1, pr.blk_off = p.blk1;
    pr.blocks = mx::max_blocks(rows, 1);
    return pr;
}

inline void mx8_pf_act(TpRankPf& p, const Mx8& m, const void* act, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5: paired MXFP8 weight cannot run through row-major fallback");
        mx::dense_paired(d, m.K, act, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, act, rows, false, st);
        return;
    }
    plan_rows_pf(p, rows, st);
    mx::Product pr = one_pf(p, m, act, rows);
    pr.dst = y, pr.ld_dst = m.rows;
    mx::run(pr, st);
}

inline void mx8_pf(TpRankPf& p, const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    mx::quantize_tokens(x, rows, m.K, m.K, p.xq, st);
    mx8_pf_act(p, m, p.xq, rows, y, st);
}

// Split GDP in-projection [conv_cols + out_cols, K] into contiguous conv_y [rows][conv_cols] and gate_y [rows][out_cols]
// in one persistent TMA launch so w.proj (conv_y) is dead after gdp_conv and holds routed experts' xq_h during gdp_scan.
inline void gdp_in_pf_act(TpRankPf& p, const Mx8& m, int64_t conv_cols, int64_t out_cols, const void* act, int rows,
                          float* conv_y, float* gate_y, cudaStream_t st) {
    const uint8_t* w_gate = m.w + (size_t) conv_cols * (size_t) (m.K / 128) * 132u;
    const mx::DenseOut outs[2] = {{m.w, conv_cols, conv_y, conv_cols}, {w_gate, out_cols, gate_y, out_cols}};
    if (mx::dense_fits(m.K, outs, 2)) {
        mx::dense(outs, 2, m.K, act, rows, false, st);
        return;
    }
    const Mx8 mc{m.w, conv_cols, m.K}, mg{w_gate, out_cols, m.K};
    mx8_pf_act(p, mc, act, rows, conv_y, st);
    mx8_pf_act(p, mg, act, rows, gate_y, st);
}

inline void mlp_pf_act(const Mistral5Model& mod, TpRankPf& p, const Mx8& up, const Mx8& down, const void* act, int rows,
                       float* y, cudaStream_t st) {
    if (mx::dense_relu2_fits(up.K, up.w, up.rows, p.eb.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, act, rows, mod.local_geo().clamp, p.eb.xq_h, st);
    } else {
        plan_rows_pf(p, rows, st);
        mx::Product u = one_pf(p, up, act, rows);
        u.relu2_act = p.eb.xq_h, u.relu2_rows = rows, u.relu2_cap = mod.local_geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5: paired MLP down weight cannot run through row-major fallback");
        mx::dense_paired(dd, down.K, p.eb.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, p.eb.xq_h, rows, false, st);
        return;
    }
    plan_rows_pf(p, rows, st);
    mx::Product d = one_pf(p, down, p.eb.xq_h, rows);
    d.dst = y, d.ld_dst = down.rows;
    mx::run(d, st);
}

inline void mlp_pf(const Mistral5Model& mod, TpRankPf& p, const Mx8& up, const Mx8& down, const float* x, int rows,
                   float* y, cudaStream_t st) {
    mx::quantize_tokens(x, rows, up.K, up.K, p.xq, st);
    mlp_pf_act(mod, p, up, down, p.xq, rows, y, st);
}

inline void gemm_xb_pf(TpRankPf& p, const uint16_t* w, int64_t n_out, int64_t K, int rows, float* y, int64_t ld_y,
                       bool accumulate, cudaStream_t st, const uint16_t* a_bf16 = nullptr) {
    const cublasHandle_t h = (cublasHandle_t) p.blas;
    // the workspace after the stream: cublasSetStream resets a handle to the default pool, which this model's start
    // shrinks (ModelAdapter::blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, p.blas_ws, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const uint16_t* a = a_bf16 ? a_bf16 : p.xb;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF,
                                          (int) K, a, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("mistral5 tensor-mode prompt bf16: cuBLAS status " + std::to_string((int) e));
}

inline void bf16_pf(TpRankPf& p, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y,
                    int64_t ld_y, cudaStream_t st, int64_t ldx = 0, const uint16_t* x_bf16 = nullptr) {
    if (x_bf16) {
        gemm_xb_pf(p, w, n_out, K, rows, y, ld_y, false, st, x_bf16);
        return;
    }
    if (ldx <= 0) ldx = K;
    if (ldx == K) bk::f32_to_bf16_bulk(x, p.xb, (int64_t) rows * K, st);
    else f32_to_bf16_strided(x, ldx, p.xb, rows, K, st);
    gemm_xb_pf(p, w, n_out, K, rows, y, ld_y, false, st);
}

inline void route_pf(const Geometry& g, TpRankPf& p, const float* x, int rows, const uint16_t* router,
                     const float* bias, const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids,
                     float* rw, float* lat, cudaStream_t st, uint16_t* x_bf16_mut = nullptr) {
    const int64_t E = g.n_embd, n = (int64_t) rows * E;
    uint16_t* xb = x_bf16_mut ? x_bf16_mut : p.xb;
    if (!x_bf16_mut) bk::f32_to_bf16_bulk(x, xb, n, st);
    gemm_xb_pf(p, lat_down, g.n_latent, E, rows, lat, g.n_latent, false, st, xb);
    gemm_xb_pf(p, router, g.n_expert, E, rows, rlog, g.n_expert, false, st, xb);
    bf16_lo(x, xb, n, st);
    gemm_xb_pf(p, router, g.n_expert, E, rows, rlog, g.n_expert, true, st, xb);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

inline void issue_rank_pf(const Mistral5Model& m, TpRankPf& p, int l) {
    if (!p.staging) return;
    const int b = l & 1;
    const uint64_t slot = m.stage_slot();
    cudaStreamWaitEvent(p.copy, p.done[b], 0);
    auto flush_batch = [&] {
        if (p.batch_dst.empty()) return;
        if (!(p.batch_ok && core::memcpy_batch_async(p.batch_dst, p.batch_src, p.batch_len, p.copy))) {
            p.batch_ok = false;
            for (size_t i = 0; i < p.batch_dst.size(); ++i)
                cudaMemcpyAsync(p.batch_dst[i], p.batch_src[i], p.batch_len[i], cudaMemcpyHostToDevice, p.copy);
        }
        p.batch_dst.clear(); p.batch_src.clear(); p.batch_len.clear();
    };
    for (const TpStaged& x : p.ram[(size_t) l]) {
        uint8_t* to = p.staging + ((size_t) b * p.stage_n + x.k) * slot;
        if (x.batch) {
            p.batch_dst.push_back(to); p.batch_src.push_back(x.host); p.batch_len.push_back(x.bytes);
        } else {
            cudaMemcpyAsync(to, x.host, x.bytes, cudaMemcpyHostToDevice, p.copy);
        }
    }
    flush_batch();
    cudaEventRecord(p.copied[b], p.copy);
}

inline void start_rank_pf(const Mistral5Model& m, TpRankPf& p, cudaStream_t st) {
    if (!p.staging) return;
    cudaEventRecord(p.done[0], st);
    cudaEventRecord(p.done[1], st);
    for (int l = 0; l < std::min(2, m.local_geo().n_moe); ++l) issue_rank_pf(m, p, l);
}

// Reuse dead scratch buffers for paired-head SDSA indexer panels (zero permanent VRAM).
// In SP mode, `pack_buf` (p.sp_idx_pack, dead after idx_prepare_unpack) holds query panels
// (R * 512 <= R * 672 bytes). Key panels use w.go (dead after idx_prepare / unused in SP),
// falling back to w.upd (dead until sdsa_out) when key_bytes > go_bytes.
inline bool prepare_tp_idx_panels(const Geometry& g, const Work& w, const SdsaCache& sc, int64_t pos_end,
                                  const float* qf, int nr, int heads, uint8_t* pack_buf, size_t pack_bytes,
                                  uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const int n_panel = (nr / 32) * 32;
    if (heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX) return false;
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w.R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    const size_t upd_bytes = (size_t) w.R * (size_t) g.n_embd * 4u;
    if (pack_buf && q_bytes <= pack_bytes) {
        q_panels = reinterpret_cast<float*>(pack_buf);
        if (key_bytes <= go_bytes) k_panels = reinterpret_cast<uint32_t*>(w.go);
        else if (key_bytes <= upd_bytes) k_panels = reinterpret_cast<uint32_t*>(w.upd);
    } else if (key_aligned + q_bytes <= go_bytes) {
        k_panels = reinterpret_cast<uint32_t*>(w.go);
        q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w.go) + key_aligned);
    } else if (key_aligned + q_bytes <= upd_bytes) {
        k_panels = reinterpret_cast<uint32_t*>(w.upd);
        q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w.upd) + key_aligned);
    } else if (key_bytes <= go_bytes && q_bytes <= upd_bytes) {
        k_panels = reinterpret_cast<uint32_t*>(w.go);
        q_panels = reinterpret_cast<float*>(w.upd);
    }
    if (!k_panels || !q_panels || ((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 ||
        ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(sc, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

inline void score_idx_subrange(const Geometry& g, const SdsaCache& sc, const float* qf, const float* q_panels,
                               const uint32_t* k_panels, const float* qw, const int32_t* pos, int row_off, int nn,
                               int heads, int top_k, int64_t pos_end, int nr, int64_t kb, float* scores,
                               cudaStream_t st) {
    const int n_panel = (k_panels && q_panels && (row_off % 32 == 0)) ? (nn / 32) * 32 : 0;
    if (n_panel > 0) {
        const int live = (int) std::min<int64_t>(pos_end, pos_end - nr + row_off + n_panel);
        idx_panel_scores(q_panels + (size_t) row_off * g.idx_dim, qw + (size_t) row_off * heads, pos + row_off,
                         n_panel, top_k, k_panels, live, scores, kb, st);
    }
    if (n_panel < nn) {
        idx_scores(qf + (size_t) (row_off + n_panel) * heads * g.idx_dim, qw + (size_t) (row_off + n_panel) * heads,
                   pos + row_off + n_panel, nn - n_panel, heads, top_k, sc, kb, scores + (size_t) n_panel * kb, kb,
                   st);
    }
}

// The SDSA prefill kernels a long prompt picks by size, each launched once on zeroed caches in the first `cap` bytes of
// warm_rank_pf's scratch (no extra VRAM): idx_scores_kernel<true> (over 32 MiB of scores), the decode scorer (<= 8
// rows), the sampled top-k (>= 16 rows of >= 16K keys), the top-k with one cutoff for a row's chunks (few rows over >= 32K keys),
// the chunked top-k with its one- and two-level merges (more rows than the cutoff's chunks have blocks for), and the attention
// of 32 rows of top_k keys. Loading
// these modules during warming avoids stalling the context while cold-expert H2D copies are in flight.
inline void warm_sdsa_pf(const Mistral5Model& m, const BlockWeights& b, uint8_t* scratch, size_t cap, cudaStream_t st) {
    const Geometry& g = m.local_geo();
    const int H = g.idx_heads, TK = g.top_k, SR = 1024, AR = 32;
    const int64_t KB = 16384, ld_q = b.sdsa.qkv.rows, qd = (int64_t) g.n_head * g.head_dim;
    int dev = 0, sms = 1;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess)
        (void) cudaGetLastError();
    const int few = std::clamp(sms / 3, 1, 64);   // sms / few >= 3 chunks of over 8K keys each at 64K keys
    const int nine = std::clamp(sms / 9, 1, 63);  // sms / nine >= 9 chunks at 256K keys: the merge in two levels
    size_t cur = 0;
    auto take = [&](size_t bytes) {
        uint8_t* q = scratch + cur;
        cur += align256(bytes);
        return q;
    };
    float* scores = reinterpret_cast<float*>(take((size_t) SR * KB * 4));   // 64 MiB, then every top-k's scores
    float* qf = reinterpret_cast<float*>(take((size_t) SR * H * g.idx_dim * 4));
    float* qw = reinterpret_cast<float*>(take((size_t) SR * H * 4));
    int32_t* pos = reinterpret_cast<int32_t*>(take((size_t) (SR + 128) * 4));
    int32_t* sel = reinterpret_cast<int32_t*>(take((size_t) std::max({AR, few, nine}) * TK * 4));
    float* q = reinterpret_cast<float*>(take((size_t) AR * ld_q * 4));
    float* att = reinterpret_cast<float*>(take((size_t) AR * qd * 4));
    uint8_t* kv = take((size_t) KB * kv_row_bytes(m.kv_fmt()));
    uint8_t* idx = take((size_t) KB * kIdxRowBytes);
    uint32_t* kpan = reinterpret_cast<uint32_t*>(take(idx_panel_key_bytes((int) KB)));
    float* qpan = reinterpret_cast<float*>(take(idx_panel_query_bytes(SR)));
    void* tscr = take(std::max({idx_topk_scratch_bytes(1, TK, 4 * KB), idx_topk_scratch_bytes(nine, TK, 16 * KB),
                                idx_topk_scratch_bytes(few, TK, 4 * KB)}));
    if (cur > cap || TK >= KB) return;
    // pos: [0, SR) the last of 16K keys, [SR, SR + 64) of 64K, the rest of 256K.
    std::vector<int32_t> pos_h((size_t) SR + 128, (int32_t) KB - 1);
    std::fill(pos_h.begin() + SR, pos_h.begin() + SR + 64, (int32_t) (4 * KB - 1));
    std::fill(pos_h.begin() + SR + 64, pos_h.end(), (int32_t) (16 * KB - 1));
    cudaMemsetAsync(scratch, 0, cur, st);
    cudaMemcpyAsync(pos, pos_h.data(), pos_h.size() * 4, cudaMemcpyHostToDevice, st);
    const SdsaCache sc{kv, idx, m.kv_fmt(), 0};
    idx_scores(qf, qw, pos, SR, H, TK, sc, KB, scores, KB, st);
    idx_scores(qf, qw, pos, 1, H, TK, sc, KB, scores, KB, st);
    if (H == 4 && g.idx_dim == kIdxDim) {
        idx_panels(sc, (int) KB, qf, SR, kpan, qpan, st);
        idx_panel_scores(qpan, qw, pos, SR, TK, kpan, (int) KB, scores, KB, st);
        idx_panel_scores(qpan, qw, pos, 32, TK, kpan, (int) KB, scores, KB, st);
    }
    cudaMemsetAsync(scores, 0, (size_t) SR * KB * 4, st);
    idx_topk(scores, KB, pos, 16, TK, KB, sel, nullptr, st);
    idx_topk(scores, 4 * KB, pos + SR, 1, TK, 4 * KB, sel, tscr, st);
    idx_topk(scores, 16 * KB, pos + SR + 64, nine, TK, 16 * KB, sel, tscr, st);
    idx_topk(scores, 4 * KB, pos + SR, few, TK, 4 * KB, sel, tscr, st);
    cudaMemsetAsync(sel, 0, (size_t) AR * TK * 4, st);   // every selected key in the 16K-row cache
    sdsa_attend_rows(q, ld_q, pos, sel, AR, g.n_head, TK, 0.0625f, sc, att, st);
    cudaStreamSynchronize(st);   // pos_h stays alive until its copy has landed
}

// Warm ALL prefill CUDA kernels & cuBLAS on a tiny temporary 256-row arena (freed immediately) so Rep 1 hits
// zero lazy-load context syncs behind start_rank_pf H2D.
inline void warm_rank_pf(const Mistral5Model& m, TpRankPf& rk, int r) {
    const cudaStream_t st = m.stream(r);
    const Geometry& g = m.local_geo();
    const int E = g.n_embd, W = 256;
    TpRankPf tmp;
    tmp.blas = rk.blas;
    if (alloc_rank_pf(m, tmp, W, 0, false) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    Work& w = tmp.w;
    cudaMemsetAsync(tmp.bufs[0], 0, 16 * kMiB, st);
    cudaMemsetAsync(w.streams, 0, (size_t) W * kStreams * E * 4, st);
    cudaMemsetAsync(w.xa, 0, (size_t) W * E * 4, st);
    cudaMemsetAsync(tmp.xb, 0, (size_t) W * E * 2, st);
    cudaMemsetAsync(w.ids, 0xff, (size_t) g.n_used * 4, st);
    const BlockWeights& b0 = m.blocks(r)[0];
    const StreamRead rd{m.readout(r), m.output_norm(r), w.hn, nullptr};
    const PfStreamRead prd{{m.readout(r), m.output_norm(r), w.hn, nullptr, nullptr, nullptr}, tmp.xq};
    cudaMemsetAsync(w.io, 0, 64, st);
    embed_streams(m.embedding(), w.io, 1, E, w.streams, st);
    stream_step(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &rd, 1, g.rms_eps, W, E, st);
    const auto* fp8_z = reinterpret_cast<const uint8_t*>(tmp.xb);
    stream_step_fp8_halves(w.streams, fp8_z, fp8_z, fp8_z, fp8_z, b0.attn.write, b0.attn.retain, g.max_forget, &rd, 1,
                           g.rms_eps, 1, E, st);
    stream_step_pf(w.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, &prd, 1, g.rms_eps, 1, E, st);
    stream_step_fp8_halves_pf(w.streams, fp8_z, fp8_z, fp8_z, fp8_z, b0.attn.write, b0.attn.retain, g.max_forget,
                              &prd, 1, g.rms_eps, 1, E, st);
    stream_step_bf16_halves_pf(w.streams, tmp.xb, tmp.xb, b0.attn.write, b0.attn.retain, g.max_forget, &prd, 1,
                               g.rms_eps, 1, E, st);
    stream_step_sp_pf(w.streams, w.xa, w.xa, fp8_z, fp8_z, b0.attn.write, b0.attn.retain, g.max_forget, &prd, 1,
                      g.rms_eps, 1, E, st);
    f32_to_bf16_strided(w.xa, E, tmp.xb, 1, E, st);
    bf16_lo(w.xa, tmp.xb, E, st);
    add(w.xa, w.xa, w.upd, E, st);
    mtp_concat(w.xa, w.xa, m.output_norm(r), m.output_norm(r), g.rms_eps, 1, E, w.upd, st);
    bk::rms_norm_rows(w.xa, m.output_norm(r), 1, E, g.rms_eps, w.upd, st);
    const BlockWeights *b_gdp = nullptr, *b_moe = nullptr, *b_sdsa = nullptr;
    if (b0.b.kind == Kind::Gdp) {
        b_gdp = &b0;
        const GdpShape& gs = g.gdp;
        const int64_t abw = (int64_t) gs.heads * (1 + gs.n), lab = abw + (int64_t) gs.heads * gs.rec_n();
        mx8_pf(tmp, b0.gdp.in, w.xa, W, w.proj, st);
        gdp_in_pf_act(tmp, b0.gdp.in, gs.conv_cols(), gs.out_cols(), tmp.xq, W, w.proj, w.routed, st);
        bf16_pf(tmp, b0.gdp.ab.w, abw, E, w.xa, W, w.ab, lab, st);
        cudaMemsetAsync(w.upd, 0, (size_t) gs.heads * kGdpV * kGdpK * 4, st);
        cudaMemsetAsync(w.proj, 0, (size_t) W * b0.gdp.in.rows * 4, st);
        cudaMemsetAsync(w.ab, 0, (size_t) W * lab * 4, st);
        gdp_conv_prep_gram_prompt(w.proj, b0.gdp.in.rows, b0.gdp.conv, w.upd, W, gs, w.conv, nullptr, w.ab, lab,
                                  b0.gdp.a_log, b0.gdp.dt_bias, st);
        gdp_conv_commit(w.proj, b0.gdp.in.rows, 0, w.upd, 1, 1, gs, st);
        gdp_scan_prompt_tp2(w.conv, w.ab, lab, w.upd, w.upd, 1, gs, w.go, st);
        gdp_scan_tc_tp2(w.conv, w.ab, lab, w.upd, w.upd, W, gs, w.go, st, w.proj, (size_t) W * b0.gdp.in.rows * 4);
        gdp_gate_norm_mxfp8(w.go, w.proj + gs.conv_cols(), b0.gdp.in.rows, b0.gdp.norm, g.rms_eps, W, gs, tmp.xq, st);
        mx8_pf_act(tmp, b0.gdp.out, tmp.xq, W, w.upd, st);
    }
    for (const BlockWeights& bk_w : m.blocks(r)) {
        if (bk_w.b.kind == Kind::Mlp) {
            mlp_pf(m, tmp, bk_w.up, bk_w.down, w.xa, W, w.upd, st);
            break;
        }
    }
    for (const BlockWeights& bk_w : m.blocks(r)) {
        if (bk_w.moe.layer < 0) continue;
        b_moe = &bk_w;
        bk::RouterArgs ra;
        ra.n_expert = g.n_expert, ra.n_embd = E, ra.k = g.n_used, ra.weight_scale = g.routed_scale,
        ra.gate = bk::RouterGate::Sigmoid;
        route_pf(g, tmp, w.xa, W, bk_w.moe.router.w, bk_w.moe.bias, ra, bk_w.moe.lat_down.w, w.rlog, w.ids, w.rw,
                 w.lat, st);
        gemm_xb_pf(tmp, bk_w.moe.lat_up.w, E, g.n_latent / 2, W, w.routed, E, false, st,
                   reinterpret_cast<const uint16_t*>(w.latn));
        mlp_pf(m, tmp, bk_w.moe.sh_up, bk_w.moe.sh_down, w.xa, W, w.upd, st);
        break;
    }
    for (const BlockWeights& bk_w : m.blocks(r)) {
        if (bk_w.b.kind != Kind::Sdsa) continue;
        b_sdsa = &bk_w;
        bf16_pf(tmp, bk_w.sdsa.idx_kw.w, bk_w.sdsa.idx_kw.rows, E, w.xa, W, w.kw, bk_w.sdsa.idx_kw.rows, st);
        mx8_pf(tmp, bk_w.sdsa.qkv, w.xa, W, w.proj, st);
        const int64_t warm_kb = 8448;
        const int warm_r = 16;
        const size_t kv_bytes = (size_t) warm_kb * kv_row_bytes(m.kv_fmt());
        const size_t idx_bytes = (size_t) warm_kb * kIdxRowBytes;
        const size_t sc_bytes = (size_t) warm_r * warm_kb * sizeof(float);
        uint8_t* dummy_kv = nullptr;
        if (cudaMalloc(&dummy_kv, kv_bytes + idx_bytes + sc_bytes) == cudaSuccess) {
            cudaMemsetAsync(dummy_kv, 0, kv_bytes + idx_bytes + sc_bytes, st);
            SdsaCache sc{dummy_kv, dummy_kv + kv_bytes, m.kv_fmt(), 0};
            float* d_scores = reinterpret_cast<float*>(dummy_kv + kv_bytes + idx_bytes);
            const int64_t qd = (int64_t) g.n_head * g.head_dim;
            int32_t pos_h[16];
            for (int i = 0; i < warm_r; ++i) pos_h[i] = (int32_t) (warm_kb - 1);
            cudaMemcpyAsync(w.io, pos_h, sizeof(pos_h), cudaMemcpyHostToDevice, st);
            cudaMemsetAsync(w.sel, 0, (size_t) warm_r * g.top_k * 4, st);
            bk::layernorm_rows(w.xa, bk_w.sdsa.q_norm, bk_w.sdsa.q_norm_b, 1, E, g.idx_eps, w.xln, st);
            kv_store(w.proj + qd, w.proj + qd + g.head_dim, bk_w.sdsa.qkv.rows, w.io, 1, sc, st);
            idx_prepare(w.iq, w.kw, bk_w.sdsa.idx_kw.rows, bk_w.sdsa.k_norm, bk_w.sdsa.k_norm_b, g.idx_eps, w.io, 1,
                        g.idx_heads, 0.1f, sc, w.qf, w.qw, st);
            if (g.idx_heads <= 4) {
                idx_prepare_pack(w.iq, w.kw, bk_w.sdsa.idx_kw.rows, bk_w.sdsa.k_norm, bk_w.sdsa.k_norm_b, g.idx_eps, 1,
                                 g.idx_heads, 0.1f, reinterpret_cast<uint8_t*>(w.upd), st);
                idx_prepare_unpack(reinterpret_cast<const uint8_t*>(w.upd), w.io, 1, g.idx_heads, sc, w.qf, w.qw, st);
            }
            idx_scores(w.qf, w.qw, w.io, warm_r, g.idx_heads, g.top_k, sc, warm_kb, d_scores, warm_kb, st);
            idx_topk(d_scores, warm_kb, w.io, warm_r, g.top_k, warm_kb, w.sel, nullptr, st);
            sdsa_attend_rows(w.proj, bk_w.sdsa.qkv.rows, w.io, w.sel, 1, g.n_head, g.top_k, 0.0625f, sc, w.att, st);
            cudaStreamSynchronize(st);
            cudaFree(dummy_kv);
        } else {
            (void) cudaGetLastError();
        }
        break;
    }
    cudaMemsetAsync(tmp.up_ptrs, 0, (size_t) g.n_expert * sizeof(void*), st);
    cudaMemsetAsync(tmp.dn_ptrs, 0, (size_t) g.n_expert * sizeof(void*), st);
    cudaMemsetAsync(w.ids, 0xff, (size_t) W * g.n_used * 4, st);
    cudaMemsetAsync(tmp.pf_mask, 0, (size_t) g.n_expert, st);
    split_peer_ids(w.ids, tmp.pf_mask, tmp.ids_skip, tmp.ids_mine, g.n_used, st);
    mx::quantize_tokens(w.lat, W, g.n_latent, g.n_latent, tmp.xq_lat, st);
    const bool colmajor_dn = m.tp_experts() && m.tp_experts()->sparse_down();
    expert_products(g, tmp.eb, reinterpret_cast<const unsigned long long*>(tmp.up_ptrs),
                    reinterpret_cast<const unsigned long long*>(tmp.dn_ptrs), tmp.xq_lat, W, w.ids, W,
                    (int64_t) W * g.n_used, w.ex_rows, st, colmajor_dn);
    clear_expert_counts(tmp.picks, g.n_expert, st);
    add_expert_counts(tmp.eb.bounds, g.n_expert, tmp.picks, st);
    latent_peer_sum(w.ex_rows, w.rw, w.ids, 1, g.n_used, g.n_latent, w.lat, st);
    rms_norm_bf16_halves_kshard(tmp.xb, tmp.xb + g.n_latent / 2, m.output_norm(r), 1, g.n_latent, r, g.rms_eps,
                                reinterpret_cast<uint16_t*>(w.upd), st);
    rms_norm_fp8_halves_kshard(fp8_z, fp8_z, fp8_z, fp8_z, m.output_norm(r), 1, g.n_latent, r, g.rms_eps,
                               reinterpret_cast<uint16_t*>(w.upd), st);
    cudaStreamSynchronize(st);
    free_rank_pf(tmp);
    // Warm large-N cuBLAS BF16 GEMM tile variants (sliced N=1856/2048 and full N=14856/16384) in a 240 MiB scratch buffer.
    uint8_t* scratch = nullptr;
    if (cudaMalloc(&scratch, 240 * kMiB) == cudaSuccess) {
        cudaMemsetAsync(scratch, 0, 240 * kMiB, st);
        tmp.blas_ws = scratch + 208 * kMiB;
        const uint16_t* xb_big = reinterpret_cast<const uint16_t*>(scratch);
        float* out_big = reinterpret_cast<float*>(scratch + 96 * kMiB);
        if (b_gdp) {
            const GdpShape& gs = g.gdp;
            const int64_t abw = (int64_t) gs.heads * (1 + gs.n), lab = abw + (int64_t) gs.heads * gs.rec_n();
            for (int nr : {1856, 1857, 2048, 14856, 16384})
                gemm_xb_pf(tmp, b_gdp->gdp.ab.w, abw, E, nr, out_big, lab, false, st, xb_big);
        }
        if (b_moe) {
            for (int nr : {1856, 1857, 2048, 14856, 16384}) {
                gemm_xb_pf(tmp, b_moe->moe.router.w, g.n_expert, E, nr, out_big, g.n_expert, false, st, xb_big);
                gemm_xb_pf(tmp, b_moe->moe.lat_down.w, g.n_latent, E, nr, out_big, g.n_latent, false, st, xb_big);
            }
            const uint16_t* xb_lat = reinterpret_cast<const uint16_t*>(scratch);
            float* out_lat = reinterpret_cast<float*>(scratch + 16 * kMiB);
            for (int nr : {14856, 16384})
                gemm_xb_pf(tmp, b_moe->moe.lat_up.w, E, g.n_latent / 2, nr, out_lat, E, false, st, xb_lat);
        }
        if (b_sdsa)
            for (int nr : {14856, 16384})
                gemm_xb_pf(tmp, b_sdsa->sdsa.idx_kw.w, b_sdsa->sdsa.idx_kw.rows, E, nr, out_big,
                           b_sdsa->sdsa.idx_kw.rows, false, st, xb_big);
        if (b_sdsa) warm_sdsa_pf(m, *b_sdsa, scratch, 208 * kMiB, st);
        cudaStreamSynchronize(st);
        cublasSetWorkspace((cublasHandle_t) tmp.blas, nullptr, 0);
        tmp.blas_ws = nullptr;
        cudaFree(scratch);
    } else {
        (void) cudaGetLastError();
    }
}

// One 256-row BF16 and FP8 sliced all-reduce and SP exchange on both ranks, so their kernels are loaded before
// start_rank_pf queues the cold-expert H2D: a lazily loaded module stalls the context until in-flight copies drain.
// Symmetric on both ranks (every begin has its end), it leaves the pair's epochs and events as a real exchange does.
inline void warm_tp_exchange(Mistral5Model& m, TpRankPf& rk0, TpRankPf& rk1) {
    const Geometry& g = m.local_geo();
    const int E = g.n_embd, LT = g.n_latent, W = 256;
    auto run = [&](int r, TpRankPf& p) {
        const cudaStream_t st = m.stream(r);
        const bk::TpSync& sync = m.tp_pf(r);
        cudaMemsetAsync(p.w.upd, 0, (size_t) W * E * 4, st);
        if (bk::tp_sliced_bf16_fits(sync, W, LT)) {
            const bk::TpSlicedBf16 sl = bk::tp_sliced_begin_bf16(p.w.upd, W, LT, sync, st);
            for (int s = 0; s < sl.slices; ++s) {
                const uint16_t *lo = nullptr, *hi = nullptr;
                bk::tp_sliced_slice_bf16(sl, s, sync, st, lo, hi);
            }
            bk::tp_sliced_end_bf16(sl, sync, st);
        }
        if (bk::tp_sliced_fp8_fits(sync, W, E)) {
            const bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(p.w.upd, W, E, sync, st);
            for (int s = 0; s < sl.slices; ++s) {
                const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                bk::tp_sliced_slice_fp8(sl, s, sync, st, lc, ls, hc, hs);
            }
            bk::tp_sliced_end_fp8(sl, sync, st);
        }
        bk::TpSpPlan pl{};
        if (bk::tp_sp_plan(sync, W, E, W, pl)) {
            const bk::TpSp op = bk::tp_sp_begin(pl, p.w.upd, nullptr, sync, st);
            for (int s = pl.own_lo(r); s < pl.own_hi(r); ++s) {
                const uint8_t *qc = nullptr, *qs = nullptr;
                bk::tp_sp_peer_partial(op, s, sync, st, qc, qs);
                bk::tp_sp_push(op, s, nullptr, 0, sync, st);
            }
            bk::tp_sp_end(op, sync, st);
        }
        cudaStreamSynchronize(st);
    };
    m.tp_worker().run_pair([&] { run(0, rk0); }, [&] { run(1, rk1); });
}

template <class Produce, class Between, class OnSlice>
bool sliced_ar_step(const float* in_f32, const float* in_f32_2, float* scratch_xln, float* tmp_f32, void* streams,
                    const float* write, const float* retain, float max_forget, const PfStreamRead* reads, int n_reads,
                    float eps, int rows, int E, bool fp8_ag, const bk::TpSync& sync,
                    cudaStream_t st, Produce&& produce, Between&& between, OnSlice&& on_slice,
                    const uint16_t* slice_bf16_base = nullptr, void* slice_mxfp8_base = nullptr) {
    auto slice_reads = [&](int r0, int sn, PfStreamRead (&sr)[2], bool allow_mx) {
        for (int j = 0; j < n_reads; ++j) {
            sr[j] = reads[j];
            sr[j].out = reads[j].out ? reads[j].out + (size_t) r0 * E : nullptr;
            if (reads[j].out_bf16) {
                // If out_bf16 points to the 1-slice buffer (slice_bf16_base), keep offset 0 when sn <= 4096; else offset by r0.
                if (slice_bf16_base && reads[j].out_bf16 == slice_bf16_base)
                    sr[j].out_bf16 = sn <= 4096 ? reads[j].out_bf16 : nullptr;
                else
                    sr[j].out_bf16 = reads[j].out_bf16 + (size_t) r0 * E;
            }
            sr[j].out_mxfp8 = (allow_mx && slice_mxfp8_base && reads[j].out_mxfp8 == slice_mxfp8_base)
                                  ? slice_mxfp8_base
                                  : nullptr;
        }
    };
    if (fp8_ag && bk::tp_sliced_fp8_fits(sync, rows, E)) {
        bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(in_f32, rows, E, sync, st, std::forward<Produce>(produce), in_f32_2);
        between();
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_fp8_rows(sl, s, r0, sn);
            const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
            bk::tp_sliced_slice_fp8(sl, s, sync, st, lc, ls, hc, hs);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, true);
            stream_step_fp8_halves_pf(stream_row_ptr(streams, r0, E), lc, ls, hc, hs, write, retain, max_forget, sr,
                                      n_reads, eps, sn, E, st);
            on_slice(r0, sn);
        }
        bk::tp_sliced_end_fp8(sl, sync, st);
        return true;
    } else if (bk::tp_sliced_bf16_fits(sync, rows, E)) {
        bk::TpSlicedBf16 sl = bk::tp_sliced_begin_bf16(in_f32, rows, E, sync, st, std::forward<Produce>(produce), in_f32_2);
        between();
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_bf16_rows(sl, s, r0, sn);
            const uint16_t *lo = nullptr, *hi = nullptr;
            bk::tp_sliced_slice_bf16(sl, s, sync, st, lo, hi);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, true);
            stream_step_bf16_halves_pf(stream_row_ptr(streams, r0, E), lo, hi, write, retain, max_forget, sr, n_reads,
                                       eps, sn, E, st);
            on_slice(r0, sn);
        }
        bk::tp_sliced_end_bf16(sl, sync, st);
        return true;
    } else {
        auto prod_wrap = [&](int r0, int sn) {
            produce(r0, sn);
            if (in_f32_2) add(in_f32 + (size_t) r0 * E, in_f32_2 + (size_t) r0 * E,
                              const_cast<float*>(in_f32) + (size_t) r0 * E, (int64_t) sn * E, st);
        };
        uint16_t* out16 = reinterpret_cast<uint16_t*>(scratch_xln);
        bk::TpSliced sl = bk::tp_sliced_begin(in_f32, out16, rows, E, sync, st, prod_wrap);
        for (int s = 0; s < sl.slices; ++s) {
            int r0 = 0, sn = 0;
            bk::tp_sliced_rows(sl, s, r0, sn);
            const uint16_t* s16 = bk::tp_sliced_slice(sl, s, sync, st);
            bf16_to_f32_bulk(s16, tmp_f32 + (size_t) r0 * E, (int64_t) sn * E, st);
            PfStreamRead sr[2];
            slice_reads(r0, sn, sr, false);
            stream_step_pf(stream_row_ptr(streams, r0, E), tmp_f32 + (size_t) r0 * E, nullptr, write, retain,
                           max_forget, sr, n_reads, eps, sn, E, st);
        }
        bk::tp_sliced_end(sl, sync, st);
        between();
        return false;
    }
}

// Disjoint staging count per rank if `d0`/`d1` main-layer residents per layer are evicted (bandwidth-balanced).
inline void most_cold_after(const std::vector<int>& c0_l, const std::vector<int>& c1_l, int n_expert,
                            int d0, int d1, double ms0, double ms1, int& m0, int& m1) {
    m0 = m1 = 0;
    for (size_t l = 0; l < c0_l.size(); ++l) {
        const int a0 = std::max(0, c0_l[l] - d0), a1 = std::max(0, c1_l[l] - d1);
        int k0 = 0, k1 = 0;
        tp_cold_split(a0, a1, n_expert, ms0, ms1, k0, k1);
        m0 = std::max(m0, k0);
        m1 = std::max(m1, k1);
    }
}

// Predict the post-lend staging growth (128 MiB segments after idle MTP cache) so lend() finishes in one round.
inline void predict_lend_needs(const std::vector<int>& c0_l, const std::vector<int>& c1_l, int n_expert, uint64_t slot,
                               uint64_t own_b, uint64_t n0, uint64_t n1, uint64_t av0, uint64_t av1,
                               uint64_t mm0, uint64_t mm1, double ms0, double ms1, uint64_t& e0, uint64_t& e1) {
    const uint64_t av[2] = {av0, av1}, mm[2] = {mm0, mm1}, nl = (uint64_t) c0_l.size();
    constexpr uint64_t kSeg = 128ull << 20;
    e0 = n0; e1 = n1;
    for (int it = 0; it < 3 && nl > 0; ++it) {
        int d[2] = {0, 0};
        for (int r = 0; r < 2; ++r) {
            const uint64_t cur = r == 0 ? e0 : e1;
            if (cur <= av[r] || cur - av[r] <= mm[r]) continue;
            const uint64_t lend_b = ((cur - av[r] - mm[r] + kSeg - 1) / kSeg) * kSeg;
            d[r] = (int) ((((lend_b + slot - 1) / slot) + nl - 1) / nl);
        }
        if (d[0] == 0 && d[1] == 0) break;
        int pm0 = 0, pm1 = 0;
        most_cold_after(c0_l, c1_l, n_expert, d[0], d[1], ms0, ms1, pm0, pm1);
        const uint64_t next0 = own_b + 2 * (uint64_t) pm0 * slot, next1 = own_b + 2 * (uint64_t) pm1 * slot;
        if (next0 == e0 && next1 == e1) break;
        e0 = next0; e1 = next1;
    }
}

}  // namespace basalt::models::mistral5::tp_pf
