// src/models/mistral5/prompt_tp2_kv.hpp - host-VMM KV staging helpers for Mistral 5 TP=2 prefill.
// Both ranks already hold identical (Q, K, V) rows in VRAM, so when p.kv_stage fits [0, pos_end), both write the new
// chunk [p0, pos_end) directly into their own VRAM kv_stage (invalidating tail_tags) with zero tp_barrier and zero
// [p0, pos_end) host-VMM round-trip. Rank 0 asynchronously writes [p0, pos_end) back D2H to host-VMM sc.kv on kv_copy,
// while any prior prefix [kv_pass_staged, p0) is copied H2D on kv_copy before sdsa_attend_rows reads it.
#pragma once

#include "models/mistral5/prompt_tp2_helpers.hpp"

#include <algorithm>

namespace basalt::models::mistral5::tp_pf {

inline bool ensure_tp_kv_sync(TpRankPf& p) {
    if (!p.kv_copy && cudaStreamCreateWithFlags(&p.kv_copy, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!p.kv_src_ready && cudaEventCreateWithFlags(&p.kv_src_ready, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!p.kv_copied && cudaEventCreateWithFlags(&p.kv_copied, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!p.kv_d2h_done && cudaEventCreateWithFlags(&p.kv_d2h_done, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

inline void stage_tp_kv_drain(TpRankPf& p, cudaStream_t st) {
    if (!p.kv_d2h_pending) return;
    (void) cudaStreamWaitEvent(st, p.kv_d2h_done, 0);
    p.kv_d2h_pending = false;
}

inline uint8_t* ensure_tp_kv_stage_buf(TpRankPf& p, int64_t chunk_rows, int64_t pass_rows, size_t row_bytes,
                                       cudaStream_t st) {
    if (!p.kv_stage_en || chunk_rows <= 0 || row_bytes == 0 || !ensure_tp_kv_sync(p)) return nullptr;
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
                p.kv_d2h_pending = false;
                if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return nullptr;
                }
            }
            const size_t alloc_bytes = (free_b > keep && want_bytes <= free_b - keep) ? want_bytes : min_bytes;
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
    return p.kv_stage;
}

// Fast path: writes [p0, pos_end) directly into VRAM kv_stage on both ranks (zero tp_barrier, zero host round-trip for
// new rows). Call BEFORE kv_store so any previous layer's D2H drains before kv_stage is overwritten and any prior
// prefix [from, p0) H2D begins immediately in parallel with kv_store + indexer scoring.
inline bool stage_tp_kv_store_and_sync(TpRankPf& p, int layer, int rank, const float* k, const float* v, int64_t ld,
                                       const int32_t* pos, int nr, int64_t pos_end, int64_t pass_pos_end,
                                       const SdsaCache& sc, const bk::TpSync& sync, SdsaCache& att_sc,
                                       cudaStream_t st) {
    att_sc = sc;
    p.kv_copy_pending = false;
    const size_t rb = kv_row_bytes(sc.fmt);
    const int64_t p0 = pos_end - nr;
    uint8_t* stg = (p.kv_stage_en && pos_end > 0) ? ensure_tp_kv_stage_buf(p, pos_end, pass_pos_end, rb, st) : nullptr;
    if (stg && sc.kv && p0 >= 0 && nr > 0 && (size_t) pos_end * rb <= p.kv_stage_cap) {
        if (layer < 0 || layer != p.kv_pass_layer || sc.kv != p.kv_pass_src || p0 < p.kv_pass_staged) {
            stage_tp_kv_drain(p, st);
            p.kv_pass_staged = 0;
        }
        const int64_t from = std::min(p.kv_pass_staged, p0);
        bool h2d_ok = true;
        if (p0 > from) {
            const size_t off = (size_t) from * rb;
            const size_t len = (size_t) (p0 - from) * rb;
            // Wait for any previous layer's sdsa_attend_rows on `st` to finish reading `stg` before H2D overwrites it.
            h2d_ok = cudaEventRecord(p.kv_src_ready, st) == cudaSuccess &&
                     cudaStreamWaitEvent(p.kv_copy, p.kv_src_ready, 0) == cudaSuccess &&
                     cudaMemcpyAsync(stg + off, sc.kv + off, len, cudaMemcpyDefault, p.kv_copy) == cudaSuccess &&
                     cudaEventRecord(p.kv_copied, p.kv_copy) == cudaSuccess;
            if (!h2d_ok) {
                (void) cudaGetLastError();
                p.kv_pass_layer = -1;
                p.kv_pass_staged = 0;
            } else {
                p.kv_copy_pending = true;
            }
        }
        if (h2d_ok) {
            SdsaCache store_sc = sc;
            store_sc.kv = stg;
            store_sc.cs = (int64_t) rb;
            kv_store(k, v, ld, pos, nr, store_sc, st, /*write_kv=*/true);
            bool d2h_ok = true;
            if (rank == 0) {
                const size_t off = (size_t) p0 * rb;
                const size_t len = (size_t) nr * rb;
                d2h_ok = cudaEventRecord(p.kv_src_ready, st) == cudaSuccess &&
                         cudaStreamWaitEvent(p.kv_copy, p.kv_src_ready, 0) == cudaSuccess &&
                         cudaMemcpyAsync(sc.kv + off, stg + off, len, cudaMemcpyDefault, p.kv_copy) == cudaSuccess &&
                         cudaEventRecord(p.kv_d2h_done, p.kv_copy) == cudaSuccess;
                if (d2h_ok) {
                    p.kv_d2h_pending = true;
                } else {
                    (void) cudaGetLastError();
                    kv_store(k, v, ld, pos, nr, sc, st, /*write_kv=*/true);
                }
            }
            if (d2h_ok) {
                p.kv_pass_layer = layer;
                p.kv_pass_src = sc.kv;
                p.kv_pass_staged = pos_end;
            } else {
                p.kv_pass_layer = -1;
                p.kv_pass_staged = 0;
            }
            att_sc.kv = stg;
            att_sc.cs = (int64_t) rb;
            att_sc.tail_data = nullptr;
            att_sc.tail_tags = nullptr;
            return true;
        }
    }

    // Fallback when kv_stage is disabled or unavailable: rank 0 writes host-VMM directly and barriers.
    kv_store(k, v, ld, pos, nr, sc, st, !p.kv_stage_en || rank == 0);
    if (p.kv_stage_en) tp_barrier(sync, st);
    return false;
}

}  // namespace basalt::models::mistral5::tp_pf
