// include/basalt/models/qwen4exp/kernels/kv_shadow.hpp - dual-write FP16 shadow KV (attention sinks + rolling tail).
//
// Keeps an FP16 shadow copy of the first M sink tokens ([0, M)) and the most recent N tokens in a power-of-two ring
// ([M, M + tail_cap)) alongside quantized QSA KV caches (nvfp4, int8, k8v4, k8v5). Values are stored in the exact
// rotation basis of the main pool (WHT-256-rotated for nvfp4/k8v5, V-rotated for k8v4, unrotated for int8), so Q
// rotation and single output inverse-WHT remain unified across mixed shadow and quantized keys.
//
// CUDA-graph capturable: k, v, meta, sink_len, tail_len, tail_mask are immutable across replays; dynamic rewind and
// legacy-snapshot validity live in the 2-int32 device buffer `meta` = {sink_valid_len, tail_valid_from}.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <algorithm>
#include <cstdint>

#ifdef __CUDACC__
#define QSA_SHADOW_HD __host__ __device__
#else
#define QSA_SHADOW_HD
#endif

namespace basalt::kernels {

/// Maximum speculative/batch verify window rows (matches kQsaSegMaxRows / kVerifyMaxT).
inline constexpr int32_t kKvShadowVerifyMargin = 256;

/// Power-of-two ring capacity for a rolling tail window of `tail_len` tokens (0 when tail_len <= 0).
/// Guarantees zero overwrite hazard across any decode or verify window of up to kKvShadowVerifyMargin rows.
inline int32_t kv_shadow_tail_cap(int32_t tail_len) {
    if (tail_len <= 0) return 0;
    const int64_t need = (int64_t) tail_len + kKvShadowVerifyMargin;
    int64_t cap = 1;
    while (cap < need && cap < (1ll << 30)) cap <<= 1;
    return (int32_t) cap;
}

/// Bytes of one FP16 K (or V) row across all KV heads for one cell in one QSA layer.
inline uint64_t kv_shadow_row_bytes(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * (uint64_t) s.head_dim * sizeof(uint16_t);
}

/// Total FP16 shadow bytes (K + V) for one QSA layer at (sink_len, tail_len).
inline uint64_t kv_shadow_layer_bytes(const QsaShapes& s, int32_t sink_len, int32_t tail_len) {
    if (sink_len <= 0 && tail_len <= 0) return 0;
    const int64_t rows = (int64_t) (sink_len > 0 ? sink_len : 0) + (int64_t) kv_shadow_tail_cap(tail_len);
    return (uint64_t) rows * 2ull * kv_shadow_row_bytes(s);
}

struct QsaShadowKv {
    uint16_t* k = nullptr;             ///< [sink_len + tail_cap][n_head_kv][head_dim] FP16
    uint16_t* v = nullptr;             ///< [sink_len + tail_cap][n_head_kv][head_dim] FP16
    const int32_t* meta = nullptr;     ///< device int32[2]: {sink_valid_len, tail_valid_from}; null => {sink_len, 0}
    const uint16_t* chunk_k = nullptr; ///< prefill-only transient [T][n_head_kv][head_dim] FP16 (null on decode/verify)
    const uint16_t* chunk_v = nullptr; ///< prefill-only transient [T][n_head_kv][head_dim] FP16
    int32_t sink_len = 0;              ///< M (--kv-sink)
    int32_t tail_len = 0;              ///< N (--kv-tail)
    int32_t tail_mask = 0;             ///< tail_cap - 1 (0 when tail_len == 0)
    int32_t chunk_pos0 = 0;            ///< prefill chunk starting logical cell when chunk_k != nullptr

    QSA_SHADOW_HD bool enabled() const { return k != nullptr && v != nullptr && (sink_len > 0 || tail_len > 0); }
    QSA_SHADOW_HD int32_t tail_cap() const { return tail_len > 0 ? tail_mask + 1 : 0; }
};

/// Host-side shadow validity tracker per slot/session (synced to device `meta[2]` on reset/rewind/restore).
struct QsaShadowTrack {
    int32_t sink_valid = 0;         ///< live sink length in [0, sink_len]
    int32_t valid_from = 0;         ///< lowest cell whose tail ring entry is valid
    int64_t tail_hi = 0;            ///< highest logical position + 1 written to the ring
    int32_t synced_sink = -1;       ///< last sink_valid synced to device meta[0] (-1 = unsynced)
    int32_t synced_valid_from = -1; ///< last valid_from synced to device meta[1] (-1 = unsynced)
};

inline void kv_shadow_track_reset(QsaShadowTrack& tr, int32_t sink_len) {
    tr.sink_valid = sink_len > 0 ? sink_len : 0;
    tr.valid_from = 0;
    tr.tail_hi = 0;
}

inline void kv_shadow_track_advance(QsaShadowTrack& tr, int64_t pos_end) {
    if (pos_end > tr.tail_hi) tr.tail_hi = pos_end;
}

inline void kv_shadow_track_rewind(QsaShadowTrack& tr, int64_t pos, int32_t sink_len, int32_t tail_cap) {
    if (pos <= 0) {
        kv_shadow_track_reset(tr, sink_len);
        return;
    }
    if (pos < tr.tail_hi) {
        if (tail_cap > 0) {
            const int64_t ring_floor = std::max<int64_t>(0, tr.tail_hi - (int64_t) tail_cap);
            const int64_t vf = std::max<int64_t>((int64_t) tr.valid_from, ring_floor);
            tr.valid_from = (int32_t) std::min<int64_t>(pos, vf);
        } else {
            tr.valid_from = (int32_t) pos;
        }
        tr.tail_hi = pos;
    }
}

inline void kv_shadow_track_invalidate(QsaShadowTrack& tr, int64_t pos) {
    const int64_t p = std::max<int64_t>(pos, 0);
    tr.sink_valid = 0;
    tr.valid_from = (int32_t) p;
    tr.tail_hi = p;
}

inline void kv_shadow_track_copy(QsaShadowTrack& dst, const QsaShadowTrack& src) {
    dst.sink_valid = src.sink_valid;
    dst.valid_from = src.valid_from;
    dst.tail_hi = src.tail_hi;
    dst.synced_sink = -1;
    dst.synced_valid_from = -1;
}

/// Dual-write T FP32 K/V rows (already in the main pool's rotation basis) for positions [p0, p0 + T) into shadow sink
/// and either `dst_chunk_k/v` (when non-null, leaving the ring untouched for pre-chunk history) or the shadow ring.
void kv_shadow_append_f32(const QsaShadowKv& sh, int64_t p0, int64_t T, const float* k, const float* v,
                          const QsaShapes& s, void* stream, uint16_t* dst_chunk_k = nullptr,
                          uint16_t* dst_chunk_v = nullptr);

/// Same as kv_shadow_append_f32 for BF16 inputs (unrotated INT8 BF16 prefill path).
void kv_shadow_append_bf16(const QsaShadowKv& sh, int64_t p0, int64_t T, const uint16_t* k, const uint16_t* v,
                           const QsaShapes& s, void* stream, uint16_t* dst_chunk_k = nullptr,
                           uint16_t* dst_chunk_v = nullptr);

/// Capturable single-token FP32 shadow append (position read from `step[kStepPos]`) for non-fused decode fallbacks.
void kv_shadow_append_step(const QsaShadowKv& sh, const int32_t* step, const float* kcur, const float* vcur,
                           const QsaShapes& s, void* stream);

/// After prompt attention on chunk [p0, p0 + T), copy the last min(T, tail_cap) rows from `chunk_k/v` into `sh`'s ring.
void kv_shadow_commit(const QsaShadowKv& sh, const uint16_t* chunk_k, const uint16_t* chunk_v, int64_t p0, int64_t T,
                      const QsaShapes& s, void* stream);

}  // namespace basalt::kernels
