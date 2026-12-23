// src/models/mistral5/kernels/prefill_tp2_ops.hpp - prefill-only TP=2 stream kernels (fused MXFP8 activation plane
// output matching basalt::prefill::mxfp8::quantize_tokens bit-for-bit, and sequence-parallel residual updates).
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

/// StreamRead extended with optional MXFP8 activation plane output (`[rows][width]` E4M3 codes, then UE8M0 scales at
/// `((rows * width + 15) & ~15)` matching basalt::prefill::mxfp8::quantize_tokens bit-for-bit).
struct PfStreamRead : StreamRead {
    void* out_mxfp8 = nullptr;
};

/// Prefill FP32-stream steps accepting PfStreamRead (fused `out_mxfp8` + hoisted constant mHC gate sigmoids).
void stream_step_pf(float* streams, const float* update, const float* update2, const float* write, const float* retain,
                    float max_forget, const PfStreamRead* reads, int n_reads, float eps, int rows, int width,
                    void* stream);
void stream_step_fp8_halves_pf(float* streams, const uint8_t* lo_codes, const uint8_t* lo_scales,
                               const uint8_t* hi_codes, const uint8_t* hi_scales, const float* write,
                               const float* retain, float max_forget, const PfStreamRead* reads, int n_reads, float eps,
                               int rows, int width, void* stream);
void stream_step_bf16_halves_pf(float* streams, const uint16_t* u_lo, const uint16_t* u_hi, const float* write,
                                const float* retain, float max_forget, const PfStreamRead* reads, int n_reads,
                                float eps, int rows, int width, void* stream);

/// Sequence-parallel step of a rank's own rows (FP32 streams): the update is `update` (+ `update2`), this rank's exact
/// FP32 partial, plus the peer's Q8_0 partial (`peer_codes` [rows][width] INT8, `peer_scales` [rows][width / 32] BF16),
/// so the residual takes one rounding. Without `write` it only reads (update and peer partial unused).
void stream_step_sp_pf(float* streams, const float* update, const float* update2, const uint8_t* peer_codes,
                       const uint8_t* peer_scales, const float* write, const float* retain, float max_forget,
                       const PfStreamRead* reads, int n_reads, float eps, int rows, int width, void* stream);

/// Head slots of a packed SP SDSA indexer row: 4 for up to 4 heads, else 8 (kIdxMaxHeads).
constexpr int sp_idx_pack_slots(int heads) { return heads <= 4 ? 4 : 8; }
/// 16-byte-aligned packed row size for SP SDSA indexer gather (128B idx_k codes + 4B scale + 12B pad + qw[slots] +
/// qf_e4m3[slots][128]: 672 B/row with 4 slots, 1200 with 8; ~3.9x smaller than raw FP32 w.kw + sp_iq and bit-exact to
/// idx_prepare).
constexpr int64_t sp_idx_pack_bytes(int heads) {
    return kIdxDim + 16 + (int64_t) sp_idx_pack_slots(heads) * (4 + kIdxDim);
}

/// Exact worst-case Q8_0 receive-half element count for sequence-parallel TP=2 prompt sync buffers.
/// Covers `max(5/8 * R * E, min(R, ceil_128(ceil(R/2))) * (E + ceil(E/32) * 2) + 4 * 256)` rounded up to 256.
inline int64_t tp_sp_sync_elems(int rows, int E) noexcept {
    const int64_t full = (int64_t) rows * (int64_t) E;
    const int64_t n0_raw = (((int64_t) rows + 1) / 2 + 127) / 128 * 128;
    const int64_t n0 = n0_raw < rows ? n0_raw : rows;
    const int64_t per_row = (int64_t) E + (((int64_t) E + 31) / 32) * 2;
    const int64_t exact_need = n0 * per_row + 4 * 256;
    const int64_t base = full * 5 / 8;
    const int64_t need = exact_need > base ? exact_need : base;
    return (need + 255) & ~(int64_t) 255;
}

/// Runs idx_prepare's LayerNorm + E4M3 quantization on a slice (`heads` <= kIdxMaxHeads) into packed rows of
/// sp_idx_pack_bytes(heads) for P2P gather.
void idx_prepare_pack(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias,
                      float eps, int rows, int heads, float head_scale, uint8_t* packed, void* stream);

/// Unpacks gathered rows of sp_idx_pack_bytes(heads) into the indexer cache `c.idx[pos[r]]`, `qf`, and `qw` (bit-exact
/// to idx_prepare).
void idx_prepare_unpack(const uint8_t* packed, const int32_t* pos, int rows, int heads, const SdsaCache& c,
                        float* qf, float* qw, void* stream);

}  // namespace basalt::models::mistral5
