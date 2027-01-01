// include/basalt/model/loop/kernels.hpp - the looped adapter's device math, shared by every model (see
// basalt/model/loop/schedule.hpp): grouped RMSNorm, the low-rank products, the workspace entry, the cross-pass mixer and
// the gated LoRA delta.
//
// Everything is FP32 with a fixed reduction order.  A product's output is the sum, in order, of 256-wide chunks of its
// inner dimension, each chunk summed in order with fused multiply-adds; every row kernel reduces a row the same way
// whatever the launch holds.  So a row's bits depend on neither the row count of the launch nor the row's place in it:
// a decode window of any width and a prompt chunk of any width give the same bits.  Rows sit in gridDim.x (no
// 65535-row cap) and a row kernel's streams in gridDim.y, no launch takes dynamic shared memory, and every launcher
// returns false with `err` instead of throwing.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

inline constexpr int kLoopChunk = 256;          ///< the inner dimension's chunk of the products' fixed order
inline constexpr int64_t kLoopMaxInner = 65536; ///< the widest inner dimension a product takes

/// One LoRA pair, folded: y[o] += sum_k b[o][k] * sum_j a[k][j] * x[j].  a is [rank, in], b is [out, rank].
struct LoopLora {
    const float* a = nullptr;
    const float* b = nullptr;
    int in = 0, out = 0, rank = 0;
    bool on() const { return a != nullptr; }
};

/// R = anchor + gs (match(GRMS(M), anchor) - anchor) + gm match(b a [GRMS(M); GRMS(anchor)], anchor), where match(v, a)
/// scales each stream of v to the anchor stream's RMS.  A null norm is a weight of 1; with delta_rms_match off the
/// low-rank delta is added as it is.
struct LoopEntry {
    const float* norm_s = nullptr;   ///< [hc_dim] or null
    const float* norm_a = nullptr;   ///< [hc_dim] or null
    const float* a = nullptr;        ///< [rank, 2 hc_dim]
    const float* b = nullptr;        ///< [hc_dim, rank]
    const float* gs = nullptr;       ///< [hc_dim], the host fold's final gate
    const float* gm = nullptr;       ///< [hc_dim]
    int rank = 0;
    bool delta_rms_match = true;
};

/// R = R + dk R + g match(b a GRMS(M), R); the gates are the host fold's final values.
struct LoopMixer {
    const float* norm = nullptr;     ///< [hc_dim] or null
    const float* a = nullptr;        ///< [rank, hc_dim]
    const float* b = nullptr;        ///< [hc_dim, rank]
    const float* g = nullptr;        ///< [hc_dim]
    const float* dk = nullptr;       ///< [hc_dim]
    int rank = 0;
    bool delta_rms_match = true;
};

/// The row drivers' scratch for n rows: ns and na n * hc_dim floats, rms n * hc, tmp n * (the widest rank), part tmp's
/// floats times hc_dim's chunks (a split product's chunk sums, `part_floats` of them).
struct LoopScratch {
    float* ns = nullptr;
    float* na = nullptr;
    float* rms = nullptr;
    float* tmp = nullptr;
    float* part = nullptr;
    size_t part_floats = 0;
};

/// The floats of each LoopScratch buffer for `rows` rows.
struct LoopScratchFloats {
    size_t ns = 0, na = 0, rms = 0, tmp = 0, part = 0;
    size_t total() const { return ns + na + rms + tmp + part; }
};
LoopScratchFloats loop_scratch_floats(int64_t rows, int64_t hc, int64_t n_embd, int max_rank);
/// Carves `rows` rows' scratch out of `base` (loop_scratch_floats(...).total() floats).
LoopScratch loop_scratch_at(float* base, int64_t rows, int64_t hc, int64_t n_embd, int max_rank);

// Rows are hc streams of n_embd floats, contiguous.

/// y[t][o] = (accumulate ? y[t][o] : 0) + sum_k w[o][k] x[t][k] on n rows; x rows `ldx` apart, w rows `ldw`, y rows `ldy`.
/// `part` (or null) holds `part_floats` floats: a product over several chunks sums each chunk on its own there when
/// n * out * chunks fit (a few rows a block per chunk and 8 outputs, more rows a block per chunk when the tiles are few), then
/// adds them in order: the same bits, more of the card busy.
bool loop_gemm(const float* x, int64_t ldx, const float* w, int64_t ldw, float* y, int64_t ldy, int64_t n, int64_t out,
               int64_t in, bool accumulate, float* part, size_t part_floats, void* stream, std::string& err);
/// Per (row, stream) RMSNorm: y = x rsqrt(mean(x^2) + 1e-6) w (w is hc * n_embd, null: 1); rms (n * hc, optional) the root.
bool loop_grms(const float* x, const float* w, float* y, float* rms, int64_t n, int64_t hc, int64_t n_embd, void* stream,
               std::string& err);
/// The workspace entry on n rows: R from the anchor and M.
bool loop_entry_rows(const LoopEntry& e, const float* anchor, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream, std::string& err);
/// The cross-pass mixer on n rows of R, from M.
bool loop_mixer_rows(const LoopMixer& m, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream, std::string& err);
/// y[t] += b . (a . x[t]) on n rows; tmp holds n * rank floats and is the caller's own (one per concurrent stream).
bool loop_lora_rows(const LoopLora& w, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n, float* tmp, void* stream,
                    std::string& err);
/// dst (rows * cols, dense) = src's f16 rows, `lds` apart.
bool loop_f16_rows(const uint16_t* src, int64_t lds, float* dst, int64_t cols, int64_t rows, void* stream, std::string& err);

}  // namespace basalt::kernels
