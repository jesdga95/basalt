// include/basalt/models/qwen4exp/kernels/loop.hpp - the looped adapter's device tables (see basalt/models/qwen4exp/loop.hpp).
#pragma once

#include <cstdint>

namespace basalt::kernels {

inline constexpr int kLoopLoraMaxRank = 16;    ///< the per-row LoRA kernels hold a row's rank in registers
inline constexpr int kLoopMixMaxRank = 128;    ///< the entry's and the mixers' low rank

/// One LoRA pair, folded: y[o] += sum_k b[o][k] * sum_j a[k][j] * x[j].  a is [rank, in], b is [out, rank].
struct LoopLora {
    const float* a = nullptr;
    const float* b = nullptr;
    int in = 0, out = 0, rank = 0;
    bool on() const { return a != nullptr; }
};

/// The workspace entry of one pass: R = A + gs (GRMS(M; norm_s) rms(A) - A) + gm (b . a . [GRMS(M); GRMS(A)]).
struct LoopEntry {
    const float* norm_s = nullptr;
    const float* norm_a = nullptr;
    const float* a = nullptr;    ///< [rank, 2 hc_dim]
    const float* b = nullptr;    ///< [hc_dim, rank]
    const float* gs = nullptr;   ///< [hc_dim], tanh already applied
    const float* gm = nullptr;   ///< [hc_dim]
    int rank = 0;
};

/// The cross-pass mixer of one (pass, core step): R = R + dk R + g (b . a . GRMS(M; norm)).
struct LoopMixer {
    const float* norm = nullptr;
    const float* a = nullptr;    ///< [rank, hc_dim]
    const float* b = nullptr;    ///< [hc_dim, rank]
    const float* g = nullptr;    ///< [hc_dim]
    const float* dk = nullptr;   ///< [hc_dim]
    int rank = 0;
};

/// The decode drivers' scratch: ns and na n * hc_dim, rms n * hc, tmp n * kLoopMixMaxRank.
struct LoopScratch {
    float* ns = nullptr;
    float* na = nullptr;
    float* rms = nullptr;
    float* tmp = nullptr;
};

// Every launch is a plain one, and one block computes one row's output, in a fixed order: a row's bits do not depend
// on the launch's row count or on the row's place in it.  Rows are hc streams of n_embd floats, contiguous.

/// Per (row, stream) RMSNorm: y = x rsqrt(mean(x^2) + 1e-6) w (w is hc * n_embd); rms (n * hc, optional) the root.
void loop_grms(const float* x, const float* w, float* y, float* rms, int64_t n, int64_t hc, int64_t n_embd, void* stream);
/// tmp[t][r] = x1[t] . a[r][0, k1) + x2[t] . a[r][k1, 2 k1) (x2 optional), rows of x1/x2 `ldx` apart, a's `lda`.
void loop_rows_a(const float* x1, const float* x2, int64_t ldx, int64_t k1, const float* a, int64_t lda, int rank, float* tmp,
                 int64_t n, void* stream);
/// The entry's combine from ns = GRMS(M), the anchor's rms and the low rank (tmp, or a given delta n * hc_dim).
void loop_entry_combine(const LoopEntry& e, const float* anchor, const float* ns, const float* rms_a, const float* tmp,
                        const float* delta, float* R, int64_t n, int64_t hc, int64_t n_embd, void* stream);
/// The mixer's combine, in place on R.
void loop_mixer_combine(const LoopMixer& m, float* R, const float* tmp, const float* delta, int64_t n, int64_t hcd, void* stream);
/// The workspace entry on n rows: R from the anchor and M.
void loop_entry_rows(const LoopEntry& e, const float* anchor, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream);
/// The cross-pass mixer on n rows of R, from M.
void loop_mixer_rows(const LoopMixer& m, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream);
/// y[t] += b . tmp[t] (tmp n * rank).
void loop_lora_b(const LoopLora& w, const float* tmp, float* y, int64_t ldy, int64_t n, void* stream);
/// y[t] += b . (a . x[t]) on n rows; tmp holds n * rank floats and is the caller's own (one per concurrent stream).
void loop_lora_rows(const LoopLora& w, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n, float* tmp, void* stream);
/// dst (rows * cols, dense) = src's f16 rows, `lds` apart.
void loop_f16_rows(const uint16_t* src, int64_t lds, float* dst, int64_t cols, int64_t rows, void* stream);

}  // namespace basalt::kernels
