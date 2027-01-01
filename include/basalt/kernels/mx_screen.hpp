// include/basalt/kernels/mx_screen.hpp - the argmax of an MXFP8 head (block_mxfp8 rows, row r = token r) over one q8_1
// activation, screened by a 2-bit copy of every row (head_proxy.cuh, as q80_screen.hpp screens a Q8_0 head): the
// approximate pass over the copy, the rows near its best scored exactly (native_mxfp8_mmvq_rows: the bits of the head's
// own logits), the exact best is the pick.  A draft head: the pick is the full head's whenever its best row is among the
// rescored ones.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Whether rows of `n_in` values have a screen (the widths the kernels are built for).
bool mx_screen_supported(int n_in) noexcept;
/// The 2-bit copy of `n_rows` rows of `n_in` values, and the scratch a call needs.
size_t mx_screen_bytes(int n_in, int64_t n_rows);
size_t mx_screen_scratch_bytes(int64_t n_rows);
/// Packs the copy (mx_screen_bytes) from the head's rows.
void mx_screen_pack(const void* head_mxfp8, int n_in, int64_t n_rows, void* screen, void* stream);
/// Repacks rows row0 .. row0 + n of a copy of `n_rows` rows (a head's rows rewritten in place). Capturable.
void mx_screen_pack_rows(const void* head_mxfp8, int n_in, int64_t n_rows, int64_t row0, int64_t n, void* screen,
                         void* stream);
/// Maximum support size exported by stochastic mx_screen_top1 (matches px::kMaxCand).
constexpr int kMxScreenQMax = 64;

/// Stochastic draft sampling parameters for mx_screen_top1 (device-readable POD).
/// When temperature <= 0 (or the pointer is null), mx_screen_top1 runs the exact greedy argmax path.
struct MxScreenDraw {
    int32_t top_k = 0;       ///< 0: keep all rescored candidates (up to kMxScreenQMax)
    int32_t min_keep = 1;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int64_t pos = 0;         ///< anchor position; step j draws on Philox(seed, pos + 1 + j, kPhiloxDraft)
    uint64_t seed = 0;
};

/// out_id = the head's argmax over x_q8_1 (n_in values as q8_1 blocks), the lowest row on a tie; `map` (device, may be
/// null): a subset head's rows' tokens, out_id the pick's token.  out_prob / out_logprob, when given: the pick's softmax
/// probability over the head's rows (its log), the copy's approximate terms with the rescored rows' exact ones.
/// When `draw`, `out_q_ids` (`[kMxScreenQMax]`) and `out_q_p` (`[kMxScreenQMax]`) are given and `draw->temperature > 0`,
/// sorts the rescored candidates by exact logit, applies top_k / top_p / min_p / temperature, exports the normalized
/// proposal `(out_q_ids, out_q_p)` (-1 / 0 padded) and writes the drawn token to `out_id`.  Capturable.
void mx_screen_top1(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                    const int32_t* map, void* scratch, int32_t* out_id, float* out_prob, float* out_logprob, void* stream,
                    const MxScreenDraw* draw = nullptr, int step = 0, int32_t* out_q_ids = nullptr,
                    float* out_q_p = nullptr);

/// Per-shard top-1 + log-sum-exp partial for 2-GPU vocab-sharded draft screening (16 bytes).
struct alignas(16) MxScreenPartial {
    int32_t id;      ///< mapped token id of shard's best exact row (or 0 if all rows masked)
    float best_ex;   ///< exact logit of shard's best row (-inf if all rows masked)
    float lse_m;     ///< reference max logit for shard's denominator sum (best_ex, or -inf if empty)
    float lse_sum;   ///< sum_{r in shard} exp(score_r - lse_m) with rescored rows swapped to exact (0 if empty)
};
/// Runs the 2-bit screen + exact rescore on one shard of rows, writing its 16-byte `MxScreenPartial` (device pointer)
/// for cross-rank reduction (`tp_draft_screen_reduce`). Capturable.
void mx_screen_top1_partial(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                            const int32_t* map, void* scratch, MxScreenPartial* out_partial, void* stream);

/// Per-shard top-4 partial for drawn-draft screening: the shard's four best exact rows ((score desc, lower row)
/// order; slot 0 is the top-1 pick) plus the same LSE partial as `MxScreenPartial`. Invalid slots carry
/// `ex = -inf` (id 0). 48 bytes, layout {ids, scores, lse_m, lse_sum, pad}.
struct alignas(16) MxScreenTopkPartial {
    int32_t id[4];    ///< mapped token ids of the shard's top-4 exact rows (0 if invalid)
    float ex[4];      ///< their exact logits (-inf if invalid)
    float lse_m;      ///< reference max logit for the denominator sum (best exact score)
    float lse_sum;    ///< sum_{r in shard} exp(score_r - lse_m) with rescored rows swapped to exact
    float pad[2];
};
/// `mx_screen_top1_partial` writing the top-4 `MxScreenTopkPartial` instead (same scratch). Capturable.
void mx_screen_topk_partial(const void* screen, const void* head_mxfp8, const void* x_q8_1, int n_in, int64_t n_rows,
                            const int32_t* map, void* scratch, MxScreenTopkPartial* out_partial, void* stream);

}  // namespace basalt::kernels
