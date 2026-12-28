// include/basalt/models/flint/kernels.hpp - the Flint kernels: the embedding rows, the attention's per-head norms, rotary
// embedding and cache writes, attention with a learned sink per head over a sliding window's ring or a full layer's
// cells, the experts' weighted sum with the residual, and the hand-off of the experts off the card.
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises).
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/model/batch_rows.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::flint {

constexpr int kRows = 16;          ///< rows of a decode window (one conversation's or a batch's): the products' columns
constexpr int kBatchRows = 64;     ///< the widest batch window
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows).
constexpr int window_rows(int sessions) { return model::batch_window_rows(sessions, kRows, kBatchRows); }
constexpr int kHeadDim = 128;      ///< the head width the attention kernels are built for
constexpr int kMaxHeads = 32;      ///< query heads a layer may have
constexpr int kMaxGroup = 16;      ///< query heads per key/value head

/// One attention layer's shape as the kernels see it.
struct LayerShape {
    int n_head = 0, n_kv = 0;
    bool rope = false;                  ///< q and k rotated: dims i and i + kHeadDim / 2 a pair
    int window = 0;                     ///< a sliding-window layer's window (a position sees the last `window`); 0: full
};

/// The rotary angles as two tables of (cos, sin) float pairs, [256][kHeadDim / 2] for the position's low 8 bits and
/// [positions / 256][kHeadDim / 2] for the rest: a position's cos and sin are one product of the two entries.
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
/// The tables of `positions` positions for base `base` (f_i = base^(-2i / kHeadDim), in double): host arrays to upload.
void rope_tables(double base, int64_t positions, float* lo, float* hi);
constexpr size_t kRopeLoFloats = (size_t) 256 * kHeadDim;
inline size_t rope_hi_floats(int64_t positions) { return (size_t) ((positions + 255) / 256) * kHeadDim; }

/// One conversation's fp16 caches of a layer, position p in cell p % cap (a window layer's ring; a full layer's cap is its
/// context, so the cell is the position); `cs` bytes from one cell to the next in both (a conversation's caches lie in one
/// range, a position's cells side by side: core::PooledKv::add_cells).
struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    int64_t cs = 0;
};
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct KvSegs {
    basalt::kernels::WindowSegs at;
    SegKv c[basalt::kernels::kWindowSegsMax];
};

/// The attention's preparation: per row and head, q and k RMS-normed by their weights and (a rope layer) rotated at the
/// row's position, v as it is; k and v written to the row's cache cell.
struct Prep {
    const float* q = nullptr;            ///< projection outputs, heads end to end: [rows][n_head][128], [rows][n_kv][128]
    const float* k = nullptr;
    const float* v = nullptr;
    const int32_t* pos = nullptr;        ///< each row's position [rows]
    const float* q_norm = nullptr;       ///< [128]
    const float* k_norm = nullptr;       ///< [128]
    RopeTab rope;
    float eps = 1e-6f;
    LayerShape sh;
    float* q_out = nullptr;              ///< out: [rows][n_head][128]
    KvSegs kv;
};
void attn_prep(const Prep& p, int rows, void* stream);

/// Attention of each row over its conversation's cells: a window layer's positions (pos - window, pos], a full layer's
/// [0, pos]; scores q . k / sqrt(128), and in the softmax one more key per head whose score is the head's sink and whose
/// value is zero. The keys are split in chunks by the row's own key count, each chunk a block, the chunks merged by a
/// second kernel. `max_keys` bounds every row's key count (the launch's grid; a captured window passes a bound that holds
/// for every replay).
struct Attn {
    const float* q = nullptr;            ///< [rows][n_head][128], prepared
    const int32_t* pos = nullptr;
    const float* sinks = nullptr;        ///< [n_head]
    LayerShape sh;
    KvSegs kv;
    int64_t max_keys = 0;
    float* scratch = nullptr;            ///< attn_scratch_floats
    void* act = nullptr;                 ///< the output as the next product's bf16 rows (window_gemm.hpp) [rows][n_head][128]
};
size_t attn_scratch_floats(int rows, int n_head);
void attn_decode(const Attn& a, int rows, void* stream);

/// The prompt attention: `rows` consecutive positions pos0.. of one conversation, each over the keys attn_decode gives it,
/// read from the cache (the rows' own keys written by attn_prep first: a window layer's ring holds the window and the
/// rows). The key tiles sit on a fixed grid of positions, so a row's result does not depend on the call's other rows.
struct AttnPrompt {
    const float* q = nullptr;            ///< [rows][n_head][128], prepared
    int64_t pos0 = 0;
    const float* sinks = nullptr;        ///< [n_head]
    LayerShape sh;
    SegKv kv;
    float* out = nullptr;                ///< [rows][n_head][128]
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);

// ---- glue -------------------------------------------------------------------------------------------------------------

/// out[r] = table[tokens[r]]: BF16 rows of `width` (the table may be mapped host memory).
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);

// ---- the routed experts on the card (kernels/experts.cu)

/// An expert layer's feed-forward input rms(x) * w: bf16 rows for the shared expert, fp32 rows for the router and the f16
/// rows the experts read (basalt/kernels/expert_rows.hpp).
struct FfnInput {
    const float* x = nullptr;            ///< [rows][width]
    const float* w = nullptr;
    float eps = 1e-6f;
    void* act = nullptr;
    float* xn = nullptr;
    void* xh = nullptr;
};
void ffn_input(const FfnInput& f, int rows, int width, void* stream);
/// Bytes of the experts' inner rows for `pairs` (row, slot) pairs.
constexpr size_t expert_h_bytes(int64_t pairs, int64_t n_ff) { return (size_t) (pairs * n_ff) * 2; }

/// A window's experts over moe_plan's groups: gate/up with the SwiGLU, then down, an entry's row to out[dst[entry]]. NVFP4
/// weights, f16 activations, fp32 sums. An entry's bits do not depend on what else shares the call.
struct ExpertCall {
    kernels::NativeExpertLayout L;
    const unsigned long long* ptr = nullptr;
    const int32_t *start = nullptr, *n_groups = nullptr, *dst = nullptr, *tok = nullptr;
    int pairs = 0;                   ///< rows * k
    int n_expert = 0;
    const void* x = nullptr;         ///< FfnInput::xh
    void* h = nullptr;               ///< expert_h_bytes
    float* out = nullptr;            ///< [pairs][width]
};
void experts(const ExpertCall& e, void* stream);

/// An expert layer's end: x[r] += sum_s w[r][s] e[r * k + s] (slot order), then the next step's input rms(x) * next_w, as
/// bf16 rows of window_gemm.hpp into `act` or as fp32 rows into `xn` (either may be null).
struct MoeEnd {
    float* x = nullptr;
    const float* experts = nullptr;      ///< [rows * k][width]
    const float* weights = nullptr;      ///< [rows][k]
    int k = 0;
    float eps = 1e-6f;
    const float* next_w = nullptr;
    void* act = nullptr;
    float* xn = nullptr;
};
void moe_end(const MoeEnd& m, int rows, int width, void* stream);

// ---- the experts off the card (experts.hpp): the decode window's hand-off to the host through mapped memory

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the host sets `done` to the ticket once the rows of the pairs off the card are in;
/// `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};
constexpr int kMoePairs = 512;   ///< a window's (row, slot) pairs at most (kBatchRows * 8)
/// When a pair's expert is off the card (tab[e] == 0): advances `seq` (device), publishes the choices to ids_m and the
/// experts' inputs x[r] of the rows with such a pair to x_m (width floats each, mapped), then the ticket and the ring.
/// rows <= kBatchRows, rows * k <= kMoePairs.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream);
/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`; the
/// card's pairs stay.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
               MoeBell* bell, const uint32_t* seq, void* stream);

}  // namespace basalt::models::flint
