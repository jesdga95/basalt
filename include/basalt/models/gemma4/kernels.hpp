// include/basalt/models/gemma4/kernels.hpp - the Gemma 4 kernels: the embedding rows, the attention's per-head norms,
// rotary embedding and cache writes, attention over a sliding window's ring or a full layer's cells (a full layer whose
// keys are its values stores each position once: K = rope(V * k_norm), V the unweighted-normed projection), and the glue
// between the products (the post-sublayer norms and residuals, GELU, the logit softcap).
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory unless a comment says
// otherwise. A row's result never depends on how many rows share its call or where it sits among them. `stream` may be
// null (the call then synchronises).
#pragma once

#include "basalt/model/batch_rows.hpp"
#include "basalt/kernels/window_segs.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::gemma4 {

constexpr int kRows = 16;          ///< rows of a decode window (one conversation's or a batch's): the products' columns
constexpr int kBatchRows = 64;     ///< the widest batch window (a pack with experts keeps kRows without the KV pool or with experts off the card)
/// Rows of the batch windows of `sessions` sessions (model::batch_window_rows): up to kBatchRows when `wide`, else kRows.
constexpr int window_rows(int sessions, bool wide) { return model::batch_window_rows(sessions, kRows, wide ? kBatchRows : kRows); }
constexpr int kMaxHeads = 32;      ///< query heads a layer may have
constexpr int kMaxGroup = 16;      ///< query heads per key/value head

/// One attention layer's shape as the kernels see it.
struct LayerShape {
    int n_head = 0, n_kv = 0, hd = 0;   ///< query heads, key/value heads, head width (256 or 512)
    int rot = 0;                        ///< rotated pairs: dims i and i + hd/2 for i < rot (the rest pass through)
    int window = 0;                     ///< a sliding-window layer's window (a position sees the last `window`); 0: full
    bool one = false;                   ///< keys are the values (k_eq_v): one cache holds V, K is derived from it
};

/// A layer kind's rotary angles as two tables of (cos, sin) float pairs, [256][hd / 2] for the position's low 8 bits and
/// [positions / 256][hd / 2] for the rest: the angle of position p and pair i is (p & ~255) f_i + (p & 255) f_i, so its
/// cos and sin are one product of the two entries (rope_tables).
struct RopeTab {
    const float* lo = nullptr;
    const float* hi = nullptr;
};
/// The tables of `positions` positions for head width hd, base `base`, the first `rot` pairs rotated (f_i =
/// base^(-2i / hd), computed in double; past `rot`, cos 1 and sin 0): host arrays to upload, lo then hi.
void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi);
inline size_t rope_lo_floats(int hd) { return (size_t) 256 * hd; }
inline size_t rope_hi_floats(int hd, int64_t positions) { return (size_t) ((positions + 255) / 256) * hd; }

/// The cache element type: fp16, unit-scale E4M3 (keys are normed, so they fit), or per-16 NVFP4 (E2M1 codes + E4M3 scale).
enum class KvType : int { F16 = 0, F8 = 1, F4 = 2 };
/// Bytes of one head row (`hd` values) in the cache: fp16 is 2 * hd, E4M3 is hd, NVFP4 is hd / 2 code bytes + hd / 16 scale bytes
/// (144 B for hd = 256, 288 B for hd = 512 — both 16-byte aligned).
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr int kv_row_bytes(int hd, KvType t) {
    return t == KvType::F4 ? hd / 2 + hd / 16 : t == KvType::F8 ? hd : hd * 2;
}

/// One conversation's caches of a layer: [cap][n_kv][hd] each, position p in cell p % cap (a window layer's ring; a full
/// layer's cap is its context, so the cell is the position). A layer with `one` keeps only `k` (V; K derived).
struct SegKv {
    void* k = nullptr;
    void* v = nullptr;
    int64_t cap = 0;
    /// Bytes from one cell to the next in `k` and in `v`: a conversation's caches in one range, a position's cells side by
    /// side (core::PooledKv::add_cells). 0: [cap][n_kv][hd] alone.
    int64_t cs = 0, vcs = 0;
};
/// Head `h`'s byte offset in cell `cell` of a cache of n_kv heads of `row_bytes` bytes each, cells `cs` bytes apart
/// (0: end to end).
#if defined(__CUDACC__)
__host__ __device__
#endif
inline int64_t kv_row_off(int64_t cs, int64_t cell, int n_kv, int h, int row_bytes) {
    return cs ? cell * cs + (int64_t) h * row_bytes : (cell * n_kv + h) * row_bytes;
}
/// The caches of the rows of one call: segment i's rows (at.row0[i]..) take c[i]'s; at.n = 0: every row takes c[0].
struct KvSegs {
    basalt::kernels::WindowSegs at;
    SegKv c[basalt::kernels::kWindowSegsMax];
};

/// The attention's preparation: per row and head, the projections normed (q and k by their weights, v unweighted), q and
/// k rotated at the row's position, and k and v written to the row's cache cell.
struct Prep {
    const float* q = nullptr;            ///< projection outputs: row r's heads at q + r * ldq (likewise k, v)
    const float* k = nullptr;
    const float* v = nullptr;            ///< unused with sh.one (V is the key projection, normed without a weight)
    int64_t ldq = 0, ldk = 0, ldv = 0;
    const int32_t* pos = nullptr;        ///< each row's position [rows]
    const float* q_norm = nullptr;       ///< [hd]
    const float* k_norm = nullptr;       ///< [hd]
    RopeTab rope;
    float eps = 1e-6f;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    float* q_out = nullptr;              ///< out: [rows][n_head][hd]
    KvSegs kv;
    bool q_only = false;                 ///< the queries alone (a drafter reading the model's caches)
};
void attn_prep(const Prep& p, int rows, void* stream);

/// Attention of each row over its conversation's cells: a window layer's positions (pos - window, pos], a full layer's
/// [0, pos]; scores q . k unscaled, softmax in fp32. The keys are split in chunks by the row's own key count (so a row's
/// bits do not depend on the other rows), each chunk a block, the chunks merged by a second kernel. `max_keys` bounds
/// every row's key count (the launch's grid; a captured window passes a bound that holds for every replay).
struct Attn {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    const int32_t* pos = nullptr;
    const float* k_norm = nullptr;       ///< sh.one: K = rope(V * k_norm)
    RopeTab rope;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    int64_t max_keys = 0;
    float* scratch = nullptr;            ///< attn_scratch_floats
    float* out = nullptr;                ///< [rows][n_head][hd]
    void* act = nullptr;                 ///< set: the output as the next product's bf16 rows (window_gemm.hpp) in place of out
};
size_t attn_scratch_floats(int rows, int n_head, int hd);
void attn_decode(const Attn& a, int rows, void* stream);

/// A layer whose keys are its values (sh.one): its keys key0..key0+n-1 (at most kv.cap of them) as fp16 rotated keys,
/// K = rope(V * k_norm), into k16 ([key - key0][n_kv][hd]), and with a quantized (E4M3 or NVFP4) cache its values as fp16
/// into v16 (null with an fp16 cache). The prompt attention then reads them as an fp16 cache with stored keys, its tiles straight from memory.
void derive_keys(const SegKv& kv, const float* k_norm, RopeTab rope, const LayerShape& sh, KvType kv_type, int64_t n,
                 void* k16, void* v16, void* stream, int64_t key0 = 0);

/// The prompt attention: `rows` consecutive positions pos0.. of one conversation, each over the keys attn_decode gives it,
/// read from the cache (the rows' own keys written by attn_prep first: a window layer's ring holds the window and the
/// rows), flash style on the fp16 tensor cores (q, k, v and the probabilities rounded to fp16; fp32 products and
/// softmax). A full layer whose keys are its values derives each key tile from its values as it stages it. The key
/// tiles sit on a fixed grid of positions, so a row's result does not depend on the call's other rows. With `span`, the
/// call's rows are one picture's, read together: a window layer's row also sees the later rows of the call (the picture
/// attends to itself both ways); a full layer's row stays causal.
///
/// `planes` (16-byte aligned, none of the call's other buffers) spares every block that derivation when a full layer of
/// 512-wide heads keeps its values alone in an E4M3 cache: as many keys as the planes hold are derived once
/// (derive_keys), every row reads them in place, and the next keys take their room. Between two such passes a row keeps
/// its unnormalized output in `out` and its softmax's state in the planes, so its tiles, their order and its bits are
/// those of the call without planes.
struct AttnPrompt {
    const float* q = nullptr;            ///< [rows][n_head][hd], prepared
    int64_t pos0 = 0;
    bool span = false;
    const float* k_norm = nullptr;       ///< sh.one: K = rope(V * k_norm)
    RopeTab rope;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    SegKv kv;
    float* out = nullptr;                ///< [rows][n_head][hd]
    void* planes = nullptr;              ///< scratch for the derived keys (null: each block derives its own tiles)
    size_t plane_bytes = 0;              ///< its size: key_plane_bytes of the keys a pass is to hold
};
void attn_prompt(const AttnPrompt& a, int rows, void* stream);
/// What a (row, query head) keeps between two passes: its softmax's maximum, then its four partial sums (floats).
constexpr int kPassCarry = 8;
/// The bytes of planes whose passes hold `keys` keys: what the rows keep, then the keys and the values as fp16.
inline size_t key_plane_bytes(const LayerShape& sh, int rows, int64_t keys) {
    return (size_t) rows * sh.n_head * kPassCarry * sizeof(float) + (size_t) keys * sh.n_kv * sh.hd * 2 * sizeof(uint16_t);
}

// ---- glue -------------------------------------------------------------------------------------------------------------

/// out[r] = table[tokens[r]] * scale: BF16 rows of `width` (the table may be mapped host memory).
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float scale, float* out, void* stream);
/// x[r] += rms(y[r]) * w (the post-sublayer norm and the residual).
void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream);
/// out[r][i] = gelu_tanh(g[r][i]) * u[r][i] for i < n, 0 for n <= i < ld (the padding the next product reads).
void gelu_mul(const float* g, const float* u, int rows, int n, int64_t ld_gu, int64_t ld, float* out, void* stream);
/// gelu_mul (ld_gu = ld) and the rounding of its rows for the prompt's down product in one kernel that reads g and u once
/// and writes no fp32 row. The bytes of `act` are those of prefill::fp4_dense::quantize over gelu_mul's rows, the token
/// scales in `gs`; with `gs` null, those of prefill::fp8::quantize. g, u and act are 16-byte aligned, act neither g nor u.
void gelu_quantize(const float* g, const float* u, int rows, int n, int64_t ld, void* act, float* gs, void* stream);
/// Whether the prompt path takes gelu_quantize for rows of `ld` values (`fp4`: into FP4 rows, else FP8): a width that gives
/// each thread of a row's block one to three runs of 16 values. A narrow MLP beside experts keeps the two kernels.
bool gelu_quantize_fits(int64_t ld, bool fp4);
/// gelu_mul into the next product's bf16 rows (window_gemm.hpp) [rows][ld].
void gelu_pack(const float* g, const float* u, int rows, int n, int64_t ld_gu, int64_t ld, void* act, void* stream);
/// The experts' inputs: xr[r] = rms(x[r]) (unweighted: the router's), xq the q8_1 blocks (36 bytes, 32 values each) of
/// rms(x[r]) * w (width a multiple of 32).
void moe_inputs(const float* x, const float* w, float eps, int rows, int width, float* xr, void* xq, void* stream);
/// The feed-forward's end: mlp = rms(mlp_out) * n1 when the layer has experts (then + rms(sum_s w[r][s] e[r * k + s]) * n2,
/// in slot order), or mlp_out alone; x = (x + rms(mlp) * n_post) * scalar[0]. With `next_w`, then the next step's input
/// rms(x) * next_w: as bf16 rows of window_gemm.hpp into `act`, or as fp32 rows into `xn`.
struct FfnEnd {
    float* x = nullptr;
    const float* mlp = nullptr;
    const float* experts = nullptr;      ///< [rows * k][width]; null: no experts
    const float* weights = nullptr;      ///< [rows][k]
    int k = 0;
    const float* n1 = nullptr, *n2 = nullptr, *n_post = nullptr;
    const float* scalar = nullptr;       ///< device [1]
    float eps = 1e-6f;
    const float* next_w = nullptr;
    void* act = nullptr;
    float* xn = nullptr;
};
void ffn_end(const FfnEnd& f, int rows, int width, void* stream);

// ---- the per-layer embeddings (E4B's hidden_size_per_layer_input)

/// The inputs of every layer for `rows` rows: ctx [rows][n_layers * width] holds the context projection of the scaled token
/// embedding (a product of `per_layer_model_projection`), and becomes (rms(ctx * proj_scale) * w + table[token] * tok_scale)
/// * 2^-0.5 per layer's `width` values: `table` BF16 rows of n_layers * width (the per-layer token table, mapped host
/// memory), `w` [width]. The layer l's input is at ctx + row * n_layers * width + l * width.
void ple_combine(float* ctx, const uint16_t* table, const int32_t* tokens, const float* w, float proj_scale, float tok_scale,
                 float eps, int rows, int n_layers, int width, void* stream);
/// g[r][i] = gelu_tanh(g[r][i]) * in[r][i] for i < n (g rows `ld_g` apart, in rows `ld_in` apart): a layer's gate times its input.
void ple_gate_mul(float* g, int64_t ld_g, const float* in, int64_t ld_in, int n, int rows, void* stream);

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
/// experts' inputs xr[r] * w of the rows with such a pair to x_m (width floats each, mapped), then the ticket and the ring.
/// rows <= kBatchRows, rows * k <= kMoePairs.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xr, const float* w, int width,
              int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream);
/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`; the
/// card's pairs stay.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
               MoeBell* bell, const uint32_t* seq, void* stream);
/// x = cap * tanh(x / cap), n values.
void softcap(float* x, int64_t n, float cap, void* stream);

}  // namespace basalt::models::gemma4
