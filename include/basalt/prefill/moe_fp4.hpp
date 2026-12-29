// include/basalt/prefill/moe_fp4.hpp - the prompt path's NVFP4 experts on the FP4 block-scaled tensor cores.
// Weights stay in the pack's NVFP4 blocks (read in place from each expert's blob); activations are rounded to FP4
// codes with a UE4M3 scale per 16 values and one FP32 scale per token (W4A4).  A layer's input is rounded once per
// token (token planes: the gate/up product reads each row's token); H is laid out per 64-token tile of one expert
// (each expert's rows padded to whole tiles), so a tile's codes and scales are one contiguous, bank-swizzled run.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::fp4 {

constexpr int kTileTokens = 64;
constexpr int kMaxExperts = 16;   // experts per launch

/// Bytes of the activation planes for `rows` rows of `cols` values (multiple of 64: a last half k-tile is padded) split
/// over up to `experts` segments, each padded to whole tiles.
size_t a4_bytes(int64_t rows, int64_t cols, int experts);
/// Floats of the per-token scale array for the same split.
size_t scale_count(int64_t rows, int experts);

/// tile_off[0..n]: the first tile of each of the n segments of `bounds` (n + 1 row bounds on the device) and the
/// total.  One tiny launch.
void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream);

/// out[i] = bounds[i] - bounds[0] for i in 0..n: a run of segments' own row bounds.
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream);

/// Rounds rows to FP4: row i of the segments is row ids[i] of x (or i), `ld` floats per row.  `bounds`/`tile_off` as
/// planned; writes the planes `a4` and the token scales `gs`.  With `two`, each row is two FP4 terms under its one token
/// scale, its rounding and the rounding of what that leaves (about 8 bits); the planes then hold 2 * cols values a row
/// (size them as for 2 * cols, cols rounded up to 128), the k-tiles alternating the two terms of the same 128 columns.
void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two = false);
/// Same as quantize(..., two = true) reading fp16 rows (halves intermediate H traffic between gate/up and down).
void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream);

/// The plan of a layer's experts all at once (n <= 1024, rows grouped by expert, bounds on the device): tile_off as
/// plan() gives it, and blk_off[0..n] the first GEMM block (two tiles, 128 rows) of each expert and the total.
///  With blk_gate (n + 1 entries), also the first gate/up block of each expert in the TMA kernels' wider blocks.
///  With `map` (map_bytes, 16-byte aligned; sm_89, needs blk_gate), also each of those wide blocks' expert and rows.
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate = nullptr,
                 void* map = nullptr);
size_t map_bytes(int64_t rows, int n);
/// Bytes of run_batch's rounded hidden rows a4h over `experts` experts (a4_bytes; sm_89: E4M3 values).
size_t batch_h_bytes(int64_t rows, int ff, int experts);
/// The most GEMM blocks plan_blocks can give for `rows` rows over n experts.
inline int64_t max_blocks(int64_t rows, int n) { return (rows + 2 * kTileTokens - 1) / (2 * kTileTokens) + n; }

/// Bytes of the token planes of `tokens` rows of `cols` values: the codes [tokens][cols / 2] (each 16 values' 8 bytes
/// in order), then the UE4M3 scales [tokens][cols / 16].
size_t token_bytes(int64_t tokens, int64_t cols);
/// Rounds each of `tokens` rows of x (`ld` floats apart) to FP4 once, into the token planes `a4` and the token scales
/// gs[tokens]: the same codes and scales quantize() gives every row that reads that token.
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two = false);
/// quantize_tokens (one term) from FP16 rows (uint16_t bits, `ld` values apart).
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream);

/// n experts' products: expert j's matrix [w_rows, w_cols] of NVFP4 blocks starts at blob[j] + w_off; its rows
/// [bounds[j], bounds[j+1]) of the planes go to dst rows of the same indices (dst + row * ld_dst).  The result is the
/// plain product (no per-expert tail scale).  `max_rows`: the most rows one segment has.
/// `swiglu` (the gate/up product: gate rows, then as many up rows): row i reads token ids[i] of token planes over
/// `tokens` rows (a4, gs from quantize_tokens; no tile_off), and dst gets [w_rows / 2] values per row, the tail-scaled
/// SwiGLU silu(g s_gate) (u s_up) s_down of the blob's 16-byte tail at tail_off, the same bits as the plain product
/// followed by mmq::swiglu.
struct Product {
    const uint8_t* blob[kMaxExperts] = {};
    size_t w_off = 0;
    int64_t w_rows = 0, w_cols = 0;
    int n = 0;
    const void* a4 = nullptr;
    const float* gs = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* tile_off = nullptr;
    float* dst = nullptr;
    uint16_t* dst_f16 = nullptr;   ///< optional fp16 output for FLAT (replaces dst)
    int64_t ld_dst = 0, max_rows = 0;
    bool swiglu = false;
    const int32_t* ids = nullptr;
    int64_t tokens = 0;
    size_t tail_off = 0;
    /// A layer's experts in one launch (any n): expert j's blob at base + j * stride (blob[] unused), its GEMM blocks
    /// from blk_off (plan_blocks; the grid covers `blocks`, max_blocks()); output row r goes to dst row dst_ids[r]
    /// (null: r); the SwiGLU, with a softcap > 0, is mmq::swiglu's softcapped form (both 0: the plain tail-scaled SwiGLU).  Its w_cols may end in a half
/// k-tile (a multiple of 64) when the weight rows are 8-byte aligned or the product is `two` with w_rows a multiple of 256.
    const uint8_t* base = nullptr;
    size_t stride = 0;
    /// In place of base + j * stride: expert j's blob at blobs[j] (device [n], blobs where a tier keeps them).
    const unsigned long long* blobs = nullptr;
    const int32_t* blk_off = nullptr;
    int64_t blocks = 0;
    const int32_t* dst_ids = nullptr;
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    float swiglu_limit = 0.0f;   ///< optional clamped SwiGLU limit (> 0: gate <= limit, up in [-limit, limit], IEEE expf)
    bool two = false;   ///< the activations as two FP4 terms (quantize's `two`: planes of 2 * w_cols values a row)
    /// A layer's gate/up product (base set, swiglu): the tail-scaled GELU gate (tanh form) gelu(g s_gate) (u s_up) s_down
    /// in place of the SwiGLU (no softcaps).
    bool gelu = false;
};
void run(const Product& p, void* stream);
/// The 16-byte scale tail at `tail_off` of each of p's n blobs to dst[4 j .. 4 j + 3] (the tail swiglu reads).
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream);

/// A group of up to kMaxExperts consecutive experts of one layer, as the prompt path runs them: the layer's token
/// planes (already rounded to FP4) and, per run of the group, the gate/up product as the tail-scaled SwiGLU, the FP4
/// rounding of H and the down product.  `h` holds one run's rows only (its row 0 is the run's first row); `dm` is the
/// layer's own output, indexed by absolute row.
struct Group {
    int n = 0;
    const uint8_t* blob[kMaxExperts] = {};
    const int32_t* bounds_host = nullptr;   ///< n + 1 absolute row bounds, on the host
    const int32_t* bounds_dev = nullptr;    ///< the same bounds on the device
    const int32_t* ids = nullptr;           ///< the layer's token of each absolute row
    const void* a4x = nullptr;              ///< the layer's token planes and token scales (quantize_tokens)
    const float* gsx = nullptr;
    int64_t tokens = 0;
    size_t down_off = 0, tail_off = 0;      ///< the down matrix and the 16-byte scale tail inside a blob
    float *h = nullptr, *dm = nullptr;      ///< (h: see group_h_f16)
    void* a4h = nullptr;                    ///< a run's H planes, token scales, tile table and relative bounds
    float* gsh = nullptr;
    int32_t *toh = nullptr, *rel = nullptr; ///< kMaxExperts + 1 entries each
    int n_embd = 0, ff = 0;                 ///< the expert's input and intermediate widths (the caller's)
};
/// Whether run_experts leaves a run's H rows in FP16 (compute capability 8.x) rather than FP32.
bool group_h_f16();
/// Runs consecutive experts [i0, i0 + n) of the group (n >= 1): rows of `bounds_host` rows [i0, i0 + n].
void run_experts(const Group& g, int i0, int n, void* stream);
/// How many experts from i0 form the next run: as many consecutive ones as hold at most `row_cap` rows, and at least
/// one (an expert's rows are never split).
int run_length(const Group& g, int i0, int64_t row_cap);
/// The whole group as runs of at most `row_cap` rows each (H holds a run's rows); returns the number of runs.
int run_group(const Group& g, int64_t row_cap, void* stream);

/// Experts per host-sync-free flat NVFP4 batch (blob pointers travel in kernel params, 1 KB).
constexpr int kMaxBatch = 128;

/// GPU-grouped flat NVFP4 batch of up to kMaxBatch consecutive experts [e0, e0 + n):
/// zero host syncs, zero per-group rebase/plan, packed blk_off grid (zero wasted empty blocks),
/// BF16 intermediate H (full FP32 dynamic range, 2x less H traffic) with single-pass BF16->FP4 quantization.
struct Batch {
    int n = 0;                              ///< experts in this batch (1..kMaxBatch)
    const uint8_t* blob[kMaxBatch] = {};    ///< device blob pointers for experts [e0, e0 + n)
    const int32_t* bounds = nullptr;        ///< device bounds + e0 (n + 1 absolute row offsets)
    const int32_t* tile_off = nullptr;      ///< device tile_off + e0 (n + 1 absolute tile offsets)
    const int32_t* blk_off = nullptr;       ///< device blk_off + e0 (n + 1 absolute block offsets)
    const int32_t* blk_gate = nullptr;      ///< device blk_gate + e0 (plan_blocks' blk_gate; the TMA kernels' gate/up blocks)
    const void* map = nullptr;              ///< plan_blocks' map, the whole layer's (sm_89's FP8 kernels)
    int first = 0;                          ///< e0
    const int32_t* ids = nullptr;           ///< row -> token (for gate/up)
    const void* a4x = nullptr;              ///< layer's token planes (quantize_tokens)
    const float* gsx = nullptr;
    int64_t tokens = 0;                     ///< chunk tokens T
    int64_t total_rows = 0;                 ///< T * K (upper bound for grid sizing)
    size_t down_off = 0, tail_off = 0;
    uint16_t* h_bf16 = nullptr;             ///< [T * K][ff] BF16 intermediate H (absolute rows)
    void* a4h = nullptr;                    ///< H FP4 planes sized for (T * K, ff, E)
    float* gsh = nullptr;                   ///< H token scales sized for (T * K, E)
    float* dm = nullptr;                    ///< [T * K][H] FP32 down output (absolute rows)
    int n_embd = 0, ff = 0;                 ///< the expert's input and intermediate widths (the caller's; ff 512 or 640 for the BF16 H)
    /// Widths the TMA kernels take (tma_fits): the down product leaves BF16 rows in dm16 when set, else FP32 rows
    /// in dm.
    uint16_t* dm16 = nullptr;
};
/// Whether run_batch takes the TMA kernels for these widths.
bool tma_fits(int n_embd, int ff);
/// Whether run_batch is the path the prompt layout picks for experts of these widths; the others run through run_group.
bool batch_supported(int n_embd, int ff);
/// The token planes of run_batch, from FP32 rows x32 or, null, the FP16 rows x16: quantize_tokens' where the batch
/// reads those, E4M3 rows with one scale a token where it runs on the FP8 tensor cores (sm_89, tma_fits).
void quantize_batch_tokens(const float* x32, const uint16_t* x16, int64_t tokens, int cols, int ff, void* a4, float* gs, void* stream);
/// Runs gate/up (SwiGLU -> BF16 H), single-pass BF16->FP4 quantize, and down for the batch on GPU.
void run_batch(const Batch& b, void* stream);
/// TP=2: one layer's batches with the down product's FP4 rows scaled by the full row's amax (both ranks' ff halves),
/// as one card scales them: every batch's gate/up and this rank's amax (in pick order) into buf[rank * rows + j],
/// exchange (a sum across the ranks of 2 rows floats, buf zeroed first), then every batch's quantize and down.
/// `buf` holds 3 rows + 4 floats; rows = the batches' total_rows.
struct TpAmax {
    float* buf = nullptr;
    int rank = 0;
    void (*exchange)(void* user, float* buf, int64_t n, void* stream) = nullptr;
    void* user = nullptr;
    const int32_t* slot = nullptr;   ///< [rows]: pick t * k + j -> its grouped row (each rank groups its own way)
};
void run_batches_tp(const Batch* bs, int nb, const TpAmax& h, void* stream);

/// Loads this file's kernels now (their first launch otherwise loads them, milliseconds, inside the first prompt).
void warm();
}  // namespace basalt::prefill::fp4
