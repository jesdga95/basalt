// src/models/deepseek41/dspine2_kernels.hpp - device kernels of the DSpine2 drafter that no shared kernel covers.  All
// calls enqueue on `stream`; rows are fp32 of kDspine2N values unless a comment says otherwise.
#pragma once

#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/dspark_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {

struct RopeTable;

constexpr int kDspine2N = 5120;
constexpr int kDspine2Latent = 512;
constexpr int kDspine2Win = 128;                              ///< target window rows a stage attends
constexpr int kDspine2Ring = kWindowSlots;                    ///< slots of a window's own-latent ring
constexpr int kDspine2Union = 768;                            ///< selected layer-20 rows a stage attends
constexpr int kDspine2Block = 8;                              ///< most slots of a draft block
constexpr int kDspine2Sel = kDspine2Union + kDspine2Block;    ///< key rows of one session beside its window
constexpr int kDspine2Slots = 8;                              ///< most sessions of one pass
constexpr int kDspine2Tok = kDspine2Block + 1;                ///< stride of the token rows: the anchor, then the drafts
constexpr int kDspine2TopK = 1024;                            ///< shortlist of a slot
constexpr int kDspine2CandCap = 1152;                         ///< room for the shortlist and the ties at its threshold
constexpr int kDspine2ScoreCols = 8;                          ///< most columns of one shortlist pass

// ---- commit: the fused row and the window latents of its own ---------------------------------------------------------

/// out[t][i] = rms_norm(aux[t][i]) * w[i] for the four target layers i; aux and out are [n_rows][4][n].
void dspine2_aux_norm(const float* aux, const float* w, int n_rows, float eps, float* out, void* stream);
/// out[t][i] = silu(a[t][i]) * sigmoid(g[t][i] + bias[i]) for rows of `width` values (a multiple of 256).
void dspine2_aux_act(const float* a, const float* g, const float* bias, int n_rows, int width, float* out, void* stream);
/// fused[t] = h[t] + up[t]; the last row also goes to `last` (may be null).
void dspine2_fuse(const float* h, const float* up, int n_rows, float* fused, float* last, void* stream);
/// ring[pos % kDspine2Ring] = bf16(rope(rms_norm(raw) * norm_w * gate)) for the rows at positions pos0 ...
void dspine2_own_rows(const float* raw, const float* norm_w, const float* gate, int64_t pos0, int n_rows, float eps,
                      const RopeTable& rope, uint16_t* ring, void* stream);
/// out[0..512) = idx36, then the first 256 rows of idx32 that are >= 0 and not in idx36, in order; -1 beyond them.
void dspine2_union(const int32_t* idx36, const int32_t* idx32, int32_t* out, void* stream);

// ---- a block's inputs: the keys the target holds, the anchor row, the slots -----------------------------------------

/// Where one session's keys are.
struct Dspine2KeySeg {
    const uint8_t* win[3] = {};      ///< the target's window rings, FP8 rows
    const uint16_t* own = nullptr;   ///< [3][kDspine2Ring][512] bf16
    const uint8_t* glob = nullptr;   ///< the target's layer-20 cache, FP4 rows
    const int32_t* ids = nullptr;    ///< [kDspine2Union] rows of `glob`; null: none
    int64_t start = 0;               ///< first window position
    int64_t limit = 0;               ///< rows of `glob` at or above it are not read
    uint32_t own_mask[4] = {};       ///< bit r: `own` holds position start + r
    int n = 0;                       ///< window rows
    int win_cap = kDspine2Ring;
};
struct Dspine2KeySegs {
    Dspine2KeySeg s[kDspine2Slots];
};
/// Window keys as fp16: win[l * cap_slots * kDspine2Win + s * kDspine2Win + r][512] = target row + own row.
void dspine2_win_keys(const Dspine2KeySegs& segs, int n_slots, int cap_slots, uint16_t* win, void* stream);
/// Layer-20 keys as fp16 at rows s * kDspine2Sel + j of `comp`, and their row ids (or -1) in the first kDspine2Union
/// columns of sel[s * rows_per_slot + t][kDspine2Sel].
void dspine2_glob_keys(const Dspine2KeySegs& segs, int n_slots, int rows_per_slot, uint16_t* comp, int32_t* sel,
                       void* stream);

struct Dspine2SlotMeta {
    int32_t anchor = 0;
    int32_t pos = 0;                 ///< the anchor's position
    int32_t win_n = 0;               ///< window rows before it
    int32_t window = 0;              ///< its row of `prev_store`
    int32_t prev_valid = 0;          ///< prev_store holds the fused row of pos - 1
};
/// The index arrays of `n_slots` blocks of `rows` slots and their two input rows; `meta` and `emb` may be mapped host
/// memory.  sel gets the block's causal columns.
struct Dspine2Inputs {
    int32_t *pos, *win_start, *win_n, *limit, *sel, *tok;   ///< [n_slots * rows] each; sel x kDspine2Sel; tok x kDspine2Tok
    float *raw0, *prev, *valid;                             ///< [n_slots][n], [n_slots][n], [n_slots]
};
void dspine2_inputs(const Dspine2SlotMeta* meta, const float* emb, const float* prev_store, int n_slots, int rows,
                    const Dspine2Inputs& out, void* stream);

/// eh1[s] = [norm(raw0) e1 | norm(prev) h1], eh2[s] = [norm(raw0) e2 | norm(prev) h2 valid]; rms[s] = rms(raw0).
void dspine2_entry_norms(const float* raw0, const float* prev, const float* valid, const float* e1, const float* h1,
                         const float* e2, const float* h2, int n_slots, float eps, float* eh1, float* eh2, float* rms,
                         void* stream);
/// row0[s * rows] = raw0[s] + eh[s] * gate * valid[s], and rms[s] of it.
void dspine2_slot0(const float* raw0, const float* eh, const float* gate, const float* valid, int n_slots, int rows,
                   float* row0, float* rms, void* stream);
/// lat[s][g] = silu(down[s][g]) for the first `groups` of its seven groups of 512.
void dspine2_slot_latents(const float* down, int n_slots, int groups, float* lat, void* stream);
/// Slots t > 0: cur = mask + rms_fused * slot_embed[t - 1] + rms_raw * up[s][t - 1]; every slot's row goes to the four
/// streams of x.
void dspine2_slots(const float* mask, const float* slot_embed, const float* up, const float* rms_fused,
                   const float* rms_raw, int n_slots, int rows, float* cur, float* x, void* stream);
/// The block's own keys: fp8-rounded rope(rms_norm(raw) * norm_w) as fp16 at rows s * kDspine2Sel + kDspine2Union + t.
void dspine2_block_keys(const float* raw, const float* norm_w, const int32_t* pos, int n_slots, int rows, float eps,
                        const RopeTable& rope, uint16_t* comp, void* stream);

// ---- routed experts -------------------------------------------------------------------------------------------------

/// The picks of a pass grouped by expert, as kernels::native_expert_grouped reads them.
struct Dspine2Groups {
    unsigned long long* ptr = nullptr;                                             ///< each group's expert, a device address
    int32_t *start = nullptr, *count = nullptr, *dst = nullptr, *tok = nullptr;    ///< [groups + 1], [1], [pairs], [pairs]
};
/// Groups ids[rows][k] (at most 192 pairs): expert e's blob is at `experts` + e * stride; pair p writes row p.
void dspine2_group(const int32_t* ids, int rows, int k, const void* experts, size_t stride, const Dspine2Groups& out,
                   void* stream);

// ---- shortlist, tail and draw -----------------------------------------------------------------------------------------

size_t dspine2_topk_workspace_bytes();
/// cand[c][0..kDspine2CandCap) = the tokens whose score in y[c][n_vocab] is at least column c's 1,024th largest, in no
/// set order, -1 beyond them.  Ties past the room are left out together.  At most kDspine2ScoreCols columns;
/// `workspace` is zeroed once after its allocation.
void dspine2_topk(const float* y, int n_vocab, int n_cols, int32_t* cand, void* workspace, void* stream);

/// The tail's token rows: x[s] = q8_1(rms_norm(emb[tok[s * kDspine2Tok + step]]) * w), emb bf16 rows in mapped host
/// memory.
void dspine2_tail_embed(const uint16_t* emb, int n_vocab, const int32_t* tok, int step, const float* w, int n_slots,
                        float eps, void* x_q8_1, void* stream);
/// x[s] = q8_1(silu(gh + ge) * (uh + ue)), gh and uh rows s * h_stride + h_row.
void dspine2_tail_act(const float* gh, const float* uh, int h_stride, int h_row, const float* ge, const float* ue,
                      int n_slots, void* x_q8_1, void* stream);
/// m = h + scale * d; out[s] = m * rms(h) / rms(m), h row s * h_stride + h_row.
void dspine2_tail_state(const float* h, int h_stride, int h_row, const float* d, float scale, int n_slots, float* out,
                        void* stream);
/// score[s][i] = head[cand[s * c_stride + c_row][i]] . h[s * h_stride + h_row] in fp32; -inf where cand is -1. The rows
/// of head are BF16, or with q6k Q6_K blocks, decoded as dequantize_q6_K does.
void dspine2_cand_scores(const void* head, bool q6k, const int32_t* cand, int c_stride, int c_row, const float* h, int h_stride,
                         int h_row, int n_slots, float* score, void* stream);
/// Draws slot `step` of each block from its scores (greedy where meta's temperature is not above 0): the token to
/// tok[s * kDspine2Tok + step + 1], the proposal to row s * rows + step of q_ids and q_p, and the probability of the
/// most likely token, known before the draw, to conf.
void dspine2_pick(const float* score, const int32_t* cand, int c_stride, int c_row, const DsparkDrawMeta* meta, int step,
                  int n_slots, int rows, int32_t* tok, int32_t* q_ids, float* q_p, float* conf, void* stream);

/// Loads every kernel above on the current device, so none loads while a card waits.
void dspine2_preload_kernels();
void dspine2_preload_key_kernels();   ///< dspine2_mqa.cu's part of it

}  // namespace basalt::models::deepseek41
