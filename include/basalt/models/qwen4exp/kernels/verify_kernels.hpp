// include/basalt/models/qwen4exp/kernels/verify_kernels.hpp - kernels for the speculative VERIFY window, where T
// tokens (the last accepted token and T-1 drafts) go through a layer at once.
//
// The GDN recurrence is the one piece of state that cannot simply be overwritten by the next window, so its
// kernels come in two halves:
//
//   * the verify half reads the conv history and the recurrent state, runs all T tokens in order (bitwise the
//     single-token kernels' arithmetic per token) and writes ONLY the per-token outputs - the state is left
//     untouched;
//   * the commit half, launched once acceptance is known, replays the first `n_keep` tokens from the inputs the
//     verify half stored and writes the state.  Rejected tokens therefore never touch the state and there is no
//     snapshot of the 113 MB recurrent state to keep.
//
// Everything that varies per window (token ids, `n_keep`) is read from DEVICE memory so the kernels can be captured.
#pragma once

#include <cstdint>

#include "basalt/model/batch_rows.hpp"
#include "basalt/kernels/gdn_window.hpp"

namespace basalt::kernels {

/// Rows of one batch window (the rows of every slot in it).
inline constexpr int kVerifyMaxT = 256;
/// The routed entries (rows x top-k) one window's device plan takes (resident_plan).
inline constexpr int kResidentPlanEntries = 2048;
/// Rows of one window of a single sequence (a solo window, a batch window's segment, a commit's kept rows): the
/// kernels with per-row registers and the GDN window kernels take this many.
inline constexpr int kVerifySegMaxT = 32;
/// The most sequences (slots) a verifier keeps state for: a batch window holds at most kVerifyMaxT of their rows, so a round of
/// more slots runs several windows (the rows of each are bitwise what they are alone).
inline constexpr int kMaxBatchSlots = 64;
/// Rows a round fills when no device-planned tail is built (every window then plans its experts on the host: past this a
/// slot takes one row).
inline constexpr int kVerifyHostPlanRows = 12;
/// The rows a round packs into one window while its experts are planned on the host (not every expert resident). The host
/// dispatch's tables hold kVerifyMaxT rows (expert_dispatch.cpp's kMaxWindowRows): a window packed for the zero-doorbell
/// graph still runs there when an expert leaves VRAM before it runs.
inline constexpr int kVerifyHostMaxT = 64;
/// Rows of a window the device-planned MoE tail (dec_moe) holds, on one card and on a peer card alike: its planners take one
/// entry a thread of a block, kDmCap of them, at the model's routed experts (8 routed experts: kDmCap / 8), at most this
/// many; a batch window of more rows plans its experts on the host.  A peer's expert groups run in tiles of kDmTileEnt
/// entries, so its window is as wide as CUDA0's.
inline constexpr int kVerifyDmMaxRows = 32;
/// Entries of one expert group the grouped GPU kernels take (s2_expert_grouped.cu): a plan splits an expert that more
/// rows of a window route to into several groups of one blob.
inline constexpr int kGroupMaxEntries = 8;
static_assert(kVerifySegMaxT <= kDecMaxT, "a segment fits the GDN window kernels");
/// The rows a verifier's windows take for `slots` slots: the shared batch-window rows of a slot's window (`spec`,
/// at most kSegMaxT for the segmented kernels), up to kVerifyMaxT (no slots: a solo verifier, `spec` rows); never
/// fewer than `spec` or 2.  A batch's total may sit above kSegMaxT; one slot's window may not.
inline int verify_window_rows(int slots, int spec) {
    // a batch window's total may sit above one segment (the segmented kernels hold kSegMaxT rows a segment); each
    // slot's window is its own (spec) rows, capped at kSegMaxT for the segmented kernels, so the default spec 8
    // batch arena is slots x 8 rows as on main
    const int per_slot = spec < 1 ? 1 : (spec > kSegMaxT ? kSegMaxT : spec);
    const int r = slots > 1 ? basalt::model::batch_window_rows(slots, per_slot, kVerifyMaxT) : 0;
    return r > spec ? (r > 2 ? r : 2) : (spec > 2 ? spec : 2);
}
/// Rows of the widest single-sequence window the verifier submits for `slots` slots and `spec`: a slot run's
/// windows arrive as segments (at most kSegMaxT), a solo or single-slot run the whole width (at most
/// kVerifySegMaxT). The splits sized on one sequence's window - the head by vocabulary, the GDN mixer by key
/// head, the streamed KV's residency - size on this, never the batch window's total.
inline int solo_window_rows(int slots, int spec) {
    const int s = spec < 1 ? 1 : spec;
    return slots > 1 ? (s > kSegMaxT ? kSegMaxT : s) : (s > kVerifySegMaxT ? kVerifySegMaxT : s);
}
static_assert(kVerifyMaxT <= kDecBatchRows, "a batch window fits the batched GDN calls");

/// For token t of T: conv over [history(3) | qkv_0 .. qkv_t] -> SiLU -> L2 norm of the q/k heads -> h[t].
/// `history` is NOT written.  Bitwise `fused_gdn_conv_l2` per token.
void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin = 0);
/// Counters of the commit's dynamic items, two sets used by epoch parity (claim, done, started, pre; one line each),
/// then the newest epoch, the last epoch a finisher finished and the lazy layers' claims.  Zeroed once (then
/// gdn_commit_lazy_none); a set and the lazy claims are reset by the begin kernel of the epoch that uses them.
struct CommitCtl {
    uint32_t w[32 * 11];
};
/// The commit epoch's start: reads the epoch (> 0) from `epoch` (a device alias of mapped memory), resets that epoch's
/// counter set, publishes `started` and writes the epoch to `begun` (a device alias of mapped memory the host polls).
void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream);
/// gdn_commit_layers with its items claimed from the epoch's counter, so another grid can take items too.  Block 0
/// publishes `pre` on entry: the work stream-ordered before this launch (the indexer and PLE commits) is complete.
void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks = 32,
                           int max_n = basalt::kernels::kVerifySegMaxT);
/// The first node of a verify window.  With the newest epoch not yet finished (its begin kernel has run: the host
/// checks `begun` before launching the window) the blocks claim the epoch's remaining items, then wait until all are
/// done and `pre` is published, and the epoch is marked finished; otherwise every block returns.
void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks,
                       int max_n = basalt::kernels::kVerifySegMaxT, const char* site = "gdn_commit_finish");
/// The newest epoch's commit of the layers in `a` (as gdn_commit_layers), its items claimed in order from the epoch's
/// lazy counter: every item of the first `must_layers` not claimed yet, then further ones while *stop != stop_value
/// (device word; null: none).  A launch after the epoch's earlier ones finds their items done.
/// `pf` (or null): what the launch also reads into L2 for the next layer while the layer it runs beside waits for a
/// tier: once *stop holds stop_value with bit 31 (the combine waits for the CPU pool) or bit 30 (for the peers' rows)
/// and while it still does, if the layer has entries off CUDA0 at all (ids against ptab, that layer's CUDA0 blob table).
/// The launch waits a bounded time for the combine to start that wait; past it, it reads nothing ahead.
// record_window fills up to six projections, the FFN read's three 8-bit copies and two router rows; it warns once
// when a layer has more ranges than this
constexpr int kLazyPfRanges = 12;
struct GdnLazyPf {
    const void* p[kLazyPfRanges] = {};   ///< byte ranges (16-byte multiples) in the order they are used; empty ones last
    uint64_t n[kLazyPfRanges] = {};
    const int32_t* ids = nullptr;
    int n_ids = 0, n_expert = 0;
    const unsigned long long* ptab = nullptr;
};
void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop,
                     uint32_t stop_value, void* stream, int blocks, const GdnLazyPf* pf = nullptr,
                     int max_n = basalt::kernels::kVerifySegMaxT);
/// The lazy counter of a new CommitCtl: nothing owed until the first begin kernel.
bool gdn_commit_lazy_none(CommitCtl* ctl);
/// gdn_conv_l2_multi over a segmented window: every row's conv from its own segment's history (hist_off floats past
/// `gdn`: the layer's conv history), all n_rows rows in one launch; bitwise the per-segment calls.
void gdn_conv_l2_seg(const SegRow* rows, size_t hist_off, const float* qkv, const float* conv_w, float* h, int channels,
                     int qk_heads, float eps, int n_rows, void* stream);
/// gdn_step_norm_multi's verify form (state read, not written) over every segment of a window, one launch.
/// state_off: floats from `gdn` to the layer's state.
void gdn_step_norm_seg(const SegRow* rows, size_t state_off, const float* h, int conv_channels, const float* gate,
                       const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                       int n_rows, void* stream, bool silu = false);
/// gdn_commit_layers over every segment of a window: segment s keeps rows[s.row0].n_keep rows of its own state.  The
/// layers' rows (h, qkv, gate, beta) are laid out as in GdnCommitLayers with the window's rows in each; state of
/// layer l at gdn + state_off + l * state_stride.
struct GdnCommitSeg {
    const SegRow* rows = nullptr;
    size_t state_off = 0, state_stride = 0, h_stride = 0, gb_stride = 0;
    const float *h = nullptr, *qkv = nullptr, *gate = nullptr, *beta = nullptr;
    int C = 0, h_k = 0, h_v = 0, n_layers = 0, n_rows = 0;
    int single_in_place = 0;   // a one-row segment's window wrote its state: its commit is the conv history alone
    int conv_only = 0;         // every segment's commit is its conv history alone (the state's rows go to gdn_fold_stash)
};
void gdn_commit_layers_seg(const GdnCommitSeg& a, void* stream, int blocks = 32, int max_n = kVerifySegMaxT);
/// The PLE history of each row's slot as data: `slots[slot]` is that slot's history (`n` floats).  Gather: work row t =
/// the slot's history; scatter: the slot's history = row (row0 + n_keep - 1) of `work` for each segment's first row
/// (n_keep <= 0 leaves it).
void ple_hist_gather(float* work, float* const* slots, const SegRow* rows, int64_t n, int n_rows, void* stream);
void ple_hist_scatter(float* const* slots, const float* work, const SegRow* rows, int64_t n, int n_rows, void* stream);
/// alpha/beta for T columns of x (T, n_embd): gate (T, h_v), beta (T, h_v).  Bitwise `fused_gdn_ab` per column.
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream,
                  int tile_rows = basalt::kernels::kVerifySegMaxT);
/// The recurrence + output norm for T tokens (h = (T, conv_channels) as q|k|v, gate/beta (T, h_v), z/y
/// (T, value_dim)).  With `n_keep == nullptr` the state is read and NOT written (verify); otherwise the first
/// *n_keep tokens are run and the state is written (commit; `y` may be scratch).  Bitwise `fused_gdn_step_norm`.
/// `silu`: the output gate is silu(z) instead of sigmoid(z).
void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin = 0, bool silu = false);
/// Up to kWordCopyMax disjoint device word ranges copied by one launch (the pipelined pair's state snapshot).
constexpr int kWordCopyMax = 32;
struct WordCopy {
    const int32_t* src = nullptr;
    int32_t* dst = nullptr;
    int n = 0;
};
struct WordCopyList {
    WordCopy e[kWordCopyMax];
    int n = 0;
};
void word_copy_list(const WordCopyList& l, void* stream);
/// the GPU's %globaltimer (ns) into buf[i] (a one-thread kernel: the verify window's stage profiler).
void gpu_stamp(unsigned long long* buf, int i, void* stream);

// ---- a layer whose routed experts are all in VRAM needs nothing from the host
/// One group's plan, built on the device when every routed expert of its n*k entries is resident: the host pool's
/// layout (counts | start | dst | tok | pad | ptr | ptr2 | start2, `capx` entries) and order (distinct experts in
/// routing order, their entries ascending), no PCIe groups.  *skip = ring when it did, else 0.
/// Without `skip` (the zero-doorbell graph) an entry whose expert is not in VRAM leaves the plan empty and sets
/// *plan_err (mapped host memory) to 1, so the host sees it instead of a window on a stale plan.
/// `tally` (device, optional): the layer's routed-expert counts [n_expert], one added per entry (the expert map's
/// activity while every expert is resident and the host never sees the routing).
void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err = nullptr,
                   uint32_t* tally = nullptr);
/// wait_flag_ge with the abort word (its wait has an end) that also returns when *skip == value (device memory).
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream);
/// The host's expert plan (counts, blob pointers, rows) into device memory, unless *skip == value (`skip` may be null). Once a
/// bounded wait has given up, zeros: no groups, so nothing follows a pointer the host had not finished writing.
void copy_plan_from_mapped(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                           void* stream);
/// copy_from_mapped, or zeros when *skip == value (n a multiple of 4, 16-byte aligned).
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream);

/// Rows of the S2/S4/S8 embedding for T token ids read from DEVICE memory; out (T, n).  Bitwise `embedding_gather`.
void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream);
/// R[t][c][:] = x[t][:] for the hc streams.
void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// dst[:n] = src[(*index) * stride + :n]  (index read from device memory; a negative index copies nothing).
void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream);

/// Copy *n (device memory) blobs of `blob_bytes` from mapped host memory (src[k], device aliases)
/// into dst + k * blob_bytes with coalesced 16-byte loads - the PCIe share of a layer's missed experts, staged
/// into VRAM before the grouped expert kernel reads them.  Launched for a capacity of `cap` blobs.
void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream);
/// ptr[k] = base + k * blob_bytes for k < *n (the staged copies `fetch_blobs` made).
void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream);

// ---- the MTP draft layer (src/core/mtp/)
/// R[t][c][:] = h[t][c][:] + e[t][:]  (the embedding branch added to every stream).
void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream);
/// Every routed expert is resident (slot = expert id): slot[i] = ids[i], dst[i] = i, *count = n.
void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream);
/// Row 0 of R, inj and mixed <- row *row_dev of each (rows R_stride, inj_stride, mixed_stride floats apart); nothing
/// when that row is 0.  The draft round takes its draft row from the catch-up with it (MTP_REUSE_ROW).
void mtp_take_row(float* R, int64_t R_stride, float* inj, int64_t inj_stride, float* mixed, int64_t mixed_stride,
                  const int32_t* row_dev, void* stream);
/// For draft steps that are conditional (IF) graph nodes (MTP_COND): handle h[0] <- the cumulative rule of
/// draft_cum.hpp for chain step j (hist[0..j) the earlier steps' probabilities, probs[*row] step j's) against the
/// threshold whose float bits are at *th_bits, and h[1..n) <- 0 (n <= 8).
/// False (nothing launched) when the build has no conditional graph nodes.
bool mtp_draft_cond(const unsigned long long* h, int n, const float* probs, const int32_t* row,
                    const int32_t* th_bits, void* stream, const float* hist, int j);
/// The draft round's staging in one launch: each of up to 6 int segments (dst, host-mapped src, count) by a block of its
/// own, and `n_f` floats (a multiple of 4, 16-byte aligned) from `f_src` to `f_dst` by the other blocks; the same copies
/// as copy_i32_from_mapped and copy_from_mapped.
struct MtpStageSeg { int32_t* dst; const int32_t* src; int n; };
void mtp_stage(const MtpStageSeg* segs, int n_segs, float* f_dst, const float* f_src, int64_t n_f, void* stream);
/// The draft chain's step end in one launch: tok_dst[0] = ids[row], out[j] = ids[row] and out_p[j] = probs[row] for
/// row = *row_dev (the residual is not carried), then, with n > 0, mtp_draft_cond's handles for the same row.  False
/// (nothing launched) when n > 0 and the build has no conditional graph nodes.
bool mtp_step_end(const int32_t* ids, const int32_t* row_dev, int32_t* tok_dst, int32_t* out, int j, const float* probs,
                  float* out_p, const unsigned long long* h, int n, const int32_t* th_bits,
                  const float* hist, void* stream);
/// Dense-attention step records for `n` cells: [cell, cell+1, (cell+1)/4, cell+1] from cells[i] (device memory).
void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream);
/// A sliding attention window: for `n` step records (kStepCount ints each, n_kv at [1]) the selection becomes the
/// last `window` cells: ids[q * ids_stride + j] = max(0, n_kv - window) + j and the record's width = the count.
void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream);
/// `n` bytes of mapped host memory into device memory.
void copy_bytes_from_mapped(void* dst, const void* src, size_t n, void* stream);
/// A draft block's `n` ids and chances into mapped host memory, then *seq_src to `done` once they are visible to the host.
void draft_finish_signal(const int32_t* ids_src, const float* conf_src, int32_t* ids_dst, float* conf_dst, int n, uint32_t* done,
                         const uint32_t* seq_src, void* stream);

/// Stage the two selector rows of each new token in the draft vocabulary ring.
void stage_selector(const int32_t* ids, int32_t* old_ids, int32_t* col_of, int base, int first, int n, int rank,
                    const uint16_t* pred_all, const uint16_t* succ_all, uint16_t* pred, uint16_t* succ, void* stream);

/// An accepted final sibling replaces one speculative row before the normal prefix commit.
/// GDN and the indexer keep replay inputs. K/V, the head, history and draft taps hold outputs.
struct ForkRows {
    float *qkv, *h, *gate, *beta, *index, *history;
    uint16_t* taps;
    float *mixed, *logits;
    int dim, vocab;
    int channels, heads, index_dim, history_dim, tap_dim;
    int layers, qsa, mt, first, from, to, page, kv_heads, width, nvfp4_row_bytes;
    struct Pools {
        int8_t *k, *v;
        uint16_t *ks, *vs;
        uint8_t *k4, *v4;
        const int32_t* table;
    } pool[16];
};
void compact_fork(ForkRows rows, void* stream);

}  // namespace basalt::kernels
