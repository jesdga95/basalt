// src/models/hy4flash/dfly.hpp - the DFly2 drafter of Hy4-flash: its pack section and weights, what the target leaves for it
// (a tap of each window's last-layer hidden states and index selections), the block pass over the target's own KV, and the
// flags. The forward and its assumptions are below; the inference reference is vLLM's hy_v4 DFly drafter.
//
// A block is the anchor token (the last pick, whose position the target has not run) and `n` mask tokens. The anchor's
// embedding is fused with the target's last-layer hidden state at the row before it (Gated Fusion); five dense MLA layers
// run over the block's rows, each attending the rows its target layer selected for that row (Index Share) in that layer's
// cache (KV Share) and the block's own rows before it; each mask row's output then passes the sequential Hidden-Correction
// with the embedding of the token drafted before it, and the target's output head gives the draft. The drafter keeps no
// cache and no indexer: a rejected block leaves nothing behind. Drafts are greedy; the target's own pick decides every row,
// so a draft only changes the speed.
//
// DFly2.1 uses n rows for n predictions starting at the anchor. The same projection is gated into rows 0, 1 and 2.
// Instead of adding a hidden residual, it scales a rank-128 correction by slot, projects it onto the vocabulary and
// adds it to the target head's logits before argmax. Confidence reads the hidden row concatenated with the scaled vector.
//
// DFly2 forward. A block is the anchor `a` at position `pos` and n (1..5) mask tokens, rows at pos .. pos + n; `s` = pos - 1 is
// the source row, the target row whose output chose `a`; e() is the target's token embedding.
//   1. Gated Fusion, row 0 only: x0 = e(a) + gate * eh_proj(enorm(e(a)) :: hnorm(h_s)), h_s the target's last-layer hidden
//      state at row s after the output norm. Rows 1..n: e(mask).
//   2. Five dense layers, one residual stream (no hyper-connections), pre-norm: y = input_ln(x);
//      x += post_proj_norm(o_proj(attention(y))); x += mlp(post_attention_ln(x)), a plain SwiGLU (no clamp). z = final_norm(x).
//   3. Attention of layer i: the target's absorbed MLA with the drafter's own weights. q = q_b(q_a_ln(q_a(y))), heads of 192
//      nope + 64 rope; latent kv_a_ln(kv_a(y)[:512]), rope part kv_a(y)[512:]; interleaved-pair rope at the target sparse layers'
//      base, position pos + r; kv_b rows per head are 192 key rows then 256 value rows, used absorbed; scale 1/sqrt(256);
//      the sink adds exp(sink) to the softmax denominator; the output is gated by sigmoid(linear_gate(y)), then o_proj.
//      KV Share: the keys and values are target layer kv_layers[i]'s cache rows (packed rows decoded to fp16).
//      Index Share: the rows are the cells target layer idx_layers[i] selected for row s (every position before pos while its
//      indexer keeps them all), the same for every block row; block row r also attends the block's rows 0..r, whose K/V come
//      from the drafter's own kv_a and live in scratch (rounded like the target's rows). Nothing is written into
//      the target's cache.
//   4. Hidden-Correction, in order, draft j = 0..n-1 from row j + 1 and the token before it (a, then draft j - 1):
//      c = hidden_norm(z[j+1]) :: embed_norm(e(prev)), h' = z[j+1] + down(silu(gate(c)) * up(c)).
//   5. Head: the target's output head over h', argmax, screened by a 2-bit copy of the head's rows: the rows near the copy's
//      best are scored exactly as the target scores them (kernels/q80_screen.hpp). Row 0's output is not used; its K/V feed
//      the later rows.
// Assumptions the reference leaves open: the confidence is sigmoid(confidence_head(h')) (vLLM does not load the head; it only
// steers the draft policy's window choice); rope positions are text positions, so after a picture the block turns by the
// text's rotary position; the draft layers read sparse target layers (checked at load); a pack with a context local window
// (dfly_context_local_window) is refused.
#pragma once

#include "basalt/model/adapter.hpp"
#include "basalt/models/hy4flash/kv_row.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::hy4flash {

struct Pack;
class DflyWeights;
class DflyTap;
class DflyRunner;

/// The device bytes the pack's drafter would take (its head screen and converted projections), false when the pack has one
/// that does not parse. A split counts them for the head card before the weights are allocated.
bool dfly_weight_bytes(const Pack& pack, uint64_t& bytes, std::string& err);

/// What a session holds of the drafter: its tap, its runner, and the calls the session forwards. Without a drafter in the
/// pack every call does nothing and `draft_begin` says the model has none.
class DflyHook {
public:
    DflyHook();
    ~DflyHook();
    /// `w` null: no drafter. `ctx` the context in positions.
    /// `dump` (--diag-dump's directory, may be empty): each block's inputs (the source row's hidden state, the cache rows it attends)
    /// are written there for the first few blocks, to compare with a reference.
    /// `row`: the target's sparse cache format.
    bool init(const DflyWeights* w, int sel_cap, int64_t ctx, std::function<bool(int32_t, float*)> embed,
              const std::string& dump, KvRow row, std::string& err);
    void release();
    bool on() const { return runner_ != nullptr; }
    void begin_window(int64_t pos0);
    void invalidate();
    void run(int row0) { row0_ = row0; }   ///< the next run of rows starts at this row of the window (-1: none is kept)
    /// The run's rows `first` .. `first` + n - 1 have the hidden states fin[0..n) (rows of E floats).
    void hidden(int first, int n, const float* fin, void* stream);
    /// Run row `t`'s selection in target layer `layer`: n cells (device), or n < 0 for every position up to the row.
    void selection(int layer, int t, const int32_t* cells, int n, void* stream);
    /// `cache`: the session's per-layer cache rows. A block is made only where the tap holds the row before `pos`. `rope_pos`
    /// as DflyRunner::begin.
    model::Result draft_begin(int32_t anchor, int64_t pos, int n, const std::vector<uint8_t*>& cache, void* stream,
                              int64_t rope_pos = -1);
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, void* stream,
                            const model::ModelSession::DraftNeed& need, bool sampled_chance = false);
    /// Called in the heads with each draft row's token as it is known (DflyRunner::finish's on_row).
    void on_row(std::function<void(int, int32_t)> f) { on_row_ = std::move(f); }

private:
    std::unique_ptr<DflyTap> tap_;
    std::unique_ptr<DflyRunner> runner_;
    const DflyWeights* w_ = nullptr;
    int row0_ = -1, pending_ = 0, dumped_ = 0, dump_n_ = 0;
    int64_t dump_pos_ = -1;
    int32_t dump_anchor_ = 0;
    std::function<bool(int32_t, float*)> embed_;
    std::function<void(int, int32_t)> on_row_;
    std::string dump_;
    int64_t ctx_ = 0;
    KvRow row_ = KvRow::Fp16;
};

/// Prompt lookup defaults to eight rows. Without lookup, default to the pack's whole block
/// (six rows for DFly2, eight for DFly2.1) or zero if there is no drafter.
void dfly_finish_flags(program::CommonOptions& o);

}  // namespace basalt::models::hy4flash
