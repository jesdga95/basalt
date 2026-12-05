// include/basalt/models/qwen4exp/decode/dflash2.hpp - the DFlash 2 block drafter on the GPU (the pack's `dflash2` section,
// meta.dflash2; tools/convert/dflash2_attach.py).
//
// Its context is the target: for a few target layers (the taps), the next layer's block input (the hyper-connection
// read's mixed rows, before attention), per position, projected (fc over the taps side by side), normed (hidden_norm)
// and, per drafter layer, keyed (k_proj, k_norm, RoPE) and valued (v_proj) into that layer's ring of `window`
// positions.  A draft is one block of `block` rows at the positions pos .. pos + block - 1: the target's embedding of
// the anchor (the token at pos), then of the mask token.  Each sliding-window layer wraps its attention and its SwiGLU
// MLP in a two-tap grouped dynamic convolution along the block's rows (prepare on the normed input, finish on the
// sublayer's output); the attention reads the context and the block's own keys, causal over the block when the drafter
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (a Q8_0 head screens its
// rows through a 2-bit copy and scores the near-best ones exactly, q80_screen_topk; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw logits stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Weights run on the window gemm: the checkpoint's BF16, or rounded once at load (Dflash2Weights); the head is the
// target's own.  One ring set per session (a batch slot or the main sequence).  Every call runs on the stream it is given.
//
// With a draft vocabulary (the pack's mtp/draft_vocab: its base tier) and a Q8_0 head, the head scores only the listed
// tokens' rows and the context rows (Dflash2CtxRows: the tokens the list lacks that the conversations used, each draft's
// anchor and a prompt's latest ones) exactly, read from the target's head through an id map, in place of the 2-bit copy.
// Each scored logit is bitwise the whole head's.  The candidates are the best scored columns (ties by column, not token
// id), normalized over the scored columns.  Relative to an exact whole-head ranking (not the 2-bit screen, itself
// approximate), apart from exact ties the candidate set changes only where a token outside the scored rows would have
// been in it, and the selector's pick can still differ at exact or near ties (the normalizer's rounding).  The target
// verifies every proposal either way.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class NativeHead;

/// The drafter's projections on the device.  Rounding changes the drafts; the target verifies each one, its rows the same
/// at any window width at fixed tokens and placement.  The memory the rounding frees can move the expert tiers and
/// conversation caches, and with them the output.  Nvfp4: q, k, v, o, gate, up and down in NVFP4 planes rounded from their
/// Q8_0 (an fp16 scale per 32 values), fc and the convolutions in Q8 planes of that Q8_0.  The selector stays BF16.
enum class Dflash2Weights { Bf16, Nvfp4 };
/// --dflash2-weights' value (bf16 or nvfp4).
inline Dflash2Weights dflash2_weights_of(const std::string& v) {
    return v == "nvfp4" ? Dflash2Weights::Nvfp4 : Dflash2Weights::Bf16;
}

struct Dflash2Config {
    int layers = 0, block = 0, mask_id = 0, window = 0, n_head = 0, n_kv = 0, head_dim = 0, ff = 0, conv_group = 0;
    int rank = 0, top_k = 0;
    bool causal = false;
    float theta = 0.0f, eps = 1e-6f;
    std::vector<int> targets;   ///< zero-based ids of the target layers it taps (each through the next layer's block input), in the fc's order
    /// meta.dflash2 of a pack, checked against the target's widths; false with `err` when it cannot run.
    static bool from_meta(const Json& meta, const ModelGeometry& g, uint64_t section_bytes, Dflash2Config& out,
                          std::string& err);
};

/// The device bytes `load` allocates past the weights and the rings, buffer by buffer: load sizes its buffers from it and
/// Dflash2Drafter::plan_bytes sums it.  Host arithmetic over the window gemm's workspace counts, which the device's
/// occupancy decides (Dflash2Drafter::scratch).
struct Dflash2Scratch {
    // each of the two lanes: taps, their bf16 rows, the context rows, k and v rows (each `kv`), positions, and the window
    // gemm's workspace (partial sums and tickets, in 4-byte entries)
    uint64_t taps = 0, act = 0, ctx = 0, kv = 0, pos3 = 0, ws_partial = 0, ws_tickets = 0;
    // the draft's block: rows of n_embd (xn, x, bh, tmp each), of the attention (q, qo, ao each), of ff (g, u, h each)
    uint64_t row = 0, attn = 0, ff = 0, pos3_block = 0, dyn = 0, att = 0, selh = 0, hq = 0, lp = 0, act_h = 0;
    uint64_t pairs = 0;     // candidate_path's pair scores
    uint64_t mask_x = 0;    // the mask token's embedding rows
    uint64_t ids = 0;       // tok, picks, ids, conf: 64 entries each
    uint64_t f32 = 0;       // the norms and base kernels as fp32
    uint64_t scales = 0;    // the NVFP4 projections' fp32 multipliers
    uint64_t staging = 0;   // the Q8_0 blocks of the largest projection while the weights round (freed at the end of load)
    static Dflash2Scratch of(const Dflash2Config& c, int64_t n_embd, Dflash2Weights wf, uint64_t ws_partial,
                             uint64_t ws_tickets);
    uint64_t lane() const { return taps + act + ctx + 2 * kv + pos3 + (ws_partial + ws_tickets) * 4; }
    uint64_t block() const { return 4 * row + 3 * attn + 3 * ff + pos3_block + dyn + att + selh + pairs + mask_x + hq + lp + act_h + 4 * ids; }
    uint64_t total() const { return 2 * lane() + block() + f32 + scales + staging; }
};

/// The head's buffers `bind` allocates: a Q8_0 head at a width the screen takes (no draft vocabulary) gets its rows' 2-bit
/// copy and the screen's top-k scratch; any other head the block's logits and their log-prob scratch, over the listed and
/// context columns for a draft vocabulary of `list_bytes`.
struct Dflash2HeadBuffers {
    bool screened = false;
    uint64_t rows = 0;      // the 2-bit copy, or the logits
    uint64_t scratch = 0;   // the top-k scratch, or the log-prob scratch
    static Dflash2HeadBuffers of(int head_type, int64_t n_vocab, int64_t n_embd, int block, uint64_t list_bytes = 0);
    uint64_t total() const { return rows + scratch; }
};

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The head's mode for a draft vocabulary of `list_bytes` (0: none) at width `n_embd`; `q80`: a Q8_0 head (true when
    /// the type is not known yet).  plan_bytes and bind both take it.
    static Dflash2Head head_mode(uint64_t list_bytes, bool q80, int64_t n_embd);
    /// The bytes `load` and `bind` place on the device for `sessions` ring sets: the weights as `wf` stores them, the rings,
    /// `s`, `head`, and kPlanMargin for the driver's rounding of the allocations.
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               Dflash2Weights wf, const Dflash2Scratch& s, const Dflash2HeadBuffers& head);
    static constexpr uint64_t kPlanMargin = 64ull << 20;
    /// Dflash2Scratch with the current device's window gemm workspace for `wf`.
    static Dflash2Scratch scratch(const Dflash2Config& c, int64_t n_embd, Dflash2Weights wf);
    /// Reads the section's weights to the current device (rounded as `wf` says) and allocates `sessions` ring sets;
    /// `vocab`: the draft vocabulary (int32 ids), empty for none.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions,
              Dflash2Weights wf,
              std::string& err);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return loaded_; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads' (a read may run beside other slots' windows).  Row r's tap of target slot k is at
    /// taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err);
    /// A block from `anchor` at `pos` for session `sess`: its drafts land in pinned memory, read by `take` once `s` has run.
    bool draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err);
    /// The last draft's tokens and chances (block - 1 of them, at most max_n); syncs `s`.
    int take(cudaStream_t s, int32_t* ids, float* conf, int max_n);

    /// Whether a commit of `n` rows on `lane` runs beside the draft that follows it: lane 0 with the draft's views in its
    /// buffers (`views`), at most one group of rows, and the rows plus a block after them inside a ring of `cap` cells.
    static constexpr bool forks(int lane, bool views, int n, int block, int64_t cap) {
        return lane == 0 && views && n <= kernels::wgemm::kRows && (int64_t) n + block <= cap;
    }
    /// Whether `b` rows at `bpos` and `n` rows at `cpos` of one session land in different cells of a ring of `cap`.
    static constexpr bool cells_apart(int64_t cpos, int n, int64_t bpos, int b, int64_t cap) {
        return bpos >= cpos + n ? bpos + b - cpos <= cap : cpos >= bpos + b && cpos + n - bpos <= cap;
    }

    double ms_draft = 0;
    int64_t rounds = 0;

private:
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;   // NVFP4: the matrix's FP32 multiplier
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    void gemm(const uint16_t* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s) const;   // BF16 matrices
    /// One call of up to three matrices of format `fmt`: w[i] ([rows[i]][K]) into y[i].
    void gemm(kernels::wgemm::Format fmt, const Mat* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
              int T, const kernels::wgemm::Workspace& ws, cudaStream_t s) const;
    void* dev(size_t bytes, bool& ok);
    void log_held(const Dflash2HeadBuffers& head) const;   // the bytes held against the plan with `head`

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    uint64_t held_ = 0;      // the bytes of allocs_
    uint64_t planned_ = 0;   // plan_bytes without the head's buffers, for load's sessions, weights and workspace
    uint8_t* w_ = nullptr;   // BF16 weights: the section's bytes on the device
    bool loaded_ = false;
    kernels::wgemm::Format big_ = kernels::wgemm::Format::Bf16;    // q, k, v, o, gate, up, down
    kernels::wgemm::Format small_ = kernels::wgemm::Format::Bf16;  // fc and the convolutions
    Mat fc_;
    const uint16_t *sel_h_ = nullptr, *pred_ = nullptr, *succ_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers; lane 0's also hold the draft's, past the rows a forked commit uses
    struct Lane {
        float* taps = nullptr;
        void* act = nullptr;   // bf16 rows for the window gemm, up to kTapRows x (targets * n_embd)
        float *ctx = nullptr, *kb = nullptr, *vb = nullptr;
        int32_t* pos3 = nullptr;
        int32_t* h_pos = nullptr;   // pinned, a ring of kStages * kTapRows rows: the commits between two syncs fit in it
        int64_t at = 0;
        kernels::wgemm::Workspace ws;
    };
    static constexpr int kStages = 4;
    Lane lane_[2];
    cudaStream_t own_ = nullptr;   // lane 1's stream
    // lane 0's commit past its pack runs on cs_, beside the draft that follows it; the draft waits for layer l's rows
    // before its attention reads layer l's ring.  tail_mu_ guards tail_ and c_pending_: a prompt read (lane 1, beside
    // lane 0's caller) launches the rest of a forked commit of its own session and waits for it on its stream.
    cudaStream_t cs_ = nullptr;
    cudaEvent_t c_in_ = nullptr;          // the commit's rows packed on the caller's stream
    std::vector<cudaEvent_t> c_layer_;    // the commit's rows in layer l's rings
    struct Tail { int lane = 0, sess = 0, n = 0; int64_t pos = 0; int next = 0; };
    std::mutex tail_mu_;
    Tail tail_;                           // the forked commit past its fc: norm, then layers next .. on cs_
    bool c_pending_ = false;              // a forked commit no lane 0 stream has waited for
    bool c_stale_ = false;                // one of its layer events was not recorded: no wait on them until cs_ drains
    // false: cs_ had to drain and did not; the commit stays pending and every later call fails the same way
    bool join(cudaStream_t s);            // `s` (lane 0's caller) waits for a forked commit, its layers launched first
    bool join_locked(cudaStream_t s);     // join with tail_mu_ held
    bool await_locked(cudaStream_t s);    // the commit's rest launched and `s` waiting for it, or cs_ drained
    bool settle(int sess, cudaStream_t s);   // `s` (lane 1's) waits for a forked commit of `sess` and for cs_'s past work
    /// Commit `t`'s norm (first) and layers below `upto` on `s`; `record` (a forked commit): each layer's event after it,
    /// false (and c_stale_) when one was not recorded.
    bool commit_tail(Tail& t, int upto, cudaStream_t s, bool record);
    kernels::wgemm::Workspace dws_;       // the draft's window gemm workspace: past a forked commit's part of lane 0's
    void* act_ = nullptr;
    void* act_h_ = nullptr;   // NVFP4: the SwiGLU pair's bf16 rows for down
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *bh_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *ao_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    float* mask_x_ = nullptr;   // the mask token's embedding, rows 1 .. block - 1 of every draft's input
    bool mask_x_set_ = false;   // mask_x_ holds the bound embedding's rows (load and bind clear it)
    float* pairs_ = nullptr;    // candidate_path's pair scores
    void* hq_ = nullptr;
    void *screen_ = nullptr, *screen_scr_ = nullptr;   // the head's 2-bit copy and its scratch (a Q8_0 head)
    int32_t *tok_ = nullptr, *pos3_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    // the draft vocabulary: column c of the head is token map_[c]; the base list, then the context rows
    bool ctx_send(int32_t anchor, cudaStream_t s, std::string& err);
    FileRange vocab_;
    int32_t* map_ = nullptr;
    int64_t n_cols_ = 0, n_base_ = 0;   ///< columns the head scores (n_vocab_ without a list), the listed ones
    Dflash2CtxRows ctx_;                ///< guarded by ctx_mu_ (prompt reads note into it beside the drafts)
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;        ///< pinned, the context rows' upload staging
    cudaEvent_t stage_done_ = nullptr;  ///< recorded after the staging's last copies
    bool stage_pending_ = false;        ///< stage_done_ is recorded and the staging is not yet released
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
};

}  // namespace basalt::core
