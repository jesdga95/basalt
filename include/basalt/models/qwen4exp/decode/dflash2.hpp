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
// is.  Rows 1 .. block - 1, normed (norm), are scored by the target's head: their top candidates (with the pack's int8 head, its
// 16 best rows per column on tensor cores without the logits, head_topk.hpp; the selector's softmax over a row's
// candidates does not change with the row's log-sum-exp, so their raw scores stand for their log probabilities), and the
// selector's rank-`rank` bilinear walk (candidate_path) picks one path through them, each draft with its chance.
//
// Projections run on the window gemm as the pack stores them: BF16 as in the checkpoint, or rounded by the converter (q,
// k, v, o and the MLP's NVFP4 planes, the others Q8_0, read as Q8 planes); drafts only, every draft is verified exactly.
// The head is the target's own.  With the pack's draft vocabulary (its mtp/draft_vocab: the base tier) the head scores
// only the listed tokens' rows and kCtxRows context rows, read from the target's head through an id map: the context
// rows hold the tokens the list lacks that the conversations used (each draft's anchor, a prompt's latest ones), the
// oldest replaced first.  The candidates are the best of those rows, each the value the whole head gives it, so a draft
// changes only where a token outside the scored rows would have been among them.  One ring set per session (a batch slot
// or the main sequence).  Every call runs on the stream it is given.
#pragma once

#include "basalt/kernels/q8_mma.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::core {

class NativeHead;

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

class Dflash2Drafter {
public:
    Dflash2Drafter() = default;
    ~Dflash2Drafter();
    Dflash2Drafter(const Dflash2Drafter&) = delete;
    Dflash2Drafter& operator=(const Dflash2Drafter&) = delete;

    /// The bytes `load` and `bind` place on the device for `sessions` ring sets (weights, rings, scratch, the head's 2-bit
    /// copy for a Q8_0 head of `head_bytes`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes);
    /// Reads the section's weights to the current device and allocates `sessions` ring sets; `vocab`: the draft vocabulary
    /// (int32 ids), empty for none.
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions, std::string& err);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return w_ != nullptr; }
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
    /// Blocks for `count` sessions (count <= kBatchSlots), in passes of pass_slots() sessions: session sess[i]'s block
    /// from anchor[i] at pos[i] takes rows [i * block, +block) of its pass's projections, its own rings in the attention.
    /// Every pass's drafts land in their own part of pinned memory, read by `take_batch` once `s` has run: the host
    /// never waits between passes.
    static constexpr int kBatchSlots = 64;
    /// The slots one pass takes: the projections' activation quantize holds at most kPassRows rows (a block each).
    static constexpr int kPassRows = 320;
    int pass_slots() const { return std::max(1, std::min(kBatchSlots, kPassRows / c_.block)); }
    bool draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s, std::string& err);
    /// Session i's drafts of the last draft_batch (i its index in that call; block - 1 of them, at most max_n); the
    /// first call syncs `s`.
    int take_batch(int i, cudaStream_t s, int32_t* ids, float* conf, int max_n);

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
    /// A projection as the window gemm reads it: BF16 rows, Q8 planes or NVFP4 planes (`scale` its FP32 multiplier).
    struct Mat {
        const uint8_t* w = nullptr;
        const float* scale = nullptr;
        kernels::wgemm::Format fmt = kernels::wgemm::Format::Bf16;
    };
    struct Layer {
        Mat q, k, v, o, gate, up, down, conv_a, conv_f;
        float *attn_norm = nullptr, *post_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *base_a = nullptr, *base_f = nullptr;
    };
    struct Ring { uint16_t *k = nullptr, *v = nullptr; };
    // many rows of a Q8 projection take q8_mma.hpp's tiles, picked from `table`
    void gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act, int T,
              const kernels::wgemm::Workspace& ws, cudaStream_t s,
              kernels::q8mma::Table table = kernels::q8mma::Table::Split) const;
    void* dev(size_t bytes, bool& ok);
    /// One pass of draft_batch: its sessions are slots out0 .. out0 + count - 1 of the call.
    bool draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                    std::string& err);

    Dflash2Config c_;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // the section's bytes on the device
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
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
    void head_logits(const void* x_q8_1, int rows, cudaStream_t s);
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *bh_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *ao_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *h_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
    float* selh_ = nullptr;
    float* mask_x_ = nullptr;   // the mask token's embedding, rows 1 .. block - 1 of every solo draft's input
    bool mask_x_set_ = false;   // mask_x_ holds the bound embedding's rows (load and bind clear it)
    float* pairs_ = nullptr;    // candidate_path's pair scores
    void* hq_ = nullptr;
    void* topk_scr_ = nullptr;   // the int8 head's top-k scratch (head_topk.hpp; a pack with the head_i8 section)
    const int8_t* i8_codes_ = nullptr;
    const float* i8_scales_ = nullptr;
    // the draft vocabulary: position p of the head's list is token map_[p]: the base list, the context rows (a ring), -1 padding
    bool ctx_send(const int32_t* anchors, int n, cudaStream_t s, std::string& err);
    FileRange vocab_;
    int32_t* map_ = nullptr;
    int64_t n_base_ = 0, n_rows_ = 0;   ///< listed tokens, and the positions the head scores (a multiple of 128)
    Dflash2CtxRows ctx_;                ///< guarded by ctx_mu_ (prompt reads note into it beside the drafts)
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;        ///< pinned, the context rows' upload staging
    cudaEvent_t stage_done_ = nullptr;  ///< recorded after the staging's last copies
    bool stage_pending_ = false;        ///< stage_done_ is recorded and the staging is not yet released
    int32_t *tok_ = nullptr, *pos3_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
    int rows_max_ = 0;          // the rows the draft scratch holds (block x batch slots)
    bool batch_synced_ = true;
};

}  // namespace basalt::core
