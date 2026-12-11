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
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"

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

    /// The bytes `load` and `bind` place on the device for `sessions` sessions (weights, session 0's ring set, the scratch
    /// of `sessions` batch slots, the head's 2-bit copy for a Q8_0 head of `head_bytes`); the other sessions' ring sets
    /// come on their first use (`rings_for`).
    static uint64_t plan_bytes(const Dflash2Config& c, const ModelGeometry& g, int sessions, uint64_t section_bytes,
                               uint64_t head_bytes);
    /// Reads the section's weights to the current device and holds `sessions` sessions, session 0's ring set allocated
    /// (the others' on their first use, `rings_for`); `vocab`: the draft vocabulary (int32 ids), empty for none.
    /// `tp_dev >= 0`: enable 2-GPU tensor parallelism for DFlash 2 (splitting attention heads and MLP ff 50/50 with `tp_dev`).
    bool load(const FileRange& section, const FileRange& vocab, const Json& meta, const ModelGeometry& g, int sessions, std::string& err,
              int tp_dev = -1);
    /// One session's ring set, in bytes as it is allocated (one allocation).
    uint64_t ring_set_bytes() const;
    /// Session `sess` holds its ring set.
    bool has_rings(int sess) const { return sess >= 0 && (size_t) sess < rings_.size() && rings_[(size_t) sess][0].k != nullptr; }
    /// Allocates session `sess`'s ring set, zeroed before it returns, unless it holds one; on failure nothing is held. The
    /// caller makes room for it first (the server counts it against the expert cache); commit, commit_window, draft and
    /// draft_batch refuse a session without one.
    bool rings_for(int sess, std::string& err);
    /// The target's head (Q8_0 rows the native MMVQ takes) and its vocabulary.
    bool bind(const NativeHead* head, int64_t n_vocab, std::string& err);
    /// A request's prompt: its latest tokens the list lacks take context rows (with a draft vocabulary).
    void note_prompt(const int32_t* ids, int64_t n);
    bool on() const { return loaded_; }
    int device() const { return device_; }
    bool tp_on() const { return tp_on_; }
    float* tp_taps(int lane) const { return tp_.lane[lane].taps; }
    const Dflash2Config& config() const { return c_; }
    int drafts() const { return c_.block - 1; }

    /// The taps: [kTapRows][targets][n_embd] fp32 on the device, one set a lane: lane 0 the windows' (the serving thread's
    /// drafts), lane 1 the prompt reads' (a read may run beside other slots' windows).  Row r's tap of target slot k is at
    /// taps(lane) + (r * targets + k) * n_embd.
    static constexpr int kTapRows = 2048;
    int tap_rows() const { return lane1_rows_; }
    float* taps(int lane) const { return lane_[lane].taps; }
    int64_t tap_ld() const { return (int64_t) c_.targets.size() * n_embd_; }
    /// The tap slot that reads completed layer `l`, or -1.
    int tap_slot(int64_t l) const;
    /// A layer split whose target layers sit on earlier cards (`remote_mask` bit k set for targets[k]): allocates pinned
    /// host relays for `n_ver_slots` decode chains and `n_prefill_slots` pipelined prompt chunks.  No-op when `remote_mask == 0`.
    bool setup_remote_taps(uint64_t remote_mask, int n_prefill_slots, std::string& err, int n_ver_slots = 1);
    bool has_remote_taps() const { return !remote_cols_.empty(); }
    const std::vector<int>& remote_targets() const { return remote_targets_; }
    int64_t remote_tap_ld() const { return (int64_t) remote_cols_.size() * n_embd_; }
    float* relay_ver(int slot = 0) const {
        return relay_ver_.empty() ? nullptr : relay_ver_[(size_t) (slot % (int) relay_ver_.size())];
    }
    const std::vector<float*>& relay_prefill() const { return relay_prefill_; }

    /// Context: tap rows [row0, row0 + n) of `lane` are positions pos .. pos + n - 1 of session `sess`.  Lane 1 runs on the
    /// drafter's own stream and returns once it has run.  `relay_slot` selects the lane-0 decode chain or lane-1 prefill
    /// relay slot when remote taps are active.
    bool commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err, int relay_slot = 0);
    /// commit(0, sess, 0, n, ...) on the drafter's early stream once `after` has fired (a solo window's taps), and work
    /// queued on `s` from now on waits for it.  The window's rejected rows land at positions the next draft's block
    /// writes before it reads them (pos + kept onwards, fewer than a block), so a window's rows commit before the host
    /// knows how many it keeps.
    bool commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err, int ver_slot = 0,
                      cudaEvent_t tp_after = nullptr);
    /// A batch window's context on lane 0 at once: slot i's tap rows [row0[i], row0[i] + n[i]) are positions pos[i] ..
    /// of session sess[i].  One pass of the projections over the window's rows (each row's result is its own, so the
    /// same as `commit` slot by slot), then each slot's rows into its rings.
    bool commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count, cudaStream_t s,
                       std::string& err, int ver_slot = 0);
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
    void clear_draft_graphs();
    void commit_rank(int rank, int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, int relay_slot);
    void record_draft_body_rank(int rank, int sess, int64_t pos, bool use_pos_dev, bool use_pdl, cudaStream_t s);
    bool ensure_draft_graph(int sess, cudaStream_t s);

    Dflash2Config c_;
    bool loaded_ = false;
    bool tp_on_ = false;
    int device_ = 0;
    int n_head_local_ = 0, n_kv_local_ = 0, ff_local_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0, cap_ = 0;
    std::vector<int> remote_cols_;      ///< target slot indices k whose producer layer runs on another device
    std::vector<int> remote_targets_;   ///< target layer ids for remote_cols_, in order
    std::vector<float*> relay_ver_;     ///< pinned host relays for remote lane-0 (decode) taps
    std::vector<float*> relay_prefill_; ///< pinned host relays for remote lane-1 (pipelined prefill) taps
    void copy_remote_taps(int lane, int row0, int n, int relay_slot, cudaStream_t s) const;
    std::vector<void*> allocs_;
    uint8_t* w_ = nullptr;   // the section's bytes on the device
    Mat fc_, sel_h_;
    const uint16_t *pred_ = nullptr, *succ_ = nullptr;
    float *hidden_norm_ = nullptr, *norm_ = nullptr;
    std::vector<Layer> L_;
    std::vector<std::vector<Ring>> rings_;   // [session][layer]
    const NativeHead* head_ = nullptr;
    // scratch: a lane's taps and commit buffers, lane 0's also the draft's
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
    int kv_layers(int T, int max_rows) const;
    void kv_project(Lane& ln, const std::vector<Layer>& layers, int T, int l0, int l1, cudaStream_t s) const;
    cudaStream_t own_ = nullptr;   // lane 1's stream
    cudaStream_t early_ = nullptr;   // commit_after's
    cudaEvent_t early_done_ = nullptr;
    void* act_ = nullptr;
    void head_logits(const void* x_q8_1, int rows, cudaStream_t s);
    float *xn_ = nullptr, *kb_ = nullptr, *vb_ = nullptr;
    float *x_ = nullptr, *dyn_ = nullptr, *q_ = nullptr, *qo_ = nullptr, *tmp_ = nullptr;
    float *g_ = nullptr, *u_ = nullptr, *att_scr_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *lp_scr_ = nullptr;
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
    int64_t n_base_ = 0, n_base0_ = 0, n_rows_ = 0;   ///< listed tokens, rank-0 listed tokens, and scored rows (multiple of 128)
    float* tp_r1_lp_ = nullptr;         ///< Rank 0 destination for Rank 1's head_topk P2P push
    Dflash2CtxRows ctx_;                ///< guarded by ctx_mu_ (prompt reads note into it beside the drafts)
    std::mutex ctx_mu_;
    int32_t* h_stage_ = nullptr;        ///< pinned, the context rows' upload staging
    cudaEvent_t stage_done_ = nullptr;  ///< recorded after the staging's last copies
    bool stage_pending_ = false;        ///< stage_done_ is recorded and the staging is not yet released
    int32_t *tok_ = nullptr, *picks_ = nullptr, *ids_ = nullptr;
    int64_t sel_rows_ = 0;
    float* conf_ = nullptr;
    int32_t *h_meta_ = nullptr, *h_ids_ = nullptr;   // pinned
    float* h_conf_ = nullptr;
    int64_t att_cells_ = 0;
    int rows_max_ = 0;          // the rows the draft scratch holds (block x batch slots)
    int lane0_rows_ = 0;        // rows allocated for decode lane 0 (far smaller than kTapRows)
    int lane1_rows_ = kTapRows; // rows allocated for prefill lane 1 (capped to sliding window)
    bool batch_synced_ = true;
    std::vector<cudaGraphExec_t> draft_graphs_;   // [session], captured solo draft graph (rank 0)
    bool draft_warmed_ = false;                   // one uncaptured draft ran (initializes lazy kernel attrs)
    bool draft_graph_off_ = false;                // set if capture/instantiate fails
    bool draft_graph_pdl_off_ = false;            // retry capture without PDL if PDL instantiation fails

    // Rank 1 state when TP=2 DFlash 2 is active (`tp_on_ == true`)
    struct TpState {
        int dev = -1;
        std::vector<void*> allocs;
        Mat fc;
        float* hidden_norm = nullptr;
        float* norm = nullptr;
        int8_t* head_codes = nullptr;
        float* head_scales = nullptr;
        int32_t* head_ids = nullptr;
        int32_t* head_local_ids = nullptr;
        void* topk_scr = nullptr;
        float* lp = nullptr;
        int64_t n_base1 = 0;
        std::vector<Layer> L;
        std::vector<std::vector<Ring>> rings;
        Lane lane[2];
        cudaStream_t own = nullptr;
        cudaStream_t early = nullptr;
        cudaStream_t draft_s = nullptr;
        cudaEvent_t early_done = nullptr;
        cudaEvent_t draft_done = nullptr;
        void* act = nullptr;
        float *xn = nullptr, *kb = nullptr, *vb = nullptr;
        float *x = nullptr, *dyn = nullptr, *q = nullptr, *qo = nullptr, *tmp = nullptr;
        float *g = nullptr, *u = nullptr, *att_scr = nullptr;
        float* mask_x = nullptr;
        int32_t* tok = nullptr;
        std::vector<cudaGraphExec_t> draft_graphs;
    };
    TpState tp_;
    kernels::TpSync tp_sync_[2];
    bool tp_sync_ready_ = false;
    void* tp_dev(size_t bytes, bool& ok);
};

}  // namespace basalt::core
