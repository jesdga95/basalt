// include/basalt/models/qwen4exp/decode/verify.hpp - the speculative VERIFY window.
//
// T tokens at consecutive positions p0 .. p0+T-1 - the last accepted token and T-1 drafts - go through all 48
// layers in ONE captured graph, and the head's argmax is produced for every one of them.  Token t's argmax is
// what plain greedy decode would produce after token t, BIT FOR BIT: every kernel here is either the single-token
// kernel applied per token, or a multi-token kernel whose per-token arithmetic is the single-token kernel's
// (multi-column MMVQ in exact mode, the T-token GDN kernels, the per-token hit activation, the multi-token CPU
// expert rows).  So a draft is accepted exactly when greedy decode would have produced it.
//
// What the window costs is the dense weights read ONCE for T tokens and the union of the T tokens' missed
// experts on the CPU.
//
// STATE.  The window appends K/V and indexer keys for all T positions and leaves the GDN state untouched.
// `commit(n_keep)` then makes the first `n_keep` tokens permanent: the GDN conv history and recurrent state are
// advanced by replaying those tokens from inputs the window stored, the indexer's key tail is restored from a
// snapshot and the accepted keys re-appended (a rejected key can land in a slot the current block still needs),
// and the PLE history is set to its snapshot after token n_keep-1.  K/V cells past the accepted prefix are simply
// overwritten when those positions are processed again, before any query can read them.
//
// Requires the default native decode configuration (native projections, fused GR, fused GDN, fast attention and
// selection, native indexer) and a profile-filled VRAM expert tier with its residency table on the device.
#pragma once

#include <functional>
#include <cstdio>

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/decode/phase_sampler.hpp"
#include "basalt/models/qwen4exp/decode/slot_draws.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/verify_types.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <map>
#include <memory>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu { class ExpertPool; }
namespace basalt::kernels { struct DmMixLayer; struct TpSync; }

namespace basalt::core {
class LoadPlan;

class NativeHead;
class Dflash2Drafter;
class PeerExperts;
struct DecMoe;

class Verifier {
public:
    static constexpr uint64_t kBatchGraphBytes = 28ull << 20;   ///< room budget for one row count's window and commit graphs
    static constexpr int kBatchGraphDense = 32;                 ///< exact batch graphs for R = 1..32
    static constexpr int kBatchGraphMid = 64, kBatchGraphMidStep = 8;   ///< step 8 for R = 33..64 (40..64)
    static constexpr int kBatchGraphStep = 16;                  ///< step 16 for R > 64 (80..max_t)
    static constexpr int batch_graph_bucket(int R, int max_t);
    static constexpr int batch_graph_count(int max_t);
    int batch_graph_rows(int R) const;
    uint64_t batch_graph_charge() const;
    /// Optional callback to free bytes above the VRAM reserve before on-demand graph capture.
    std::function<bool(uint64_t bytes, std::string& err)> graph_room;
    Verifier() = default;
    ~Verifier();
    /// Free graphs and arenas on their owning cards. The verifier cannot run again.
    void give_back();
    Verifier(const Verifier&) = delete;
    Verifier& operator=(const Verifier&) = delete;
    void set_peer(PeerExperts* peer, bool kv_loan_expected = false);
    /// After set_peer and before init, add a peer with its own ring and kernel for the device-planned MoE tail.
    void add_peer(PeerExperts* peer) { xpeers_.push_back(peer); }
    /// Before init, enable CPU expert prefetch for the device-planned tail. Between doorbells, parked workers use
    /// the current FFN input to predict which experts the next layer will need.
    void set_cpu_warm(basalt::kernels::cpu::ExpertPool* pool, ExpertSource* src) { warm_pool_ = pool; warm_src_ = src; }
    /// Stops the warm-up batch if one is live.
    void stop_cpu_warm() { if (warm_pool_ != nullptr) warm_pool_->idle_stop(); }
    /// Opt-in routing changes, each of which changes the output; before init, and only with the device-planned MoE
    /// tail (otherwise init switches them off).  Route tail skip: see `kernels::route_tail_skip` (0 = off).
    void set_route_tail_skip(int rank) { route_tail_skip_ = rank; }
    /// Residency-biased routing: see `kernels::route_prior_top10` (0 = off).
    void set_route_prior(float lambda) { route_prior_ = lambda; }
    /// What the routing changes did since the start, one line each; empty when none applied.
    std::vector<std::string> route_report() const;

    /// The watchdog's view of the window in flight: the layer, the GPU's sequence, the flags.
    void diag(std::FILE* f) const;
    /// the device plan's words while a window is stalled - the ring CUDA0 last published and its tiers, and on the peer
    /// card the ring it was rung for, the ring it finished and whether its kernel still runs.  Empty without the
    /// device plan.
    std::string dm_note() const;

    /// raise every flag the window's spin kernels wait on past any ring (UINT32_MAX), so a window the GPU cannot finish
    /// drains instead of staying resident, then wait up to `timeout_ms` for its streams.  For the paths that give up on
    /// the engine (a timed-out window, the serve watchdog): the window then ran on whatever the flags guarded, so this
    /// verifier refuses every later window.  Returns cudaSuccess on completion, cudaErrorNotReady on timeout or the stream query error.
    cudaError_t release_gpu_waits(int timeout_ms);

    /// `max_t` <= kVerifyMaxT (a batch window's rows; a solo window and a segment hold at most kVerifySegMaxT).  `head` may be null (the canonical head is then run per token).
    bool init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
              const NativeHead* head, int max_t, std::string& err, int max_seg = basalt::kernels::kSegMaxT,
              int max_solo = basalt::kernels::kVerifySegMaxT, Dflash2Drafter* drafter = nullptr, bool solo = false);
    /// Device bytes for one session with max_cells cells, max_t rows and k experts per token. Both startup cache
    /// sizing and --gpu-plan use this estimate from the model geometry, head format and flags.
    static uint64_t arena_bytes(const ModelGeometry& g, const NativeHead::Form* head, int64_t n_vocab, int64_t k,
                                int64_t max_cells, int max_t, bool solo = false);
    /// The bytes of the device arena `init_slots` allocates for `slots` sessions (0: none) under windows of up to `max_t`
    /// rows with `k` routed experts a token, and with `fold` the GDN fold's (fold_rule).
    static uint64_t slots_arena_bytes(const ModelGeometry& g, int64_t k, int slots, int max_t, bool fold);
    /// The GDN fold runs on every batch window of a server with two or more slots on one card, a K/V with batch kernels,
    /// the MTP drafter alone (`mtp_only`), no image input and a width whose batch GDN runs in place.
    static bool fold_rule(const ModelGeometry& g, bool serve, int batch, bool one_card, bool slot_windows, bool mtp_only,
                          bool vision, int spec);
    /// The current card's one-time kernel checks and tables (and the kernel modules they load), which `init` needs: a
    /// start runs it before the expert cache is sized, so the free memory the cache is sized from has them out.
    static void prepare_device();
    /// Whether the local device-planned tail covers every row of a solo NVFP4 window.
    static bool device_window(const ModelGeometry& g, int64_t k, int rows);
    /// The planner must respect this verifier's capacity even when kVerifyMaxT is larger.
    int max_t() const { return max_t_; }
    /// The bytes of the device arena init carved.
    uint64_t arena_held() const { return arena_held_; }
    /// Additional complete series width, captured on first use in a lone slot.
    void enable_series() { allow_series_ = true; }
    /// A single DFlash slot provisions one exact shape, and only on a complete device tail.
    void enable_dflash_series() { if (dm_rows_ == max_t_ && max_t_ > solo_max_t()) series_rows_ = max_t_; }
    void enable_elastic_series(int rows) { elastic_series_ = rows; }
    bool back_series(uint64_t reserve, std::string& err);
    bool release_series(std::string& err);
    const uint16_t* series_taps() const { return elastic_series_ && max_t_ == series_rows_ ? df_taps_ : nullptr; }
    int series_rows() const { return series_rows_; }
    /// Startup widths 1 through solo_max_t size the split vocabulary head. The series graph is separate.
    int solo_max_t() const { return max_t_ < solo_max_t_ ? max_t_ : solo_max_t_; }
    /// Maximum rows planned on the device. The host plans larger windows, or all windows if zero.
    int dm_rows() const { return dm_ != nullptr ? dm_rows_ : 0; }
    bool loan_cpu_misses(int segmented_rows = 0) const;
    bool zero_doorbell() const { return ar_on(); }   // every window plans its experts on the device (no host-planned rows)
    bool batch_rows_held(int R) const;
    /// A slot's QSA K/V is streamed from RAM (batch windows resolve it before they attend).
    bool batch_streamed() const { return batch_stream_; }
    /// The batch window's and its commit's graphs for R rows captured now (a start's warm-up), as its first window would.
    bool capture_batch_rows(int R, std::string& err);
    /// The stream its windows and commits run on.
    cudaStream_t stream() const { return cs_; }

    /// For a full-prefix solo window, the last row may be a sibling of row d.
    /// Only captured graphs with every participating kernel available qualify.
    bool can_fork(int T, int64_t pos) const;
    void keep_fork(int src, int dst);

    /// One window: `tokens[0..T)` at positions pos0.., the pool served per layer; `out[t]` = argmax after token t.
    /// The PLE rows are gathered here from `ss.ple_prev` and the tokens.  Captures the T-token graph on first use.
    bool run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out, std::string& err, int sibling = 0);
    /// Row `t` of the last window's head logits (n_vocab floats) to the host, every one exact. Valid after run().
    bool copy_logits(int t, float* host) const;
    /// Rows t0..t0+n of the last window's head: picks[t]'s log probability and the row's `top` likeliest tokens,
    /// kernels::kLogprobStride floats a row to `host` (basalt/kernels/logprobs.hpp). Valid after run().
    /// `bounded`: a screened head's rows outside its exact list stay at their upper bounds (no exact pass again), so
    /// the log-sum-exp reads a little high: for an estimate, such as the draft rule's confidence of the target.
    bool row_logprobs(int t0, int n, const int32_t* picks, int top, float* host, bool bounded = false);
    int64_t vocab() const { return next_ ? next_->vocab() : n_vocab_; }
    void set_sampling(const basalt::kernels::SamplerParams& sp);
    /// The sampler's buffers for a list longer than its top_k kernels keep (top_k 0, or above 64), on the stream the
    /// head samples on (the last stage's); false with `err` when the memory cannot be had.
    bool reserve_wide_sampler(std::string& err);
    /// A wide list or a logit bias needs every logit: a two-stage head (exact only near the top,
    /// q6k_vhead, or a Q8_0 head's screened window, q80p_vhead) is run again exactly over the window's columns, the
    /// plain kernel's bits.  Other heads, or a window whose head was exact: nothing.
    bool exact_head_rows(std::string& err);
    /// Draws row `t` of the window just run again under optional packed allow bitmask `allow_mask` (`n_words` uint32_t
    /// words; bit 0 bans) and optional per-token `bias` (`n_vocab` floats, overriding the request's logit_bias for this
    /// draw when non-null), keeping penalties, filters and position draw. `pos0` is the window's first position; a
    /// batch window's row ignores it and draws with its own slot's sampling and position. The token is in `token`; the
    /// window's other rows are untouched.
    bool resample_row(int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias, int32_t& token,
                      std::string& err);

    void set_history(const int32_t* history, int history_len);
    /// Off: `run` skips the request's head sampling and `out` is the recorded greedy pick.  For windows whose picks are
    /// discarded - a prompt read through windows commits every token - so they cost no sampler launch or sync and
    /// never read a history staged for another position.
    void set_head_sampling(bool on) { head_sampling_ = on; if (next_) next_->set_head_sampling(on); }
    /// Skip exact head scoring below this row for the next window.
    void set_head_from(int t) { head_from_ = t; if (next_) next_->set_head_from(t); }
    /// On: a sampled window also leaves draft_prob(t), the probability row t's final distribution gives the window's
    /// token t + 1 (t < T - 1), for relaxed acceptance.  The picks are unchanged.  Off by default; set per request.
    void set_draft_probe(bool on) { draft_probe_ = on; if (next_) next_->set_draft_probe(on); }
    /// Valid after a sampled run() with the probe on.
    float draft_prob(int t) const { return next_ ? next_->draft_prob(t) : ((volatile float*) h_qp_)[t]; }
    /// After a sampled run(): row t's kept list at [t * kTopIds, (t + 1) * kTopIds), best first, -1 after it.
    /// nullptr after a window that did not sample.
    static constexpr int kTopIds = 8;
    const int32_t* top_ids() const { return next_ ? next_->top_ids() : (top_valid_ ? h_top_ : nullptr); }

    void set_stage(int64_t layer_begin, int64_t layer_end, const float* handoff_in, float* handoff_out);
    /// The next stage: `run` and `commit` continue into it (its pool calls get `next_user`); sampling settings
    /// and `final_R_all` are the last stage's.
    void set_next(Verifier* next, void* next_user) { next_ = next; next_user_ = next_user; }
    void set_tp_rank0(Verifier* peer, const basalt::kernels::TpSync* sync, int r0, int r1);
    void set_tp_rank1(const basalt::kernels::TpSync* sync, const void* head_w, float* head_logits, int r0, int r1);
    /// Rank 1: where its logits rows land for rank 0, row t at peer_logits[t * ld] (rank 0's head_logits_ + r0 with
    /// ld n_vocab over P2P; mapped host rows with ld r1 over host memory).  Rank 0: `r1_rows`, those host rows (null
    /// over P2P, the rows are already in place).
    void set_tp_peer_logits(float* peer_logits, int ld) { tp_peer_logits_ = peer_logits; tp_peer_ld_ = ld; }
    void set_tp_r1_rows(const float* r1_rows) { tp_r1_rows_ = r1_rows; }
    float* head_logits_ptr() const { return head_logits_; }
    /// floats per token in a hand-off buffer
    static int64_t handoff_floats(const ModelGeometry& g) { return (int64_t) g.hc * g.n_embd + g.n_embd + g.hc; }
    /// The 8-bit copies of every layer's hyper-connection matrices (and the head's) on the current device, from the
    /// model file's table, their bytes copied in `reads`' pass; called before the expert cache takes the free memory.
    /// False with `err` when a matrix this device holds has no copy in the table or no VRAM for it.
    static bool prepare_hc8(const WeightTable& wt, const ModelGeometry& g, LoadPlan& reads, std::string& err);
    /// The CUDA0 bytes the GDN mixer split by key head loads after the expert cache is sized (CUDA0's packed rows and
    /// columns of its key heads), for CUDA0 on dev0 and the peer on dev1; 0 when the split is not taken.
    static int64_t gs_cuda0_bytes(const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1);
    /// The peer bytes the split loads after the peer's expert tier is filled (its key heads' rows, columns, gates,
    /// state slices and the mixer's rows); 0 when the split is not taken.
    static int64_t gs_peer_bytes(const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1);
    /// Prices the GDN mixer split at start and keeps it only when its modelled decode saving beats its cost: the
    /// `displaced` expert bytes its peer reserve pushes off the peer.  Windows of up to max_t tokens.  Call before
    /// gs_cuda0_bytes / gs_peer_bytes; true when the split is taken.
    static bool gs_decide(const WeightTable& wt, const ModelGeometry& g, int dev0, int dev1, int max_t, int64_t displaced);
    /// The peer bytes the head split by vocabulary loads after the peer's expert tier is filled, for a head of
    /// `row_bytes` per row and native `type`, windows of up to max_t tokens; 0 when the split is not taken.
    static int64_t hs_peer_bytes(size_t row_bytes, int type, int64_t n_vocab, int64_t n_embd, int max_t, int dev0, int dev1);
    /// The head is split for its two-stage screen (a Q8_0 head, a peer slower than CUDA0): the peer's bytes are taken
    /// before its expert tier is filled.
    static bool hs_two_stage(int type, int64_t n_vocab, int64_t n_embd, int max_t, int dev0, int dev1);
    /// The bytes prepare_hc8 will place when `has` names the tensors the model holds (0 with the copies off).
    static uint64_t hc8_plan_bytes(const std::function<bool(const std::string&)>& has, const ModelGeometry& g);

    /// Keep the first `n_keep` (1..T) tokens of the last window; advances `ss.ple_prev` by them.  `parts`: 1 launches
    /// the commit graph, 2 advances `ss.ple_prev` (3: both, in that order).
    bool commit(int n_keep, std::string& err, int parts = 3);
    /// The commit with its graph launched later: `ss.ple_prev` advances now, the graph at commit_flush (the drafter's
    /// launch hook, so the draft's kernels go first), or before anything that needs it (a window, wait_commit, a commit)
    bool commit_defer(int n_keep, std::string& err);
    bool commit_flush(std::string& err);
    /// --exp commit_early: a one-row window's commit graph goes out right behind the window, before its results are
    /// read (its only row is always kept); the window's commit call then advances only the host's side.
    bool commit_early(std::string& err);
    /// the residency tables uploaded now (between windows) rather than at the next run()
    bool dm_presync(std::string& err) { return !tail_on() || dm_sync(err); }
    /// Work queued on `s` after this call starts only once the window stream has run everything queued on it so far (the
    /// residency uploads of dm_presync), so a large copy on `s` cannot hold the small uploads back in the copy queue.
    bool dm_fence(cudaStream_t s);
    /// The adaptive tier's landed words (DmGlueArgs::landed): device, one per layer, null without the device-planned
    /// tail.  A round's copies into the slots write the round's number into a layer's word once that layer's are in.
    unsigned int* landed_words() const;
    /// Every window's gate/up launch waits for its layer's word (each window size captured, each layer's routed experts
    /// through dec_moe_glue): a round's incoming experts may be resident before their copies are done.
    bool landed_ok() const;
    /// The windows from the next on wait for `round`'s copies (queued on the window stream).
    bool landed_need(uint32_t round, std::string& err);
    /// `f` runs on the calling thread of the next `run`, right after the window's graph is launched.
    void set_post_launch(std::function<void()> f) { post_launch_ = std::move(f); }
    std::function<void()> take_post_launch();
    /// runs it now if no window has since (a request ending)
    void flush_post_launch() { if (auto f = take_post_launch()) f(); }
    /// `f` runs on the calling thread of the next `run`, once the host has served the last layer's ring (every routed
    /// entry of the window has been counted) and before the window's end is awaited.
    void set_served_hook(std::function<void()> f) { served_hook_ = std::move(f); }

    // ================================ SEVERAL SEQUENCES IN ONE WINDOW ================================
    //
    // A batch window holds the SEGMENTS of several INDEPENDENT sequences: segment s is `lens[s]` consecutive tokens
    // of slot s at the slot's own positions, reading and writing slot s's own state (GDN recurrence and conv
    // history, QSA K/V and indexer, PLE history), which lives in `slots[s]` - a session carved like this
    // verifier's own (same layer range, same max_cells).  Everything that is per row (hyper-connections, dense
    // projections, router, shared expert, the routed experts on the GPU and the CPU, the head) runs once over the
    // window's rows, so the weights are read once per window for all the sequences.  A segment's rows are a solo
    // window of that slot, so a slot's greedy tokens are its solo greedy tokens (modulo the multi-token CPU kernel
    // choice).  The window graph is keyed by the row count alone; the split into segments is data.  Each segment
    // then keeps its own number of rows (commit_slots), as a solo commit does.
    //
    // No drafting here: the caller supplies the tokens of every segment.  `init_slots` once after `init` (S <= max_t); a layer
    // split's stages each get their own sessions, and run_slot_segs/commit_slots continue into the next stage.
    bool init_slots(const std::vector<SessionState*>& slots, std::string& err);
    int n_slots() const { return (int) slots_.size(); }
    /// Captures every window width's graph now (the solo windows, and the batch windows when slots exist), so no
    /// request pays a capture while others decode.  After the verifier is configured.
    bool warm_graphs(std::string& err);
    /// A window of S segments: segment s feeds lens[s] tokens (concatenated in `tokens`, at most max_t in all) of
    /// slot slots[s] (distinct slots in any order) from position pos0[s]; out[r] = the pick after row r.  The slots
    /// not listed are not touched, so an idle slot keeps its state (a finished conversation it may continue later).
    bool run_slot_segs(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                       PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// This stage's part of run_slot_segs only: its window, no next stage.  `out` is filled when this is the last stage.
    bool run_slot_segs_one(const int* slots, const int* lens, int S, const int32_t* tokens, const int64_t* pos0,
                           PoolMultiFn pool, void* user, int32_t* out, std::string& err);
    /// Keep the first n_keep[s] (1..lens[s]) rows of segment s: its slot's state advances by those tokens only and
    /// is exactly what a solo commit of that many leaves.
    /// With the GDN fold on, `keep` names the window: its ticket and its slots as their sessions hold them.
    struct FoldKeep {
        uint64_t ticket = 0;
        const int* slots = nullptr;
        const uint32_t* gens = nullptr;
        int n = 0;
    };
    bool commit_slots(const int* n_keep, std::string& err, const FoldKeep* keep = nullptr);
    /// The same in two halves: `begin` stages the counts and launches the commit graph, `end` waits for it.  What
    /// does not read the committed state (the draft layer from the window's rows) can run between them.
    bool commit_slots_begin(const int* n_keep, std::string& err, const FoldKeep* keep = nullptr);
    bool commit_slots_end(std::string& err);

    // ---- the GDN fold (fold_rule; fold_book.hpp, decode/verify/gdn_fold.hpp) ----
    // A batch commit leaves each multi-row segment's kept rows pending in its slot's rows of P instead of replaying them
    // into the state; the slot's next fold window replays them in its recurrence's prologue (the same bits), or a settle
    // does before anything else reads or writes the state.
    /// After init_slots, before graph capture. Mode 2 also compares with an unfused shadow.
    bool fold_init(int mode, std::string& err);
    bool fold_fits(std::string& why) const;
    bool fold_on() const { return fold_ != nullptr; }
    uint64_t fold_ticket() const;
    uint32_t fold_gen(int slot) const;
    /// Replay pending rows for the named slots (n == 0 means all) before reading or replacing state.
    bool fold_settle(const int* slots, int n, const char* why, bool writes, std::string& err);
    bool fold_restore_begin(int slot, std::string& err);
    bool fold_restored(int slot, std::string& err);
    bool fold_release(int slot, std::string& err);
    void fold_zeroed(int slot, bool ok);
    bool fold_zero_check(int slot, std::string& err);
    void fold_revoke_window();
    std::string fold_summary();
    bool fold_check_failed() const;
    int fold_pending(int slot) const;
    bool fold_current(int slot) const;
    bool fold_digest(int slot, uint64_t d[3], std::string& err);
    void fold_fail_next_stage();
    bool fold_counts(int slot, uint64_t c[4], std::string& err);

    void set_slot_rope_offset(int slot, int32_t offset);
    void set_solo_rope_offset(int32_t offset);
    void set_slot_adapter(int slot, int adapter);
    void set_slot_sampling(int slot, const basalt::kernels::SamplerParams& sp);
    void set_batch_history(const int32_t* rows, int len);
    bool last_stage() const { return g_ != nullptr && le_ == g_->n_layers; }
    /// commit() returns without waiting for its graph (a single-GPU session sets it): the next window follows it on
    /// the same stream and the drafter reads nothing it writes, so it overlaps the draft. Whoever reads or writes
    /// the session from another stream or the host afterwards (a new request, a checkpoint, a snapshot, the prompt
    /// path, the end of a run) calls wait_commit() first.
    static void set_commit_async(bool on);
    /// Waits for the last commit graph when commit() did not (an event recorded after it, not the whole device);
    /// false with `err` when it failed.  Free when nothing is pending.
    bool wait_commit(std::string& err);
    /// The solo windows (run, commit) work on session `s` from here on: a session carved like init's, kept at one
    /// address (its graphs are keyed by it).  Back to init's session: bind_session(&ss).  No copy of any state; a
    /// session's graphs are captured on its first use, or ahead of it by warm_session.
    /// A session without graphs of its own takes a new set when `fresh` (its own instances, captured for it), else the
    /// least recently bound other session's set, pointed at it on each graph's next capture.
    bool bind_session(SessionState* s, std::string& err, bool fresh = false);
    /// Captures every solo window width's graph and the commit for session `s` now (a new set when `fresh`, else another
    /// session's, pointed at `s`); free when `s` holds a set of its own already.
    bool warm_session(SessionState* s, std::string& err, bool fresh = false);
    bool has_solo_set(SessionState* s) const;
    /// The sets of solo graphs held for sessions other than init's; with `like`, those it could take over.
    int solo_set_count(const SessionState* like = nullptr) const;
    /// The rows a solo window of session `s` may hold: a segment's for an adapter's.
    int solo_max_t(const SessionState& s) const { return s.adapter >= 0 ? std::min(solo_max_t(), basalt::kernels::kSegMaxT) : solo_max_t(); }
    /// The last batch window's staged-copy stamps (ns, two a layer: start, end; 0: no copy that layer); false before any.
    bool link_stamps(std::vector<unsigned long long>& out);

    // ---- PIPELINED WINDOWS (a layer split of two stages with two chains of verifiers over the same sessions, A and B).
    /// The next window's graph on this verifier waits for `e` (then it forgets it): work on the same card it must not
    /// overlap, such as the drafter's chain.
    void set_wait_event(cudaEvent_t e) { wait_ev_ = e; }
    void set_dflash2_taps(uint16_t* taps, int64_t ld, std::vector<int> layers, bool hc_mean = false);
    /// A solo window's graph records this once its layers (so its taps) are done (a one-card chain of one stage,
    /// zero-doorbell or device-planned tail with at most one peer), else null: the block drafter's commit of the
    /// window's rows may start there, beside the window's head.
    cudaEvent_t df_taps_event() const {
        return lb_ == 0 && next_ == nullptr && (!tail_on() || (xpeers_.empty() && tp_sync_ == nullptr))
            ? df_taps_ev_ : nullptr;
    }
    /// `f` runs on the calling thread of the next solo `run` (right after launch for a zero-doorbell window, or once
    /// every ring is served for a doorbell window), when that graph records the taps event: a window that leaves a
    /// recording graph drops it, and nothing ran early.
    void set_taps_hook(std::function<void()> f) { taps_hook_ = std::move(f); }
    /// The DMTP drafter's taps: the same rows for its target layers, in place of the dflash2 drafter's.
    void set_dmtp_taps(uint16_t* taps, int64_t ld, std::vector<int> layers) { set_dflash2_taps(taps, ld, std::move(layers)); }

    Verifier* next_stage() const { return next_; }
    /// run_slot_segs goes on into next_stage() after this stage's window (not the last stage).
    bool continues() const { return next_ != nullptr && le_ < g_->n_layers; }
    /// The user pointer next_stage()'s pool calls get.
    void* next_user() const { return next_user_; }
    const float* final_R_all() const { return next_ ? next_->final_R_all() : R_; }

    /// The GPU plan the pool writes each layer (VRAM hits + the PCIe share of the misses); give it to the
    /// dispatch (`ExpertDispatch::plan`) before the first `run`.
    GpuPlanSink* plan_sink() { return &sink_; }

    double ms_wait = 0, ms_pool = 0, ms_host = 0, ms_commit = 0;
    double ms_launch = 0;   ///< host time inside the window graph's launch
    double ms_stage_run = 0;   ///< host time from the window graph's launch to the end of its sync (run_slot_segs)
    int64_t windows = 0;
    /// --profile: GPU stage times of the windows since the last call (ms per window), as one line; empty when off.
    std::string profile_report();

#include "verify_fields.inc"

};

#include "verify_inline.hpp"

/// Registers the table's copy of `name` on the current device, keyed by the bf16 matrix `w` or, with w == nullptr, by
/// the copy itself (the key is returned); its bytes are copied from the table in `reads`' pass.  nullptr: no such
/// copy, or no VRAM.
const void* hc8_table_adopt(const std::string& name, const uint16_t* w, int rows, int cols, LoadPlan& reads);
/// The pack's hc_fp8 matrices (the 2048-wide shape's only form of the hyper-connection down and up matrices): the
/// device bytes of the copies a card holding the layers [lb, le) places (those layers' and the head's, not the draft
/// layer's).
uint64_t hc_fp8_bytes(int64_t lb, int64_t le);
/// Adds every such matrix to `wt` as an FP8 row (WeightTable::add_fp8), the layers [lb, le)'s and the head's on the
/// current device at `at` (null: an allocation of its own) and registered with hc_fp8; the others not resident.  The
/// bytes are read from the file in `reads`' pass.
bool hc_fp8_place(WeightTable& wt, int64_t lb, int64_t le, uint8_t* at, LoadPlan& reads, std::string& err);
/// The draft layer's copy of `name` ("mtp." + its mtp/dense name) on the current device, registered with hc_fp8: its
/// codes (the key its reads pass as the matrix), or nullptr (no such copy, or no VRAM).
const uint8_t* hc_fp8_draft(const std::string& name, int rows, int cols, LoadPlan& reads);

}  // namespace basalt::core
