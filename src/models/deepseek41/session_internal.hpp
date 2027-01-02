// src/models/deepseek41/session_internal.hpp - Session, the DeepSeek-V4.1 layer loop for one token at a time.
//
// Per layer: Engram (on its layers), hyper-connection mixes and collapse, attention, expansion, the FFN's mixes and
// collapse, router, routed and shared experts, expansion. Prefill runs the same path token by token.
#pragma once

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "models/deepseek41/session.hpp"
#include "basalt/ggml/ggml.h"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/q6k_vhead.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "basalt/adapter/apply.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/vhead_policy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"

namespace basalt::models::deepseek41 {
#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

namespace session_detail {

constexpr int kLendTierTokens = 4096;   // a prompt this long reads without the VRAM tier, in larger chunks
constexpr int kStepTailTokens = 48;     // a short prompt/tail below this runs decode windows beside the tier instead of lending it
constexpr int kStqStepTailTokens = 128; // STQ/EXL3 packs use a wider decode-window tail threshold to avoid lending the VRAM tier

constexpr int kMaxWindow = kMaxT;   // rows one session's decode window verifies

// The window rows every session's windows share on one card (DsModel::window_rows): windows run one at a time, each to
// its end, so the layers' rows, the router's and the head's live once a card, sized for a batch window, and a session
// keeps only what lives with its conversation (its logits and drafter rows: fixed regions of the pool).
struct WindowRows {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
          *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *blogits = nullptr, *lp_buf = nullptr;
    int32_t *ids = nullptr, *am_dev = nullptr;
    void *am_ws = nullptr, *q8 = nullptr;
    std::vector<float*> ekv;
    std::vector<void*> eq8;
    // host, on the first card's: the drafter's feature rows on their way to it
    float *h_feat = nullptr, *h_dfeat = nullptr;
    // The split hand-off's two slots, on the first card's: device memory where the head card reads it directly, else
    // pinned. They alternate so a window's stage 1 still reads its rows while the next window's stage 0 writes its own.
    float *hand_x[2] = {nullptr, nullptr}, *hand_coef[2] = {nullptr, nullptr};
    int hand_next = 0;
    ~WindowRows() {
        core::OnDevice here(dev);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        dev_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool host(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMallocHost(&v, count * sizeof(*p)) != cudaSuccess) return false;
        host_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
};

}  // namespace session_detail
using namespace session_detail;

class Session final : public model::BatchSession {
public:
    explicit Session(DsModel& m) : m_(m), g_(m.geo()) {}
    // session.cpp
    ~Session() override;
    void free_card(int c);
    bool init(std::string& err);
    void attach_vhead();
    bool init_card(int card, std::string& err);
    bool init_drafter(std::string& err);

    // A device buffer of the card that is current, freed with it.
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        allocs_.push_back(v);
        p = (P*) v;
        return true;
    }

    uint64_t adapter_id(const std::string& name, bool& known) const override { return adapter::id_of(m_.adapters(), name, known); }
    bool adapter_decode_only(uint64_t id) const override { return adapter::decode_only_of(m_.adapters(), id); }
    void set_adapter(uint64_t id) override {
        adapter_ = m_.adapters() ? m_.adapters()->by_id(id) : adapter::Bank::kBase;
        for (int c = 0; c < nc_; ++c) op_[(size_t) c]->set_adapter(adapter_);
    }

    int max_window() const override { return std::clamp(m_.tiers().spec, 1, kMaxWindow); }
    bool copy_drafts() const override { return max_window() > 1; }
    // session_decode.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override;

    // The lossy routing flags apply to decode windows only, solo and batched alike: prompts route as the model does (each
    // card's own tier carries its layers' held tables). Set for one window, cleared on every way out.
    struct LossyWindow {
        Session& s;
        int lo, hi, was;
        LossyWindow(Session& s, int lo, int hi) : s(s), lo(lo), hi(hi), was(s.card_) { set(true); }
        explicit LossyWindow(Session& s) : LossyWindow(s, 0, s.nc_) {}
        ~LossyWindow() { set(false); }
        void set(bool on) {
            for (int c = lo; c < hi; ++c) {
                s.set_card(c);
                std::string e;
                core::ExpertTier* t = on && s.op_[(size_t) c] ? s.op_[(size_t) c]->expert_tier(e) : nullptr;
                s.lossy_ = t && t->route_lossy() ? t : nullptr;
            }
            s.set_card(was);
        }
    };
    model::Result decode_window(const model::DecodeRequest& r) override;
    // session_prompt.cpp
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prepare() override;
    size_t running_bytes() const override;
    // session_state.cpp
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;

    // a read of a few thousand tokens streams every expert over the bus
    int64_t disk_min_tokens() const override { return 2048; }
    /// Each card's tier, made by its operations at the first ask.
    std::array<core::ExpertTier*, 2> tiers() const {
        std::string e;
        std::array<core::ExpertTier*, 2> t{};
        for (int c = 0; c < nc_; ++c) t[(size_t) c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
        return t;
    }
    ExpertCounts expert_counts() const override;
    void between_requests() override;
    void end_serving() override;
    std::vector<CardExperts> experts_by_card() const override;
    double off_card_expert_share() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    size_t cells_bytes(int64_t positions) const override;
    bool copies_cells() const override { return m_.single_gpu() && m_.sessions() > 1; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    void cells_restored(int64_t positions);
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    // session_prompt.cpp
    void end_prompt() override;
    model::Result set_logit_bias(const float* bias) override;
    // session_decode.cpp
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    // session_prompt.cpp
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) override;
    void images_done() override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid,
                                     const model::PrefillCallbacks&) override;
    model::Result kv_back(int64_t positions) override;
    // session_state.cpp
    void kv_trim(int64_t positions) override;
    bool can_resume(int64_t pos, int64_t stop) const override {
        return prefillp::may_resume(pos, (int64_t) hist_.size(), stop, whole_from_, kWindow);
    }
    std::string kv_pool_line() const override;
    int kv_fits_after(int64_t positions, const ModelSession& freed) override;
    uint64_t kv_room_wanted(int64_t) override;
    void kv_room_take() override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    // A slot's prompt reads in chunks of the canonical grid. The prompt path shares the expert tier, the CPU pool and the
    // second cards' shares with the windows, so every chunk reads on the serving thread and the windows run between chunks.
    // While no other slot is decoding, keep the wider kHomeChunk grid (8192) so solo reads on slots >= 1 do not stream
    // RAM experts twice as often while still honouring BYIELD boundaries.
    int prefill_window_rows() const override { return prefillp::kGridChunk; }
    int prefill_alone_rows() const override { return prefillp::kHomeChunk; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches, window ring and compressor state (its layer ops),
    // its Engram reads and history, its drafter rows, logits and draws; the attention (with the compressor and the
    // indexer) and the Engram run per segment over its own state, as its solo window of that many rows would, the rest
    // over every row. The host places the experts layer by layer, so the forward runs directly every window
    // (batch_captured false). A batch window holds DsModel::batch_rows() rows, a segment at most a session's own window (kMaxT).
    int batch_rows() const override { return m_.batch_rows(); }
    // a window's cost a row is its missed experts' (the CPU's and the bus's), which wider windows share: with routed_experts()
    // the engine fits a single-window cost model (DraftCost) and prices each draft row against it instead of splitting rounds
    bool measured_rounds() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {g_.n_expert, g_.n_used}; }
    void set_split_pipeline_overlap(bool on) override { split_pipe_overlap_ = on; }

protected:
    const char* batch_name() const override { return "deepseek41"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    // The batch's head rows, logits and draws live on the head card: the driver syncs this stream at the window's end
    // and queues every session's take and draw on it, so with a split it is that card's stream, not the leader's card-0 one.
    cudaStream_t batch_stream() const override { return stream_on(head_); }
    bool batch_captured() const override { return false; }
    bool batch_stage0_capable() const override {
        return split_ && (!drafter_ || drafter_card_ == 0) && cs_[0].dev != cs_[(size_t) head_].dev;
    }
    cudaStream_t batch_stream_stage0() const override { return stream_on(0); }
    cudaStream_t batch_stream_stage1() const override { return stream_on(head_); }
    // session_batch.cpp
    bool batch_ready() const override;
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override;
    bool batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) override;
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) override;
    bool batch_forward(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override;
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override;
    void batch_take(const model::BatchView& v, int i) override;
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override;
    bool batch_end(std::optional<cudaError_t> synced) override;
public:
private:
    void save_profile(const char* why);
    std::chrono::steady_clock::time_point profile_saved_at_ = std::chrono::steady_clock::now();
    int64_t saved_lookups_ = 0;
    // session_prompt.cpp
    bool make_prefill_fit(int tokens, std::string& err, int64_t rows_after = 0, bool text_prompt = true);
    uint64_t prefill_lend_bytes(int tokens, int64_t rows_after = 0, bool text_prompt = true) const;
    bool dual_prompt_ok(int tokens, int cap, int64_t rows_after, bool text_prompt) const;
    void lend_tiers(uint64_t need_bytes = 0);
    void lend_peer_reserve(uint64_t bytes);
    bool ensure_positions(int64_t positions, std::string& err);
    model::Result prompt_failed(const std::string& err, model::Status status = model::Status::Error);
    // The caches' positions or the prompt workspaces found no room: refused, as kv_back refuses a short pool.
    model::Result prompt_no_room(const std::string& err) { return prompt_failed(err, model::Status::Refused); }
    model::Result positions_failed(const std::string& err);
    bool open_prompt_path(int n_tokens, bool text_prompt = true);
    void settle_tier();
    void forget_tier_use();
    void detach_short_prompt();
    void release_short_prompt();
    void close_prompt_path(bool reset_prompt = true);
    void tap_features();
    bool flush_features(int64_t upto, std::string& err);
    // session_decode.cpp
    core::HeadRows head_rows() const { return {logits_, stream_, d_hist_, history_len_}; }   // on the head card
    bool can_use_vhead(int ncols, bool want_logits) const;
    bool ensure_exact_head(std::string& err);
    bool prepare_draw(const model::DecodeRequest& r, std::string& err);
    bool fail(const std::string& s);
    const float* wf(int layer, const char* suffix);
    void dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes);
    bool engram_at(int il) const;
    // The Engram projection of layer `il` runs ahead of layer `il` on `eng_st_` (graphs only), never across a split
    // cut where layer il - 1 ran on card 0 and its tail was already flushed before hand-off.
    bool engram_ahead(int il) const { return fused_ && il > 0 && !(split_ && il == xcut_) && engram_at(il); }
    bool need_x0() const { return engram_at(0) || (drafter_ && drafter_->feature_slot(0) >= 0) || !dump_dir_.empty(); }
    bool engram_ready(size_t k) const;
    void engram_prev(int64_t pos, int32_t* prev) const;
    // session_step.cpp
    void engram_issue_prev(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first, const int32_t* prev);
    void engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first);
    void finish_read(ngram::PleReader::Ticket& t);
    bool engram_rows_of(size_t k, int T, std::string& err);
    bool engram_project_of(int il, int T, void* s, float* erow, void* q8, float* ekv);
    void prepare_row0(int32_t token, int64_t pos);
    bool take_row0(int32_t token, int64_t pos);
    void drop_row0();
    bool enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T = 1);
    bool enqueue_tail(int il, int64_t pos, void* st, int T = 1);

    // Captures `body` once into a graph and launches it; later calls launch the instance.
    template <class F>
    bool run_graph(cudaGraphExec_t& exec, bool use_node_priority, F&& body) {
        if (!exec && graph_pause_ > 0) {
            --graph_pause_;
            return body();
        }
        if (!exec) {
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess)
                return fail("cannot begin a graph capture");
            const bool ok = body();
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream_, &g);
            if (!ok || ce != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                return ok ? fail(std::string("graph capture: ") + core::cuda_error_text(ce)) : false;
            }
            const unsigned long long flags =
                use_node_priority ? (unsigned long long) cudaGraphInstantiateFlagUseNodePriority : 0ULL;
            const cudaError_t ci = cudaGraphInstantiateWithFlags(&exec, g, flags);
            cudaGraphDestroy(g);
            if (ci == cudaErrorMemoryAllocation) {   // the card is full: the same kernels, launched one by one
                (void) cudaGetLastError();
                exec = nullptr;
                graph_pause_ = kGraphPause;
                basalt::log::warn("basalt deepseek41", "no device memory for a window's graph: its kernels are launched one by one");
                return body();
            }
            if (ci != cudaSuccess) return fail(std::string("graph instantiate: ") + core::cuda_error_text(ci));
        }
        DS_CUDA(core::window_sync::timed_graph_launch(exec, stream_));
        return true;
    }
    int graph_pause_ = 0;

    int graph_row(int T) const { return T - 1; }
    bool run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T = 1);
    bool run_tail(int il, int64_t pos, int T = 1) {
        return run_graph(tail_g_[((adapter_ >= 0 ? kMaxWindow : 0) + (size_t) graph_row(T)) * g_.n_layers + il],
                         ctxp::graph_use_node_priority(false, T, m_.tiers().reproducible),
                         [&]() { return enqueue_tail(il, pos, stream_, T); });
    }
    bool step_prompt_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                            const std::function<bool()>& stop, std::string& err);
    bool step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err);
    void sync_rewind(int64_t pos);
    // session_batch.cpp
    bool run_batch_head(const model::BatchView& v, int R, void* st);
    bool batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only);
    bool batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage);
    bool batch_layers(const model::BatchView& v);
    bool batch_layers_stage0(const model::BatchView& v);
    bool batch_layers_stage1(const model::BatchView& v);
    // session_step.cpp
    bool step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out);
    /// The window's head on the head card after its last layer: the collapse, the norm, the logits and the draws.
    bool emit_head(int T, int64_t pos, bool want_out, int32_t* next, float* logits_out);
    // gpu-mode tensor (session_tp2.cpp): rank 1's state stands in cs_[1] (set_card(1) brings it in) while nc_ stays 1:
    // the tier, the prompt path and the batch see rank 0 alone
    bool tp_init(std::string& err);
    bool step_tp(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out);
    bool tp_tail_both(int il, int64_t pos, int T);
    bool tp_failed();   // after a failed window: the pair's waits released, its counters zeroed
    bool tp_mirror(int64_t from, int64_t positions, std::string& err);   // rank 0's read of from.. becomes rank 1's too
    bool tp_dead_ = false;   // the pair did not recover from a failed window: the session takes no more windows
    // session_tp2_batch.cpp: a batch window's layers on both ranks, and what a failed one leaves (every segment's
    // sequence ends: the ranks may hold different rows of its caches)
    bool batch_layers_tp(const model::BatchView& v);
    void tp_batch_lost(model::BatchSession* const* segs, int n);
    bool tp_batch_init(kernels::TpLink link, std::string& err);   // the sessions' shared batch pair, by the first session
    bool tp_batch_usable() const;
    uint8_t* tp_batch_bounce(size_t bytes);   // the sessions' shared mirror bounce on rank 0's card (null: none)
    bool tp_batch_timed_out() const;
    bool tp_batch_broken() const;   // the shared pair did not recover: no window of any session runs
    int states() const { return tp_ ? 2 : nc_; }   // the cards that hold this session's layer state

    // ---- gpu-mode split: the current card's state stands in the members, the other card's in its CardState (the
    // hy4flash session's pattern). cs_[c] holds card c's state while another card is current; while its own card is,
    // it keeps a stale duplicate and must not be read: use the resolvers below. set_card rotates the two and makes its
    // device current; without a split it does nothing at all.
    struct CardState {
        int dev = 0;
        cudaStream_t stream = nullptr, mix_st = nullptr, row_st = nullptr, eng_st = nullptr;
        cudaEvent_t mix_ev[4] = {}, row_ev[2] = {}, eng_go = nullptr, feat_ev = nullptr, feat_xfer_ev = nullptr;
        std::vector<cudaEvent_t> eng_ev;
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
              *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr},
              *hc_ws = nullptr, *rlogits = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        void* q8 = nullptr;
        std::vector<float*> erow_d, ekv;
        std::vector<void*> eq8;
        std::vector<cudaGraphExec_t> head_g, tail_g;
        float* dfeat = nullptr;
        core::ExpertTier* lossy = nullptr;
        std::vector<void*> allocs;
        LayerOps* ops = nullptr;
    };
    // session.cpp
    void set_card(int to);

    struct ToCard {
        Session& s;
        int was;
        ToCard(Session& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };

    // One card's pieces, live or stored: never cs_[card_] itself.
    cudaStream_t stream_on(int c) const { return (!split_ && !tp_) || c == card_ ? stream_ : cs_[(size_t) c].stream; }
    float* dfeat_on(int c) const { return !split_ || c == card_ ? dfeat_ : cs_[(size_t) c].dfeat; }
    cudaEvent_t feat_ev_on(int c) const { return !split_ || c == card_ ? feat_ev_ : cs_[(size_t) c].feat_ev; }
    cudaEvent_t feat_xfer_ev_on(int c) const {
        return !split_ || c == card_ ? feat_xfer_ev_ : cs_[(size_t) c].feat_xfer_ev;
    }
    float* ekv_on(size_t k, int c) const { return (!split_ && !tp_) || c == card_ ? ekv_[k] : cs_[(size_t) c].ekv[k]; }
    float* erow_d_on(size_t k, int c) const { return (!split_ && !tp_) || c == card_ ? erow_d_[k] : cs_[(size_t) c].erow_d[k]; }
    void* eq8_on(size_t k, int c) const { return (!split_ && !tp_) || c == card_ ? eq8_[k] : cs_[(size_t) c].eq8[k]; }
    bool hand_off_out(int R);
    bool hand_off_in(int R);
    bool hand_off_rows(int R);
    bool carry_feature_slots(Session& s, int T, int src_card, int dst_card);

    DsModel& m_;
    const Geometry& g_;
    std::vector<cudaGraphExec_t> head_g_, tail_g_;
    int adapter_ = adapter::Bank::kBase;  ///< the conversation's (set_adapter)
    core::ExpertTier* lossy_ = nullptr;   ///< in a decode window with --route-tail-skip / --route-prior on: the tier
    static constexpr int kHistoryCap = 4096;
    struct DrawnPack {
        int32_t ids[kDsparkBlock];
        int32_t q_ids[kDsparkBlock * kDsparkQMax];
        float q_p[kDsparkBlock * kDsparkQMax];
    };
    kernels::SamplerParams sampling_{};
    bool has_sampling_ = false, draw_kernel_ = false;
    int history_len_ = 0;
    core::HeadDraws draws_;          // the request's bias and the requests on the head rows, on the head card
    int32_t* d_hist_ = nullptr;
    DrawnPack* h_drawn_ = nullptr;   // pinned staging for drawn drafts (per session, uploaded to head_ on sample stream)
    DrawnPack* d_drawn_ = nullptr;   // head_-card device copy of DrawnPack (freed with head_ allocs_)
    cudaStream_t stream_ = nullptr;
    cudaStream_t mix_st_ = nullptr;   // the hyper-connection mixes, a branch of the head
    cudaEvent_t mix_ev_[4] = {};      // its fork and join points: attention sublayer, FFN sublayer
    cudaStream_t row_st_ = nullptr;   // the routed experts' rows, a branch beside the router
    cudaEvent_t row_ev_[2] = {};      // its fork and join
    LayerOps* ops_ = nullptr;         // the layer state of the card that is current
    std::unique_ptr<LayerOps> op_[2]; // one per card, bound to its device and tier
    int nc_ = 1;                      // the cards the run divides its layers over
    int card_ = 0;                    // the card the members stand for (always 0 without a split)
    int xcut_ = 0;                    // the first layer the head card runs
    int head_ = 0;                    // the card that runs the last layer, the head and the draws
    bool split_ = false;
    bool tp_ = false;                 // gpu-mode tensor: rank 1 in cs_[1] / op_[1], every layer on both ranks
    kernels::TpSync tp_sync_[2];      // the ranks' all-reduce pair (two a layer: the attention's and the FFN's partials)
    float* tp_logits1_ = nullptr;     // rank 1: its half of the vocabulary's logits [kMaxWindow][V/2] (on its card)
    float* tp_logits0_ = nullptr;     // rank 0: its half before a window's rows take their place in logits_
    cudaEvent_t tp_head_ev_ = nullptr;   // rank 1's half has landed in rank 0's logits_
    uint8_t* tp_bounce_ = nullptr;       // plain memory on rank 0's card the prompt's mirror goes through
    static constexpr size_t kTpBounce = 32ull << 20;
    bool tp_head(int T);   // both halves of the head into logits_ on rank 0 (its stream waits for rank 1's)
    bool peer_ = false;               // the cards can copy to each other's memory directly
    bool split_pipe_overlap_ = false; // another microbatch's stage 1 is concurrently active on card 1
    CardState cs_[2];
    float* hand_x_ = nullptr;         // the hand-off slot of this leader's last window: the rows, and the FFN's pre-mix
    float* hand_coef_ = nullptr;
    float* h_feat_ = nullptr;         // the feature rows a stage waits for, per slot and row
    std::shared_ptr<Prefill> prefill_;
    bool short_prompt_ = false;   // prefill_ is a short read's and stays between reads
    bool in_prompt_ = false;      // a multi-chunk prompt is in flight (more chunks follow)
    int reopen_plan_ = 0;         // a read closed between its chunks for the windows: the tokens its path was planned for
    std::unique_ptr<VisionEncoder> vis_;
    int vis_merge_ = 3, vis_min_pixels_ = 0;
    bool vis_borrowed_ = false;
    std::vector<void*> allocs_;
    std::vector<int32_t> hist_;
    std::string dump_dir_, err_;
    int64_t whole_from_ = 0;   ///< the first position to save at or go back to, after a read that left rows short (prefillp::whole_from)
    int64_t kv_valid_ = 0;     ///< upper bound on valid KV cells in VRAM (zeroed by kv_trim(0) so stale checkpoints cannot mount past it)
    std::vector<std::pair<Session*, int64_t>> batch_cells_;
    static constexpr const char* kSkippedRows = "deepseek41: a prompt read skipped window rows that this position needs";
    float *x_ = nullptr, *x2_ = nullptr, *cur_ = nullptr, *normed_ = nullptr, *attn_out_ = nullptr, *moe_out_ = nullptr,
          *sh_out_ = nullptr, *ffn_sum_ = nullptr, *coef_a_ = nullptr, *coef_f_[2] = {nullptr, nullptr},
          *hc_ws_ = nullptr, *rlogits_ = nullptr, *rw_ = nullptr, *logits_ = nullptr;
    float* blogits_ = nullptr;  // a batch window's logits (the card's WindowRows), which each segment's take copies out
    std::shared_ptr<WindowRows> rows_[2];   // [card] the window rows every session shares there
    float* lp_buf_ = nullptr;   // row_logprobs: its scratch, kLogprobStride floats a row, then the picks
    // per Engram layer: its dequantized rows (mapped host memory) as the host and the kernels see them, the projection's
    // q8_1 scratch and result; the stream a projection one layer ahead runs on, its start and its end per layer
    std::vector<float*> erow_h_, erow_d_, ekv_;
    std::vector<void*> eq8_;
    cudaStream_t eng_st_ = nullptr;
    cudaEvent_t eng_go_ = nullptr;
    std::vector<cudaEvent_t> eng_ev_;
    // per Engram layer: a window's rows as read from the table ([row][column]) and the two reads that fill them
    // (engram_issue); one read's table rows; the slot of the first Engram layer
    std::vector<std::vector<uint8_t>> eraw_;
    std::vector<std::array<ngram::PleReader::Ticket, 2>> eread_;
    std::vector<int32_t> eids_;
    std::vector<uint32_t> erows_;
    size_t efirst_ = 0;
    // row 0 of the next window, made while the drafter runs (prepare_row0): its token, position and n-gram tokens
    bool row0_ = false;
    int32_t row0_token_ = 0;
    int64_t row0_pos_ = 0;
    int32_t row0_prev_[8] = {};
    int32_t* ids_ = nullptr;
    int32_t *am_dev_ = nullptr, *h_next_ = nullptr;
    void *am_ws_ = nullptr, *head_q8_ = nullptr;
    VheadLazyState head_vstate_{};
    bool batch_head_approx_ = false;
    float* h_emb_ = nullptr;    // a window's embeddings (one stream; broadcast to four on device), pinned
    bool fused_ = false;
    void* q8_ = nullptr;
    // the drafter and the main model's side of its feature hand-off
    std::shared_ptr<DsparkDrafter> drafter_;
    int dwin_ = 0;               // this session's window in the drafter
    DsparkDraft held_;           // the drafts of a draft_batch, which draft_end returns
    DsparkDraft last_drawn_{};   // last completed draft block (token + proposal distribution for drawn_drafts)
    bool holding_ = false;
    PromptHost::Image* image_ = nullptr;   ///< this slot's image buffers, filled per request
    float* dfeat_ = nullptr;     // [rows][target layers][n_embd]
    float* h_dfeat_ = nullptr;
    int64_t feat_pos0_ = 0;      // the first position of the rows in dfeat_ that await the drafter, and how many
    int feat_n_ = 0;
    bool staged_ = false;        // those rows' latents were made beside their window (DsparkDrafter::stage)
    int feat_last_ = -1;               // the drafter's last target layer
    int feat_first_on_[2] = {-1, -1};        // its first target layer on each card: where that card's taps begin
    std::vector<int> feat_layers_;   // the target layer behind each feature slot (-1: none)
    int drafter_dev_ = -1;           // the device the shared drafter runs on
    int drafter_card_ = 0;           // the card whose rows its stages read (the head card, or card 0 of a split)
    cudaEvent_t feat_ev_ = nullptr;          // the last target layer's rows are in dfeat_
    cudaEvent_t feat_xfer_ev_ = nullptr;     // this card's feature rows crossed the cut (order only, never host-synced)
    int tap_rows_ = 0;           // the rows the running prompt chunk leaves in dfeat_
};

}  // namespace basalt::models::deepseek41
