// src/models/deepseek41/ops_kernels_internal.hpp - KernelOps, the layer ops built from the kernel groups' entry points: attention
// (window ring, compressor, indexer, query path, sparse MQA, grouped output) with per-layer state owned here. With
// gpu-mode split one instance runs one card: it allocates only its own layers' state, on that card's device.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace basalt::models::deepseek41 {

namespace ops_kernels_detail {

constexpr uint64_t kModuleRoom = 7ull << 27;    // kernel modules still to load when the tier opens
constexpr uint64_t kStqModuleRoom = 4ull << 27; // smaller module reserve for STQ/EXL3 packs (no MMQ instances)
constexpr uint64_t kVisionRoom = 3ull << 29;    // what the homes leave beside them when the pack carries a projector, whether or not vision is on: it sets the homes-or-copies plan, so the plan is the same in both; the encoder borrows the copies per picture and holds no memory of its own at rest
// One layer's GPU plan for the grouped expert kernel, uploaded with a single copy.
struct ExpertPlan {
    unsigned long long ptr[8];
    int32_t start[16];
    int32_t ng[4];
    int32_t dst[8];
    int32_t tok[8];
};

// Entries of a window's lookup: a batch window's rows, at most kMaxK routed experts each.
constexpr int kLookupK = kMaxRows * 8;
static_assert(kLookupK <= kWindowRowPtrs, "a window's entries fit its row pointers");
static_assert(kAttnMaxRows == kMaxRows, "the projections take a batch window's rows");
/// A mapped id not written yet (-1 is an entry --route-tail-skip dropped).
constexpr int32_t kIdPending = INT32_MIN;

// Joins a started CPU share on every way out of a layer's experts.
struct CpuJoin {
    core::ExpertTier* tier = nullptr;
    ~CpuJoin() { now(); }
    void now() {
        if (tier) tier->finish_cpu();
        tier = nullptr;
    }
};

// The word a layer's weighted sum waits for is core::JoinWord: the host raises it once the CPU's and the second
// card's rows landed, or on any way out, so the stream never waits for good.

// Raises an armed second-card share on every way out before its plan, so the card never waits for good (the share
// then has nothing to do).
struct PeerArm {
    core::PeerExperts* peer = nullptr;
    ~PeerArm() {
        std::string e;
        if (peer) peer->raise(0, nullptr, nullptr, e);
    }
};

// A window's plan: the distinct experts of its rows, each with the rows it computes.
struct WindowPlan {
    unsigned long long ptr[core::ExpertTier::kMaxK];
    int32_t start[core::ExpertTier::kMaxK + 2];
    int32_t ng[4];
    int32_t dst[kLookupK];
    int32_t tok[kLookupK];
};
static_assert(sizeof(ExpertPlan) <= 4 * kPutWords, "a token's plan fits one put_words launch");
constexpr int kMaxPlanBuckets = 8;   // distinct (gu_type, d_type) buckets per v8 layer launch without aliasing
constexpr size_t kPlanSlotBytes = (std::max(sizeof(ExpertPlan), sizeof(WindowPlan)) + 255) & ~(size_t) 255;

// Layer roles: the kv source whose compressed rows a layer reads (derived from ctxp::kSplitCuts so split cuts and
// kv_source cannot drift), and the latest index source at or below it.
inline int kv_source(int il) {
    int s = -1;
    for (int b : ctxp::kSplitCuts)
        if (b <= il) s = b;
    return s;
}
inline IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

// What every session's ops share on one card (DsModel::ops_scratch): a window's attention rows, the experts' staging and
// the shared expert's graphs. Windows run one at a time, each to its end, so one set serves every session; it is sized
// for a batch window of DsModel::batch_rows() rows.
struct CardScratch {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    void *xq = nullptr, *xq2 = nullptr, *cws = nullptr;
    float *kvraw = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr, *oa = nullptr, *mws = nullptr;
    int32_t *ids = nullptr, *idn = nullptr, *cand = nullptr, *cand_n = nullptr, *wpos = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr;
    void *sh_q1 = nullptr, *sh_q2 = nullptr;
    int32_t* ad_rows = nullptr;                      // with adapters: each window row's,
    float* ad_z[3] = {nullptr, nullptr, nullptr};    // and their steps' scratch: the window's stream, the latent's branch, the Engram's stream
    // the experts' staging, made with the card's tier
    bool experts = false;
    bool has_exl3 = false, has_gguf = false, has_v8 = false;
    void *ex_plan = nullptr, *ex_plan2 = nullptr, *ex_xq = nullptr, *ex_xf32 = nullptr, *ex_scr = nullptr, *d_plan_host = nullptr;
    float* ex_rows = nullptr;
    ExpertPlan* h_plan = nullptr;
    int32_t *h_ids = nullptr, *d_ids_host = nullptr;
    int32_t *h_wants = nullptr, *d_wants_host = nullptr;   // lab: route_wants
    float *h_rw = nullptr, *d_rw_host = nullptr;           // lab: LAB_LATE_RAM: the routed weights beside the ids
    float *h_late[2] = {}, *d_late[2] = {};                // lab: the late experts' rows, of even and of odd layers
    float* d_pend[2] = {};                                 // lab: LAB_PLAN_LATE: their weights, on the card
    float *h_logits = nullptr, *d_logits_host = nullptr;   // lab: LAB_TRACE_L, the router's logits of a window
    float *h_early = nullptr, *d_early_host = nullptr;     // lab: [layer][row][expert] the look ahead's logits
    int early_rows = 0;
    uint32_t *h_join = nullptr, *d_join = nullptr;   // the word a layer's weighted sum waits for (mapped)
    uint32_t* d_peer_join = nullptr;                 // on-card completion word signaled via P2P (tail of ex_rows)
    uint32_t join_seq = 0;                           // the value h_join was last armed with
    uint32_t peer_join_seq = 0;                      // the value d_peer_join was last armed with
    bool ids_read = false;                           // a layer took the mapped ids and has not cleared them yet
    std::vector<cudaGraphExec_t> share_g;            // [layer * (kMaxK + 1) + experts on the card]
    ~CardScratch() {
        core::OnDevice here(dev);
        for (cudaGraphExec_t e : share_g)
            if (e) cudaGraphExecDestroy(e);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    bool alloc(void** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        dev_allocs.push_back(v);
        *p = v;
        return true;
    }
    bool host(void** p, size_t bytes, unsigned flags) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        host_allocs.push_back(v);
        *p = v;
        return true;
    }
};

// The card's expert staging (made with its tier, once for every session): its buffers' bytes, by the pack's layer kinds.
struct Staging {
    bool exl3 = false, gguf = false, v8 = false;
    size_t xq = 0, xf32 = 0, scr = 0, rows = 0, plan = 0;
};
inline Staging expert_staging(const DsModel& m) {
    const Geometry& g = m.geo();
    const int rows = m.batch_rows();
    const int routed = rows * g.n_used;
    Staging st;
    for (const ExpertLayer& el : m.pack().experts) {
        const bool ex = layer_is_exl3(el);
        st.exl3 = st.exl3 || ex;
        st.gguf = st.gguf || !ex;
        st.v8 = st.v8 || el.has_per_expert();
    }
    st.plan = (size_t) (st.v8 ? kMaxPlanBuckets : 1) * kPlanSlotBytes;
    st.scr = kernels::native_expert_scratch_bytes(routed, g.n_ff_exp);
    if (st.exl3) st.scr = std::max(st.scr, kernels::exl3_expert_scratch_bytes(routed, g.n_embd, g.n_ff_exp));
    st.xq = st.gguf ? kernels::native_q8_1_bytes(g.n_embd, rows) : 0;
    st.xf32 = st.exl3 ? (size_t) rows * (size_t) g.n_embd * sizeof(float) : 0;
    st.rows = (((size_t) routed * g.n_embd * 4 + 255) & ~(size_t) 255) + 64;
    return st;
}
// The staging's device bytes, each buffer at the driver's 2 MiB rounding.
inline uint64_t staged_bytes(const Staging& st) {
    const auto up = [](size_t b) { return (uint64_t) (b + (2u << 20) - 1) / (2u << 20) * (2u << 20); };
    return up(st.xq) + up(st.xf32) + up(st.scr) + up(st.rows) + 2 * up(st.plan);
}

}  // namespace ops_kernels_detail
using namespace ops_kernels_detail;

class KernelOps final : public LayerOps {
public:
    KernelOps(const DsModel& m, int card)
        : m_(m), card_(card), dev_(m.card_device(card)), tier_lo_(m.tier_lo(card)), g_(m.geo()), ctx_((int) m.context()),
          fmt_(m.cache_format()), lat_b_(ctxp::latent_row_bytes(fmt_)), idx_b_(ctxp::index_row_bytes(fmt_)) {}
    // ops_kernels.cpp
    ~KernelOps() override;
    bool init(uint64_t extra_fixed, std::string& err);
    bool shared_scratch();
    /// The device bytes of a session's fixed region of card `card`'s pool (init): the layers' positions, each of the card's
    /// layers' window ring, its kv-source layers' compressor state, and `extra_fixed` bytes of the session's own rows.
    static uint64_t fixed_bytes(const DsModel& m, int card, uint64_t extra_fixed);

    // each kv-source layer's latents and index keys, in layer order
    template <class Fn>
    void each_cache(int64_t positions, Fn fn) const {
        for (int il = 0; il < g_.n_layers; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            const uint64_t rows = (uint64_t) positions / (uint64_t) g_.compress_ratio[(size_t) il] + 1;
            fn(comp_kv_[(size_t) il], rows * lat_b_);
            fn(comp_ik_[(size_t) il], rows * idx_b_);
        }
    }
    size_t cache_bytes(int64_t positions) const override;
    bool copy_prefix(const LayerOps& from, int64_t positions, void* src_stream, void* dst_stream, std::string& err) override;
    bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) override;
    bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) override;
    size_t turn_bytes() const override;
    void turn_regions(std::vector<core::DeviceRegion>& out) const override;

    void turn_restored() override { win_n_ = 0, undo_n_ = 0; }
    void reset() override;

    void begin_token(int64_t, int n_tokens) override {
        heavy_.clear(), heavy_layers_ = 0;   // lab
        settle();
        if (tier_) tier_->begin_token(n_tokens);
    }
    void nan_report(int64_t pos, int n_tokens) override;
    /// lab: LAB_NAN=2: a layer's rows as this window computes them: the inputs and the processor's rows are looked at here, the card's by it.
    struct NanLayer { int T = 0, planned = 0; int32_t id[64]; const uint8_t* dev[64]; };
    std::vector<NanLayer> nan_;
    unsigned long long* nan_mask_ = nullptr;   // mapped: [layer] the card's rows, [n_layers + layer] the sum's
    int nan_said_ = 0;
    void nan_places(int il, const core::ExpertTier::Lookup& lk, bool reading, const char* what);   // does every expert the processor has just computed still own its place?
    static bool nan_on() { static const bool on = [] { const char* v = std::getenv("LAB_NAN"); return v != nullptr && std::atoi(v) >= 2; }(); return on; }
    void nan_inputs(int il, int T, int planned);
    void nan_host(const char* what, int il, const core::ExpertTier::Lookup& lk, const int* start, const int* row, const float* rows, bool reading);
    void nan_card(int il, int T, const core::ExpertTier::Lookup& lk, const int* uidx, const float* out, void* stream);
    void end_window() override {
        settle();
        if (tier_) {
            for (const auto& p : tier_->peers()) {
                if (p) {
                    std::string e;
                    (void) p->finish(nullptr, e);
                }
            }
            tier_->pump(-1, core::ExpertTier::kAllPieces);
        }
    }
    bool attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                         void* stream, std::string& err) override;
    bool attention_part(LayerOps& lead, int part, int r0, int il, int64_t pos0, int n_tokens, const float* x, float* out, void* stream, std::string& err) override;
    AttnCaches caches();
    std::string lab_state(int64_t positions) override;
    bool open_batch(int max_tokens, std::string& err) override;
    void close_batch() override;
    bool batch_open(std::string& err) const;

    bool compress_batch(int il, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) override {
        if (!ensure_positions(pos0 + n_tokens, err) || !batch_open(err)) return false;
        batch_->part(0, 0, caches());
        return batch_->compress_only(il, pos0, n_tokens, x, stream, err);
    }
    bool stage_token(int64_t pos, int T, void* stream, std::string& err) override;
    void commit_window(int64_t next_pos, void* stream) override;
    void set_as_window(bool on) override { as_window_ = on; }
    int64_t backed_positions() const override { return backed_positions_; }
    bool commit_unjudged(void* stream) override;
    bool attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override;

    bool shared_expert_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, T, x, out, stream, err);
    }
    bool graph_capable() const override { return true; }
    bool ensure_positions(int64_t positions, std::string& err) override;
    bool kv_pool_short() const override { return pool_short_; }

    void trim_positions() override { trim_to(m_.keep_positions(backed_positions_, card_)); }
    void trim_to(int64_t keep) override;
    bool mirror_rows(bool out, int64_t pos, int n, uint8_t*& host, void* stream, std::string& err) override;
    bool mirror_window_lists(bool out, int rows, int64_t end, uint8_t*& host, void* stream, std::string& err) override;
    bool mirror_chunk_lists(bool out, int rows, int64_t end, uint8_t*& host, void* stream, std::string& err) override;
    uint64_t kv_backing() const override;
    uint64_t kv_pool_held() const override;
    uint64_t kv_growth(int64_t positions) const override;
    bool stage_positions(int64_t pos0, int T, void* stream);
    bool attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream,
                   std::string& err) override;
    // ops_kernels_attn.cpp
    CompressArgs compress_args(int il);
    bool attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err);
    bool attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                        const float* x, float* out, void* stream, std::string& err) override;
    const int32_t* window_positions(const int32_t* pos, int rows, void* stream) override;

    void* fixed_extra() const override { return extra_; }
    bool attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
                   const float* x, float* out, void* stream, std::string& err);
    Staging staging() const { return expert_staging(m_); }
    core::ExpertTier::Reserve tier_reserve() const { return m_.tier_reserve(card_); }
    bool ensure_staging(std::string& err) override;
    bool ensure_tier(std::string& err);

    core::ExpertTier* expert_tier(std::string& err) override { return ensure_tier(err) ? tier_.get() : nullptr; }
    void stage_rows(int T, const float* x, void* stream) override;

    void stage_ids(int T, const int32_t* ids, void* stream) override {
        copy_words(ids, d_ids_host_, T * g_.n_used, stream);   // after the rows: the host goes on once all of them landed
    }
    bool routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                        std::string& err) override;
    bool routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream,
                               std::string& err) override;
    bool routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_out,
                                  void* stream, std::string& err) override;
    // ops_kernels_routed.cpp
    bool routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                              std::string& err) override;
    void set_routed_overlap(bool (*fn)(void*), void* ctx) override {
        overlap_fn_ = fn;
        overlap_ctx_ = ctx;
    }
    void set_next_head(bool (*fn)(void*), void* ctx) override {
        next_fn_ = fn;
        next_ctx_ = ctx;
    }
    void next_head(int tl, bool copies, cudaStream_t st);
    bool await_ids(cudaStream_t st, int n_ids, bool blocked = false);
    int32_t* wants_out() override { return sc_->d_wants_host; }
    float* logits_out() override { return sc_->d_logits_host; }
    float* early_out(int il) override { return sc_->d_early_host ? sc_->d_early_host + (size_t) il * sc_->early_rows * g_.n_expert : nullptr; }
    void ask_early(int il, int T);   // lab
    void set_named() override { named_ = true; }
    void set_plan(const int32_t* ids) override;
    bool plan_loaded_ = false;
    void set_far(FarShared* far) override { far_ = far; }
    void far_send(int il, int T, const float* x, void* stream) override;
    void set_behind(void* event) override { behind_ = static_cast<cudaEvent_t>(event); }
    void set_two_windows(bool on) override { two_windows_ = on; }
    const std::vector<int32_t>* heavy_choices(int layers) const override { return heavy_layers_ == layers ? &heavy_ : nullptr; }
    bool two_windows_ = false;
    FarShared* far_ = nullptr;            // lab: LAB_FAR
    cudaStream_t far_in_ = nullptr;       // the results that come in, beside the experts
    cudaEvent_t far_ev_[2] = {};
    cudaEvent_t behind_ = nullptr;
    const int32_t* plan_ids_ = nullptr;   // lab: LAB_PLAN
    bool planned_window(int il, int T, const float* w, float* out, float* shared_out, void* stream, std::string& err);
    /// lab: LAB_PLAN_LATE=1: in planned windows the experts that RAM holds join the next layer's sum. The processor then has a layer's time for them and the card waits for none of
    /// it. Not from a card's last layer: there is no sum behind it that could take them.
    static bool plan_late() {
        static const bool on = [] { const char* v = std::getenv("LAB_PLAN_LATE"); return v != nullptr && v[0] == '1'; }();
        return on;
    }
    static float late_most() {   // LAB_LATE_MOST=x: one that carries this part of its token's weight or more is waited for all the same
        static const float x = [] { const char* v = std::getenv("LAB_LATE_MOST"); return v != nullptr ? (float) std::atof(v) : 2.f; }();
        return x;
    }
    bool late_open_ = false;   // the last layer left its experts from RAM to the next one's sum: the pool may still be at them
    bool named_ = false;   // lab: LAB_WARM: this layer's head names the next layer's experts
    void set_ghost(const Ghost* g) override { ghost_ = g; }
    static float late_ram() {
        static const float x = [] { const char* v = std::getenv("LAB_LATE_RAM"); return v != nullptr ? (float) std::atof(v) : 0.f; }();
        return x;
    }
    void set_late(bool on) override;
    void stage_routes(int T, const int32_t* ids, const float* w, void* stream) override {
        if (sc_->d_rw_host == nullptr) return stage_ids(T, ids, stream);
        deepseek41::stage_routes(ids, w, d_ids_host_, sc_->d_rw_host, T * g_.n_used, stream);
    }
    bool ghost_go() override;
    bool ghost_layer(int il, int T, bool compute, const float* w, float* out, float* shared_out, void* stream, bool& on, std::string& err) override;
    bool ghost_window(int il, int T, bool compute, const float* w, float* out, float* shared_out, void* stream, bool& on, std::string& err);
    bool ghost_wait(int il, int T, core::ExpertTier::Lookup& lk, const int* start, const int* tok, const int* row, std::string& err);
    void ghost_keep(int il, int T, const float* w, const float* out, void* stream);
    void ghost_back(int il, int T, void* stream);
    bool ghost_buffers(std::string& err);
    bool launch_share(int il, const kernels::NativeExpertLayout& L, const core::ExpertTier::Lookup& lk, const void* act, int& nhits, void* stream,
                      std::string& err);
    void learn_wants(int tl, int T, const int32_t* ids, int k);   // lab
    void take_wants(int T);
    void lab_quiet(int il) const;
    // lab: LAB_SIZES
    struct SizeNote {
        std::vector<int32_t> ids;
        bool out = false;
    };
    static constexpr size_t kSizeFloats = 256;
    std::vector<SizeNote> size_;
    float *size_host_ = nullptr, *lab_zero_ = nullptr;
    void size_note(int il, int T);
    float* size_out(int il);
    int32_t want_[kLookupK] = {};   // the window's wishes, taken before a look ahead writes its own
    int n_want_ = 0;
    void take_choices(int il, int T);   // lab: LAB_RULE=1: what the router chose, by place, computed or left out
    int32_t choice_[kLookupK] = {};
    int n_choice_ = 0;
    std::vector<int32_t> heavy_;   // lab: LAB_SEE_LEARN: the window's heavy choices on this card, row << 20 | layer * n_expert + expert
    int heavy_layers_ = 0;         // the layers they come from
    uint8_t want_heavy_[kLookupK] = {};
    bool routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                    std::string& err);
    bool shared_expert(int il, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, 1, x, out, stream, err);
    }
    bool shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err);
    void set_adapter(int adapter) override { adapter_ = adapter; }
    void stage_adapters(std::span<const int32_t> rows, void* stream) override;
    void adapt_window(int il, At at, const float* x, float* y, int rows, void* stream) override { adapt(il, {{at, y}}, x, rows, 0, stream); }
    bool adapts_chunk(int il, At at) const override { return adapter_ >= 0 && m_.adapters()->host(place_of(il, at), adapter_) != nullptr; }
    void adapt_chunk(int il, At at, const float* x, float* y, int64_t rows, void* stream) override;

private:
    /// The rows layer `il`'s caches hold for `positions` positions.
    int64_t rows_of(int il, int64_t positions) const { return (int64_t) ctxp::cache_rows(positions, g_.compress_ratio[(size_t) il]); }
    /// What `to` queues from now on runs after what `from` has queued so far (a branch's fork or join).
    static bool after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
    }
    bool shared_iws(size_t bytes);
    /// An adapter of the window's rows changes `at`.
    bool touched(int il, At at) const { return adapted_ && m_.adapters()->touches(place_of(il, at)); }
    /// A window's steps on scratch CardScratch::ad_z[region].
    void adapt(int il, std::initializer_list<std::pair<At, float*>> to, const float* x, int rows, int region, void* stream);
    bool alloc(void** p, size_t bytes);
    static bool oom(std::string& err);

    const DsModel& m_;
    const int card_, dev_;      // the card this instance runs, and its CUDA device (0 and the main device with one card)
    const int tier_lo_;         // the global layer its tier's layer 0 covers: a call's tier index is il - tier_lo_
    const Geometry& g_;
    std::unique_ptr<AttnBatch> batch_;
    std::vector<void*> allocs_;
    std::vector<uint8_t*> ring_, comp_kv_, comp_ik_;
    std::vector<core::PooledKv> pk_;   // [layer] a kv-source layer's comp_kv_ and comp_ik_, counted in rows
    core::PooledKv fixed_;             // the conversation's rings, compressor state and positions (and the session's add_fixed)
    std::shared_ptr<CardScratch> sc_;  // the card's scratch every session's ops share
    void* extra_ = nullptr;            // the session's own bytes of fixed_ (make_kernel_ops' extra_fixed)
    int64_t backed_positions_ = 0;
    bool pool_short_ = false;          // the last ensure_positions found the KV pool or device short of room
    bool lent_here_ = false;   // ensure_positions lent the tier's slots; stage_token takes back what is left
    int ctx_ = 0;
    CacheFormat fmt_ = CacheFormat::Fp8;   // the caches' rows (--kv)
    uint64_t lat_b_ = 0, idx_b_ = 0;       // a compressed row's and an index key's bytes
    std::vector<float*> st_kv_, st_sc_;
    float* freq_[2] = {nullptr, nullptr};
    RopeTable rope_[2];
    // the attention's branches beside the query path: the window latent then the selection; the compressor and the
    // indexer's head weights
    cudaStream_t br_[2] = {nullptr, nullptr};
    cudaEvent_t br_ev_[6] = {};
    void *xq_ = nullptr, *xq2_ = nullptr, *cws_ = nullptr, *iws_ = nullptr;
    std::shared_ptr<void> iws_hold_;   // the card's shared workspace iws_ points into
    float *kvraw_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *attn_ = nullptr, *oa_ = nullptr, *mws_ = nullptr;
    void *ex_plan_ = nullptr, *d_plan_host_ = nullptr, *ex_xq_ = nullptr, *ex_xf32_ = nullptr, *ex_scr_ = nullptr;
    void* ex_plan2_ = nullptr;
    float* ex_rows_ = nullptr;
    ExpertPlan* h_plan_ = nullptr;
    float *h_x_ = nullptr, *h_rows_ = nullptr, *d_rows_ = nullptr, *d_x_host_ = nullptr;
    int32_t *h_ids_ = nullptr, *h_pos_ = nullptr, *d_ids_host_ = nullptr;
    uint32_t *h_join_ = nullptr, *d_join_ = nullptr, *d_peer_join_ = nullptr;   // weighted-sum join words (mapped host / local VRAM)
    int64_t staged_pos_ = -1;
    std::shared_ptr<core::ExpertTier> tier_;
    static constexpr int kMaxK = 8;                 // routed experts of a token
    float *sh_g_ = nullptr, *sh_u_ = nullptr, *sh_h_ = nullptr;
    void *sh_q1_ = nullptr, *sh_q2_ = nullptr;
    static constexpr int kPosStride = 4 * kMaxT;   // per layer: pos, window start, window rows, visible compressed rows
    std::vector<void*> cws_l_;                      // [layer] compressor workspace of a window, kept until its commit
    int staged_T_ = 1;
    int adapter_ = -1;       // the conversation's
    bool adapted_ = false;   // the window's rows have adapters
    int win_n_ = 0;
    bool as_window_ = false;   // lab: LAB_PIPE: the one row staged is a guess
    int undo_n_ = 0;           // lab: the rows of the window that commit_unjudged took in last, from undo_pos0_ on; what they brought is in undo_ws_ [layer], laid out as a compressor workspace
    int64_t undo_pos0_ = 0;
    int32_t* undo_pos_ = nullptr;
    std::vector<float*> undo_ws_;
    int64_t win_pos0_ = 0;
    int32_t *dpos_ = nullptr, *ids_ = nullptr, *idn_ = nullptr, *cand_ = nullptr, *cand_n_ = nullptr;
    bool (*overlap_fn_)(void*) = nullptr;
    bool (*next_fn_)(void*) = nullptr;
    void* next_ctx_ = nullptr;
    bool gap_marked_ = false;   // next_head put the copies' mark in front of the next layer already
    // lab: the look ahead
    const Ghost* ghost_ = nullptr;
    LateRows late_ram_{};       // LAB_LATE_RAM: the last layer's late rows, still being computed
    int late_ram_n_ = 0;        // how many experts (0: nothing is out)
    bool late_ram_on_ = false;
    // lab: a layer's books (the experts that earned a place on the card, the copies there, the wishes of the background loader): done by the host once
    // the next layer is launched, not before (LAB_BOOKS=0: at once, as it was)
    struct Books {
        bool open = false, promote = false;
        int tl = 0, T = 0, n = 0, pieces = 0;
        int32_t ids[core::ExpertTier::kMaxK];
        core::ExpertTier::Lookup lk;
    } books_;
    void keep_books(int tl, int T, const core::ExpertTier::Lookup& lk, const int32_t* ids, int n, bool promote, int pieces, cudaStream_t st);
    void settle();
    float *gh_x2_ = nullptr, *gh_coef_ = nullptr, *gh_w_ = nullptr, *gh_sum_ = nullptr, *gh_zero_ = nullptr;
    bool late_buffers(std::string& err);   // lab: LAB_LATE
    float *late_acc_ = nullptr, *late_w_ = nullptr, *late_zero_ = nullptr;
    std::vector<uint8_t> late_used_;       // [layer] late parts wait for its sum
    struct LatePart { int from, to; float w[4]; };   // LAB_LATE_HC: the part of layer `from` and how much of it each stream holds by now
    std::vector<LatePart> late_parts_;
    float late_post_[4] = {};
    bool late_carry(int il, void* stream, std::string& err);
    int32_t* gh_sel_ = nullptr;
    std::vector<float> gh_x_;
    std::chrono::steady_clock::time_point gh_t0_{};
    double gh_ms_ = 3.0;   // what a layer's reads usually take
    void* overlap_ctx_ = nullptr;
};

/// lab: LAB_TRACE (ops_kernels_lab.cpp): the experts of a layer of a decode window, written down
void lab_trace(int il, int rows, int k, int width, const int32_t* ids, const float* x, int n_expert, const float* logits);

}  // namespace basalt::models::deepseek41
