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
#include "models/deepseek41/loop_adapter.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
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
    float *lora_sc = nullptr, *lora_sc_br = nullptr;
    // the experts' staging, made with the card's tier
    bool experts = false;
    bool has_exl3 = false, has_gguf = false, has_v8 = false;
    void *ex_plan = nullptr, *ex_plan2 = nullptr, *ex_xq = nullptr, *ex_xf32 = nullptr, *ex_scr = nullptr, *d_plan_host = nullptr;
    float* ex_rows = nullptr;
    ExpertPlan* h_plan = nullptr;
    int32_t *h_ids = nullptr, *d_ids_host = nullptr;
    uint32_t *h_join = nullptr, *d_join = nullptr;   // the word a layer's weighted sum waits for (mapped)
    uint32_t join_seq = 0;                           // the value it was last armed with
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
    bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) override;
    bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) override;
    size_t turn_bytes() const override;
    void turn_regions(std::vector<core::DeviceRegion>& out) const override;

    void turn_restored() override { win_n_ = 0; }
    void reset() override;

    void begin_token(int64_t, int n_tokens) override {
        if (tier_) tier_->begin_token(n_tokens);
    }
    void end_window() override {
        if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
    }
    bool attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                         void* stream, std::string& err) override;
    bool open_batch(int max_tokens, std::string& err) override;
    void close_batch() override;
    bool batch_open(std::string& err) const;

    bool compress_batch(int il, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) override {
        return ensure_positions(pos0 + n_tokens, err) && batch_open(err) && batch_->compress_only(il, pos0, n_tokens, x, stream, err);
    }
    bool stage_token(int64_t pos, int T, void* stream, std::string& err) override;
    void commit_window(int64_t next_pos, void* stream) override;
    bool attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override;

    bool shared_expert_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, T, x, out, stream, err);
    }
    bool graph_capable() const override { return true; }
    void set_loop_state(int pass, bool lora_active) override {
        loop_pass_ = pass;
        loop_lora_ = lora_active;
        if (batch_) batch_->set_loop_state(pass, lora_active);
    }
    bool ensure_positions(int64_t positions, std::string& err) override;
    bool kv_pool_short() const override { return pool_short_; }
    uint64_t kv_floor_bytes(int64_t positions) const override;

    void trim_positions() override { trim_to(m_.keep_positions(backed_positions_, card_)); }
    void trim_to(int64_t keep) override;
    uint64_t kv_backing() const override;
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
    // The card's expert staging (made with its tier, once for every session): its buffers' bytes, by the pack's layer kinds.
    struct Staging {
        bool exl3 = false, gguf = false, v8 = false;
        size_t xq = 0, xf32 = 0, scr = 0, rows = 0, plan = 0;
    };
    Staging staging() const {
        const int rows = m_.batch_rows();
        const int routed = rows * g_.n_used;
        Staging st;
        for (const ExpertLayer& el : m_.pack().experts) {
            const bool ex = layer_is_exl3(el);
            st.exl3 = st.exl3 || ex;
            st.gguf = st.gguf || !ex;
            st.v8 = st.v8 || el.has_per_expert();
        }
        st.plan = (size_t) (st.v8 ? kMaxPlanBuckets : 1) * kPlanSlotBytes;
        st.scr = kernels::native_expert_scratch_bytes(routed, g_.n_ff_exp);
        if (st.exl3) st.scr = std::max(st.scr, kernels::exl3_expert_scratch_bytes(routed, g_.n_embd, g_.n_ff_exp));
        st.xq = st.gguf ? kernels::native_q8_1_bytes(g_.n_embd, rows) : 0;
        st.xf32 = st.exl3 ? (size_t) rows * (size_t) g_.n_embd * sizeof(float) : 0;
        st.rows = (size_t) routed * g_.n_embd * 4;
        return st;
    }
    // What the card's expert tier leaves free beside its slots.
    core::ExpertTier::Reserve tier_reserve() const {
        const prefillp::Dims d = m_.prompt_dims();
        uint64_t mod_room = d.stq_dq_bytes > 0 ? kStqModuleRoom : kModuleRoom;
        if (m_.loop_active() && card_ == m_.head_card()) {
            const uint64_t extra_passes = (uint64_t) std::max(1, m_.loop_adapter()->passes() - 1);
            mod_room += (uint64_t) std::clamp(m_.sessions(), 1, 8) * extra_passes * (32ull << 20);
        }
        core::ExpertTier::Reserve r;
        // the caches of one full-context conversation grow into the reserve beside the copies (the slots' caches beside it
        // come from the KV pool as they grow, the tier giving its copies way); a prompt borrows the copies; a card of a
        // split counts only its own layers' caches, and the image encoder opens with the first card's tier alone
        r.copies = m_.context_bytes(card_) + mod_room;
        // beside the homes a prompt keeps the full context's caches and a kHomeChunk chunk, and a shorter prompt (whose
        // caches are small) the largest chunk the context allows
        const uint64_t prompt_room = std::max(m_.context_bytes(card_) + prefillp::workspace_bytes(d, prefillp::kHomeChunk),
                                              prefillp::workspace_bytes(d, std::min(prefillp::kMaxChunk, ctx_)));
        r.homes = prompt_room + prefillp::ahead_bytes(d) + prefillp::kMargin + mod_room +
                  (card_ == 0 && m_.pack().vision.bytes ? kVisionRoom : 0);
        r.beside_homes = prefillp::workspace_bytes(d, prefillp::kShortChunk) + prefillp::kShortMargin;
        r.modules = mod_room;
        return r;
    }
    // the tier's least placement and the staging made before it (each buffer counted at the driver's 2 MiB rounding)
    uint64_t kv_floor_after() const override {
        const auto up = [](size_t b) { return (uint64_t) (b + (2u << 20) - 1) / (2u << 20) * (2u << 20); };
        uint64_t staged = 0;
        if (!sc_->experts) {
            const Staging st = staging();
            staged = up(st.xq) + up(st.xf32) + up(st.scr) + up(st.rows) + 2 * up(st.plan);
        }
        return staged + core::ExpertTier::least_free(m_.tier_spec(card_), tier_reserve());
    }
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
    void await_ids(cudaStream_t st, int n_ids);
    bool routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                    std::string& err);
    bool shared_expert(int il, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, 1, x, out, stream, err);
    }
    bool shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err);

private:
    uint8_t* active_ring(int il) const {
        if (loop_pass_ >= 1 && (size_t) loop_pass_ < pass_ring_.size() &&
            (size_t) il < pass_ring_[(size_t) loop_pass_].size() && pass_ring_[(size_t) loop_pass_][(size_t) il])
            return pass_ring_[(size_t) loop_pass_][(size_t) il];
        return ring_[(size_t) il];
    }
    const DsLayerLoRA* active_lora(int il) const {
        return loop_lora_ && m_.loop_adapter() ? m_.loop_adapter()->lora_for(il) : nullptr;
    }
    /// The rows layer `il`'s caches hold for `positions` positions.
    int64_t rows_of(int il, int64_t positions) const { return (int64_t) ctxp::cache_rows(positions, g_.compress_ratio[(size_t) il]); }
    /// What `to` queues from now on runs after what `from` has queued so far (a branch's fork or join).
    static bool after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
    }
    bool shared_iws(size_t bytes);
    bool alloc(void** p, size_t bytes);
    static bool oom(std::string& err);

    const DsModel& m_;
    const int card_, dev_;      // the card this instance runs, and its CUDA device (0 and the main device with one card)
    const int tier_lo_;         // the global layer its tier's layer 0 covers: a call's tier index is il - tier_lo_
    const Geometry& g_;
    std::unique_ptr<AttnBatch> batch_;
    std::vector<void*> allocs_;
    std::vector<uint8_t*> ring_, comp_kv_, comp_ik_;
    std::vector<std::vector<uint8_t*>> pass_ring_;   // [pass][layer] extra SWA rings for loop passes >= 1
    int loop_pass_ = 0;
    bool loop_lora_ = false;
    float *lora_sc_ = nullptr, *lora_sc_br_ = nullptr;
    std::vector<core::PooledKv> pk_;   // [layer] a kv-source layer's comp_kv_ and comp_ik_, counted in rows
    core::PooledKv fixed_;             // the conversation's rings, compressor state and positions (and the session's add_fixed)
    std::shared_ptr<CardScratch> sc_;  // the card's scratch every session's ops share
    void* extra_ = nullptr;            // the session's own bytes of fixed_ (make_kernel_ops' extra_fixed)
    int64_t backed_positions_ = 0;
    bool pool_short_ = false;          // the last ensure_positions found the KV pool short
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
    uint32_t *h_join_ = nullptr, *d_join_ = nullptr;   // the word a layer's weighted sum waits for (mapped)
    int64_t staged_pos_ = -1;
    std::shared_ptr<core::ExpertTier> tier_;
    static constexpr int kMaxK = 8;                 // routed experts of a token
    float *sh_g_ = nullptr, *sh_u_ = nullptr, *sh_h_ = nullptr;
    void *sh_q1_ = nullptr, *sh_q2_ = nullptr;
    static constexpr int kPosStride = 4 * kMaxT;   // per layer: pos, window start, window rows, visible compressed rows
    std::vector<void*> cws_l_;                      // [layer] compressor workspace of a window, kept until its commit
    int staged_T_ = 1;
    int win_n_ = 0;
    int64_t win_pos0_ = 0;
    int32_t *dpos_ = nullptr, *ids_ = nullptr, *idn_ = nullptr, *cand_ = nullptr, *cand_n_ = nullptr;
};

}  // namespace basalt::models::deepseek41
