// src/models/deepseek41/prefill_ffn_internal.hpp - PrefillFfnImpl, the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: a chunk groups (token, slot) pairs by expert. The MMQ products (gate/up, clamped SwiGLU, down) run on all
// the expert's rows together. The first two groups can take weights copied from pinned RAM during attention. Staging
// of later launches overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare); in a short chunk
// the CPU also takes RAM experts with few rows. Their rows join the main card's before the weighted sum. Shared: the dense
// matvec over columns of up to eight tokens.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/core/lab_queue_reads.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/many_rows.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/iq1s_tiles.hpp"
#include "basalt/prefill/moe_iq.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/prefill_reads.hpp"
#include "basalt/prefill/moe_stq.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

namespace prefill_ffn_detail {

using prefillp::kStageExperts;
using prefillp::kSharedRows;
constexpr int kCpuRows = 8;         // a RAM expert with this few rows in a short chunk may stay on the CPU
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail
constexpr int kStqChunkRows = 2048; // row sub-chunk for STQ/EXL3 FP16 GEMM (fits inside xq1_/xq2_/gu_)
constexpr int kStqFusedRows = 24;   // experts with <= this many rows run fused exl3_expert_grouped (avoids 70 MiB FP16 materialization)

struct CpuRows {
    std::vector<kernels::cpu::ExpertJobMulti> jobs;
    std::vector<int32_t> act_tokens, pair;   // distinct input tokens, then one (token, slot) pair per output

    void add(const Geometry& g, const PromptHost& host, const uint8_t* blob, const std::vector<int32_t>& pairs,
             std::vector<int32_t>& tok_row);
    void run(const PromptHost& host, const kernels::cpu::NativeFmt& fmt, kernels::cpu::ExpertPool& pool,
             bool parallel_quant = false);
};

struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

// Both products must stay inside the blob to use per-expert pointers without staging padding.
inline bool direct_weights(const ExpertLayer& layer, const Geometry& g) {
    namespace mmq = basalt::prefill::mmq;
    return mmq::read_past_bytes(layer.gu_type, g.n_embd) == 0 && mmq::read_past_bytes(layer.d_type, g.n_ff_exp) == 0;
}

// The scale tails of a launch's experts (NVFP4 only), either via per-expert device pointers or strided staging blobs.
inline basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs,
                                                    const uint8_t* blobs, const int32_t* bounds, int n) {
    basalt::prefill::mmq::ClampedTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

inline ExpertTails tails_of(const ExpertLayer& el, const void* const* w_ptrs, const uint8_t* blobs,
                            const int32_t* bounds, int n, bool scale_down = true) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    t.scale_down = scale_down;
    return t;
}

inline ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    return tails_of(el, nullptr, blobs, bounds, n, true);
}

}  // namespace prefill_ffn_detail
using namespace prefill_ffn_detail;

class PrefillFfnImpl final : public PrefillFfn {
public:
    PrefillFfnImpl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), g_(m.geo()), ops_(&ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    // prefill_ffn.cpp
    ~PrefillFfnImpl() override;
    void* attention_loan() const override {
        return peer_windows_ ? rows_ : nullptr;
    }
    bool init(std::string& err, bool peer_windows);
    bool prime_files(int il, int rows, std::string& err) override;
    void chunk_layers(const std::vector<int>& tokens) override;
    void lab_rows(const int32_t* tokens, int n_tokens, int64_t pos0, bool more = false) override;
    bool prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x, std::string& err, const float* w = nullptr) override;
    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override;
    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override;
    void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) override;
    void set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) override;
    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override;
    void detach() override;
    bool rebind(LayerOps& ops, std::string& err) override;
    bool enable_dual(std::string& err) override;
    void disable_dual() override;
    bool dual_enabled() const override { return dual_ready_; }
    bool can_dual_ahead(int T0) const override;
    bool quantize_routed_input(int layer, int n_tokens, const float* x, int slot, void* stream,
                               std::string& err) override;
    bool prepare_routed_slot(int layer, int n_tokens, const int32_t* ids, int slot, void* stream,
                             std::string& err) override;
    bool routed_dual(int layer, int T0, int T1, void* stream, std::string& err) override;
    void finish_dual_slot(int slot, int n_tokens, const float* weights, float* out, void* stream) override;
private:
    friend struct PromptShared;   // adapter_parity.cpp
    // prefill_ffn_stq.cpp
    bool routed_stq(int il, int T, const float* x, bool x_pre_staged, const float* w, float* out,
                    cudaStream_t st, std::string& err);

    struct Share {
        CpuRows cpu;
        bool cpu_err = false;
        std::vector<kernels::cpu::ManyRows::Expert> many;   // lab: LAB_CPU_MANY: whole experts, all their rows at once
        std::vector<float> many_w;                          // their weights, [T][k], where the rows come back summed by token
        size_t many_rows = 0;                               // the rows that come back
        bool many_sum = false, many_ok = true;
        double many_in = 0.0, many_run = 0.0;               // ms: the inputs' way to the host, the computing
        bool prefix_rows = false;
        int64_t cpu_at = 0;                      // the CPU rows' first row in the layer's rows
        bool peer = false;                       // the second card took a share
        const float* peer_acc = nullptr;         // non-null when PeerShare reduced into [T, n_embd] on main
        int layer = -1;                          // whose (the tier's layer): the share of that card joins it
        prefill::PeerShare* peer_share = nullptr;
        void* peer_stream = nullptr;
        std::thread cpu_thread;
        void join() {
            if (cpu_thread.joinable()) cpu_thread.join();
        }
        ~Share() {
            join();
            if (peer && peer_share) {
                std::string ignored;
                (void) peer_share->join(peer_stream, ignored);
                peer = false;
            }
        }
    };

    // Orders the main stream behind the peer card's row copies when routed_stq leaves through an early return: the
    // weighted sum must not read rows the second card has not delivered yet. Analogous to Share::~Share().
    struct StqPeerGuard {
        StqPeerPrefill* sp = nullptr;
        void* stream = nullptr;
        bool armed = false;
        ~StqPeerGuard() {
            if (!armed) return;
            armed = false;
            std::string ignored;
            (void) sp->join(stream, ignored);
        }
        void disarm() { armed = false; }
    };
    // prefill_ffn_ahead.cpp
    StqPeerPrefill* stq_peer_for(int tl) const;
    const prefill::ShareRates* stq_share_rates_for(int tl) const;
    prefill::PeerShare* active_share(int tl) const;

    bool has_share() const { return (tier_ && tier_->peer_share()) || split_share_ != nullptr; }
    prefill::PeerShare::Layer share_layer(int il) const;
    bool start_peer(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h, const float*& peer_acc,
                    void* stream, std::string& err, void* input_ready_event = nullptr);
    std::vector<int> peer_order(int tl) const;
    void prepare_peer(int il);
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0, bool use_lead = false) const;
    bool ensure_cpu_rates(int il, prefillp::CpuPrefillRates& out);
    bool wait_cpu_rows(std::string& err);
    bool plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err,
                    void* input_ready_event = nullptr);
    bool finish_share(Share& s, void* stream, std::string& err, void* rows_over = nullptr);
    bool start_many(Share& s, int tl, int T, const float* x, int64_t at, int32_t* map_h);   // lab: LAB_CPU_MANY (prefill_ffn_lab.cpp)
    bool finish_many(Share& s, void* rows_over, std::string& err);
    static void lab_join(Share& s);
    bool lab_skip(int il, int T, const float* w, bool staged, std::vector<std::vector<int32_t>>& by, std::vector<int>& used, int32_t* map_h,
                  cudaStream_t st, std::string& err);
    void lab_order(int il, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used);
    static double lab_cpu_row_ms();
    bool lab_cpu_share(int il, int T, const float* w, const std::vector<std::vector<int32_t>>& by, const std::vector<int>& used, Share& s,
                       std::vector<uint8_t>& stays, std::vector<int32_t>& tok_row, std::string& err);
    void plan_peer();
    bool start_ahead();
    void release_done(bool wait_oldest);
    bool wait_ready(int64_t seq, std::string& err);
    bool ahead_buffers();
    int group_copy_blobs(int64_t seq) const;
    bool can_issue_next(int max_layer = -1) const;
    bool issue_next(std::string& err);
    bool routed_ahead(int il, int T, const float* x, const float* w, float* out, cudaStream_t st,
                      std::string& err, cudaEvent_t input_ready);
    cudaError_t stop_prefetch();
    void prefetch_loop(int nl);
    // prefill_ffn.cpp
    bool iq_layer(const ExpertLayer& el) const;
    int iq_vram_slice_tokens(int T) const;
    bool all_vram_iq(int il, int T) const;
    bool chunk_all_vram_iq(int T) const;
    basalt::prefill::iq::Geom iq_geom(int il, const ExpertLayer& el, const kernels::NativeExpertLayout& L) const;
    bool stage_next(int il, std::string& err);
    bool reads_ahead(int T) const;
    void dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream);

    template <class P>
    bool dev(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    LayerOps* ops_ = nullptr;
    core::ExpertTier* tier_ = nullptr;
    bool tier_tried_ = false;
    prefill::PeerShare* split_share_ = nullptr;
    prefill::ShareRates split_rates_{};
    StqPeerPrefill* split_stq_ = nullptr;
    prefill::ShareRates split_stq_rates_{};
    struct Stage {
        uint8_t *blobs = nullptr, *host = nullptr;
        int32_t* tok = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        const void **h_w_gu = nullptr, **h_w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
        int64_t blob_lo = 0, blob_hi = 0;
        cudaEvent_t back = nullptr;   // lab: what goes from it to RAM has left it
        void *plan = nullptr, *h_plan = nullptr;   // lab: LAB_TILES=2: the launch's chunks and tiles
    };
    /// lab: what a layer's groups share while experts change places (LAB_PROMPT_HEAT, LAB_COLDEST).
    struct LabLayer {
        bool heat = false;
        int swaps = 0;
        std::vector<int32_t> card_in, card_out, heat_in, heat_out;
        std::vector<uint8_t> stays;    // the processor and the other card read the places of the experts they compute until the layer's end
        std::vector<uint8_t> passed;   // the experts of the groups so far
        std::vector<uint8_t> moved;    // a swap has just sent them to RAM: their bytes are on their way on another stream than the file experts', so their places stay until the layer's end
    };
    /// lab: a group whose products are queued, for lab_keep_hot: `used` its experts, `from_file` those that were read for it, `destination` where expert q lies in the stage.
    struct LabGroup {
        int tl, nb;
        size_t bytes;
        const int* used;
        const std::vector<std::vector<int32_t>>& by;
        std::vector<int>& from_file;
        std::function<uint8_t*(int)> destination;
        Stage& stage;
        cudaStream_t stream;
    };
    void lab_heat(int tl, int T, LabLayer& ll);
    void lab_stays(const std::vector<std::vector<int32_t>>& by, const std::vector<int>& used, LabLayer& ll) const;
    bool lab_keep_hot(LabGroup& lg, LabLayer& ll, std::string& err);
    void lab_keep_hot_ahead(int tl, int e0, int G, size_t bytes, Stage& D, const std::vector<uint8_t>& away, LabLayer& ll, cudaStream_t st);
    bool lab_fits(int il, int e, bool ups, int nb, bool& on_card, int& staged) const;
    void lab_places(int il, const int* used, int nb, const bool* on_card, int stage, int* place, bool* here) const;
    void lab_free();
    Stage stage_[2];
    kernels::cpu::ManyRows many_;     // lab: LAB_CPU_MANY
    // lab: LAB_EARLY_UP=N: while the next layer's attention and router run, up to N experts that RAM holds and that this layer's rows would weigh the heaviest there cross into the two stages
    struct Up {
        int expert, stage, slot;
        const uint8_t* src;
    };
    std::vector<Up> up_;
    int up_layer_ = -1;
    bool early_up(int il, std::string& err);
    const Up* crossed(int il, int e) const {
        if (up_layer_ != il) return nullptr;
        for (const Up& u : up_)
            if (u.expert == e && tier_->locate(il - tier_lo_, e).pinned == u.src) return &u;
        return nullptr;
    }
    bool votes_there() const;
    std::vector<float> many_hw_;      // the layer's weights on the host, when the part that leaves out light experts has read them
    float* h_w_ = nullptr;            // lab: the same as they come with the routing (pinned), so that the host need not wait for what the card computes behind it
    bool w_staged_ = false;
    std::vector<std::vector<int32_t>> by_;   // each expert's pairs of the layer; kept from layer to layer for its memory
    cudaStream_t back_ = nullptr;     // lab: LAB_COLDEST: the copies from the card to RAM: the bus carries both directions at once
    cudaEvent_t sum_done_ = nullptr;   // lab: LAB_EARLY_UP: the layer's sum has read the map and the rows
    double link_rate() const;          // bytes a second over the card's bus, asked for once: it opens the driver's library
    cudaEvent_t out_ev_ = nullptr, in_ev_ = nullptr;   // lab: experts that change places: their slots are read, and written before
    prefillp::EarlyExperts early_;
    int early_layer_ = -1;
    std::vector<std::vector<int>> recent_;   // first main-card experts of each layer in the previous chunk
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr, x_f16_ev_ = nullptr;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    bool ids_x_f16_ready_ = false;
    uint64_t launch_ = 0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    double skip_ = 0.0;                             // lab: the part of the weight that may be left out of the chunk at work (LAB_PROMPT_SKIP, LAB_PROMPT_START)
    bool message_seen_ = false;                     // lab: the prompt read so far holds a message
    int64_t start_end_ = -1;                        // lab: where the part of the instructions read last ended
    std::vector<uint8_t> lab_mark_;                 // [row of the chunk] a special mark or one of the first words: the prompt shortcut spares it
    std::vector<std::vector<uint8_t>> on_peer_;     // [layer][expert] the second card computes it in a long chunk
    static constexpr int kAheadBlobs = prefillp::kAheadSlots * kStageExperts;
    static constexpr int kAheadDesc = 24;
    static int ahead_blobs() { return prefillp::ahead_slots() * kStageExperts; }   ///< the pool's, kAheadBlobs at most (lab: LAB_AHEAD)
    int64_t issued_ = 0, consumed_ = 0;
    uint8_t* ahead_pool_ = nullptr;
    Stage dstage_[kAheadDesc];
    int64_t ahead_blob_issued_ = 0;
    int64_t ahead_slot_owner_[kAheadBlobs] = {};
    int32_t *tok_all_ = nullptr, *bnd_all_ = nullptr;
    // read-ahead of the experts that only the file has
    std::thread pf_th_;
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    int64_t pf_ready_ = 0, pf_released_ = 0;   // ring pieces read; pieces whose copies are done
    bool pf_on_ = false, pf_stop_ = false, pf_failed_ = false;
    uint8_t* ring_ = nullptr;                  // the tier's PromptHost ring
    int64_t ring_pieces_ = 0;
    std::deque<std::pair<cudaEvent_t, int64_t>> pf_out_;   // copies out of the ring in flight: event, pieces done after it
    std::vector<cudaEvent_t> pf_events_;                  // events free for reuse
    std::vector<std::vector<int32_t>> pf_idx_;
    std::vector<std::vector<int>> pf_list_;
    std::vector<int64_t> pf_base_;             // [layer] the ring order's first piece of the layer
    int cap_;
    const int device_;    // the card this runs on (the main device with one card)
    const int tier_lo_;   // the global layer its tier's layer 0 covers: a tier call's index is il - tier_lo_
    bool peer_windows_ = false;
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    size_t slot_ = 0;
    std::vector<void*> dev_, pinned_;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    uint16_t* x_f16_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr, *h_ad_ = nullptr;
    size_t gu_bytes_ = 0;
    bool has_iq_ = false;
    void* iq_scr_ = nullptr;
    int32_t* iq_src_ = nullptr;
    const void** iq_blobs_d_ = nullptr;
    const void** iq_blobs_h_[2] = {nullptr, nullptr};
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t cpu_hrows_done_ev_ = nullptr;
    bool cpu_hrows_pending_ = false;
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    // Dual-chunk layer-major second-slot buffers (prefill_ffn_dual.cpp)
    void release_dual();
    bool dual_ready_ = false;
    std::vector<void*> dual_dev_, dual_pinned_;
    void* xq_tok1_ = nullptr;
    float* rows1_ = nullptr;
    int32_t *map1_ = nullptr, *tok_all1_ = nullptr, *bnd_all1_ = nullptr;
    int32_t *h_ids1_ = nullptr, *h_tok1_[2] = {nullptr, nullptr}, *h_map1_[2] = {nullptr, nullptr},
            *h_bnd1_[2] = {nullptr, nullptr};
    cudaEvent_t ids1_ev_in_ = nullptr, ids1_ev_out_ = nullptr;
    cudaEvent_t h_done1_[2] = {nullptr, nullptr};
    int ids1_staged_layer_ = -1, ids1_staged_tokens_ = 0;
    basalt::prefill::mmq::Context ctx_;
    basalt::prefill::iq1s::Context tiles_;   // lab: LAB_TILES=2, the IQ1_S experts' own kernels
    bool tiles_on_ = false;
    int stage_n_ = prefillp::kStageExperts;   // experts a launch stages (prefillp::stage_experts)
    bool has_stq_ = false, all_stq_ = false;
    bool has_pair1_ = false, need_exl3_dq_ = false;
    void* stq_scr_ = nullptr;
    int64_t stq_cap_rows_ = 0;
    int stq_max_group_ = 0;
    cublasHandle_t blas_ = nullptr;
    cudaStream_t dq_st_ = nullptr;
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    cudaEvent_t dq_done_[2] = {nullptr, nullptr}, dq_free_[2] = {nullptr, nullptr};
    void* stq_fused_scr_ = nullptr;
    StqFusedPlan *stq_fused_plan_ = nullptr, *h_fused_plan_ = nullptr;
    uint32_t *stq_v8_plan_ = nullptr, *h_v8_plan_ = nullptr;
    size_t stq_v8_plan_words_ = 0;
    int64_t stq_v8_max_rows_ = 0;
    uint64_t stq_stage_seq_ = 0, stq_dq_seq_ = 0;
    // Only the STQ path uses these banks. A bank is writable after the last H2D
    // from it, independently of the two device stages consumed by the kernels.
    core::FileReads stq_reads_;
    // The other packs' experts that neither a card nor the RAM tier holds.
    prefillp::PromptFileReads<core::FileReads> blob_reads_;
    bool read_blobs(const std::vector<core::FileReads::Blob>& blobs, std::string& err);
    // lab: LAB_NEXT=N: a layer's experts from the file go into the ring one after the other, as fast as its places are free again, so the drive
    // always has a full queue (before: 32 at a time, each time to the last piece). Behind them, up to N experts that the next layer will
    // probably ask for (those the prompts before used most), read while the cards end this layer and run the next one's attention. Once the
    // next layer's routing is known, what it does not need and is not begun is dropped
    struct Next {
        core::LabQueueReads::Job job;
        int layer = -1, expert = -1;   // whose bytes it holds or waits for
        int drain = -1;                // the stage whose copies to the card still read it
    };
    std::vector<std::unique_ptr<Next>> next_;   // [ring piece]
    std::unique_ptr<core::LabQueueReads> next_reads_;
    std::vector<int> need_;                     // this layer's experts from the file in the products' order
    std::vector<int> guess_;                    // the next layer's likeliest
    size_t need_at_ = 0, guess_at_ = 0;
    int need_layer_ = -1;
    // LAB_PROMPT_VOTES: what the next layer's router says about this layer's rows
    float *votes_dev_ = nullptr, *votes_ = nullptr;   // the sums on the card; mapped: [n_expert] and the number of the last ones written
    uint32_t votes_seq_ = 0;
    int votes_layer_ = -1;                      // whose votes they are
    void votes(int il, int T, const float* x, float* logits, void* stream) override;
    bool next_open();
    bool next_ready(const ExpertLayer& el);
    void next_routed(int il, const std::vector<std::vector<int32_t>>& by);
    void next_need(int il, const std::vector<int>& used);
    void next_pump();
    void next_free(int stage) { for (auto& n : next_) if (n->drain == stage) n->drain = -1; }
    int next_piece(int il, int e) const;
    bool next_take(int il, int e, int parity, size_t bytes, uint8_t* dst, int& k, std::string& err);
    bool next_rest(const ExpertLayer& el, size_t bytes, const int* used, const std::vector<int>& from_file, const std::function<uint8_t*(int)>& destination, Stage& B, std::string& err);
    void next_end();
    void lab_detach();
    bool own_read_ahead() const;
    // Demand reads follow launch order. Drain them before the layer releases the ring, even on an early return.
    struct LayerFiles {
        std::vector<int> experts;
        core::FileReads* reader = nullptr;    // borrowed from blob_reads_ for this layer's demand reads
        uint8_t* data = nullptr;
        size_t stride = 0;
        size_t first = 0, end = 0, next = 0;   // the ones being read, and the next one a launch takes

        LayerFiles() = default;
        LayerFiles(const LayerFiles&) = delete;
        LayerFiles& operator=(const LayerFiles&) = delete;
        ~LayerFiles() {
            if (!reader) return;
            std::string ignored;
            (void) reader->wait(ignored);
        }
    };
    std::vector<core::FileReads::ReadState> file_ready_;   // [ring place]
    cudaEvent_t ring_free_ = nullptr;                      // last copy out of the ring or the IQ read-ahead stage
    bool in_file(int tl, int e) const;
    prefillp::FileSpan file_place(int tl, int e) const;
    bool prime_iq_files(int il, int rows, std::string& err);
    bool wait_file_copies(std::string& err);
    bool start_files(LayerFiles& files, int tl, std::string& err);
    const uint8_t* take_file(LayerFiles& files, int tl, int e, std::string& err);
    size_t file_stride_ = 0;
    cudaEvent_t file_free_[prefillp::kFileBanks] = {};
    std::vector<const uint8_t*> primed_;
    bool acquire_bank(size_t bank, std::string& err);
    const uint8_t* file_request(int il, int expert, size_t index, std::vector<core::FileReads::Blob>& reads);
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;   // one per second card (--gpu-mode peer); null where open failed
};

}  // namespace basalt::models::deepseek41
