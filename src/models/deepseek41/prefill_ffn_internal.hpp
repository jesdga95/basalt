// src/models/deepseek41/prefill_ffn_internal.hpp - PrefillFfnImpl, the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: the (token, slot) pairs of the chunk are grouped by expert; each expert's blob is staged once (copied from the
// VRAM tier or the pinned RAM tier, else read from the file) and runs over all its tokens on the MMQ products (gate/up,
// clamped SwiGLU, down). Staging of one launch overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare); in a short chunk
// the CPU also takes RAM experts with few rows. Their rows join the main card's before the weighted sum. Shared: the dense
// matvec over columns of up to eight tokens.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {

namespace prefill_ffn_detail {

using prefillp::kStageExperts;
constexpr int kReadThreads = 8;     // concurrent blob reads
constexpr int kSharedRows = 1024;   // tokens per shared-expert sub-chunk
constexpr int kCpuRows = 8;         // a RAM expert with this few rows in a short chunk may stay on the CPU
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail
constexpr int kStqChunkRows = 2048; // row sub-chunk for STQ/EXL3 FP16 GEMM (fits inside xq1_/xq2_/gu_)
constexpr int kStqFusedRows = 24;   // experts with <= this many rows run fused exl3_expert_grouped (avoids 70 MiB FP16 materialization)

struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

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

inline ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

}  // namespace prefill_ffn_detail
using namespace prefill_ffn_detail;

class PrefillFfnImpl final : public PrefillFfn {
public:
    PrefillFfnImpl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), g_(m.geo()), ops_(ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    // prefill_ffn.cpp
    ~PrefillFfnImpl() override;
    bool init(std::string& err);
    void chunk_layers(const std::vector<int>& tokens) override;
    void prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x = nullptr) override;
    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override;
    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override;
    void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) override;
    void set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) override;
    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override;
    // prefill_ffn_pipe.cpp
    bool pipe_open(int n_tokens, int r, int layers) override;
    bool pipe_rows(int c0, int r) override;
    void pipe_ids(int sub, const int32_t* ids, void* stream) override;
    bool pipe_route(int layer, int sub, const float* x, const float* w, void* stream, std::string& err) override;
    bool pipe_products(int layer, const float* x, void* stream, std::string& err) override;
    bool pipe_finish(int layer, int sub, const float* w, float* out, void* stream, std::string& err) override;
    float* pipe_scratch(int sub) override;
private:
    // prefill_ffn_stq.cpp
    bool routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                    std::string& err);

    struct Share {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> act_tokens, pair;   // tokens whose activations the CPU needs; each CPU row's (token, slot) pair
        int cpu_rows = 0;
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
                    void* stream, std::string& err, float* acc_at = nullptr);
    std::vector<int> peer_order(int tl) const;
    void prepare_peer(int il);
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0, bool use_lead = false) const;
    bool share_buffers(std::string& err);
    bool plan_share(int il, int T, const float* x, const float* w, const std::vector<std::vector<int32_t>>& by,
                    std::vector<int>& used, Share& s, int32_t* map_h, void* stream, std::string& err);
    bool finish_share(Share& s, void* stream, std::string& err);
    void plan_peer();
    bool start_ahead();
    void release_done(bool wait_oldest);
    bool wait_ready(int64_t seq, std::string& err);
    bool ahead_buffers();
    bool issue_next(std::string& err);
    bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                      std::string& err);
    void stop_prefetch();
    void prefetch_loop(int nl);
    // prefill_ffn.cpp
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
    LayerOps& ops_;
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
    };
    Stage stage_[2];
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr, x_f16_ev_ = nullptr;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    bool ids_x_f16_ready_ = false;
    uint64_t launch_ = 0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    std::vector<std::vector<uint8_t>> on_peer_;     // [layer][expert] the second card computes it in a long chunk
    // EXPERIMENT (BASALT_EXP_BALANCE): the second card's experts the main card takes in a long chunk, copied here
    static constexpr int kBalMax = 96;
    uint8_t* bal_buf_ = nullptr;
    int bal_n_ = 0, bal_dev_ = 0, bal_src_dev_ = 1;
    bool bal_off_ = false;
    cudaStream_t bal_st_ = nullptr;
    cudaEvent_t bal_ev_[kBalMax] = {}, bal_done_ = nullptr;
    bool bal_buffers();
    const void** bal_ptrs_ = nullptr;   // [2 kBalMax] gate/up then down pointers of the moved experts' main card copies
    std::vector<const void*> bal_h_ptrs_;
    std::vector<int> bal_wait_;   // [moved] the staged blob its launch waits for, -1 none
    bool bal_ptrs();
    void bal_release();
    int64_t issued_ = 0, consumed_ = 0;
    Stage dstage_[prefillp::kAheadSlots];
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
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    size_t slot_ = 0;
    std::vector<void*> dev_, pinned_;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    uint16_t* x_f16_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr;
    float *hx_ = nullptr, *hrows_ = nullptr;
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    uint8_t* act_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
    bool has_stq_ = false, all_stq_ = false;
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
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;
    // the two sub-chunks of a pipelined chunk (pipe_open): rows [r0, r0 + n), rows_/map_/tok_all_ from base on
    struct PipeRange {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    struct PipeSub {
        int r0 = 0, n = 0;
        int64_t base = 0;                              // r0 * n_used: its first pair, row of rows_ and entry of tok_all_
        std::vector<int64_t> start;                    // [expert] its first main row, relative to base
        std::vector<std::vector<PipeRange>> granges;   // [group] the launches of its main rows
        bool peer = false;
        int peer_set = 0;
        const float* peer_acc = nullptr;
    };
    PipeSub pipe_[2];
    int pipe_tokens_ = 0;
    bool pipe_on_ = false;   // pipe_open took the chunk under way
    bool pipe_plan_ = false;   // start_ahead plans a pipelined chunk
    // BASALT_EXP_PIPE_JOINT=1: one second-card run per layer for both sub-chunks, started with the second, so its RAM
    // experts cross its link once; the first sub-chunk's pairs wait in joint_by_, the sum lands in joint_acc_
    bool joint_ = false;
    std::vector<std::vector<int32_t>> joint_by_;
    float* joint_acc_ = nullptr;
    size_t joint_cap_ = 0;
    int64_t plan_ram_ = 0, plan_take_ = 0;   // a pipelined plan_peer: RAM experts, and those priced for the second card
    size_t bnd_cap_ = 0;   // one per second card (--gpu-mode peer); null where open failed
};

}  // namespace basalt::models::deepseek41
