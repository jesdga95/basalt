// src/models/ernie55/session_internal.hpp - ERNIE-5.5-Flash inference session:
//   - 43-layer hybrid HCA (37x) + MLA-DSA (6x) + mHC (4 streams) + Latent MXFP4 MoE (42x 512 top-10)
//   - Decode windows (1..8 rows) via core::ExpertTier (GPU 0 LRU + peer cards + CPU pool) + DSpark drafter
//   - Prompt prefill via Basalt's Tensor-Core prefill::mmq (MXFP4 + SiTU-GLU 4/25) + copy-stream double-buffered
//     staging + per-layer peer prefill::PeerShare + temporary tier->lend()/reclaim() (keeps Decode VRAM cache warm)
//   - --gpu-mode split: the layers split at the model's cut between two cards (the head card runs the output head,
//     the logits, the sampling and the drafter); every card-bound state lives in a CardState, set_card rotates the
//     active one into the members, and the mHC rows cross the cut on hand_off's link, device or pinned path
#pragma once

#include "models/ernie55/session.hpp"
#include "models/ernie55/stq_peer_prefill.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"
#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_stq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/program/expert_spill.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <set>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::ernie55 {

namespace session_detail {

constexpr int kMaxDecodeWindow = 8;
constexpr int kAttRows = 128;          ///< attention & dense-layer slice width (bounds attention scratch VRAM)
constexpr int kMaxPromptChunk = 32768; ///< max prompt MoE chunk width (amortizes 512-expert PCIe streaming)
constexpr int kHomePromptChunk = 8192; ///< prompt MMQ chunk guaranteed beside permanent VRAM homes (`homes_.main > 0`)
constexpr int kRingRows = 8192;        ///< a prompt chunk this wide routes to ~all 512 experts, justifying ring preload
constexpr int kRingMinExperts = 64;    ///< the smallest prompt expert ring worth opening (experts per layer slot)
constexpr int kHomeRingExperts = 128;  ///< ring experts per layer slot reserved beside permanent VRAM homes
constexpr int kStageExperts = 16;      ///< MXFP4 experts per GPU-0 double-buffered staging slot
constexpr int kIdxKeyTile = 4096;      ///< BF16 Tensor-Core Lightning Indexer key tile width
constexpr uint64_t kL2Prefetch = 56ull << 20;   ///< next-layer weight budget read into L2 ahead while waiting on the host's rows
constexpr int kLaunchRows = 2048;      ///< max token-expert rows per MMQ launch
constexpr int kMmqTile = 128;          ///< MMQ tile alignment padding for identity row tables
constexpr int kCpuShortLimit = 256;    ///< prompts <= this may offload 1..4-row RAM experts to CPU pool
constexpr int kPeerPrepareRows = 1024; ///< long chunks pre-stage next layer's GPU-1 resident experts during attention
constexpr int kMinSplitShareTokens = 128;   ///< smallest split-mode prompt worth opening temporary PeerShare staging
constexpr uint64_t kSplitShareRoom = 280ull << 20;   ///< VRAM headroom lent per card for temporary split PeerShare staging
constexpr int kCutSliceRows = 128;    ///< rows of a chunk the cut's pinned bounce carries per pass (no peer link)
constexpr int kCpuMaxRowPerExp = 4;
constexpr int kCpuMaxRows = 1024;
constexpr int kHcaWinCap = 256;
constexpr int64_t kGrowPositions = 4096;   ///< elastic MLA-DSA KV growth/trim granularity (matches hy4flash)
constexpr int kHcaFp8RowBytes = layout::kHcaFp8RowBytes;
constexpr int kDsaFp8RowBytes = layout::kDsaFp8RowBytes;
constexpr int kIdxFp4RowBytes = layout::kIdxFp4RowBytes;
constexpr int kTypeQ8_0 = 8;
constexpr size_t kCublasWorkspace = 4ull << 20;
constexpr size_t kMmqHeadroom = 160ull << 20;   ///< free VRAM a prompt chunk leaves for MMQ's own buffers
constexpr int kTypeBF16 = 30;
constexpr int kTypeMXFP4 = 39;
constexpr int kStqFusedRows = 24;       ///< experts with <= this many rows run fused exl3_expert_grouped (no FP16 materialization)
constexpr int kStqChunkRows = 256;      ///< FP16 GEMM sub-chunk width for dequantized STQ prompt experts
constexpr int kStqMaxBuckets = 32;      ///< max distinct PAIR1/EXL3 rate buckets per decode window (21 PAIR1 + 7 EXL3)
static_assert(kLaunchRows >= kStqChunkRows, "STQ prompt sub-chunk fits stage.tok and big.gu");

// A decode layer's host plan for the grouped expert kernel and every routed row's output pointer (the card's own
// expert rows or the mapped host rows), put into a fixed device buffer with one put_words launch between the two
// graphs of the layer (their contents change per window, their address never does).
constexpr int kLookupK = core::ExpertTier::kMaxWindow * 16;   // a window's distinct experts at most (its rows * k)
constexpr int kMaxV8Words = 9 * kLookupK + 16;                // max u32 words in a v8 grouped decode plan
static_assert(kMaxDecodeWindow <= core::ExpertTier::kMaxWindow,
              "a decode window fits the tier's per-expert row lists");

struct StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

inline bool layer_is_exl3(const ExpertLayer& el) noexcept {
    return kernels::cpu::exl3_supported(el.gu_type) || kernels::cpu::stq_pair_supported(el.gu_type);
}

inline void put_words_chunked(const void* src, void* dst, int n_words, cudaStream_t stream) {
    const auto* s = static_cast<const uint32_t*>(src);
    auto* d = static_cast<uint32_t*>(dst);
    int off = 0;
    while (off < n_words) {
        const int take = std::min(kPutWords, n_words - off);
        put_words(s + off, d + off, take, stream);
        off += take;
    }
}

struct WindowPlan {
    unsigned long long ptr[kLookupK];
    int32_t start[kLookupK + 2];
    int32_t ng[4];
    int32_t dst[kLookupK];
    int32_t tok[kLookupK];
};
struct WindowPut {
    WindowPlan plan;
    unsigned long long rows[kLookupK];
};
static_assert(sizeof(WindowPut) <= 4 * kPutWords, "a window's plan fits put_words");

inline double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("ernie55: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool dalloc(T*& p, size_t count, const char* what, std::string& err) {
    p = nullptr;
    if (count == 0) return true;
    return ck(cudaMalloc(&p, count * sizeof(T)), what, err);
}

template <typename T>
void dfree(T*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

struct HcaLayerState {
    uint8_t* win_cache = nullptr;
    uint8_t* comp_cache = nullptr;
    float* state_kv = nullptr;
    float* state_score = nullptr;
    size_t win_bytes = 0, comp_bytes = 0, state_bytes = 0;
};

struct DsaLayerState {
    uint8_t* kv_cache = nullptr;
    uint8_t* idx_k_cache = nullptr;
    size_t kv_bytes = 0, idx_bytes = 0;
    std::unique_ptr<core::ElasticArray> kv_ea;
    std::unique_ptr<core::ElasticArray> idx_ea;
};

struct MmqStage {
    uint8_t* blobs = nullptr;
    int32_t* tok = nullptr;
    int32_t* bounds = nullptr;
    cudaEvent_t copied = nullptr;
    cudaEvent_t done = nullptr;
};

// Persistent parallel file reader for spilled prompt experts (overlaps QD=8 reads with PCIe H2D + GPU MMQ).
struct PromptFileReader {
    struct Job { int e; int q; };
    static constexpr int kWorkers = 16;   // 16 so each disk of a mirror pair keeps its own 8-deep stream

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int active_workers = 0;

    int fd = -1;
    uint64_t base_off = 0;
    size_t blob_bytes = 0;
    size_t stride = 0;
    uint8_t* dst_base = nullptr;
    Job jobs[kStageExperts]{};
    ///< --expert-mirror: a checked copy of the experts range on another disk (owned by the tier); blobs inside
    /// its extents are read there (an extent is half this pool's working window, so both disks feed every
    /// batch together), and a failed read is retried on the pack - the bytes agree in the checked range
    const core::MirrorFile* mir = nullptr;
    int n_jobs = 0;
    std::atomic<int> next_job{0};
    std::atomic<int> fail_e{-1};
    // session_prompt.cpp
    void ensure_started();
    void start(int fd_, uint64_t base_off_, size_t blob_bytes_, size_t stride_, uint8_t* dst_,
               const Job* job_list, int count, const core::MirrorFile* mir_ = nullptr);
    bool wait(std::string& err);
    void shutdown();

    ~PromptFileReader() { shutdown(); }
};

// Temporary prompt buffers lent from the VRAM expert tier for the duration of a prompt and returned in end_prompt().
struct PromptBufs {
    bool ready = false;
    int rows = 0;
    bool own_row_bufs = false;   ///< true when rows > kAttRows

    // Row buffers (point to permanent kAttRows buffers when rows <= kAttRows, else owned here)
    int32_t *pos = nullptr, *exp_ids = nullptr;
    float *res_a = nullptr, *res_b = nullptr, *x_in = nullptr, *x_norm = nullptr, *sub_out = nullptr;
    float *mhc_ws = nullptr, *mhc_coef = nullptr;
    float *ff_g = nullptr, *ff_u = nullptr, *ff_h = nullptr;
    float *rlogits = nullptr, *exp_w = nullptr;
    float *x_lat = nullptr, *lat_sum = nullptr, *lat_norm = nullptr, *routed_out = nullptr;
    float* router_w = nullptr;   ///< a layer's router widened to F32 for a chunk's SGEMM (rows > kMaxDecodeWindow)

    // Prompt MMQ MoE buffers (always owned here)
    float* pair_rows = nullptr;
    int32_t *pair_map = nullptr, *pair_ident = nullptr;
    int32_t *h_pair_map = nullptr, *h_ids = nullptr;
    int32_t *h_launch_tok = nullptr, *h_launch_bounds = nullptr;
    size_t h_launch_bounds_cap = 0;   ///< entries h_launch_bounds holds (both launch paths write into it)
    float *gu = nullptr, *h = nullptr;
    void *xq1 = nullptr, *xq2 = nullptr, *xq_lat = nullptr;
    // Prompt Attention acceleration scratch (MLA-DSA FP16 W_UK/W_UV + BF16 TC Indexer + HCA 8-group batched oa MMQ)
    uint16_t *kvb_f16 = nullptr, *q_nope_f16 = nullptr, *o_lat_f16 = nullptr;
    uint16_t *idx_q_bf16 = nullptr, *idx_k_bf16 = nullptr;
    float* idx_dots = nullptr;
    int32_t *oa_bounds = nullptr, *oa_ids = nullptr;
    int oa_cached_A = -1;
    MmqStage stage[2]{};
    cudaEvent_t ev_route = nullptr, ev_ids = nullptr, ev_xlat = nullptr, ev_map = nullptr;

    // STQ / EXL3 prompt dequant + fused scratch (allocated only when model has STQ layers)
    uint16_t* stq_x_f16 = nullptr;
    uint16_t* stq_dq_gu[2] = {nullptr, nullptr};
    uint16_t* stq_dq_dn[2] = {nullptr, nullptr};
    void* stq_fused_scr = nullptr;
    StqFusedPlan* stq_fused_plan = nullptr;
    StqFusedPlan* h_stq_fused_plan = nullptr;
    void* stq_pair1_scr = nullptr;
    int64_t stq_pair1_cap_rows = 0;
    int stq_pair1_max_group = 0;
    uint8_t* stq_stage_host[2] = {nullptr, nullptr};
    cudaStream_t stq_dq_stream = nullptr;
    cudaEvent_t stq_dq_done[2] = {nullptr, nullptr};
    cudaEvent_t stq_dq_free[2] = {nullptr, nullptr};
    cudaEvent_t stq_h_done[2] = {nullptr, nullptr};
    uint64_t stq_dq_seq = 0, stq_stage_seq = 0, stq_launch_seq = 0;

    std::vector<void*> dev_owned;
    std::vector<void*> host_owned;

    void release() {
        if (stq_dq_stream) cudaStreamSynchronize(stq_dq_stream);
        for (int i = 0; i < 2; ++i) {
            if (stage[i].copied) { cudaEventDestroy(stage[i].copied); stage[i].copied = nullptr; }
            if (stage[i].done) { cudaEventDestroy(stage[i].done); stage[i].done = nullptr; }
            if (stq_dq_done[i]) { cudaEventDestroy(stq_dq_done[i]); stq_dq_done[i] = nullptr; }
            if (stq_dq_free[i]) { cudaEventDestroy(stq_dq_free[i]); stq_dq_free[i] = nullptr; }
            if (stq_h_done[i]) { cudaEventDestroy(stq_h_done[i]); stq_h_done[i] = nullptr; }
            stq_dq_gu[i] = nullptr;
            stq_dq_dn[i] = nullptr;
            stq_stage_host[i] = nullptr;
        }
        if (stq_dq_stream) { cudaStreamDestroy(stq_dq_stream); stq_dq_stream = nullptr; }
        stq_x_f16 = nullptr;
        stq_fused_scr = nullptr;
        stq_fused_plan = nullptr;
        h_stq_fused_plan = nullptr;
        stq_pair1_scr = nullptr;
        stq_pair1_cap_rows = 0;
        stq_pair1_max_group = 0;
        stq_dq_seq = stq_stage_seq = stq_launch_seq = 0;
        auto destroy_ev = [](cudaEvent_t& e) { if (e) { cudaEventDestroy(e); e = nullptr; } };
        destroy_ev(ev_route);
        destroy_ev(ev_ids);
        destroy_ev(ev_xlat);
        destroy_ev(ev_map);
        for (void* p : dev_owned) cudaFree(p);
        for (void* p : host_owned) cudaFreeHost(p);
        dev_owned.clear();
        host_owned.clear();
        ready = false;
        rows = 0;
        own_row_bufs = false;
        h_launch_bounds_cap = 0;
        router_w = nullptr;
        idx_q_bf16 = nullptr;
        idx_k_bf16 = nullptr;
        idx_dots = nullptr;
        oa_cached_A = -1;
    }
};

}  // namespace session_detail
using namespace session_detail;

class ErnieSession final : public model::ModelSession {
public:
    explicit ErnieSession(ErnieModel& m) : m_(m), g_(m.geo()) {}

    ~ErnieSession() override { release(); }
    // session.cpp
    bool init(std::string& err);
    bool init_card(int card, std::string& err);

    // ---- gpu-mode split: the active card's state stands in the members, the other card's in its CardState (the
    // hy4flash session's pattern). cs_[c] holds card c's state while another card is current; while its own card is,
    // it keeps a stale duplicate and must not be read: use the resolvers below. set_card rotates the two and makes its
    // device current; without a split it does nothing at all.
    struct CardState {
        int dev = 0;
        cudaStream_t stream = nullptr, copy_stream = nullptr, ra_stream = nullptr, ring_stream = nullptr;
        cudaEvent_t ra_ev = nullptr;
        uint32_t* ra_mark = nullptr;              // device: [0] the word the read ahead stops at, [1] its scratch
        cublasHandle_t cublas = nullptr;
        void* cublas_ws = nullptr;
        std::unique_ptr<prefill::mmq::Context> mmq_own;   // not movable: the card's state holds it by pointer
        prefill::mmq::Context* mmq = nullptr;
        std::set<std::pair<int, int64_t>> loaded_mmq;
        RopeTable hca_rope{}, dsa_rope{};
        PromptBufs big{};
        bool lent = false;
        uint8_t* ring = nullptr;
        int ring_cap = 0;
        std::vector<int32_t> ring_pos[2];
        cudaEvent_t ring_copied[2] = {nullptr, nullptr}, ring_done[2] = {nullptr, nullptr};
        int ring_layer[2] = {-1, -1};
        std::thread ring_thr[2];
        bool ring_ok[2] = {false, false};
        // the split decode graphs: MoE layers [rows - 1][layer][part 0 = up to the doorbell, 1 = after the join],
        // dense layers whole, and the output head (the head card's); captured once on this card as windows run
        std::vector<cudaGraphExec_t> gx_moe, gx_dense;
        std::array<cudaGraphExec_t, kMaxDecodeWindow> gx_head = {};
        // the doorbell's mapped state: [0] the ids' sequence the Part 0 graphs ring, [1] the join word the host
        // writes once the pool's and the second card's rows landed; the ids of the window that last rang
        uint32_t* h_words = nullptr;              // mapped; d_words is its device mirror
        uint32_t* d_words = nullptr;
        int32_t* h_ids_dec = nullptr;           // mapped; d_ids_dec is its device mirror
        int32_t* d_ids_dec = nullptr;
        float* d_x = nullptr;                     // this card's SharedTier h_x and h_rows as the card addresses them
        float* d_rows = nullptr;
        uint32_t seq_want = 0;                    // the sequence the next await_ids waits for (one per Part 0 replay)
        uint32_t join_seq = 0;                    // the join words written so far (the waits match these values)
        std::vector<L2Ranges> ra;                 // [layer] the read ahead's ranges, built once
        int peer_prepared = -1;
        int last_mmq_bounds_t = -1;
        int32_t *d_pos = nullptr, *d_sel_idx = nullptr, *d_exp_ids = nullptr;
        int32_t *d_mmq_bounds = nullptr, *d_mmq_iota = nullptr;
        int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        void* d_ex_plan = nullptr;                // the WindowPut the host's moe_group puts between the two graphs
        void* d_ex_plan2 = nullptr;               // the fetched experts' plan, put behind their copies' wait
        void *d_v8_plan = nullptr, *d_v8_plan2 = nullptr, *d_rowptr = nullptr;
        float *d_res_a = nullptr, *d_res_b = nullptr, *d_x_in = nullptr, *d_x_norm = nullptr, *d_sub_out = nullptr;
        float *d_mhc_ws = nullptr, *d_mhc_coef = nullptr;
        unsigned* d_mhc_cnt = nullptr;
        float *d_qr = nullptr, *d_q = nullptr, *d_kv = nullptr, *d_ckv = nullptr, *d_cscore = nullptr;
        float *d_attn_o = nullptr, *d_attn_o2 = nullptr, *d_gate = nullptr, *d_z = nullptr;
        float *d_iq = nullptr, *d_ik = nullptr, *d_iw = nullptr, *d_idx_scores = nullptr;
        float *d_ff_g = nullptr, *d_ff_u = nullptr, *d_ff_h = nullptr;
        float *d_rlogits = nullptr, *d_exp_w = nullptr, *d_x_lat = nullptr, *d_lat_sum = nullptr;
        float *d_lat_norm = nullptr, *d_routed_out = nullptr, *d_exp_out = nullptr;
        float *d_attn_part = nullptr, *d_attn_qlat = nullptr;
        uint16_t* d_bf16_x = nullptr;
        void *d_xq = nullptr, *d_xq_lat = nullptr, *d_exp_scratch = nullptr, *d_idx_sel_ws = nullptr;
        // the head card's own (the others' stay null): output head, logits, sampling, history and the drafter's tap
        float *d_logits = nullptr, *d_lp_scratch = nullptr, *d_lp_out = nullptr;
        int32_t *d_picks = nullptr, *d_hist = nullptr;
        float* d_bias = nullptr;
        uint32_t* d_mask = nullptr;
        size_t d_hist_cap = 0;
        float* d_feat = nullptr;
    };
    std::array<CardState, 2> cs_;
    void set_card(int to);

    struct ToCard {   // temporarily on another card, back to the caller's on the way out
        ErnieSession& s;
        int was;
        ToCard(ErnieSession& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };
    struct EndCall {   // every entry point is served from the first card: the call ends where it began
        ErnieSession& s;
        ~EndCall() { s.set_card(0); }
    };
    bool hand_off(int T, std::string& err);
    model::Result prepare() override;

    void end_prompt() override { release_prompt(); }
    int max_window() const override;
    bool copy_drafts() const override { return max_window() > 1; }
    bool draft_pending_ = false;   ///< a drafter draft_begin runs between this session's two calls
    int window_limit(int64_t pos) const override;
    // session_decode.cpp
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    // session_state.cpp
    size_t running_bytes() const override;
    model::Result running_state(int64_t, bool, core::RunningState& rs) override;
    model::Result running_restored(int64_t pos, const uint8_t*) override;

    // ---- conversations: DSA latent/indexer rows (k/v) and HCA compressed rows (pooled) by position
    int cell_format() const { return m_.cache_fp8() ? 1 : 3; }   // 1: FP8/FP4 packed, 3: FP16
    size_t hca_row_bytes() const { return m_.cache_fp8() ? (size_t) kHcaFp8RowBytes : (size_t) g_.hca_head_dim * 2; }
    size_t dsa_row_bytes() const {
        return m_.cache_fp8() ? (size_t) kDsaFp8RowBytes : (size_t) (g_.mla_kv_lora + g_.mla_qk_rope) * 2;
    }
    size_t idx_row_bytes() const { return m_.cache_fp8() ? (size_t) kIdxFp4RowBytes : (size_t) g_.idx_dim * 2; }
    int hca_ratio() const;

    int64_t disk_row_cells() const override { return hca_ratio(); }
    size_t cells_bytes(int64_t positions) const override;
    bool copies_cells() const override { return true; }
    bool can_copy_cells_from(const model::ModelSession& from, int64_t positions) const override;
    model::Result copy_cells_from(model::ModelSession& from, int64_t positions) override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    bool hold_kv_floor(std::string& err);
    /// The KV floor (--kv-pool full|N) on card `card` of `m` (core::KvFloorShape) from the pack and the flags alone, the
    /// one the start holds and --gpu-plan lays out: a conversation maps its MLA-DSA caches' rows on the card; the expert
    /// tier, opened after it, keeps its least placement (planned_reserve).
    static core::KvFloorShape kv_floor_shape(ErnieModel& m, int card);
    /// What a card's expert tier leaves free beside its slots (sized for the card set current).
    core::ExpertTier::Reserve tier_reserve();
    /// tier_reserve of a session of `m` before any card is set up (the dry run's): the prompt buffers counted, nothing allocated.
    static core::ExpertTier::Reserve planned_reserve(ErnieModel& m) {
        ErnieSession s(m);
        s.stride_ = m.expert_stride();
        return s.tier_reserve();
    }

    // ---- elastic MLA-DSA KV (core/elastic_kv.hpp): with context > kv_base(), each session backs its first
    // kv_base() positions at start (kElasticKvBase solo, kElasticKvBaseBatch batch); more come out of the expert tier
    // in steps of kGrowPositions (4096) when a prompt or generation needs them (ensure_positions), and trim_kv() gives
    // them back to the expert tier when a shorter prompt starts or a conversation is parked.
    // (--kv-pool full|N holds the model's floor of pages beside them: a trim gives pages back to it, never to the driver)
    int64_t kv_base() const { return ctxp::dsa_base_positions(m_.context(), m_.sessions()); }
    bool elastic() const { return m_.context() > kv_base(); }
    bool kv_above_base() const override { return elastic() && backed_ > kv_base(); }

    static constexpr uint64_t kPromptFloorBuffers = 1ull << 30;
    uint64_t prompt_floor_bytes() const { return kPromptFloorBuffers; }
    static size_t free_on_device(int device);
    double card_dsa_cell_bytes(int c) const;
    double card_spare_bytes(int c) const;
    int64_t kv_ceiling() override;
    int64_t kv_ceiling_total() const;
    uint64_t grow_bytes_card(int c, int64_t target) const;
    bool ensure_positions(int64_t positions, std::string& err);
    int64_t trim_kv(int64_t keep) override;
    /// Each card's tier, the model's own: every session of the model shares it.
    std::array<core::ExpertTier*, 2> tiers() const {
        return {m_.shared_tier(0).tier.get(), nc_ > 1 ? m_.shared_tier(1).tier.get() : nullptr};
    }
    ExpertCounts expert_counts() const override;
    std::vector<CardExperts> experts_by_card() const override;
    std::vector<CardKv> kv_by_card() const override;
    std::vector<CardKv> kv_unmapped_by_card() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::string info_words() const override;
    model::Result set_low_memory(bool low, int64_t& expert_slots) override;
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override;
private:
    int64_t cells_valid_ = 0;
    const DevTensor* req_t(const std::string& name, std::string& err) const;
    const DevTensor* req_t(int l, const char* suf, std::string& err) const {
        return req_t("blk." + std::to_string(l) + "." + suf, err);
    }
    // session_prompt.cpp
    bool make_prompt_bufs(PromptBufs& b, int R, std::string& err, uint64_t* count_only = nullptr);
    static bool bounds_fit(const PromptBufs& b, int32_t bnd_cur, int nb, std::string& err);
    prefill::PeerShare* active_share(int moe_l, core::ExpertTier* tier) const;
    int share_peer_take(int moe_l, core::ExpertTier* tier, const std::vector<int64_t>& ram_rows,
                        int64_t main_rows, double main_bytes, int64_t peer_rows) const;
    void open_split_shares(int total);
    void close_split_shares();
    StqPeerPrefill* stq_peer_for(int moe_l) const;
    void open_stq_peers(int total);
    void close_stq_peers();
    bool open_prompt(int total, std::string& err);
    bool open_prompt_card(int total, std::string& err);
    void open_prompt_ring(int total, int R);
    void release_prompt();
    void release_prompt_card();
    // session_ring.cpp
    size_t expert_past() const;
    size_t expert_ring_bytes(int cap) const { return 2 * (size_t) cap * stride_ + expert_past(); }
    int ring_target_cap(uint64_t lend_bytes = 0) const;
    bool ring_open(int want_cap, bool allow_shrink);
    void ring_join();
    void ring_close();
    bool ring_copy(int moe_l);
    void ring_start(int moe_l);
    bool ring_ready(int moe_l);
    void ring_ahead(int T);
    prefill::PeerShare::Layer make_share_layer(int moe_l) const;
    void ensure_oa_plan(int A);
    void set_mmq_bounds(int tw);
    void quantize_q8_input(const float* x, void* xq, int n_in, int T);
    // session_moe.cpp
    void matmul_q8_prequant(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int T);
    void matmul_q8(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T);

    // A decode window's (T <= 8) inputs quantized once for the matmuls that share them (mmvq8 then reads d_xq_), the
    // same bits as matmul_q8 for each.
    void quant8(const float* x, int n_in, int T) { kernels::native_quantize_q8_1(x, d_xq_, n_in, T, stream_); }
    void mmvq8(const DevTensor* w, float* y, int n_in, int n_out, int T) {
        kernels::native_q8_0_mmvq(w->ptr, d_xq_, y, n_in, n_out, T, stream_);
    }
    void q8_products(std::initializer_list<std::pair<const DevTensor*, float*>> mats, const std::vector<int>& rows,
                     int n_in, int T, const void* xq = nullptr, size_t xq_step = 0);
    void q8_run(const Q8xMat* m, int n, int n_in, int T) { q8_mmvq(m, n, n_in, T, stream_); }
    void matmul_bf16_preconv(const DevTensor* w, const uint16_t* x_bf16, float* y, int n_in, int n_out, int T);
    void matmul_bf16(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T);

    // The kernel after a cross-stream wait or an event node starts plainly (a programmatic edge joins two kernels).
    static void after_join() { kernels::pdl_state().plain = 1; }
    void router_logits(const DevTensor* rg, const float* x, float* y, int T);
    void matmul_f32(const float* w, const float* x, float* y, int n_in, int n_out, int T);
    void prepare_peer(int moe_l, core::ExpertTier* tier);
    // session_moe_prompt.cpp
    bool moe_prompt_stq(int l, int moe_l, int T, const float* x_lat, const float* exp_w, float* lat_sum,
                        std::string& err);
    bool moe_prompt(int l, int moe_l, int T, const float* x_lat, const float* exp_w, float* lat_sum,
                    std::string& err);
    // session_moe.cpp
    bool ensure_file_bounce(std::string& err);
    bool run_moe_experts_decode(int moe_l, int T, const float* x_lat, const int32_t* exp_ids, std::string& err);
    bool await_ids(std::string& err);
    void read_ahead(int l, uint32_t word, cudaStream_t st);

    // A layer's host share, waiting to be joined: the tier and stream it ran on (the joiner thread reads these as they
    // are here, not as a later set_card leaves them), what the tier placed where, and the word its sum waits for.
    struct Pending {
        bool on = false;
        int tl = -1;
        core::ExpertTier* tier = nullptr;
        cudaStream_t stream = nullptr;
        volatile uint32_t* word_at = nullptr;   // the card's join word (the members rotate cards; this layer's does not)
        core::PeerExperts* peer = nullptr;
        bool peer_raised = false;
        bool cpu = false;      ///< the pool computes experts of this layer
        bool reading = false;  ///< a RAM place a file read is still filling: the join runs it synchronously
        bool jdispatched = false;   ///< true only once joiner_ was actually woken for this Pending
        uint32_t word = 0;     ///< the join word, 0 when nothing of the layer waits for the host
        core::ExpertTier::Lookup lk;
        core::ExpertTier::Use use[kLookupK];
    };
    bool moe_group(int l, int moe_l, int T, const float* lat_norm, std::string& err);
    void joiner_loop();
    bool join_body(std::string& err);
    bool join_moe(std::string& err);
    bool stage_rows(const int32_t* tokens, int64_t pos0, int T, std::string& err);

    // One graph of a split decode window: `start` replays the graph of a stretch that was captured already, or opens a
    // capture for one that was not; `stop` closes the capture, instantiates the graph and launches it. With no graphs
    // in use - a prompt, a card without a tier - both do nothing and the stretch's launches go out one by one, which
    // is why forward_part holds no second copy of the decode path. The window's kernels start as programmatic
    // dependents of the one before them (pdl.hpp); a stretch's first kernel does not: it follows a graph, a copy or
    // the host's own launch.
    class GraphPart {
    public:
        GraphPart() = default;
        // A capture a failing layer left open is closed and thrown away, so the stream is usable again: nothing of the
        // window that failed survives anyway, and a capture ran no kernel.
        ~GraphPart() {
            if (!capturing_) return;
            std::string ignore;
            (void) close(ignore, /*launch=*/false);
        }
        // The stretch runs as the graph `*ex` once these rows were captured; the first window of them captures it.
        void start(ErnieSession& s, cudaGraphExec_t* ex, std::string& err) {
            s_ = nullptr;
            ex_ = nullptr;
            capturing_ = false;
            replayed_ = false;
            ok_ = true;
            if (!s.graphs_ || ex == nullptr) return;
            s_ = &s;
            ex_ = ex;
            if (*ex != nullptr) {
                ok_ = ck(core::window_sync::timed_graph_launch(*ex, s.stream_), "a decode window graph", err);
                replayed_ = true;
                return;
            }
            // Any pending decode join holds wait_word_mark open on stream_ until h_words_[1] is written:
            // - if !jdispatched (e.g. file-spilled experts or !use_joiner_), nothing else will write h_words_[1];
            // - if jdispatched, joiner_ calls cudaSetDevice() before writing h_words_[1], which can deadlock on
            //   the CUDA driver lock held by cudaGraphInstantiateWithFlags() while the GPU waits in wait_word_mark.
            // Joining before first-time capture (*ex == nullptr) eliminates both with zero steady-state replay cost.
            if (s.pend_.on) {
                ok_ = s.join_moe(err);
                if (!ok_) return;
            }
            ok_ = ck(cudaStreamBeginCapture(s.stream_, cudaStreamCaptureModeRelaxed), "the graph capture", err);
            if (!ok_) return;
            capturing_ = true;
            prev_pdl_ = kernels::pdl_state();   // this stretch's kernels launch programmatically, the first plainly
            kernels::pdl_state().on = kernels::pdl_requested();
            kernels::pdl_state().plain = 1;
        }
        bool stop(std::string& err) { return close(err, /*launch=*/true); }
        bool ok() const { return ok_; }
        bool replayed() const { return replayed_; }

    private:
        bool close(std::string& err, bool launch) {
            if (!capturing_) return ok_;
            capturing_ = false;
            kernels::pdl_state() = prev_pdl_;
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ne = nullptr;
            cudaError_t ce = cudaStreamEndCapture(s_->stream_, &g);
            if (ce == cudaSuccess && launch) ce = cudaGraphInstantiateWithFlags(&ne, g, 0);
            if (g != nullptr) cudaGraphDestroy(g);
            if (ce != cudaSuccess) {   // a stretch that will not stand as a graph: the window goes with it
                if (ne != nullptr) cudaGraphExecDestroy(ne);
                *ex_ = nullptr;
                ok_ = false;
                err = "ernie55: a decode window graph: " + std::string(cudaGetErrorString(ce));
                return false;
            }
            if (!launch) return ok_;   // abandoned: nothing to keep and nothing to launch
            *ex_ = ne;
            ok_ = ck(core::window_sync::timed_graph_launch(ne, s_->stream_), "a decode window graph", err);
            return ok_;
        }
        ErnieSession* s_ = nullptr;
        cudaGraphExec_t* ex_ = nullptr;
        kernels::PdlState prev_pdl_{};
        bool capturing_ = false;
        bool replayed_ = false;
        bool ok_ = true;
    };

    // A split decode window's MoE layer graphs: its two parts, keyed by the rows, the layer and the part.
    cudaGraphExec_t& gx_moe_layer(int l, int T, int part) {
        return gx_moe_[((size_t) (T - 1) * (size_t) g_.n_layers + (size_t) l) * 2 + (size_t) part];
    }
    // session_forward.cpp
    bool forward_rows(const int32_t* tokens, int64_t pos0, int T, bool want_logits, bool use_prompt_moe,
                      std::string& err);
    bool forward_part(const int32_t* tokens, int64_t pos0, int T, bool want_logits, bool use_prompt_moe, int l0,
                      int l1, std::string& err);
    // session.cpp
    void release();
    bool device_bias(float*& dev, const float* host, std::string& err);
    bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err);
    bool ensure_hist(size_t elems, std::string& err);
    bool flush_features(int64_t upto, std::string& err);

    ErnieModel& m_;
    const Geometry& g_;

    // ---- gpu-mode split: the layer cut, the cards and their states (CardState above, set_card rotates them)
    bool split_ = false;
    int nc_ = 1;                   ///< the cards the forward runs on: 2 with gpu-mode split
    int cut_ = 0;                  ///< the first global layer card 1 runs
    int card_ = 0;                 ///< the card whose state stands in the members
    int dev_ = 0;                  ///< the CUDA device of the current card
    bool peer_ = false;            ///< the cut's rows cross on the peer link
    bool same_dev_ = false;        ///< both cards on one device (--diag-gpu-same): the cut's copy is a plain D2D
    cudaEvent_t cut_ev_ = nullptr; ///< orders the cut's async copy ahead of the head card's next launch
    float* cut_host_ = nullptr;    ///< the pinned bounce of the cut's rows where the cards cannot reach each other
    size_t cut_slice_bytes_ = 0;   ///< how much of the rows one staging pass carries
    int prompt_rows_ = 0;          ///< the chunk width both cards' prompt buffers hold together

    // ---- the members below stand for the current card while it is current (set_card); the idle card's rest in cs_
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_stream_ = nullptr;
    cudaStream_t ra_stream_ = nullptr;         ///< a decode window's L2 read aheads (read_ahead)
    cudaEvent_t ra_ev_ = nullptr;
    uint32_t* ra_mark_ = nullptr;              ///< [0] the word a read ahead stops at, [1] its scratch
    cublasHandle_t cublas_ = nullptr;
    void* cublas_ws_ = nullptr;
    std::unique_ptr<prefill::mmq::Context> mmq_own_;
    prefill::mmq::Context* mmq_ = nullptr;        ///< the card's MMQ context (mmq_own_ stands behind it)
    std::set<std::pair<int, int64_t>> loaded_mmq_;
    RopeTable hca_rope_{}, dsa_rope_{};

    PromptBufs big_;
    bool lent_ = false;

    // The packed adaptive prefill expert ring: two slots of ring_cap_ expert blobs each, one per card. A long prompt
    // chunk's next MoE layer's local experts are packed into the slot it does not use, on a dedicated non-blocking
    // stream, so the PCIe RAM transfers overlap the HCA/MLA-DSA attention and dense/shared-expert compute instead of
    // queueing behind (and holding) the copy_stream_ the routing readback and the stage_[2] overflow staging share.
    cudaStream_t ring_stream_ = nullptr;
    uint8_t* ring_ = nullptr;
    int ring_cap_ = 0;                        ///< experts per ring slot (<= g_.n_expert)
    std::vector<int32_t> ring_pos_[2];        ///< [slot][expert] -> packed slot index in ring_, or -1
    cudaEvent_t ring_copied_[2] = {nullptr, nullptr}, ring_done_[2] = {nullptr, nullptr};
    int ring_layer_[2] = {-1, -1};            ///< the tier layer whose copy fills (slot) / whose MMQ read (done) it
    std::thread ring_thr_[2];                 ///< the issuer of the slot's copies (a ring stream's queue can be long)
    bool ring_ok_[2] = {false, false};
    // The split decode graphs, captured on this card as its windows run: a MoE layer's two parts (0 = up to the
    // doorbell, 1 = routed_up and the FFN's update), the dense layers of this card's range in one graph, and the
    // output head (the head card's). graphs_ says whether a forward replays them.
    std::vector<cudaGraphExec_t> gx_moe_, gx_dense_;
    std::array<cudaGraphExec_t, kMaxDecodeWindow> gx_head_ = {};
    bool graphs_ = false;               ///< the decode window that runs now replays those graphs
    // The doorbell's mapped state: [0] the ids' sequence the layers' graphs ring, [1] the join word the host writes
    // once the pool's and the second card's rows landed; h_ids_dec_ holds the ids of the window that last rang.
    uint32_t* h_words_ = nullptr;
    uint32_t* d_words_ = nullptr;
    int32_t* h_ids_dec_ = nullptr;
    int32_t* d_ids_dec_ = nullptr;
    float* d_x_ = nullptr;              ///< this card's SharedTier h_x and h_rows, as the card addresses them
    float* d_rows_ = nullptr;
    uint32_t seq_want_ = 0;             ///< the sequence the next await_ids waits for (one per layer's graph)
    uint32_t join_seq_ = 0;             ///< the join words written so far (the waits match these values)
    std::vector<L2Ranges> ra_;          ///< [global layer] the read ahead's ranges, built once
    void* d_ex_plan_ = nullptr;         ///< the WindowPut moe_group puts between a layer's two graphs
    void* d_ex_plan2_ = nullptr;        ///< the fetched experts' plan, put behind their copies' wait
    void *d_v8_plan_ = nullptr, *d_v8_plan2_ = nullptr, *d_rowptr_ = nullptr;
    int peer_prepared_ = -1;
    int last_mmq_bounds_t_ = -1;

    int32_t *d_pos_ = nullptr, *d_sel_idx_ = nullptr, *d_exp_ids_ = nullptr;
    int32_t *d_mmq_bounds_ = nullptr, *d_mmq_iota_ = nullptr;
    int32_t *d_grp_start_ = nullptr, *d_n_groups_ = nullptr, *d_ent_dst_ = nullptr, *d_ent_tok_ = nullptr;
    unsigned long long* d_grp_ptr_ = nullptr;
    float *d_res_a_ = nullptr, *d_res_b_ = nullptr, *d_x_in_ = nullptr, *d_x_norm_ = nullptr, *d_sub_out_ = nullptr;
    float *d_mhc_ws_ = nullptr, *d_mhc_coef_ = nullptr;
    unsigned* d_mhc_cnt_ = nullptr;   ///< mhc_pre_norm's counters, a row each
    float *d_qr_ = nullptr, *d_q_ = nullptr, *d_kv_ = nullptr, *d_ckv_ = nullptr, *d_cscore_ = nullptr;
    float *d_attn_o_ = nullptr, *d_attn_o2_ = nullptr, *d_gate_ = nullptr, *d_z_ = nullptr;
    float *d_iq_ = nullptr, *d_ik_ = nullptr, *d_iw_ = nullptr, *d_idx_scores_ = nullptr;
    float *d_ff_g_ = nullptr, *d_ff_u_ = nullptr, *d_ff_h_ = nullptr;
    float *d_rlogits_ = nullptr, *d_exp_w_ = nullptr, *d_x_lat_ = nullptr, *d_lat_sum_ = nullptr;
    float *d_lat_norm_ = nullptr, *d_routed_out_ = nullptr, *d_exp_out_ = nullptr;
    float *d_attn_part_ = nullptr, *d_attn_qlat_ = nullptr;
    uint16_t* d_bf16_x_ = nullptr;
    void *d_xq_ = nullptr, *d_xq_lat_ = nullptr, *d_exp_scratch_ = nullptr, *d_idx_sel_ws_ = nullptr;

    // the head card's own (null on the others): output head, logits, sampling, history and the drafter's tap
    float *d_logits_ = nullptr, *d_lp_scratch_ = nullptr, *d_lp_out_ = nullptr;
    int32_t* d_picks_ = nullptr;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_cap_ = 0;
    float* d_feat_ = nullptr;

    // ---- shared across the split: caches (allocated per layer on its card's device), host buffers and bookkeeping
    // The joiner thread: moe_group hands it a layer's pool and second-card share, join_moe waits for its result. One
    // layer is pending at a time (hand_off closes a card's last layer before the cards trade), and Pending holds that
    // layer's tier, stream and join word as they were then, so the members may rotate under the joiner.
    bool use_joiner_ = true;
    std::thread joiner_;
    std::mutex jm_;
    std::condition_variable jcv_;
    bool jwork_ = false, jstop_ = false, jok_ = true;
    std::string jerr_;
    std::atomic<bool> jdone_{true};
    Pending pend_;               ///< the decode layer whose host share has not been joined yet
    int pend_card_ = 0;          ///< the card it ran on (the joiner thread binds to that device)
    std::vector<HcaLayerState> hca_;
    std::vector<DsaLayerState> dsa_;
    size_t stride_ = 0;
    int win_cap_ = kHcaWinCap;
    int64_t backed_ = 0;     ///< positions backed in the elastic MLA-DSA caches
    bool grow_failed_ = false;
    int last_window_n_ = 0;
    bool bias_on_ = false;
    int history_len_ = 0;
    kernels::SamplerParams sampling_{};

    float *cpu_rows_ = nullptr, *cpu_x_ = nullptr;
    uint8_t* cpu_act_ = nullptr;
    double t_prompt_moe_ms_ = 0, t_prompt_peer_wait_ms_ = 0;
    int64_t n_prompt_dev_ = 0, n_prompt_bus_ = 0, n_prompt_peer_ = 0, n_prompt_cpu_ = 0, n_prompt_file_ = 0,
            n_prompt_ring_ = 0;
    std::atomic<double> t_ring_ms_{0};        ///< host ms the ring-copy threads spent queueing copies
    uint8_t* file_bounce_[2] = {nullptr, nullptr};   ///< double-buffered pinned staging for spilled prompt experts
    PromptFileReader file_reader_{};
    int64_t n_prompt_peer_rows_ = 0, n_prompt_cpu_rows_ = 0;

    ErnieDsparkDrafter* drafter_ = nullptr;
    int dwin_ = -1;
    int64_t feat_pos0_ = 0;
    int feat_n_ = 0;
    DsparkDraft last_draft_{};

    bool staged_ = false;                ///< the window's rows are in the row buffers (stage_rows)
    bool dec_window_ = false;            ///< a decode window runs now: its MoE layers take the tier's split path
    int32_t* h_stage_pos_ = nullptr;
    float* h_stage_emb_ = nullptr;
    kernels::NativeExpertLayout dec_layout_{};

    std::vector<float> h_emb_;
    std::vector<int32_t> h_pos_, h_ids_, h_grp_start_, h_ent_dst_, h_ent_tok_;
    std::vector<int32_t> h_cnt_, h_off_, h_cur_, h_pairs_, peer_tok_flat_;
    std::vector<unsigned long long> h_grp_ptr_;
    std::unique_ptr<prefill::PeerShare> split_share_[2];
    prefill::ShareRates split_share_rates_[2]{};
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;
};

}  // namespace basalt::models::ernie55
