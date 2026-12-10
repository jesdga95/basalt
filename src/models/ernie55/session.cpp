// src/models/ernie55/session.cpp - ERNIE-5.5-Flash inference session:
//   - 43-layer hybrid HCA (37x) + MLA-DSA (6x) + mHC (4 streams) + Latent MXFP4 MoE (42x 512 top-10)
//   - Decode windows (1..8 rows) via core::ExpertTier (GPU 0 LRU + GPU 1 Peer + CPU pool) + DSpark drafter
//   - Prompt prefill via Basalt's Tensor-Core prefill::mmq (MXFP4 + SiTU-GLU 4/25) + copy-stream double-buffered
//     staging + dual-GPU prefill::PeerShare + temporary tier->lend()/reclaim() (keeps Decode VRAM cache warm)
//   - --gpu-mode split: the layers split at the model's cut between two cards (the head card runs the output head,
//     the logits, the sampling and the drafter); every card-bound state lives in a CardState, set_card rotates the
//     active one into the members, and the mHC rows cross the cut on hand_off's link, device or pinned path
#include "models/ernie55/session.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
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
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/program/expert_spill.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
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
namespace {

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

double now_ms() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}

bool ck(cudaError_t e, const char* what, std::string& err) {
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
    static constexpr int kWorkers = 8;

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
    int n_jobs = 0;
    std::atomic<int> next_job{0};
    std::atomic<int> fail_e{-1};

    void ensure_started() {
        if (!workers.empty()) return;
        workers.reserve(kWorkers);
        for (int i = 0; i < kWorkers; ++i) {
            workers.emplace_back([this]() {
                uint64_t my_gen = 0;
                for (;;) {
                    int local_n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        local_n = n_jobs;
                    }
                    for (;;) {
                        const int idx = next_job.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= local_n) break;
                        const Job j = jobs[idx];
                        const uint64_t off = base_off + (uint64_t) j.e * (uint64_t) blob_bytes;
                        if (!platform::pread_all(fd, dst_base + (size_t) j.q * stride, blob_bytes, off)) {
                            fail_e.store(j.e, std::memory_order_relaxed);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    void start(int fd_, uint64_t base_off_, size_t blob_bytes_, size_t stride_, uint8_t* dst_,
               const Job* job_list, int count) {
        if (count <= 0) return;
        ensure_started();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
            fd = fd_;
            base_off = base_off_;
            blob_bytes = blob_bytes_;
            stride = stride_;
            dst_base = dst_;
            n_jobs = count;
            for (int i = 0; i < count; ++i) jobs[i] = job_list[i];
            next_job.store(0, std::memory_order_relaxed);
            fail_e.store(-1, std::memory_order_relaxed);
            active_workers = kWorkers;
            ++gen;
        }
        cv_work.notify_all();
    }

    bool wait(std::string& err) {
        int fe = -1;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
            if (n_jobs == 0) return true;
            fe = fail_e.load(std::memory_order_relaxed);
            n_jobs = 0;
        }
        if (fe >= 0) {
            err = "ernie55: cannot read expert " + std::to_string(fe) + " from the pack";
            return false;
        }
        return true;
    }

    void shutdown() {
        if (workers.empty()) return;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers)
            if (w.joinable()) w.join();
        workers.clear();
        stop = false;
    }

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
    uint16_t* stq_dq_gu[2] = {nullptr, nullptr};
    uint16_t* stq_dq_dn[2] = {nullptr, nullptr};
    void* stq_fused_scr = nullptr;
    StqFusedPlan* stq_fused_plan = nullptr;
    StqFusedPlan* h_stq_fused_plan = nullptr;
    uint8_t* stq_stage_host[2] = {nullptr, nullptr};
    cudaStream_t stq_dq_stream = nullptr;
    cudaEvent_t stq_dq_done[2] = {nullptr, nullptr};
    cudaEvent_t stq_dq_free[2] = {nullptr, nullptr};
    cudaEvent_t stq_h_done[2] = {nullptr, nullptr};
    uint64_t stq_dq_seq = 0, stq_stage_seq = 0, stq_launch_seq = 0;

    std::vector<void*> dev_owned;
    std::vector<void*> host_owned;

    void release() {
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
        stq_fused_scr = nullptr;
        stq_fused_plan = nullptr;
        h_stq_fused_plan = nullptr;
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

class ErnieSession final : public model::ModelSession {
public:
    explicit ErnieSession(ErnieModel& m) : m_(m), g_(m.geo()) {}

    ~ErnieSession() override { release(); }

    bool init(std::string& err) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        split_ = nc_ > 1;
        cut_ = m_.cut();
        dev_ = cs_[(size_t) 0].dev = m_.card_device(0);
        cudaSetDevice(dev_);
        if (split_) {
            cs_[(size_t) 1].dev = m_.card_device(1);
            same_dev_ = cs_[(size_t) 0].dev == cs_[(size_t) 1].dev;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, cs_[(size_t) 0].dev, cs_[(size_t) 1].dev) != cudaSuccess) can = 0;
            (void) cudaGetLastError();
            peer_ = can != 0 && !same_dev_;
            if (peer_) {   // the cut's copy crosses the link in both directions: enable it once per direction
                cudaSetDevice(cs_[(size_t) 0].dev);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(cs_[(size_t) 1].dev, 0);
                cudaSetDevice(cs_[(size_t) 1].dev);
                const cudaError_t e1 = cudaDeviceEnablePeerAccess(cs_[(size_t) 0].dev, 0);
                peer_ = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                        (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
                (void) cudaGetLastError();
            }
        }
        // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second
        // builds card 1's, and the session is back on card 0 when they are done.
        stride_ = m_.expert_stride();
        if (kernels::native_q8_1_bytes(g_.hca_heads / g_.hca_o_groups * g_.hca_head_dim, 8) !=
            8 * kernels::native_q8_1_bytes(g_.hca_heads / g_.hca_o_groups * g_.hca_head_dim, 1) ||
            !kernels::native_mmvq_multi_exact()) {
            err = "ernie55: the q8_1 layout of several columns is not the single-column one repeated";
            return false;
        }
        dec_layout_ = kernels::native_expert_layout(kTypeMXFP4, kTypeMXFP4, g_.n_latent, g_.n_ff_exp, 0.0f);
        dec_layout_.gate_softcap = g_.gate_softcap;
        dec_layout_.up_softcap = g_.up_softcap;
        hca_.resize((size_t) g_.n_layers);
        dsa_.resize((size_t) g_.n_layers);
        win_cap_ = std::max(g_.window, kHcaWinCap);
        kv_bytes_ = 0;
        const int maxT = kAttRows;
        h_emb_.resize((size_t) maxT * g_.n_embd);
        h_pos_.resize(maxT);
        h_ids_.resize((size_t) kMaxPromptChunk * g_.n_used);
        h_grp_ptr_.resize((size_t) kMaxDecodeWindow * g_.n_used);
        h_grp_start_.resize((size_t) kMaxDecodeWindow * g_.n_used + 1);
        h_ent_dst_.resize((size_t) kMaxDecodeWindow * g_.n_used);
        h_ent_tok_.resize((size_t) kMaxDecodeWindow * g_.n_used);
        if (split_) {   // the cut's pinned bounce where the cards cannot copy peer to peer
            cut_slice_bytes_ = std::min<size_t>((size_t) kCutSliceRows * kHcMult * g_.n_embd * sizeof(float),
                                                (size_t) kMaxPromptChunk * kHcMult * g_.n_embd * sizeof(float));
            if (!ck(cudaHostAlloc((void**) &cut_host_, cut_slice_bytes_, cudaHostAllocDefault), "cut staging", err))
                return false;
        }
        for (int c = 0; c < nc_; ++c) {
            set_card(c);
            if (!init_card(c, err)) return false;
        }
        set_card(0);
        if (!ensure_positions(elastic() ? kv_base() : m_.context(), err)) return false;
        if (split_ && !ck(cudaEventCreateWithFlags(&cut_ev_, cudaEventDisableTiming), "cut event", err)) return false;
        return true;
    }

    // One card's streams, cuBLAS and MMQ context, rope tables, KV caches, forward scratch and graphs, on its own
    // device (set_card made it current before the call).
    bool init_card(int card, std::string& err) {
        if (!ck(cudaStreamCreate(&stream_), "stream", err) ||
            !ck(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking), "copy_stream", err) ||
            !ck(cudaStreamCreateWithFlags(&ra_stream_, cudaStreamNonBlocking), "read-ahead stream", err) ||
            !ck(cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming), "read-ahead event", err) ||
            !ck(cudaStreamCreateWithFlags(&ring_stream_, cudaStreamNonBlocking), "ring stream", err))
            return false;
        if (cublasCreate(&cublas_) != CUBLAS_STATUS_SUCCESS) {
            err = "ernie55: cublasCreate failed";
            return false;
        }
        cublasSetStream(cublas_, stream_);
        // a workspace of its own, so the router's GEMM can be captured into the decode windows' graphs
        if (!ck(cudaMalloc(&cublas_ws_, kCublasWorkspace), "cublas workspace", err)) return false;
        cublasSetWorkspace(cublas_, cublas_ws_, kCublasWorkspace);
        // MMQ keeps a context per card: it stands up on the card that is current while it is built
        mmq_own_ = std::make_unique<prefill::mmq::Context>();
        mmq_ = mmq_own_.get();

        hca_rope_ = rope_table_yarn(g_.comp_rope_theta, g_.yarn_factor, g_.yarn_beta_fast, g_.yarn_beta_slow,
                                    g_.yarn_orig_ctx);
        dsa_rope_ = rope_table_plain(g_.rope_theta);

        // Allocate KV & compressor state caches for this conversation, each layer's on the card that runs it
        const int64_t ctx = m_.context();
        const size_t hca_row = hca_row_bytes();
        const size_t dsa_row = dsa_row_bytes();
        const size_t idx_row = idx_row_bytes();

        for (int l = 0; l < g_.n_layers; ++l) {
            if (m_.card_of(l) != card) continue;
            if (!g_.is_dsa(l)) {
                const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
                const size_t n_comp = (size_t) (ctx / ratio + 2);
                auto& s = hca_[(size_t) l];
                s.win_bytes = (size_t) win_cap_ * hca_row;
                s.comp_bytes = n_comp * hca_row;
                s.state_bytes = (size_t) ratio * (size_t) g_.hca_head_dim * sizeof(float);
                if (!ck(cudaMalloc(&s.win_cache, s.win_bytes), "hca win_cache", err) ||
                    !ck(cudaMalloc(&s.comp_cache, s.comp_bytes), "hca comp_cache", err) ||
                    !ck(cudaMalloc(&s.state_kv, s.state_bytes), "hca state_kv", err) ||
                    !ck(cudaMalloc(&s.state_score, s.state_bytes), "hca state_score", err))
                    return false;
                cudaMemsetAsync(s.win_cache, 0, s.win_bytes, stream_);
                cudaMemsetAsync(s.comp_cache, 0, s.comp_bytes, stream_);
                cudaMemsetAsync(s.state_kv, 0, s.state_bytes, stream_);
                cudaMemsetAsync(s.state_score, 0, s.state_bytes, stream_);
                kv_bytes_ += (int64_t) (s.win_bytes + s.comp_bytes + 2 * s.state_bytes);
            } else {
                auto& s = dsa_[(size_t) l];
                s.kv_bytes = (size_t) ctx * dsa_row;
                s.idx_bytes = (size_t) ctx * idx_row;
                s.kv_ea = std::make_unique<core::ElasticArray>();
                s.idx_ea = std::make_unique<core::ElasticArray>();
                if (!s.kv_ea->open(s.kv_bytes, err, /*step_granules=*/1) ||
                    !s.idx_ea->open(s.idx_bytes, err, /*step_granules=*/1)) {
                    err = "ernie55: elastic dsa cache open failed: " + err;
                    return false;
                }
                s.kv_cache = s.kv_ea->data();
                s.idx_k_cache = s.idx_ea->data();
            }
        }

        // Permanent forward scratch sized for kAttRows (128) rows — attention & dense layer 0 always slice to <= 128
        const int maxT = kAttRows;
        const int H = g_.n_embd;
        const int q_dim_max = std::max(g_.hca_heads * g_.hca_head_dim, g_.mla_heads * (g_.mla_qk_nope + g_.mla_qk_rope));
        const int o_dim_max = std::max({g_.hca_heads * g_.hca_head_dim, g_.mla_heads * g_.mla_v_dim,
                                        g_.mla_heads * g_.mla_kv_lora});
        const int gate_dim_max = std::max(g_.hca_o_groups * g_.hca_o_lora, g_.mla_heads * g_.mla_v_dim);
        const int ff_max = std::max(g_.n_ff, g_.n_ff_exp);
        const int q8_cols_max = std::max({H, gate_dim_max, ff_max, g_.hca_q_lora, g_.n_latent});
        const int max_entries = maxT * g_.n_used;

        if (!dalloc(d_pos_, maxT, "d_pos", err) ||
            !dalloc(d_res_a_, (size_t) maxT * kHcMult * H, "d_res_a", err) ||
            !dalloc(d_res_b_, (size_t) maxT * kHcMult * H, "d_res_b", err) ||
            !dalloc(d_x_in_, (size_t) maxT * std::max(H, (g_.hca_heads / g_.hca_o_groups) * g_.hca_head_dim), "d_x_in", err) ||
            !dalloc(d_x_norm_, (size_t) maxT * H, "d_x_norm", err) ||
            !dalloc(d_sub_out_, (size_t) maxT * H, "d_sub_out", err) ||
            !dalloc(d_mhc_ws_, mhc_workspace_bytes(maxT) / sizeof(float), "d_mhc_ws", err) ||
            !dalloc(d_mhc_coef_, (size_t) maxT * kHcCoef, "d_mhc_coef", err) ||
            !dalloc(d_mhc_cnt_, kMaxDecodeWindow, "d_mhc_cnt", err) ||
            !dalloc(d_qr_, (size_t) maxT * std::max(g_.hca_q_lora, g_.mla_q_lora), "d_qr", err) ||
            !dalloc(d_q_, (size_t) maxT * q_dim_max, "d_q", err) ||
            !dalloc(d_kv_, (size_t) maxT * std::max(g_.hca_head_dim, g_.mla_kv_lora + g_.mla_qk_rope), "d_kv", err) ||
            !dalloc(d_ckv_, (size_t) maxT * g_.hca_head_dim, "d_ckv", err) ||
            !dalloc(d_cscore_, (size_t) maxT * g_.hca_head_dim, "d_cscore", err) ||
            !dalloc(d_attn_o_, (size_t) maxT * o_dim_max, "d_attn_o", err) ||
            !dalloc(d_attn_o2_, (size_t) maxT * o_dim_max, "d_attn_o2", err) ||
            !dalloc(d_gate_, (size_t) maxT * gate_dim_max, "d_gate", err) ||
            !dalloc(d_z_, (size_t) maxT * gate_dim_max, "d_z", err) ||
            !dalloc(d_iq_, (size_t) maxT * g_.idx_heads * g_.idx_dim, "d_iq", err) ||
            !dalloc(d_ik_, (size_t) maxT * g_.idx_dim, "d_ik", err) ||
            !dalloc(d_iw_, (size_t) maxT * g_.idx_heads, "d_iw", err) ||
            !dalloc(d_sel_idx_, (size_t) maxT * (g_.idx_top_k + g_.window), "d_sel_idx", err) ||
            !dalloc(d_idx_scores_, (size_t) kMaxDecodeWindow * (size_t) ctx, "d_idx_scores", err) ||
            !dalloc(d_ff_g_, (size_t) maxT * ff_max, "d_ff_g", err) ||
            !dalloc(d_ff_u_, (size_t) maxT * ff_max, "d_ff_u", err) ||
            !dalloc(d_ff_h_, (size_t) maxT * ff_max, "d_ff_h", err) ||
            !dalloc(d_rlogits_, (size_t) maxT * 2 * g_.n_expert, "d_rlogits", err) ||
            !dalloc(d_exp_ids_, (size_t) max_entries, "d_exp_ids", err) ||
            !dalloc(d_exp_w_, (size_t) max_entries, "d_exp_w", err) ||
            !dalloc(d_x_lat_, (size_t) maxT * g_.n_latent, "d_x_lat", err) ||
            !dalloc(d_lat_sum_, (size_t) maxT * g_.n_latent, "d_lat_sum", err) ||
            !dalloc(d_lat_norm_, (size_t) maxT * g_.n_latent, "d_lat_norm", err) ||
            !dalloc(d_routed_out_, (size_t) maxT * H, "d_routed_out", err) ||
            !dalloc(d_exp_out_, (size_t) max_entries * g_.n_latent, "d_exp_out", err) ||
            !dalloc(d_mmq_bounds_, 2, "d_mmq_bounds", err) ||
            !dalloc(d_mmq_iota_, maxT + kMmqTile, "d_mmq_iota", err) ||
            !dalloc(d_attn_part_, (size_t) kAttnSplitSlots * std::max(g_.hca_heads, g_.mla_heads) * kAttnPartFloats, "d_attn_part", err) ||
            !dalloc(d_attn_qlat_, (size_t) kMaxDecodeWindow * g_.mla_heads * g_.mla_kv_lora, "d_attn_qlat", err) ||
            !dalloc(d_bf16_x_, (size_t) maxT * H, "d_bf16_x", err))
            return false;

        if (!ck(cudaMemset(d_mhc_cnt_, 0, kMaxDecodeWindow * sizeof(unsigned)), "d_mhc_cnt", err)) return false;

        // Quantized activation scratch for both MMVQ (up to 8 cols) and MMQ (up to kAttRows cols)
        const size_t q8_bytes = std::max(kernels::native_q8_1_bytes(q8_cols_max, kMaxDecodeWindow),
                                         prefill::mmq::q8_bytes(maxT, q8_cols_max));
        if (!ck(cudaMalloc(&d_xq_, q8_bytes), "d_xq", err) ||
            !ck(cudaMalloc(&d_xq_lat_, kernels::native_q8_1_bytes(g_.n_latent, kMaxDecodeWindow)), "d_xq_lat", err) ||
            !ck(cudaMalloc(&d_idx_sel_ws_, dsa_indexer_select_workspace_bytes(kMaxDecodeWindow)), "d_idx_sel_ws", err))
            return false;
        hca_attention_split_prepare(m_.cache_fp8());

        // Grouped GPU expert dispatch buffers for Decode (sized for kMaxDecodeWindow * n_used)
        const int dec_entries = kMaxDecodeWindow * g_.n_used;
        const size_t exp_scratch = std::max(
            kernels::native_expert_scratch_bytes(dec_entries, g_.n_ff_exp),
            m_.has_stq_layers() ? kernels::exl3_expert_scratch_bytes(dec_entries, g_.n_latent, g_.n_ff_exp) : (size_t) 0);
        if (!ck(cudaMalloc(&d_exp_scratch_, exp_scratch), "d_exp_scratch", err) ||
            !dalloc(d_grp_ptr_, dec_entries, "d_grp_ptr", err) ||
            !dalloc(d_grp_start_, dec_entries + 1, "d_grp_start", err) ||
            !dalloc(d_n_groups_, 1, "d_n_groups", err) ||
            !dalloc(d_ent_dst_, dec_entries, "d_ent_dst", err) ||
            !dalloc(d_ent_tok_, dec_entries, "d_ent_tok", err))
            return false;
        if (m_.has_stq_layers()) {
            if (!ck(cudaMalloc(&d_v8_plan_, (size_t) kMaxV8Words * sizeof(uint32_t)), "d_v8_plan", err) ||
                !ck(cudaMalloc(&d_v8_plan2_, (size_t) kMaxV8Words * sizeof(uint32_t)), "d_v8_plan2", err) ||
                !ck(cudaMalloc(&d_rowptr_, (size_t) kLookupK * sizeof(unsigned long long)), "d_rowptr", err))
                return false;
        }

        // The split decode windows' hand-off: the router's ids and the two words in mapped memory (a layer's graph
        // rings word [0] with its ids, the host's join writes word [1] once the pool's and the second card's rows
        // landed), the window's plan and row pointers in device buffers of their own, so their address never moves
        // between the two graphs of a layer, and the word the read ahead stops at.
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        if (!ck(cudaMalloc(&ra_mark_, 2 * sizeof(uint32_t)), "ra_mark", err) ||
            !ck(cudaMemset(ra_mark_, 0, 2 * sizeof(uint32_t)), "ra_mark", err) ||
            !ck(cudaHostAlloc((void**) &h_words_, 64, kMapped), "the doorbell's words", err) ||
            !ck(cudaHostAlloc((void**) &h_ids_dec_, (size_t) kLookupK * sizeof(int32_t), kMapped),
                "the doorbell's ids", err) ||
            !ck(cudaHostGetDevicePointer((void**) &d_words_, h_words_, 0), "the doorbell's words", err) ||
            !ck(cudaHostGetDevicePointer((void**) &d_ids_dec_, h_ids_dec_, 0), "the doorbell's ids", err) ||
            !ck(cudaMalloc(&d_ex_plan_, sizeof(WindowPut)), "d_ex_plan", err) ||
            !ck(cudaMalloc(&d_ex_plan2_, sizeof(WindowPlan)), "d_ex_plan2", err))
            return false;
        h_words_[0] = 0;
        h_words_[1] = 0;
        gx_moe_.assign((size_t) kMaxDecodeWindow * g_.n_layers * 2, nullptr);   // [(rows - 1) * n_layers * 2 + l * 2 + part]
        gx_dense_.assign((size_t) kMaxDecodeWindow, nullptr);                   // the dense prefix, one graph a row count

        prefill::mmq::iota(d_mmq_iota_, maxT + kMmqTile, stream_);

        // the head card's own: the output head's logits, the picks, the row logprobs and the sampler's scratch
        if (card == m_.head_card()) {
            if (!dalloc(d_logits_, (size_t) kMaxDecodeWindow * g_.n_vocab, "d_logits", err) ||
                !dalloc(d_picks_, kMaxDecodeWindow, "d_picks", err) ||
                !dalloc(d_lp_scratch_, kernels::row_logprobs_scratch_floats(kMaxDecodeWindow, g_.n_vocab),
                        "d_lp_scratch", err) ||
                !dalloc(d_lp_out_, (size_t) kMaxDecodeWindow * kernels::kLogprobStride, "d_lp_out", err))
                return false;
        }

        if (m_.dspark() && card == m_.head_card()) {   // the drafter runs beside the output head
            drafter_ = m_.dspark();
            dwin_ = drafter_->open_window();
            if (dwin_ < 0) {
                err = "ernie55: more sessions than dspark windows";
                return false;
            }
            if (!dalloc(d_feat_, (size_t) kDsparkWindow * (size_t) drafter_->feature_floats(), "d_feat", err))
                return false;
        }

        return ck(cudaStreamSynchronize(stream_), "init sync", err);
    }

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

    void set_card(int to) {
        if (!split_) return;
        if (to == card_) { cudaSetDevice(dev_); return; }
        ring_join();   // no ring thread may read this card's members while they rotate out
        CardState& k = cs_[(size_t) card_];
        CardState& g = cs_[(size_t) to];
#define CARRY(f)                   \
        do {                       \
            std::swap(f##_, k.f);  \
            std::swap(f##_, g.f);  \
        } while (0)
        CARRY(dev);
        CARRY(stream); CARRY(copy_stream); CARRY(ra_stream); CARRY(ra_ev); CARRY(ra_mark); CARRY(ring_stream);
        CARRY(cublas); CARRY(cublas_ws); CARRY(mmq_own); CARRY(mmq); CARRY(loaded_mmq);
        CARRY(hca_rope); CARRY(dsa_rope);
        CARRY(big); CARRY(lent);
        CARRY(ring); CARRY(ring_cap);
        for (int q = 0; q < 2; ++q) {
            std::swap(ring_pos_[q], k.ring_pos[q]);
            std::swap(ring_pos_[q], g.ring_pos[q]);
            std::swap(ring_copied_[q], k.ring_copied[q]);
            std::swap(ring_copied_[q], g.ring_copied[q]);
            std::swap(ring_done_[q], k.ring_done[q]);
            std::swap(ring_done_[q], g.ring_done[q]);
            std::swap(ring_layer_[q], k.ring_layer[q]);
            std::swap(ring_layer_[q], g.ring_layer[q]);
            std::swap(ring_thr_[q], k.ring_thr[q]);
            std::swap(ring_thr_[q], g.ring_thr[q]);
            std::swap(ring_ok_[q], k.ring_ok[q]);
            std::swap(ring_ok_[q], g.ring_ok[q]);
        }
        std::swap(gx_moe_, k.gx_moe);
        std::swap(gx_moe_, g.gx_moe);
        std::swap(gx_dense_, k.gx_dense);
        std::swap(gx_dense_, g.gx_dense);
        for (int q = 0; q < kMaxDecodeWindow; ++q) {
            std::swap(gx_head_[q], k.gx_head[q]);
            std::swap(gx_head_[q], g.gx_head[q]);
        }
        CARRY(h_words); CARRY(d_words); CARRY(h_ids_dec); CARRY(d_ids_dec);
        CARRY(d_x); CARRY(d_rows);
        CARRY(seq_want); CARRY(join_seq);
        std::swap(ra_, k.ra);
        std::swap(ra_, g.ra);
        CARRY(peer_prepared); CARRY(last_mmq_bounds_t);
        CARRY(d_pos); CARRY(d_sel_idx); CARRY(d_exp_ids);
        CARRY(d_mmq_bounds); CARRY(d_mmq_iota);
        CARRY(d_grp_start); CARRY(d_n_groups); CARRY(d_ent_dst); CARRY(d_ent_tok); CARRY(d_grp_ptr);
        CARRY(d_ex_plan); CARRY(d_ex_plan2); CARRY(d_v8_plan); CARRY(d_v8_plan2); CARRY(d_rowptr);
        CARRY(d_res_a); CARRY(d_res_b); CARRY(d_x_in); CARRY(d_x_norm); CARRY(d_sub_out);
        CARRY(d_mhc_ws); CARRY(d_mhc_coef); CARRY(d_mhc_cnt);
        CARRY(d_qr); CARRY(d_q); CARRY(d_kv); CARRY(d_ckv); CARRY(d_cscore);
        CARRY(d_attn_o); CARRY(d_attn_o2); CARRY(d_gate); CARRY(d_z);
        CARRY(d_iq); CARRY(d_ik); CARRY(d_iw); CARRY(d_idx_scores);
        CARRY(d_ff_g); CARRY(d_ff_u); CARRY(d_ff_h); CARRY(d_rlogits); CARRY(d_exp_w);
        CARRY(d_x_lat); CARRY(d_lat_sum); CARRY(d_lat_norm); CARRY(d_routed_out); CARRY(d_exp_out);
        CARRY(d_attn_part); CARRY(d_attn_qlat); CARRY(d_bf16_x);
        CARRY(d_xq); CARRY(d_xq_lat); CARRY(d_exp_scratch); CARRY(d_idx_sel_ws);
        CARRY(d_logits); CARRY(d_lp_scratch); CARRY(d_lp_out); CARRY(d_picks); CARRY(d_hist);
        CARRY(d_bias); CARRY(d_mask); CARRY(d_hist_cap); CARRY(d_feat);
#undef CARRY
        card_ = to;
        cudaSetDevice(dev_);
    }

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

    // The rows of card 0's part of a forward at the cut, onto card 1: the mHC stream stands in d_res_a_ there (every
    // layer swaps the pair twice, so the live one ends each layer in d_res_a_, and the cut falls on a layer edge).
    // Call with card 0 current. Over the peer link where the cards reach each other's memory, copied on card 0's own
    // stream and ordered ahead of card 1's next launch by cut_ev_; as a plain copy where both stand on one device
    // (--diag-gpu-same); through pinned staging, slice by slice, where they do not reach each other at all.
    bool hand_off(int T, std::string& err) {
        const size_t bytes = (size_t) T * kHcMult * g_.n_embd * sizeof(float);
        CardState& o = cs_[(size_t) m_.head_card()];
        // the rows stand in the prompt buffers when the chunk is wide on both cards (open_prompt opened them alike)
        const bool big = big_.ready && big_.own_row_bufs && T > kAttRows;
        const bool big_to = o.big.ready && o.big.own_row_bufs && T > kAttRows;
        const float* from = big ? big_.res_a : d_res_a_;
        float* to = big_to ? o.big.res_a : o.d_res_a;
        // card 0's last layer's host share lands here, on its own card, before its state rotates to the head card:
        // the joiner thread waits on its word, and its read ahead stops at that word too
        if (!join_moe(err)) return false;
        if (ra_stream_ && core::window_sync::host_sync(ra_stream_) != cudaSuccess) {
            err = "ernie55: the read aheads did not stop";
            return false;
        }
        ring_join();   // card 0's ring threads stand down before the state rotates to the head card
        if (peer_ || same_dev_) {
            const cudaError_t ce =
                peer_ ? cudaMemcpyPeerAsync(to, o.dev, from, dev_, bytes, stream_)
                      : cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToDevice, stream_);
            if (ce != cudaSuccess) {
                err = "ernie55: the rows' copy across the cut failed: " + std::string(cudaGetErrorString(ce));
                return false;
            }
            if (cudaEventRecord(cut_ev_, stream_) != cudaSuccess ||
                cudaStreamWaitEvent(o.stream, cut_ev_, 0) != cudaSuccess) {
                err = "ernie55: cannot order the cut's copy ahead of the head card";
                return false;
            }
            after_join();   // the head card's next kernel starts plainly (no PDL edge over the cut)
            return true;
        }
        if (!cut_host_) {
            err = "ernie55: the cut's pinned staging is not there";
            return false;
        }
        for (size_t off = 0; off < bytes; off += cut_slice_bytes_) {
            const size_t n = std::min(cut_slice_bytes_, bytes - off);
            if (off) {   // the last slice's upload must have read the staging before this slice overwrites it
                const core::OnDevice there(o.dev);
                if (!ck(core::window_sync::host_sync(o.stream), "the cut staging's upload", err)) return false;
            }
            if (!ck(cudaMemcpyAsync(cut_host_, (const uint8_t*) from + off, n, cudaMemcpyDeviceToHost, stream_),
                    "the rows' copy to the cut staging", err))
                return false;
            if (!ck(core::window_sync::host_sync(stream_), "the cut staging's read", err))   // whole before card 1 reads it
                return false;
            const core::OnDevice there(o.dev);
            if (!ck(cudaMemcpyAsync((uint8_t*) to + off, cut_host_, n, cudaMemcpyHostToDevice, o.stream),
                    "the rows' copy from the cut staging", err))
                return false;
        }
        after_join();
        return true;
    }

    model::Result prepare() override {
        EndCall end_call{*this};
        std::string err;
        bool opened_tier = false;
        for (int c = 0; c < nc_; ++c) {
            set_card(c);
            auto& st = m_.shared_tier(c);
            if (!st.h_x) {   // the card's pinned expert staging belongs to the model: one session allocates it
                const size_t x_bytes = (size_t) kAttRows * (size_t) g_.n_latent * sizeof(float);
                const size_t row_bytes = (size_t) kAttRows * (size_t) g_.n_used * (size_t) g_.n_latent * sizeof(float);
                if (!ck(cudaHostAlloc(&st.h_x, x_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "h_x", err) ||
                    !ck(cudaHostAlloc(&st.h_rows, row_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "h_rows",
                        err))
                    return {model::Status::Error, err};
            }
            // the decode windows read the pinned rows on the card: the doorbell writes the latent into it, the tier's
            // CPU pool and the second card write the expert rows, and rms_norm_q8_ptrs reads both through these
            if (!ck(cudaHostGetDevicePointer((void**) &d_x_, st.h_x, 0), "h_x on the card", err) ||
                !ck(cudaHostGetDevicePointer((void**) &d_rows_, st.h_rows, 0), "h_rows on the card", err))
                return {model::Status::Error, err};
            if (st.tier) continue;   // a second session runs on the card's tier that the first one opened

            auto tier = std::make_shared<core::ExpertTier>(m_.tier_spec(c));
            PromptBufs probe;
            uint64_t home_prompt = 0;
            std::string pe;
            make_prompt_bufs(probe, kHomePromptChunk, pe, &home_prompt);
            // the ring beside the homes is permanent prompt scratch: cards that keep expert homes size it in too
            const uint64_t home_ring = expert_ring_bytes(std::min(kHomeRingExperts, g_.n_expert));
            const ctxp::TierReserve tr = ctxp::plan_tier_reserve(home_prompt, kMmqHeadroom, home_ring);
            core::ExpertTier::Reserve res;
            res.copies = tr.copies;
            res.homes = tr.homes;
            res.beside_homes = tr.beside_homes;
            res.modules = tr.modules;
            core::LoadPlan* lp = m_.planning();
            core::LoadPlan local_lp;
            if (!tier->open(res, st.h_rows, lp ? *lp : local_lp, err)) return {model::Status::Error, err};
            st.tier = std::move(tier);
            opened_tier = true;
        }
        set_card(0);
        if (opened_tier && elastic())
            core::log_elastic_kv_ceiling(kv_ceiling_total(), m_.sessions(), (int64_t) m_.sessions() * m_.context(),
                                         stride_ > 0 ? (int64_t) (prompt_floor_bytes() / stride_) : 0);
        return {};
    }

    void end_prompt() override { release_prompt(); }

    int max_window() const override {
        if (m_.flags().spec < 2) return 1;
        return std::clamp(m_.flags().spec, 1, kMaxDecodeWindow);
    }
    bool copy_drafts() const override { return max_window() > 1; }
    bool draft_pending_ = false;   ///< a drafter draft_begin runs between this session's two calls

    int window_limit(int64_t pos) const override {
        if (max_window() <= 1) return 0;
        const int ratio = hca_ratio();
        const int rem = ratio - (int) (pos % ratio);
        return rem < kMaxDecodeWindow ? rem : 0;
    }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!drafter_) return {model::Status::NotImplemented, "ernie55: no dspark drafter loaded"};
        EndCall end_call{*this};
        set_card(m_.head_card());   // the drafter runs beside the output head, on its stream and rows
        std::string err;
        if (!flush_features(pos, err)) return {model::Status::Error, err};
        drafter_->forget_from(dwin_, pos);
        const int lim = std::min(max_window() - 1, drafter_->block_size());
        if (lim < 1) {
            last_draft_ = {};
            draft_pending_ = false;
            return {};
        }
        const int want = std::clamp(n, 1, lim);
        if (!drafter_->draft_begin(dwin_, anchor, pos, want, stream_, err))
            return {model::Status::Error, err};
        draft_pending_ = true;
        return {};
    }

    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        if (!drafter_) return {model::Status::NotImplemented, "ernie55: no dspark drafter loaded"};
        n = 0;
        if (!draft_pending_) return {};   // draft_begin declined to start one (no room in the window)
        draft_pending_ = false;
        std::string err;
        if (!drafter_->draft_end(last_draft_, need, err)) return {model::Status::Error, err};
        n = std::min(max_n, last_draft_.n);
        std::copy(last_draft_.token, last_draft_.token + n, ids);
        std::copy(last_draft_.conf, last_draft_.conf + n, conf);
        return {};
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        EndCall end_call{*this};
        set_card(0);
        if (big_.ready || (split_ && cs_[(size_t) 1].big.ready)) release_prompt();
        if (r.n_tokens <= 0 || r.n_tokens > kMaxDecodeWindow)
            return {model::Status::Error, "ernie55: decode_window n_tokens out of range"};
        if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
            return {model::Status::Refused, "ernie55: context limit reached"};
        std::string err;
        if (r.pos + r.n_tokens > backed_ && !ensure_positions(r.pos + r.n_tokens, err))
            return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
        if (drafter_) {
            if (r.pos == 0) {
                drafter_->reset(dwin_);   // the window's pending or held drafts go with the context
                draft_pending_ = false;
                feat_n_ = 0;
            } else {
                if (!flush_features(r.pos, err)) return {model::Status::Error, err};
                drafter_->forget_from(dwin_, r.pos);
            }
        }
        // every card's tier begins this window (its device current as the copies it queues land layer by layer); a
        // card without a tier keeps the plain expert path
        bool tiers = true;
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            auto& st = m_.shared_tier(c);
            if (!d_x_ && st.h_x) {
                if (!ck(cudaHostGetDevicePointer((void**) &d_x_, st.h_x, 0), "h_x on the card", err) ||
                    !ck(cudaHostGetDevicePointer((void**) &d_rows_, st.h_rows, 0), "h_rows on the card", err))
                    return {model::Status::Error, err};
            }
            core::ExpertTier* tier = st.tier.get();
            tiers = tiers && tier != nullptr;
            if (!tier) continue;
            tier->begin_token(r.n_tokens);
        }
        bool fwd = stage_rows(r.tokens, r.pos, r.n_tokens, err);
        if (fwd)   // the lossy routing's held slots land on each card ahead of its first MoE layer
            for (int c = 0; c < nc_; ++c) {
                ToCard there{*this, c};
                if (auto* tier = m_.shared_tier(c).tier.get(); tier && tier->route_lossy())
                    tier->publish_held(stream_);
            }
        if (fwd) {
            // the layers run as graphs of their own, with the host's expert placement between the two of a MoE
            // layer: one replay per part instead of thousands of launches, and the host is free while the cards run
            staged_ = true;
            dec_window_ = true;
            graphs_ = tiers;
            set_card(0);
            const int l1 = split_ ? cut_ : g_.n_layers;
            fwd = forward_part(r.tokens, r.pos, r.n_tokens, !split_, false, 0, l1, err);
            if (fwd && split_) {   // card 0's rows cross, then its head card runs the rest
                if ((fwd = hand_off(r.n_tokens, err))) {
                    set_card(1);
                    fwd = forward_part(r.tokens, r.pos, r.n_tokens, true, false, cut_, g_.n_layers, err);
                    set_card(0);
                }
            }
            graphs_ = false;
            dec_window_ = false;
            staged_ = false;
        }
        // the last layer's host share lands and every card's promotions go out; a failed window leaves no kernel
        // running on either card, and no read ahead waiting for a word that will not come
        if (!join_moe(err)) fwd = false;
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            if (auto* tier = m_.shared_tier(c).tier.get(); tier) tier->pump(-1, core::ExpertTier::kAllPieces);
            if (!fwd) {
                core::window_sync::host_sync(stream_);
                core::window_sync::host_sync(ra_stream_);
            }
        }
        if (!fwd) return {model::Status::Error, err};
        last_window_n_ = r.n_tokens;
        if (drafter_) {
            feat_pos0_ = r.pos;
            feat_n_ = r.n_tokens;
        }

        // Sample next token(s) on the head card, where the window's logits stand
        set_card(m_.head_card());
        sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling) sampling_.greedy = true;
        sampling_.logit_bias = bias_on_ ? d_bias_ : nullptr;

        history_len_ = (r.history && r.history_len > 0) ? r.history_len : 0;
        if (history_len_ > 0) {
            const size_t elems = (size_t) r.n_tokens * (size_t) history_len_;
            if (!ensure_hist(elems, err)) return {model::Status::Error, err};
            if (!ck(cudaMemcpyAsync(d_hist_, r.history, elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream_),
                    "history copy", err))
                return {model::Status::Error, err};
        }
        kernels::sample_tokens(d_logits_, r.n_tokens, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_,
                               sampling_, d_picks_, stream_);
        std::vector<int32_t> picks((size_t) r.n_tokens);
        if (!ck(cudaMemcpyAsync(picks.data(), d_picks_, (size_t) r.n_tokens * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                stream_),
                "picks copy", err))
            return {model::Status::Error, err};
        if (r.logits) {
            if (!ck(cudaMemcpyAsync(r.logits, d_logits_ + (size_t) (r.n_tokens - 1) * g_.n_vocab,
                                    (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_),
                    "logits copy", err))
                return {model::Status::Error, err};
        }
        for (int c = 0; c < nc_; ++c) {   // the window's cards both stand still before the tier's bookkeeping
            ToCard there{*this, c};
            if (!ck(core::window_sync::host_sync(stream_), "decode sync", err)) return {model::Status::Error, err};
        }
        if (r.next_token) *r.next_token = picks.back();
        if (r.row_tokens) std::memcpy(r.row_tokens, picks.data(), (size_t) r.n_tokens * sizeof(int32_t));
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (r.n_tokens <= 0) return {};
        if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
            return {model::Status::Refused, "ernie55: prefill exceeds context"};
        EndCall end_call{*this};
        set_card(0);
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            if (auto* tier = m_.shared_tier(c).tier.get(); tier) tier->forget_use();
        }
        std::string err;
        if (prompt_rows_ == 0 && elastic()) {
            const int64_t need = std::min<int64_t>(m_.context(), r.pos + std::max(r.total_tokens, r.n_tokens));
            const int64_t keep = need <= kv_base() ? kv_base()
                : std::min<int64_t>(m_.context(), (need + kGrowPositions - 1) / kGrowPositions * kGrowPositions);
            if (backed_ > keep) trim_kv(keep);
            if (need > backed_) {
                const int64_t ceiling = kv_ceiling();
                if (ceiling >= 0 && need > ceiling) {
                    const int64_t floor_slots = stride_ > 0 ? (int64_t) (prompt_floor_bytes() / stride_) : 0;
                    return {model::Status::Refused,
                            "ernie55: elastic KV: " + std::to_string(need) +
                                " positions would take the expert tier below the " + std::to_string(floor_slots) +
                                " slots a prompt chunk needs (about " + std::to_string(ceiling) +
                                " fit; --kv fp8 halves a position's bytes)"};
                }
                if (!ensure_positions(need, err))
                    return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
            }
        } else if (r.pos + r.n_tokens > backed_) {
            if (!ensure_positions(r.pos + r.n_tokens, err))
                return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
        }
        if (drafter_) {
            if (r.pos == 0) {
                drafter_->reset(dwin_);   // the window's pending or held drafts go with the context
                draft_pending_ = false;
                feat_n_ = 0;
            } else {
                if (!flush_features(r.pos, err)) return {model::Status::Error, err};
                drafter_->forget_from(dwin_, r.pos);
            }
        }

        const int total = r.total_tokens > 0 ? r.total_tokens : r.n_tokens;
        const bool want_mmq = total > kMaxDecodeWindow &&
                              (m_.has_stq_layers() ||
                               (prefill::mmq::built() && prefill::mmq::fits(kTypeMXFP4, 2 * g_.n_ff_exp) &&
                                prefill::mmq::fits(kTypeMXFP4, g_.n_latent)));
        if (want_mmq && prompt_rows_ == 0) {
            if (!open_prompt(total, err)) {
                basalt::log::warn("basalt ernie55", "prompt MMQ staging unavailable (%s); falling back to decode path",
                                  err.c_str());
                err.clear();
            }
        }

        const int chunk = prompt_rows_ > 0 ? prompt_rows_ : kAttRows;
        int done = 0;
        while (done < r.n_tokens) {
            if (r.stop && r.stop()) break;
            const int take = std::min(chunk, r.n_tokens - done);
            const bool use_prompt_moe = prompt_rows_ > 0 && take > kMaxDecodeWindow;   // every card has its buffers
            if (!forward_rows(r.tokens + done, r.pos + done, take, /*want_logits=*/false, use_prompt_moe, err)) {
                if (!r.more) release_prompt();
                return {model::Status::Error, err};
            }
            if (drafter_) {
                const int tap = std::min(take, kDsparkWindow);
                feat_pos0_ = r.pos + done + take - tap;
                feat_n_ = tap;
                if (!flush_features(r.pos + done + take, err)) {
                    if (!r.more) release_prompt();
                    return {model::Status::Error, err};
                }
            }
            done += take;
            if (r.progress) r.progress(done);
        }
        if (!r.more) release_prompt();
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        const ToCard head{*this, m_.head_card()};   // the sampling reads the bias on the head card
        std::string err;
        if (!device_bias(d_bias_, bias, err)) return {model::Status::Error, err};
        return {};
    }

    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        if (row < 0 || row >= last_window_n_) return {model::Status::Error, "ernie55: resample_row out of range"};
        const ToCard head{*this, m_.head_card()};   // the window's logits stand on the head card
        std::string err;
        if (allow_mask && !device_mask(d_mask_, allow_mask, err)) return {model::Status::Error, err};
        if (bias && !device_bias(d_resample_bias_, bias, err)) return {model::Status::Error, err};
        kernels::SamplerParams sp = sampling_;
        sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
        sp.allow_mask = allow_mask ? d_mask_ : nullptr;
        sp.counter += (uint64_t) row;
        const int32_t* hrow = history_len_ > 0 ? d_hist_ + (size_t) row * (size_t) history_len_ : nullptr;
        kernels::sample_tokens(d_logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, hrow, history_len_, sp, d_picks_,
                               stream_);
        if (!ck(cudaMemcpyAsync(&token, d_picks_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "resample copy",
                err) ||
            !ck(cudaStreamSynchronize(stream_), "resample sync", err))
            return {model::Status::Error, err};
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (row0 < 0 || n <= 0 || row0 + n > last_window_n_)
            return {model::Status::Error, "ernie55: row_logprobs out of range"};
        const ToCard head{*this, m_.head_card()};   // the window's logits stand on the head card
        std::string err;
        cudaMemcpyAsync(d_picks_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        kernels::row_logprobs(d_logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_picks_, top, d_lp_out_,
                              d_lp_scratch_, stream_);
        cudaMemcpyAsync(out, d_lp_out_, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                        stream_);
        if (!ck(cudaStreamSynchronize(stream_), "logprobs sync", err)) return {model::Status::Error, err};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (row < 0 || row >= last_window_n_) return {model::Status::Error, "ernie55: copy_logits out of range"};
        const ToCard head{*this, m_.head_card()};   // the window's logits stand on the head card
        std::string err;
        cudaMemcpyAsync(out, d_logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost, stream_);
        if (!ck(cudaStreamSynchronize(stream_), "copy_logits sync", err)) return {model::Status::Error, err};
        return {};
    }

    size_t running_bytes() const override {
        size_t tot = 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_dsa(l)) {
                const auto& s = hca_[(size_t) l];
                tot += s.win_bytes + 2 * s.state_bytes;
            }
        }
        return tot;
    }

    model::Result running_state(int64_t, bool, core::RunningState& rs) override {
        const EndCall end_call{*this};
        set_card(0);   // the first part's card stands in the members: its stream copies rs.regions out
        rs.stream = stream_;
        rs.regions.clear();
        rs.peer_regions.clear();
        rs.head.clear();
        rs.peer_stream = nullptr;
        rs.peer_device = -1;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.is_dsa(l)) continue;
            const auto& s = hca_[(size_t) l];
            auto& into = m_.card_of(l) == 0 ? rs.regions : rs.peer_regions;
            into.push_back({s.win_cache, s.win_bytes});
            into.push_back({s.state_kv, s.state_bytes});
            into.push_back({s.state_score, s.state_bytes});
        }
        if (split_ && !rs.peer_regions.empty()) {   // the other card's caches are read on that card itself
            rs.peer_stream = cs_[(size_t) 1].stream;
            rs.peer_device = m_.card_device(1);
        }
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t*) override {
        if (drafter_) drafter_->forget_from(dwin_, pos);
        return {};
    }

    // ---- conversations: DSA latent/indexer rows (k/v) and HCA compressed rows (pooled) by position
    int cell_format() const { return m_.cache_fp8() ? 1 : 3; }   // 1: FP8/FP4 packed, 3: FP16
    size_t hca_row_bytes() const { return m_.cache_fp8() ? (size_t) kHcaFp8RowBytes : (size_t) g_.hca_head_dim * 2; }
    size_t dsa_row_bytes() const {
        return m_.cache_fp8() ? (size_t) kDsaFp8RowBytes : (size_t) (g_.mla_kv_lora + g_.mla_qk_rope) * 2;
    }
    size_t idx_row_bytes() const { return m_.cache_fp8() ? (size_t) kIdxFp4RowBytes : (size_t) g_.idx_dim * 2; }
    int hca_ratio() const {
        for (int l = 0; l < g_.n_layers; ++l)
            if (!g_.is_dsa(l)) return std::max(1, g_.compress_ratios[(size_t) l]);
        return 1;
    }

    int64_t disk_row_cells() const override { return hca_ratio(); }

    size_t cells_bytes(int64_t positions) const override {
        if (positions <= 0) return 0;
        size_t tot = 0;
        const size_t hca_r = hca_row_bytes(), dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.is_dsa(l)) {
                tot += (size_t) positions * (dsa_r + idx_r);
            } else {
                const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
                tot += (size_t) (positions / ratio + 1) * hca_r;
            }
        }
        return tot;
    }

    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0 || positions > m_.context())
            return {model::Status::Error, "ernie55: positions past context"};
        EndCall end_call{*this};
        set_card(0);
        std::string err;
        if (!ck(cudaStreamSynchronize(stream_), "save_cells sync", err)) return {model::Status::Error, err};
        if (split_) {
            const ToCard there{*this, 1};
            if (!ck(cudaStreamSynchronize(stream_), "save_cells peer sync", err)) return {model::Status::Error, err};
        }
        kv.clear();
        if (positions == 0) return {};
        kv.reserve((size_t) g_.n_layers);
        const size_t hca_r = hca_row_bytes(), dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
        const auto down = [](const uint8_t* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            });
        };
        for (int l = 0; l < g_.n_layers; ++l) {
            const core::OnDevice here(m_.card_device(m_.card_of(l)));   // the layer's caches stand on its own card
            core::ConversationKv k;
            k.format = cell_format();
            k.page_size = 1;
            k.cells = positions;
            k.heads = 1;
            if (g_.is_dsa(l)) {
                const auto& s = dsa_[(size_t) l];
                k.head_dim = g_.mla_kv_lora + g_.mla_qk_rope;
                k.idx_dim = g_.idx_dim;
                k.k.resize_for_overwrite((size_t) positions * dsa_r);
                k.v.resize_for_overwrite((size_t) positions * idx_r);
                if (!down(s.kv_cache, k.k) || !down(s.idx_k_cache, k.v))
                    return {model::Status::Error, "ernie55: reading a DSA cache back failed"};
            } else {
                const auto& s = hca_[(size_t) l];
                const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
                const int64_t rows = positions / ratio + 1;
                k.head_dim = g_.hca_head_dim;
                k.pooled_rows = rows;
                k.idx_dim = g_.hca_head_dim;
                k.pooled.resize_for_overwrite((size_t) rows * hca_r);
                if (!down(s.comp_cache, k.pooled))
                    return {model::Status::Error, "ernie55: reading an HCA compressed cache back failed"};
            }
            kv.push_back(std::move(k));
        }
        return {};
    }

    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (positions < 0 || positions > m_.context())
            return {model::Status::Error, "ernie55: positions past context"};
        if (positions == 0) {
            if (drafter_) drafter_->reset(dwin_);
            draft_pending_ = false;
            return {};
        }
        if (kv.size() != (size_t) g_.n_layers)
            return {model::Status::Error, "ernie55: a parked conversation has a different layer count"};
        EndCall end_call{*this};
        set_card(0);
        std::string err;
        if (positions > backed_ && !ensure_positions(positions, err))
            return {grow_failed_ ? model::Status::Refused : model::Status::Error, "ernie55: " + err};
        if (!ck(cudaStreamSynchronize(stream_), "restore_cells sync", err)) return {model::Status::Error, err};
        if (split_) {
            const ToCard there{*this, 1};
            if (!ck(cudaStreamSynchronize(stream_), "restore_cells peer sync", err))
                return {model::Status::Error, err};
        }
        const size_t hca_r = hca_row_bytes(), dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
        const auto up = [](uint8_t* dev, const core::ConversationBuffer& from) {
            return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        for (int l = 0; l < g_.n_layers; ++l) {
            const core::OnDevice here(m_.card_device(m_.card_of(l)));   // the layer's caches stand on its own card
            const core::ConversationKv& k = kv[(size_t) l];
            if (k.format != cell_format() || k.page_size != 1 || k.cells != positions)
                return {model::Status::Error, "ernie55: a parked conversation has other caches"};
            if (g_.is_dsa(l)) {
                const auto& s = dsa_[(size_t) l];
                if (k.pooled_rows != 0 || k.k.size() != (size_t) positions * dsa_r ||
                    k.v.size() != (size_t) positions * idx_r)
                    return {model::Status::Error, "ernie55: a parked conversation has mismatched DSA caches"};
                if (!up(s.kv_cache, k.k) || !up(s.idx_k_cache, k.v))
                    return {model::Status::Error, "ernie55: writing a DSA cache back failed"};
            } else {
                const auto& s = hca_[(size_t) l];
                const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
                const int64_t rows = positions / ratio + 1;
                if (k.pooled_rows != rows || k.pooled.size() != (size_t) rows * hca_r)
                    return {model::Status::Error, "ernie55: a parked conversation has mismatched HCA caches"};
                if (!up(s.comp_cache, k.pooled))
                    return {model::Status::Error, "ernie55: writing an HCA compressed cache back failed"};
            }
        }
        if (drafter_) drafter_->reset(dwin_);
        draft_pending_ = false;
        return {};
    }

    // ---- elastic MLA-DSA KV (core/elastic_kv.hpp): with context > kv_base_limit(), each session backs its first
    // kv_base() positions at start (kElasticKvBase solo, kElasticKvBaseBatch batch); more come out of the expert tier
    // in steps of kGrowPositions (4096) when a prompt or generation needs them (ensure_positions), and trim_kv() gives
    // them back to the expert tier when a shorter prompt starts or a conversation is parked.
    int64_t kv_base_limit() const { return m_.sessions() > 1 ? core::kElasticKvBaseBatch : core::kElasticKvBase; }
    bool elastic() const { return m_.context() > kv_base_limit(); }
    int64_t kv_base() const { return std::min<int64_t>(m_.context(), kv_base_limit()); }
    bool kv_above_base() const override { return elastic() && backed_ > kv_base(); }

    static constexpr uint64_t kPromptFloorBuffers = 1ull << 30;
    uint64_t prompt_floor_bytes() const { return kPromptFloorBuffers; }

    static size_t free_on_device(int device) {
        int was = 0;
        cudaGetDevice(&was);
        cudaSetDevice(device);
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) free_b = 0;
        cudaSetDevice(was);
        return free_b;
    }

    double card_dsa_cell_bytes(int c) const {
        int dsa = 0;
        for (int l = 0; l < g_.n_layers; ++l)
            if (g_.is_dsa(l) && m_.card_of(l) == c) ++dsa;
        return (double) dsa * (double) (dsa_row_bytes() + idx_row_bytes());
    }

    double card_spare_bytes(int c) const {
        const core::ExpertTier* tier = m_.shared_tier(c).tier.get();
        if (!tier) return 0.0;
        const auto cs = tier->slots_by_card();
        const uint64_t tier_bytes =
            !cs.empty() ? cs.front().bytes : (uint64_t) tier->slots() * (uint64_t) stride_;
        return (double) free_on_device(m_.card_device(c)) - (double) tier->free_floor() +
               (double) tier_bytes - (double) prompt_floor_bytes();
    }

    int64_t kv_ceiling() override {
        if (!elastic()) return -1;
        double spare[2] = {}, cells[2] = {};
        for (int c = 0; c < nc_; ++c) {
            if (!m_.shared_tier(c).tier) return -1;
            spare[(size_t) c] = card_spare_bytes(c);
            cells[(size_t) c] = card_dsa_cell_bytes(c);
        }
        return ctxp::split_ceiling(backed_, m_.context(), nc_, spare, cells);
    }

    int64_t kv_ceiling_total() const {
        if (!elastic()) return -1;
        double spare[2] = {}, cells[2] = {};
        for (int c = 0; c < nc_; ++c) {
            if (!m_.shared_tier(c).tier) return -1;
            spare[(size_t) c] = card_spare_bytes(c);
            cells[(size_t) c] = card_dsa_cell_bytes(c);
        }
        return ctxp::split_ceiling(backed_ * m_.sessions(), (int64_t) m_.sessions() * m_.context(), nc_, spare, cells);
    }

    uint64_t grow_bytes_card(int c, int64_t target) const {
        uint64_t total = 0;
        const size_t dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_dsa(l) || m_.card_of(l) != c) continue;
            const auto& s = dsa_[(size_t) l];
            if (s.kv_ea) total += s.kv_ea->growth((uint64_t) target * dsa_r);
            if (s.idx_ea) total += s.idx_ea->growth((uint64_t) target * idx_r);
        }
        return total;
    }

    bool ensure_positions(int64_t positions, std::string& err) {
        grow_failed_ = false;
        if (positions <= backed_) return true;
        const int64_t target = !elastic() ? m_.context()
            : positions <= kv_base() ? kv_base()
            : std::min<int64_t>(m_.context(), (positions + kGrowPositions - 1) / kGrowPositions * kGrowPositions);
        const size_t dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
        bool any_tier = false;
        for (int c = 0; c < nc_; ++c) any_tier = any_tier || (m_.shared_tier(c).tier != nullptr);
        bool lent[2] = {false, false};
        bool lent_all = false;
        auto reclaim_lent = [&]() {
            if (prompt_rows_ > 0) return;
            for (int c = 0; c < nc_; ++c) {
                if (!lent[(size_t) c]) continue;
                core::ExpertTier* tier = m_.shared_tier(c).tier.get();
                if (!tier) continue;
                ToCard tc{*this, c};
                std::string r;
                if (!tier->reclaim(r))
                    basalt::log::warn("basalt ernie55", "elastic KV grow: card %d tier reclaim: %s", c, r.c_str());
            }
        };
        for (int attempt = 0; attempt < 4; ++attempt) {
            std::string e;
            bool ok = true;
            for (int l = 0; ok && l < g_.n_layers; ++l) {
                if (!g_.is_dsa(l)) continue;
                const int c = m_.card_of(l);
                ToCard lc{*this, c};
                const core::ExpertTier* tier = m_.shared_tier(c).tier.get();
                const uint64_t keep = tier ? tier->free_floor() : (256ull << 20);
                auto& s = dsa_[(size_t) l];
                ok = s.kv_ea->ensure((uint64_t) target * dsa_r, keep, e) &&
                     s.idx_ea->ensure((uint64_t) target * idx_r, keep, e);
            }
            if (ok) {
                backed_ = target;
                reclaim_lent();
                return true;
            }
            if (!any_tier || attempt == 3 || lent_all) {
                reclaim_lent();
                err = "elastic KV cannot grow to " + std::to_string(target) + " positions: " + e +
                      "; a smaller --max-context leaves more for the expert tier";
                grow_failed_ = true;
                return false;
            }
            for (int c = 0; c < nc_; ++c) {
                core::ExpertTier* tier = m_.shared_tier(c).tier.get();
                if (!tier) continue;
                const uint64_t need_c = grow_bytes_card(c, target);
                if (need_c == 0) continue;
                ToCard tc{*this, c};
                cudaStreamSynchronize(stream_);
                if (attempt == 0) {
                    if (ring_) ring_close();
                    tier->shrink();
                } else if (attempt == 1 && tier->partial_lend() && tier->lend(need_c)) {
                    lent[(size_t) c] = true;
                } else {
                    tier->lend_all();
                    lent[(size_t) c] = true;
                    lent_all = true;
                }
            }
        }
        return false;
    }

    int64_t trim_kv(int64_t keep) override {
        if (!elastic()) return 0;
        const int64_t target = keep <= kv_base() ? kv_base()
            : std::min<int64_t>(m_.context(), (keep + kGrowPositions - 1) / kGrowPositions * kGrowPositions);
        if (backed_ <= target) return 0;
        EndCall end_call{*this};
        for (int c = 0; c < nc_; ++c) {
            ToCard tc{*this, c};
            cudaStreamSynchronize(stream_);
        }
        const size_t dsa_r = dsa_row_bytes(), idx_r = idx_row_bytes();
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_dsa(l)) continue;
            ToCard lc{*this, m_.card_of(l)};
            auto& s = dsa_[(size_t) l];
            if (s.kv_ea) s.kv_ea->trim((uint64_t) target * dsa_r);
            if (s.idx_ea) s.idx_ea->trim((uint64_t) target * idx_r);
        }
        const int64_t freed = backed_ - target;
        basalt::log::info("basalt ernie55", "elastic KV: %lld -> %lld positions backed", (long long) backed_,
                          (long long) target);
        backed_ = target;
        if (prompt_rows_ == 0) {
            for (int c = 0; c < nc_; ++c) {
                core::ExpertTier* tier = m_.shared_tier(c).tier.get();
                if (!tier) continue;
                ToCard tc{*this, c};
                std::string e;
                if (!tier->reclaim(e, /*restore_lent=*/true))
                    basalt::log::warn("basalt ernie55", "elastic KV trim: card %d tier reclaim failed: %s", c, e.c_str());
                tier->grow();
            }
        }
        return freed;
    }

    // Every card of a split keeps its tier's counts of its own part of the layers: the totals answer for the run.
    ExpertCounts expert_counts() const override {
        ExpertCounts n;
        for (int c = 0; c < nc_; ++c) {
            const auto& t = m_.shared_tier(c).tier;
            if (!t) continue;
            n.hits += t->hits();
            n.lookups += t->lookups();
            n.offloaded += t->offloaded();
            n.files += t->file_lookups();
        }
        return n;
    }

    std::vector<CardExperts> experts_by_card() const override {
        std::vector<CardExperts> out;
        for (int c = 0; c < nc_; ++c) {
            const auto& t = m_.shared_tier(c).tier;
            if (!t) continue;
            for (const auto& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
        }
        return out;
    }

    int64_t kv_bytes() const override {
        int64_t tot = kv_bytes_;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.is_dsa(l)) continue;
            const auto& s = dsa_[(size_t) l];
            if (s.kv_ea) tot += (int64_t) s.kv_ea->backed();
            if (s.idx_ea) tot += (int64_t) s.idx_ea->backed();
        }
        return tot;
    }

    // The two cards' tiers cover the MoE layers in one contiguous range each, so their maps join in order.
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        bool any = false;
        std::vector<uint8_t> pair_home;
        std::vector<uint32_t> lookups;
        for (int c = 0; c < nc_; ++c) {
            const auto& t = m_.shared_tier(c).tier;
            if (!t) continue;
            std::vector<uint8_t> c_home;
            std::vector<uint32_t> c_look;
            t->expert_pairs(c_home, c_look);
            pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
            lookups.insert(lookups.end(), c_look.begin(), c_look.end());
            any = true;
        }
        total = (int64_t) pair_home.size();
        core::expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
        return any;
    }

    std::string info_words() const override {
        const std::string kv = m_.cache_fp8() ? "kv=fp8" : "kv=fp16";
        int64_t slots = 0, primary = 0, ram_mib = 0;
        program::ExpertSpill spill{};
        bool any = false;
        for (int c = 0; c < nc_; ++c) {
            const auto& t = m_.shared_tier(c).tier;
            if (!t) continue;
            slots += (int64_t) t->gpu_slots();
            primary += (int64_t) t->slots();
            ram_mib += t->ram_bytes() >> 20;
            spill.experts += t->spill().experts;
            spill.total += t->spill().total;
            spill.bytes += t->spill().bytes;
            any = true;
        }
        return any ? "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
                         " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill)
                   : kv + " " + program::spill_words({});
    }

    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        std::string e;
        expert_slots = 0;
        for (int c = 0; c < nc_; ++c) {
            const auto& t = m_.shared_tier(c).tier;
            if (!t) return {model::Status::Error, "ernie55: the expert tier is not open"};
            const ToCard there{*this, c};
            if (const cudaError_t se = cudaStreamSynchronize(stream_); se != cudaSuccess)
                return {model::Status::Error, std::string("ernie55: cudaStreamSynchronize: ") + cudaGetErrorString(se)};
            if (low) {
                t->lend_all();
            } else {
                if (!t->reclaim(e, /*restore_lent=*/true)) return {model::Status::Error, "ernie55: " + e};
                t->grow();
            }
            expert_slots += (int64_t) t->gpu_slots();
        }
        return {};
    }

    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        std::string e;
        expert_slots = 0;
        for (int c = 0; c < nc_; ++c) {
            const auto& t = m_.shared_tier(c).tier;
            if (!t) return {model::Status::Error, "ernie55: the expert tier is not open"};
            const ToCard there{*this, c};
            if (const cudaError_t se = cudaStreamSynchronize(stream_); se != cudaSuccess)
                return {model::Status::Error, std::string("ernie55: cudaStreamSynchronize: ") + cudaGetErrorString(se)};
            if (!t->replan(mib, e)) return {model::Status::Error, "ernie55: " + e};
            expert_slots += (int64_t) t->gpu_slots();
        }
        return {};
    }

private:
    const DevTensor* req_t(const std::string& name, std::string& err) const {
        const DevTensor* t = m_.tensor(name);
        if (!t) err = "ernie55: missing tensor " + name;
        return t;
    }
    const DevTensor* req_t(int l, const char* suf, std::string& err) const {
        return req_t("blk." + std::to_string(l) + "." + suf, err);
    }

    // ---- Temporary Prompt Buffer Lifecycle (lends VRAM from ExpertTier and returns it cleanly) ----

    bool make_prompt_bufs(PromptBufs& b, int R, std::string& err, uint64_t* count_only = nullptr) {
        namespace mmq = prefill::mmq;
        b.release();
        bool ok = true;
        auto alloc_bytes = [&](size_t bytes) -> void* {
            const size_t n = std::max<size_t>(bytes, 16);
            if (count_only) {
                *count_only += (n + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20);
                return (void*) 1;
            }
            if (!ok) return nullptr;
            void* p = nullptr;
            if (cudaMalloc(&p, n) != cudaSuccess) { ok = false; return nullptr; }
            b.dev_owned.push_back(p);
            return p;
        };
        auto alloc_f = [&](size_t n) { return (float*) alloc_bytes(n * sizeof(float)); };
        auto alloc_i = [&](size_t n) { return (int32_t*) alloc_bytes(n * sizeof(int32_t)); };
        auto pin_i = [&](size_t n) -> int32_t* {
            if (count_only) return (int32_t*) 1;
            if (!ok) return nullptr;
            void* p = nullptr;
            if (cudaMallocHost(&p, std::max<size_t>(n * sizeof(int32_t), 16)) != cudaSuccess) { ok = false; return nullptr; }
            b.host_owned.push_back(p);
            return (int32_t*) p;
        };

        const int H = g_.n_embd, K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp;
        b.rows = R;
        if (R > kAttRows) {
            b.own_row_bufs = true;
            b.pos = alloc_i(R);
            b.res_a = alloc_f((size_t) R * kHcMult * H);
            b.res_b = b.res_a;   // mhc_post_kernel is in-place safe (loads all 4 streams into registers before write)
            b.x_in = alloc_f((size_t) R * H);
            b.x_norm = alloc_f((size_t) R * H);
            b.sub_out = alloc_f((size_t) R * H);
            b.mhc_ws = alloc_f(mhc_workspace_bytes(R) / sizeof(float));
            b.mhc_coef = alloc_f((size_t) R * kHcCoef);
            b.ff_g = alloc_f((size_t) R * std::max(F, 2 * g_.n_expert));
            b.ff_u = alloc_f((size_t) R * std::max(F, L));
            // Disjoint-lifetime aliases (strictly serialized on stream_, cuts VRAM ~40% so R=4096/8192 fit in partial lend)
            b.ff_h = b.ff_g;        // situ_glu_f32 is in-place safe
            b.rlogits = b.ff_g;     // router completes before sg writes ff_g
            b.x_lat = b.x_in;       // x_in dead after rms_norm_rows (H >= L); x_lat dead after moe_prompt
            b.lat_sum = b.ff_g;     // ff_g/ff_h dead after sd; lat_sum written at end of moe_prompt
            b.lat_norm = b.ff_u;    // ff_u dead after situ_glu; lat_norm written after moe_prompt
            b.routed_out = b.x_in;  // x_lat dead after moe_prompt; routed_out written by lu
            b.exp_ids = alloc_i((size_t) R * K);
            b.exp_w = alloc_f((size_t) R * K);
        } else {
            b.own_row_bufs = false;
            b.pos = d_pos_; b.res_a = d_res_a_; b.res_b = d_res_b_; b.x_in = d_x_in_;
            b.x_norm = d_x_norm_; b.sub_out = d_sub_out_; b.mhc_ws = d_mhc_ws_; b.mhc_coef = d_mhc_coef_;
            b.ff_g = d_ff_g_; b.ff_u = d_ff_u_; b.ff_h = d_ff_h_;
            b.rlogits = d_rlogits_; b.exp_ids = d_exp_ids_; b.exp_w = d_exp_w_;
            b.x_lat = d_x_lat_; b.lat_sum = d_lat_sum_; b.lat_norm = d_lat_norm_; b.routed_out = d_routed_out_;
        }

        if (R > kMaxDecodeWindow) b.router_w = alloc_f((size_t) 2 * g_.n_expert * H);
        b.pair_rows = alloc_f((size_t) R * K * L);
        b.pair_map = alloc_i((size_t) R * K);
        b.pair_ident = alloc_i((size_t) R * K + kMmqTile);
        b.h_pair_map = pin_i((size_t) R * K);
        b.h_ids = pin_i((size_t) R * K);
        b.h_launch_tok = pin_i((size_t) R * K);
        // The provable worst case for the pre-packed bounds tables, which the ringed and the staged launch path share:
        // a path's launches walk <= n_expert expert slices plus one slice per kLaunchRows of its rows (<= R * K /
        // kLaunchRows extra), and each launch writes 1 + (the slices it covers) entries, so <= 2 * (n_expert +
        // R * K / kLaunchRows + 1) per path.  Twice that, plus slack (a few KiB of pinned memory), holds both at once.
        b.h_launch_bounds_cap = 4 * (size_t) g_.n_expert + 4 * ((size_t) R * K / kLaunchRows + 1) + 16;
        b.h_launch_bounds = pin_i(b.h_launch_bounds_cap);
        b.gu = alloc_f((size_t) kLaunchRows * 2 * F);
        b.h = alloc_f((size_t) kLaunchRows * F);
        const size_t stq_x_b = m_.has_stq_layers() ? (size_t) kStqChunkRows * (size_t) L * sizeof(uint16_t) : 0;
        const size_t stq_h_b = m_.has_stq_layers() ? (size_t) kStqChunkRows * (size_t) F * sizeof(uint16_t) : 0;
        b.xq1 = alloc_bytes(std::max(mmq::q8_bytes(std::max(kLaunchRows, R), std::max(L, H)), stq_x_b));
        b.xq2 = alloc_bytes(std::max(mmq::q8_bytes(std::max(kLaunchRows, R), std::max(F, L)), stq_h_b));
        b.xq_lat = alloc_bytes(mmq::q8_bytes(R, L));

        b.kvb_f16 = (uint16_t*) alloc_bytes((size_t) g_.mla_heads * (size_t) (g_.mla_qk_nope + g_.mla_v_dim) *
                                            (size_t) g_.mla_kv_lora * sizeof(uint16_t));
        b.q_nope_f16 = (uint16_t*) alloc_bytes((size_t) g_.mla_heads * (size_t) kAttRows *
                                               (size_t) g_.mla_qk_nope * sizeof(uint16_t));
        b.o_lat_f16 = (uint16_t*) alloc_bytes((size_t) g_.mla_heads * (size_t) kAttRows *
                                              (size_t) g_.mla_kv_lora * sizeof(uint16_t));
        b.idx_q_bf16 = (uint16_t*) alloc_bytes((size_t) kAttRows * (size_t) g_.idx_heads * (size_t) g_.idx_dim *
                                               sizeof(uint16_t));
        b.idx_k_bf16 = (uint16_t*) alloc_bytes((size_t) kIdxKeyTile * (size_t) g_.idx_dim * sizeof(uint16_t));
        b.idx_dots = alloc_f((size_t) kMaxDecodeWindow * (size_t) g_.idx_heads * (size_t) kIdxKeyTile);
        b.oa_bounds = alloc_i((size_t) g_.hca_o_groups + 1);
        b.oa_ids = alloc_i((size_t) g_.hca_o_groups * (size_t) kAttRows);
        b.oa_cached_A = -1;

        const size_t stage_cap = m_.has_stq_layers() ? 1u : (size_t) kStageExperts;
        for (int i = 0; i < 2; ++i) {
            b.stage[i].blobs = (uint8_t*) alloc_bytes(stage_cap * stride_);
            b.stage[i].tok = alloc_i(kLaunchRows);
            b.stage[i].bounds = alloc_i(kStageExperts + 1);
        }

        if (m_.has_stq_layers()) {
            auto pin_bytes = [&](size_t bytes) -> void* {
                if (count_only) return (void*) 1;
                if (!ok) return nullptr;
                void* p = nullptr;
                if (cudaMallocHost(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) { ok = false; return nullptr; }
                b.host_owned.push_back(p);
                return p;
            };
            const size_t dq_gu_b = (size_t) 2 * (size_t) F * (size_t) L * sizeof(uint16_t);
            const size_t dq_dn_b = (size_t) L * (size_t) F * sizeof(uint16_t);
            for (int i = 0; i < 2; ++i) {
                b.stq_dq_gu[i] = (uint16_t*) alloc_bytes(dq_gu_b);
                b.stq_dq_dn[i] = (uint16_t*) alloc_bytes(dq_dn_b);
                b.stq_stage_host[i] = (uint8_t*) pin_bytes(stride_);
            }
            b.stq_fused_scr = alloc_bytes(kernels::exl3_expert_scratch_bytes(kStqFusedRows, L, F));
            const size_t fplan_b = (size_t) 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan);
            b.stq_fused_plan = (StqFusedPlan*) alloc_bytes(fplan_b);
            b.h_stq_fused_plan = (StqFusedPlan*) pin_bytes(fplan_b);
        }

        if (count_only) {
            b.dev_owned.clear();
            b.host_owned.clear();
            b.ready = false;
            return true;
        }
        if (ok) {
            for (int i = 0; i < 2; ++i) {
                if (cudaEventCreateWithFlags(&b.stage[i].copied, cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&b.stage[i].done, cudaEventDisableTiming) != cudaSuccess) {
                    ok = false;
                    break;
                }
                cudaEventRecord(b.stage[i].copied, copy_stream_);
                cudaEventRecord(b.stage[i].done, stream_);
            }
            if (ok && m_.has_stq_layers()) {
                if (cudaStreamCreateWithFlags(&b.stq_dq_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
                for (int i = 0; ok && i < 2; ++i) {
                    if (cudaEventCreateWithFlags(&b.stq_dq_done[i], cudaEventDisableTiming) != cudaSuccess ||
                        cudaEventCreateWithFlags(&b.stq_dq_free[i], cudaEventDisableTiming) != cudaSuccess ||
                        cudaEventCreateWithFlags(&b.stq_h_done[i], cudaEventDisableTiming) != cudaSuccess) {
                        ok = false;
                        break;
                    }
                    cudaEventRecord(b.stq_dq_free[i], stream_);
                    cudaEventRecord(b.stq_h_done[i], stream_);
                }
            }
            if (ok && (cudaEventCreateWithFlags(&b.ev_route, cudaEventDisableTiming) != cudaSuccess ||
                       cudaEventCreateWithFlags(&b.ev_ids, cudaEventDisableTiming) != cudaSuccess ||
                       cudaEventCreateWithFlags(&b.ev_xlat, cudaEventDisableTiming) != cudaSuccess ||
                       cudaEventCreateWithFlags(&b.ev_map, cudaEventDisableTiming) != cudaSuccess)) {
                ok = false;
            }
            if (ok) cudaEventRecord(b.ev_map, stream_);
        }
        if (!ok) {
            b.release();
            cudaGetLastError();
            err = "out of device memory for prompt chunk R=" + std::to_string(R);
            return false;
        }
        mmq::iota(b.pair_ident, (int64_t) R * K + kMmqTile, stream_);
        b.ready = true;
        return true;
    }

    // The provable capacity of the pinned launch-bounds table (see make_prompt_bufs): one launch writes 1 + nb
    // entries at bnd_cur, and exceeding that bound would overrun the table, so the chunk fails instead of it.
    static bool bounds_fit(const PromptBufs& b, int32_t bnd_cur, int nb, std::string& err) {
        if ((size_t) bnd_cur + (size_t) (nb + 1) <= b.h_launch_bounds_cap) return true;
        assert(false);
        err = "ernie55: prompt launch bounds overflow (" + std::to_string((long long) bnd_cur) + " + " +
              std::to_string(nb + 1) + " of " + std::to_string((long long) b.h_launch_bounds_cap) + ")";
        return false;
    }

    // Temporary PeerShare helpers borrowing the idle partner card during --gpu-mode split prompts (closed in
    // release_prompt before tier->reclaim so decode keeps 100% of VRAM).
    prefill::PeerShare* active_share(int moe_l, core::ExpertTier* tier) const {
        if (tier)
            if (prefill::PeerShare* s = tier->share_for(moe_l)) return s;
        return split_ ? split_share_[(size_t) card_].get() : nullptr;
    }

    int share_peer_take(int moe_l, core::ExpertTier* tier, const std::vector<int64_t>& ram_rows,
                        int64_t main_rows, double main_bytes, int64_t peer_rows) const {
        if (tier && tier->share_for(moe_l))
            return tier->peer_take(moe_l, ram_rows, main_rows, main_bytes, peer_rows, /*tokens=*/0, 0.0);
        if (!split_ || !split_share_[(size_t) card_]) return 0;
        const ExpertLayer& el = m_.pack().experts[(size_t) (moe_l + m_.tier_lo(card_))];
        const prefill::ShareRates& r = split_share_rates_[(size_t) card_];
        const double in_row = (double) (prefill::mmq::q8_bytes(2, g_.n_latent) - prefill::mmq::q8_bytes(1, g_.n_latent));
        const double out_row = 4.0 * (double) g_.n_latent;
        return prefill::peer_take(r, ram_rows, main_rows, main_bytes, peer_rows, (double) el.blob_bytes, in_row, out_row, 0.0);
    }

    void open_split_shares(int total) {
        if (m_.has_stq_layers() || !split_ || same_dev_ || total < kMinSplitShareTokens) return;
        const double macs = 3.0 * (double) g_.n_latent * (double) g_.n_ff_exp;
        const core::DeviceRates r[2] = {core::device_rates(m_.card_device(0)), core::device_rates(m_.card_device(1))};
        for (int c = 0; c < 2; ++c) {
            const core::DeviceRates &rm = r[c], &rp = r[1 - c];
            split_share_rates_[c].link0 = rm.link_bytes;
            split_share_rates_[c].link1 = rp.link_bytes;
            split_share_rates_[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            split_share_rates_[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            split_share_rates_[c].sm_hz0 = rm.sm_hz;
        }
        const int cap_tok = std::min(std::max(total, kMaxDecodeWindow), prompt_rows_ > 0 ? prompt_rows_ : kMaxPromptChunk);
        const auto try_open = [&](int c, int lrows, int bufs) -> bool {
            prefill::PeerShare::Dims d;
            d.n_embd = g_.n_latent;
            d.n_ff = g_.n_ff_exp;
            d.launch_experts = 6;
            d.launch_rows = lrows;
            d.stage_bufs = bufs;
            d.bufs = bufs;
            d.group_bytes = stride_ * (size_t) d.launch_experts;
            d.act_bytes = prefill::mmq::q8_bytes(cap_tok, g_.n_latent);
            d.max_tokens = cap_tok;
            d.max_rows = (int64_t) cap_tok * g_.n_used;
            d.n_expert = g_.n_expert;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(m_.card_device(c), m_.card_device(1 - c), d, ignore)) return false;
            split_share_[(size_t) c] = std::move(sh);
            return true;
        };
        for (int c = 0; c < 2; ++c) {
            if (!try_open(c, 2048, 3)) (void) try_open(c, 1024, 2);
        }
        if (split_share_[0] || split_share_[1])
            basalt::log::info("basalt ernie55", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                              split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_tok);
    }

    void close_split_shares() {
        split_share_[0].reset();
        split_share_[1].reset();
    }

    // A prompt chunk every card of the split can run: each opens its own buffers beside its tier, or none runs the
    // MMQ path at all. prompt_rows_ is the width all of them hold (the same doubling plan usually gives them all one).
    bool open_prompt(int total, std::string& err) {
        int rows = 0;
        bool share_room_ok = split_ && !same_dev_ && total >= kMinSplitShareTokens;
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            if (!big_.ready && !open_prompt_card(total, err)) {
                release_prompt();
                return false;
            }
            rows = rows == 0 ? big_.rows : std::min(rows, big_.rows);
            if (share_room_ok) {
                size_t free_b = 0, total_b = 0;
                if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b < kMmqHeadroom + kSplitShareRoom)
                    share_room_ok = false;
            }
        }
        prompt_rows_ = rows;
        if (share_room_ok && !split_share_[0] && !split_share_[1]) open_split_shares(total);
        return true;
    }

    bool open_prompt_card(int total, std::string& err) {
        if (big_.ready) return true;
        cudaStreamSynchronize(stream_);
        core::ExpertTier* tier = m_.shared_tier(card_).tier.get();

        // Pre-load MMQ MXFP4 (when used) & Q8_0 modules before any async copy stream starts
        if (!m_.has_stq_layers()) {
            if (loaded_mmq_.insert({kTypeMXFP4, 2 * g_.n_ff_exp}).second) prefill::mmq::load(kTypeMXFP4, 2 * g_.n_ff_exp);
            if (loaded_mmq_.insert({kTypeMXFP4, g_.n_latent}).second) prefill::mmq::load(kTypeMXFP4, g_.n_latent);
        }
        if (loaded_mmq_.insert({kTypeQ8_0, g_.n_ff_exp}).second) prefill::mmq::load(kTypeQ8_0, g_.n_ff_exp);
        if (loaded_mmq_.insert({kTypeQ8_0, g_.n_latent}).second) prefill::mmq::load(kTypeQ8_0, g_.n_latent);
        if (loaded_mmq_.insert({kTypeQ8_0, g_.n_embd}).second) prefill::mmq::load(kTypeQ8_0, g_.n_embd);
        if (loaded_mmq_.insert({kTypeQ8_0, g_.hca_o_lora}).second) prefill::mmq::load(kTypeQ8_0, g_.hca_o_lora);
        if (loaded_mmq_.insert({kTypeQ8_0, g_.hca_head_dim}).second) prefill::mmq::load(kTypeQ8_0, g_.hca_head_dim);
        if (loaded_mmq_.insert({kTypeQ8_0, g_.hca_o_groups * g_.hca_o_lora}).second)
            prefill::mmq::load(kTypeQ8_0, g_.hca_o_groups * g_.hca_o_lora);

        // the promotions queued by the decode windows land first: until then an evicted home has neither its slot nor
        // its RAM place, and the prompt reads the places
        if (tier) tier->settle();

        int want = kMaxDecodeWindow * 2;
        if (m_.flags().diag_rows > 0) {
            want = std::clamp(m_.flags().diag_rows, kMaxDecodeWindow * 2, kMaxPromptChunk);
        } else {
            while (want < total && want < kMaxPromptChunk) want *= 2;
            want = std::min(want, kMaxPromptChunk);
            // Cap `want` to what fits in free VRAM plus this card's lendable tier slots so a wide prompt on a tight
            // card stays in partial lend at the largest width that fits instead of falling through to lend_all().
            // Never halve `want` (e.g. 32K -> 16K) just to fit optional split PeerShare staging: one 32K expert sweep
            // beats two 16K sweeps with PeerShare.
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) {
                const uint64_t floor_b = tier ? tier->free_floor() : 0;
                uint64_t room = (uint64_t) free_b > floor_b ? (uint64_t) free_b - floor_b : 0;
                const int cur_dev = m_.card_device(card_);
                if (tier)
                    for (const core::ExpertTier::CardSlots& cs : tier->slots_by_card())
                        if (cs.device == cur_dev) room += cs.bytes;
                while (want > kMaxDecodeWindow * 2) {
                    PromptBufs probe;
                    uint64_t need = 0;
                    std::string pe;
                    make_prompt_bufs(probe, want, pe, &need);
                    if (need + kMmqHeadroom <= room) break;
                    want /= 2;
                }
            }
        }

        t_prompt_moe_ms_ = 0;
        t_prompt_peer_wait_ms_ = 0;
        t_ring_ms_ = 0.0;
        n_prompt_dev_ = n_prompt_bus_ = n_prompt_peer_ = n_prompt_cpu_ = n_prompt_file_ = n_prompt_ring_ = 0;
        n_prompt_peer_rows_ = n_prompt_cpu_rows_ = 0;

        // First try bounded partial lend, which leaves GPU 0's hottest decode experts on the card. A chunk wide enough
        // to route to (almost) every expert asks for its ring first and for `want` without the ring second: the ring
        // only pays off at that width (its bytes are 2 * cap expert blobs, and a narrower chunk reloads each layer's
        // experts either way), so a long prompt that does not fit goes to lend_all() whole rather than to a chunk
        // whose MoE PCIe reloads are no longer amortized. A shorter chunk keeps its halving shrink instead.
        if (tier && tier->partial_lend()) {
            struct Try {
                int r;
                uint64_t ring;    ///< ring bytes to leave room for beside the chunk
                uint64_t share;   ///< optional split PeerShare headroom beside the chunk
            };
            std::vector<Try> tries;
            uint64_t want_need = 0;
            if (!split_ && total >= kRingRows && want >= kRingRows) {
                PromptBufs probe;
                std::string pe;
                make_prompt_bufs(probe, want, pe, &want_need);
            }
            const int rcap =
                (!m_.has_stq_layers() && !split_ && total >= kRingRows && want >= kRingRows)
                    ? ring_target_cap(want_need + kMmqHeadroom)
                    : 0;
            const uint64_t ring_need = rcap > 0 ? expert_ring_bytes(rcap) : 0;
            const uint64_t share_room =
                (!m_.has_stq_layers() && split_ && !same_dev_ && total >= kMinSplitShareTokens) ? kSplitShareRoom : 0;
            if (share_room > 0) {
                // Prefer full `want` with PeerShare, then full `want` without PeerShare before ever halving `want`.
                tries.push_back({want, 0, share_room});
                tries.push_back({want, 0, 0});
                for (int R = want / 2; R >= kMaxDecodeWindow * 2; R /= 2) {
                    tries.push_back({R, 0, share_room});
                    tries.push_back({R, 0, 0});
                }
            } else {
                tries.push_back({want, ring_need, 0});
                if (ring_need > 0) tries.push_back({want, 0, 0});   // the ring is what a long chunk pays for, R is not
                else
                    for (int R = want / 2; R >= kMaxDecodeWindow * 2; R /= 2) tries.push_back({R, 0, 0});
            }
            for (const Try& t : tries) {
                PromptBufs probe;
                uint64_t need = 0;
                std::string pe;
                make_prompt_bufs(probe, t.r, pe, &need);
                if (!tier->lend(need + t.ring + kMmqHeadroom + t.share)) {
                    if (m_.flags().diag_rows > 0 && t.ring == 0 && t.share == 0) break;   // --diag-rows tests exactly the width it asked for
                    continue;
                }
                // From the byte lend() gives up, `lent_` says the tier owns VRAM again: every way out of this function
                // (and release_prompt) then runs tier->reclaim(), so nothing a lend took can stay unmapped.
                lent_ = true;
                if (make_prompt_bufs(big_, t.r, pe)) {
                    // MMQ allocates its stream-k buffers on its first launches: a chunk that left the card no room
                    // for them ended the engine
                    size_t free_b = 0, total_b = 0;
                    if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= kMmqHeadroom) {
                        open_prompt_ring(total, t.r);
                        return true;
                    }
                    big_.release();
                }
                break;   // a partial lend has given all it may give: only lend_all() below can top that up
            }
        }
        if (tier) {
            tier->lend_all();
            lent_ = true;
        }
        for (int R = want; R >= kMaxDecodeWindow * 2; R /= 2) {
            if (make_prompt_bufs(big_, R, err)) {
                // MMQ allocates its stream-k buffers on its first launches: a chunk that left the card no room for
                // them ended the engine
                size_t free_b = 0, total_b = 0;
                if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b >= kMmqHeadroom) {
                    open_prompt_ring(total, R);
                    return true;
                }
                big_.release();
                err = "no room for MMQ beside the prompt chunk R=" + std::to_string(R);
            }
            if (m_.flags().diag_rows > 0) break;
        }
        if (tier && lent_) {
            std::string e;
            tier->reclaim(e, true);
            tier->grow();
            lent_ = false;
        }
        return false;
    }

    // The packed prefill expert ring beside the chunk's own buffers (long chunks only). Non-fatal: with no room for
    // it every layer's experts keep staging through stage_[2] as before.
    void open_prompt_ring(int total, int R) {
        if (m_.has_stq_layers() || split_ || ring_ || total < kRingRows || R < kRingRows || !m_.shared_tier(card_).tier)
            return;
        const int cap = ring_target_cap();
        if (cap <= 0) return;
        if (!ring_open(cap, /*allow_shrink=*/true)) cudaGetLastError();
    }

    void release_prompt() {
        const int rows = prompt_rows_;
        prompt_rows_ = 0;
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            if (stream_) cudaStreamSynchronize(stream_);
        }
        close_split_shares();   // free partner-card PeerShare buffers before tier->reclaim() so decode gets 100% VRAM
        for (int c = 0; c < nc_; ++c) {
            ToCard there{*this, c};
            release_prompt_card();
        }
        if (rows > 0 && t_prompt_moe_ms_ > 0.0) {
            const std::string ring_w =
                n_prompt_ring_ > 0 || t_ring_ms_.load() > 0.0
                    ? " ring=" + std::to_string((long long) n_prompt_ring_) + "(" +
                          std::to_string((long long) t_ring_ms_.load()) + "ms)"
                    : "";
            basalt::log::info("basalt ernie55",
                              "prompt MMQ (R=%d): moe=%.0fms (peer_wait=%.0fms), experts dev=%lld bus=%lld file=%lld "
                              "peer=%lld(%lld rows) cpu=%lld(%lld rows)%s",
                              rows, t_prompt_moe_ms_, t_prompt_peer_wait_ms_,
                              (long long) n_prompt_dev_, (long long) n_prompt_bus_, (long long) n_prompt_file_,
                              (long long) n_prompt_peer_, (long long) n_prompt_peer_rows_,
                              (long long) n_prompt_cpu_, (long long) n_prompt_cpu_rows_, ring_w.c_str());
        }
    }

    // One card's prompt buffers, its ring and its tier's lend.
    void release_prompt_card() {
        if (!big_.ready) {
            ring_close();   // belt and braces: a ring only ever opens beside a ready prompt chunk
            return;
        }
        cudaStreamSynchronize(stream_);
        cudaStreamSynchronize(copy_stream_);
        if (big_.stq_dq_stream) cudaStreamSynchronize(big_.stq_dq_stream);
        ring_close();
        big_.release();
        if (core::ExpertTier* tier = m_.shared_tier(card_).tier.get(); tier && lent_) {
            std::string e;
            if (!tier->reclaim(e, /*restore_lent=*/true))
                basalt::log::warn("basalt ernie55", "expert tier reclaim: %s", e.c_str());
            tier->grow();
        }
        lent_ = false;
    }

    // ---- Packed adaptive prefill expert ring (ring_stream_, long chunks only) ----

    // A prompt chunk of kRingRows rows or more routes to (almost) every expert of every layer, so the next layer's
    // experts do not wait for its router: a layer's local experts are packed into one of two ring slots on the ring
    // stream while the layer before it computes. ring_stream_ is its own non-blocking stream: hundreds of H2D copies
    // queue there without ever holding the copy_stream_ (the ev_ids D2H and the stage_[2] overflow staging share it)
    // or letting the routing readback wait behind them.

    // The bytes the prompt MMQ products read past the last expert of a blob buffer: the last row of a matrix whose
    // rows are not a multiple of 256 values is read on to the next multiple (zeros there, a stray scale could be NaN).
    size_t expert_past() const {
        namespace mmq = prefill::mmq;
        size_t past = 16;
        for (const ExpertLayer& el : m_.pack().experts) {
            if (el.blob_bytes == 0) continue;
            if (mmq::supported(el.gu_type)) past = std::max(past, mmq::read_past_bytes(el.gu_type, g_.n_latent));
            if (mmq::supported(el.d_type)) past = std::max(past, mmq::read_past_bytes(el.d_type, g_.n_ff_exp));
        }
        return past;
    }
    size_t expert_ring_bytes(int cap) const { return 2 * (size_t) cap * stride_ + expert_past(); }

    // How many of one layer's experts this card needs in the prefill ring: on single-GPU, only the RAM-resident experts
    // (plus slack for slots that `lend_bytes` will evict from VRAM), so high-VRAM cards do not evict warm resident
    // experts just to hold redundant D2D copies in the ring; on PeerShare, at most half of the non-peer RAM experts
    // so this card never starves its peer.
    int ring_target_cap(uint64_t lend_bytes = 0) const {
        core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
        if (!tier) return g_.n_expert;
        if (!tier->share_for(0)) {
            int ram_only = 0;
            for (int e = 0; e < g_.n_expert; ++e) {
                const core::ExpertTier::Source src = tier->locate(0, e);
                if (!src.dev && src.pinned) ++ram_only;
            }
            const int n_moe = std::max(1, g_.n_layers - g_.n_dense);
            const int extra =
                (lend_bytes > 0 && stride_ > 0)
                    ? (int) ((lend_bytes + (uint64_t) n_moe * stride_ - 1) / ((uint64_t) n_moe * stride_))
                    : 0;
            const int want = ram_only + extra;
            if (want == 0) return 0;
            const int rounded = ((want + kStageExperts - 1) / kStageExperts + 1) * kStageExperts;
            return std::clamp(rounded, kRingMinExperts, g_.n_expert);
        }
        int peer_res = 0;
        for (int e = 0; e < g_.n_expert; ++e)
            if (tier->locate(0, e).peer) ++peer_res;
        const int half_ram = std::max(0, (g_.n_expert - peer_res) / 2);
        return std::clamp(half_ram / kStageExperts * kStageExperts, kRingMinExperts, g_.n_expert);
    }

    // Shrinks the ring to whatever fits above the MMQ headroom, in whole kStageExperts steps, never below
    // kRingMinExperts; false (and nothing allocated) when even that does not fit.
    bool ring_open(int want_cap, bool allow_shrink) {
        const size_t past = expert_past();
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
        const uint64_t floor = kMmqHeadroom + (64ull << 20);
        if (stride_ == 0 || free_b <= floor + past) return false;
        int cap = std::clamp(want_cap > 0 ? want_cap : g_.n_expert, kRingMinExperts, g_.n_expert);
        int fit = (int) ((free_b - floor - past) / (2 * stride_));
        fit = std::min(fit, cap) / kStageExperts * kStageExperts;   // whole staging groups, rounded down
        if (cap > fit) {
            if (!allow_shrink) return false;
            cap = fit;
        }
        while (cap >= kRingMinExperts) {
            if (cudaMalloc((void**) &ring_, expert_ring_bytes(cap)) == cudaSuccess) {
                size_t after_free = 0;
                if (basalt::core::gpu_mem_info(&after_free, &total_b) == cudaSuccess && after_free >= kMmqHeadroom) break;
                cudaFree(ring_);   // MMQ still needs its own room beside the ring
                ring_ = nullptr;
            } else {
                cudaGetLastError();
            }
            cap -= kStageExperts;
        }
        if (!ring_) return false;
        // the whole ring starts zeroed, the read-past bytes above the last slot of slot 1 included
        if (cudaMemset(ring_, 0, expert_ring_bytes(cap)) != cudaSuccess) {
            cudaGetLastError();
            cudaFree(ring_);
            ring_ = nullptr;
            return false;
        }
        ring_cap_ = cap;
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&ring_copied_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&ring_done_[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventRecord(ring_done_[i], stream_) != cudaSuccess) {
                cudaGetLastError();
                ring_close();
                return false;
            }
        }
        ring_layer_[0] = ring_layer_[1] = -1;
        basalt::log::info("basalt ernie55", "prompt expert ring: %d of %d experts per layer (%.2f GiB)", ring_cap_,
                          g_.n_expert, (double) expert_ring_bytes(ring_cap_) / 1073741824.0);
        return true;
    }

    void ring_join() {
        for (std::thread& t : ring_thr_)
            if (t.joinable()) t.join();
    }

    void ring_close() {
        ring_join();
        if (!ring_) return;
        cudaStreamSynchronize(ring_stream_);
        cudaStreamSynchronize(stream_);
        cudaFree(ring_);
        ring_ = nullptr;
        ring_cap_ = 0;
        ring_pos_[0].clear();
        ring_pos_[1].clear();
        for (int i = 0; i < 2; ++i) {
            if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
            if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
            ring_copied_[i] = ring_done_[i] = nullptr;
        }
    }

    // Tier layer `moe_l`'s experts this card computes itself, packed into its slot on ring_stream_ once the layer
    // that last used the slot is done. Peer experts are PeerShare's business, file-only experts stage_[2]'s. When the
    // ring shrunk below the layer's local experts the RAM ones go FIRST: their slow PCIe copies then overlap the
    // attention, and the card-resident ones (a fast D2D) may fall back to staging.
    bool ring_copy(int moe_l) {
        const int slot = moe_l & 1;
        const int l = moe_l + m_.tier_lo(card_);
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
        uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        std::vector<int32_t>& pos = ring_pos_[slot];
        pos.assign((size_t) g_.n_expert, -1);
        cudaStreamWaitEvent(ring_stream_, ring_done_[slot], 0);

        int local = 0;
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            local += (!src.peer && (src.dev || src.pinned)) ? 1 : 0;
        }
        const bool ram_first = local > ring_cap_;
        int p = 0;
        for (int pass = 0; pass < (ram_first ? 2 : 1) && p < ring_cap_; ++pass) {
            for (int e = 0; e < g_.n_expert && p < ring_cap_; ++e) {
                if (pos[(size_t) e] >= 0) continue;   // a RAM expert already packed in the first pass
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                if (src.peer || (!src.dev && !src.pinned)) continue;
                if (ram_first && pass == 0 && !(src.pinned && !src.dev)) continue;
                uint8_t* dst = base + stride_ * (size_t) p;
                if (src.pinned && !src.dev && stride_ == el.blob_bytes) {
                    // a run of experts at consecutive addresses in one RAM arena goes in a single copy
                    int n = 1;
                    while (e + n < g_.n_expert && p + n < ring_cap_) {
                        const core::ExpertTier::Source nx = tier->locate(moe_l, e + n);
                        if (pos[(size_t) (e + n)] >= 0) break;
                        if (nx.peer || !nx.pinned || nx.dev) break;
                        if ((const uint8_t*) nx.pinned - (const uint8_t*) src.pinned !=
                            (ptrdiff_t) n * (ptrdiff_t) el.blob_bytes)
                            break;
                        ++n;
                    }
                    cudaMemcpyAsync(dst, src.pinned, (size_t) n * el.blob_bytes, cudaMemcpyHostToDevice, ring_stream_);
                    for (int j = 0; j < n; ++j) pos[(size_t) (e + j)] = p + j;
                    e += n - 1;
                    p += n;
                    continue;
                }
                if (src.dev)
                    cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, ring_stream_);
                else
                    cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, ring_stream_);
                pos[(size_t) e] = p;
                ++p;
            }
        }
        // The MMQ reads a few bytes past the last expert it launches (a matrix whose last row is not a multiple of 256
        // values is read on to the next multiple, and a stray scale there would be NaN): zero what follows this layer's
        // packed experts, so a layer that packed fewer of them than the one before never reads that one's bytes.
        if (p < ring_cap_) {
            const size_t zero_n = std::min(expert_past(), (size_t) (ring_cap_ - p) * stride_);
            cudaMemsetAsync(base + (size_t) p * stride_, 0, zero_n, ring_stream_);
        }
        cudaEventRecord(ring_copied_[slot], ring_stream_);
        return true;
    }

    // The copies issue from a thread of their own: hundreds of H2D calls can hold the host thread until the bus has
    // taken most of them, and the attention this chunk runs in parallel needs that thread to keep launching.
    // Joining both slots before launching ensures only one host thread queues onto ring_stream_ at a time, preserving
    // strict FIFO order between layer moe_l-1's ring_copied_ event and layer moe_l's copies.
    void ring_start(int moe_l) {
        if (moe_l < 0 || moe_l >= m_.tier_n(card_)) return;   // one card's ring holds only that card's tier layers
        const int slot = moe_l & 1;
        ring_join();
        ring_layer_[slot] = moe_l;
        ring_ok_[slot] = false;
        const int dev = dev_;
        ring_thr_[slot] = std::thread([this, moe_l, slot, dev] {
            cudaSetDevice(dev);
            const double t0 = now_ms();
            ring_ok_[slot] = ring_copy(moe_l);
            t_ring_ms_ += now_ms() - t0;
        });
    }

    // Layer `moe_l`'s experts are in their slot (waits for the thread that issued the copy); false when they are not.
    bool ring_ready(int moe_l) {
        const int slot = moe_l & 1;
        if (ring_layer_[slot] != moe_l) ring_start(moe_l);
        if (ring_thr_[slot].joinable()) ring_thr_[slot].join();
        return ring_ok_[slot];
    }

    // At the start of a part's first layer, kick its tier's MoE layer 0 onto ring_stream_: on card 0 it loads through
    // the dense layer 0 and layer 1's attention, on the head card through its first layer's attention (its cut layer
    // is a MoE layer, so the lead is shorter); later layers are kicked from moe_prompt() right after ring_ready.
    void ring_ahead(int T) {
        if (m_.has_stq_layers() || !ring_ || T < kRingRows) return;
        if (ring_layer_[0] != 0) ring_start(0);
    }

    prefill::PeerShare::Layer make_share_layer(int moe_l) const {
        const ExpertLayer& el = m_.pack().experts[(size_t) (moe_l + m_.tier_lo(card_))];
        const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
        prefill::PeerShare::Layer sl;
        sl.gu_type = el.gu_type;
        sl.d_type = el.d_type;
        sl.blob_bytes = el.blob_bytes;
        sl.stride = sl.gu_stride = sl.d_stride = stride_;
        sl.down_off = lay.down_off;
        const int F = g_.n_ff_exp;
        const float cg = g_.gate_softcap, cu = g_.up_softcap;
        sl.act = [F, cg, cu](const float* gu, float* h, const prefill::PeerShare::Launch& x, void* stream) {
            prefill::mmq::swiglu(gu, h, x.rows, F, /*interleaved=*/false, stream, nullptr, nullptr, 0,
                                 prefill::mmq::SwigluForm{cg, cu});
        };
        return sl;
    }

    void ensure_oa_plan(int A) {
        if (big_.oa_cached_A == A) return;
        const int G = g_.hca_o_groups;
        std::vector<int32_t> hb((size_t) G + 1), hi((size_t) G * A);
        for (int grp = 0; grp <= G; ++grp) hb[(size_t) grp] = grp * A;
        for (int grp = 0; grp < G; ++grp) {
            for (int t = 0; t < A; ++t) hi[(size_t) grp * A + t] = t * G + grp;
        }
        cudaMemcpyAsync(big_.oa_bounds, hb.data(), hb.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(big_.oa_ids, hi.data(), hi.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        big_.oa_cached_A = A;
    }

    void set_mmq_bounds(int tw) {
        if (last_mmq_bounds_t_ != tw) {
            const int32_t bounds[2] = {0, tw};
            cudaMemcpyAsync(d_mmq_bounds_, bounds, sizeof(bounds), cudaMemcpyHostToDevice, stream_);
            last_mmq_bounds_t_ = tw;
        }
    }

    // Quantize FP32 activations [T, n_in] into Q8_1 scratch (MMVQ layout for T <= 8, MMQ layout for T > 8).
    void quantize_q8_input(const float* x, void* xq, int n_in, int T) {
        if (T <= kMaxDecodeWindow) {
            kernels::native_quantize_q8_1(x, xq, n_in, T, stream_);
        } else {
            prefill::mmq::quantize(x, nullptr, xq, kTypeQ8_0, n_in, n_in, T, stream_);
        }
    }

    // Q8_0 matmul y[T, n_out] = xq[T, n_in] @ W[n_out, n_in]^T using pre-quantized xq.
    void matmul_q8_prequant(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int T) {
        if (T <= kMaxDecodeWindow) {
            const Q8xMat m{w->ptr, xq, y, n_out};
            q8_run(&m, 1, n_in, T);
            return;
        }
        if (loaded_mmq_.insert({kTypeQ8_0, n_out}).second) prefill::mmq::load(kTypeQ8_0, n_out);
        set_mmq_bounds(T);
        prefill::mmq::Product p;
        p.w = w->ptr;
        p.type = kTypeQ8_0;
        p.w_rows = n_out;
        p.w_cols = n_in;
        p.expert_bytes = w->bytes;
        p.n = 1;
        p.xq = xq;
        p.bounds = d_mmq_bounds_;
        p.ids = (T <= kAttRows) ? d_mmq_iota_ : big_.pair_ident;
        p.total_rows = T;
        p.max_rows = T;
        p.dst = y;
        p.ld_dst = n_out;
        mmq_->run(p, stream_);
    }

    // Q8_0 matmul y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T (MMVQ for T <= 8, full-T or sliced MMQ for T > 8).
    void matmul_q8(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T) {
        if (T <= kAttRows) {
            quantize_q8_input(x, d_xq_, n_in, T);
            matmul_q8_prequant(w, d_xq_, y, n_in, n_out, T);
            return;
        }
        if (big_.ready && T <= big_.rows && n_in <= std::max(g_.n_latent, g_.n_embd)) {
            prefill::mmq::quantize(x, nullptr, big_.xq1, kTypeQ8_0, n_in, n_in, T, stream_);
            matmul_q8_prequant(w, big_.xq1, y, n_in, n_out, T);
            return;
        }
        for (int t0 = 0; t0 < T; t0 += kAttRows) {
            const int tw = std::min(kAttRows, T - t0);
            quantize_q8_input(x + (size_t) t0 * n_in, d_xq_, n_in, tw);
            matmul_q8_prequant(w, d_xq_, y + (size_t) t0 * n_out, n_in, n_out, tw);
        }
    }

    // A decode window's (T <= 8) inputs quantized once for the matmuls that share them (mmvq8 then reads d_xq_), the
    // same bits as matmul_q8 for each.
    void quant8(const float* x, int n_in, int T) { kernels::native_quantize_q8_1(x, d_xq_, n_in, T, stream_); }
    void mmvq8(const DevTensor* w, float* y, int n_in, int n_out, int T) {
        kernels::native_q8_0_mmvq(w->ptr, d_xq_, y, n_in, n_out, T, stream_);
    }
    // A window's products of one width from the quantized inputs `xq` (the matrices' own, `xq_step` bytes apart, or
    // all the same): q8_mmvq (kernels/q8x.cu, the same bits). Called right after a kernel.
    void q8_products(std::initializer_list<std::pair<const DevTensor*, float*>> mats, const std::vector<int>& rows,
                     int n_in, int T, const void* xq = nullptr, size_t xq_step = 0) {
        Q8xMat m[kQ8xMats];
        int n = 0;
        for (const auto& [w, y] : mats) {
            m[n].w = w->ptr;
            m[n].x = (const uint8_t*) (xq ? xq : d_xq_) + (size_t) n * xq_step;
            m[n].y = y;
            m[n].n_out = rows[(size_t) n];
            ++n;
        }
        q8_run(m, n, n_in, T);
    }
    void q8_run(const Q8xMat* m, int n, int n_in, int T) { q8_mmvq(m, n, n_in, T, stream_); }

    // BF16 matmul using pre-converted BF16 activations x_bf16[T, n_in] via cuBLAS Tensor Cores (FP32 accumulate).
    void matmul_bf16_preconv(const DevTensor* w, const uint16_t* x_bf16, float* y, int n_in, int n_out, int T) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, w->ptr, CUDA_R_16BF, n_in,
                     x_bf16, CUDA_R_16BF, n_in, &beta, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }

    // BF16 matmul y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T (MMVF GEMV for T <= 8, cuBLAS BF16 GEMM for T > 8).
    void matmul_bf16(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T) {
        if (T <= kMaxDecodeWindow || n_in > g_.n_embd) {
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int take = std::min(8, T - t0);
                kernels::bf16_gemv_fp32_mmvf_cols(x + (size_t) t0 * n_in, (const uint16_t*) w->ptr,
                                                  y + (size_t) t0 * n_out, n_in, n_out, take, stream_);
            }
            return;
        }
        for (int t0 = 0; t0 < T; t0 += kAttRows) {
            const int tw = std::min(kAttRows, T - t0);
            kernels::f32_to_bf16_bulk(x + (size_t) t0 * n_in, d_bf16_x_, (int64_t) tw * n_in, stream_);
            matmul_bf16_preconv(w, d_bf16_x_, y + (size_t) t0 * n_out, n_in, n_out, tw);
        }
    }

    // The kernel after a cross-stream wait or an event node starts plainly (a programmatic edge joins two kernels).
    static void after_join() { kernels::pdl_state().plain = 1; }

    // The router's logits (BF16 weights, model.cpp): a decode window's rows by the BF16 GEMV, a prompt chunk's by SGEMM
    // over the weights widened (exactly) into the prompt's scratch.
    void router_logits(const DevTensor* rg, const float* x, float* y, int T) {
        const int H = g_.n_embd, n = 2 * g_.n_expert;
        if (rg->type != kTypeBF16) {
            matmul_f32((const float*) rg->ptr, x, y, H, n, T);
        } else if (T > kMaxDecodeWindow && big_.ready && big_.router_w) {
            bf16_widen_f32((const uint16_t*) rg->ptr, big_.router_w, (int64_t) H * n, stream_);
            matmul_f32(big_.router_w, x, y, H, n, T);
        } else {
            matmul_bf16(rg, x, y, H, n, T);
        }
    }

    // F32 matmul y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T via cuBLAS SGEMM.
    void matmul_f32(const float* w, const float* x, float* y, int n_in, int n_out, int T) {
        const float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, w, n_in, x, n_in, &beta, y, n_out);
    }

    // ---- Fast Prompt MoE (Basalt Tensor-Core MMQ + Copy-Stream Double-Buffering + Dual-GPU PeerShare) ----

    // Pre-stage layer `moe_l`'s GPU-1 resident experts on the peer card while the main card runs attention.
    void prepare_peer(int moe_l, core::ExpertTier* tier) {
        peer_prepared_ = -1;
        if (!tier || moe_l < 0 || moe_l >= m_.tier_n(card_)) return;
        if (layer_is_exl3(m_.pack().experts[(size_t) (moe_l + m_.tier_lo(card_))])) return;
        prefill::PeerShare* share = tier->share_for(moe_l);
        if (!share) return;
        std::vector<prefill::PeerShare::Expert> ex;
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            if (!src.peer) continue;
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer;
            x1.on_peer = true;
            ex.push_back(x1);
        }
        if (!ex.empty()) {
            share->prepare(make_share_layer(moe_l), ex);
            peer_prepared_ = moe_l;
        }
    }

    bool moe_prompt_stq(int l, int moe_l, int T, const float* x_lat, const float* exp_w, float* lat_sum,
                        std::string& err) {
        core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
        if (!tier) { err = "ernie55: expert tier not prepared"; return false; }

        const double t0 = now_ms();
        const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        cudaStream_t st = stream_;
        const size_t n_pairs = (size_t) T * (size_t) K;
        if (!ck(cudaEventSynchronize(big_.ev_ids), "moe_prompt_stq ids sync", err)) return false;

        // CSR bucketing by expert
        h_cnt_.assign((size_t) NE, 0);
        for (size_t p = 0; p < n_pairs; ++p) {
            const int32_t e = big_.h_ids[p];
            if (e < 0 || e >= NE) {
                err = "ernie55: router returned out-of-range expert " + std::to_string(e);
                return false;
            }
            ++h_cnt_[(size_t) e];
        }
        h_off_.resize((size_t) NE + 1);
        h_off_[0] = 0;
        for (int e = 0; e < NE; ++e) h_off_[(size_t) e + 1] = h_off_[(size_t) e] + h_cnt_[(size_t) e];
        h_cur_.assign(h_off_.begin(), h_off_.begin() + NE);
        if (h_pairs_.size() < n_pairs) h_pairs_.resize(n_pairs);
        for (size_t p = 0; p < n_pairs; ++p) h_pairs_[(size_t) h_cur_[(size_t) big_.h_ids[p]]++] = (int32_t) p;

        std::vector<int> used;
        used.reserve((size_t) NE);
        for (int e = 0; e < NE; ++e)
            if (h_cnt_[(size_t) e] > 0) used.push_back(e);

        const int buf = moe_l & 1;
        // Wait for prior layer's map/tok H2D and prior parity layer's fused plan H2D before overwriting host staging.
        if (!ck(cudaEventSynchronize(big_.ev_map), "moe_prompt_stq map sync", err)) return false;
        if (big_.stq_h_done[buf] && !ck(cudaEventSynchronize(big_.stq_h_done[buf]), "moe_prompt_stq h_done sync", err))
            return false;

        int32_t* const map_h = big_.h_pair_map;
        int32_t* const tok_h = big_.h_launch_tok;
        int64_t pos = 0;
        for (int e : used) {
            const int32_t i0 = h_off_[(size_t) e], i1 = h_off_[(size_t) e + 1];
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = h_pairs_[(size_t) idx];
                map_h[(size_t) p] = (int32_t) (pos + (idx - i0));
                tok_h[pos + (idx - i0)] = p / K;
            }
            pos += i1 - i0;
        }

        const float one = 1.0f, zero = 0.0f;
        uint16_t* const x_f16 = (uint16_t*) big_.xq1;
        uint16_t* const h_f16 = (uint16_t*) big_.xq2;
        if (cublasSetStream(cublas_, st) != CUBLAS_STATUS_SUCCESS) {
            err = "ernie55: cuBLAS stream failed in STQ prompt";
            return false;
        }

        // Batch experts so each stage[slot].tok upload stays <= kLaunchRows.
        // Single hot experts with ne > kLaunchRows (e.g. pp8192/pp16384) run solo and upload tok per kStqChunkRows slice.
        for (size_t u0 = 0; u0 < used.size();) {
            const int64_t batch_off = h_off_[(size_t) used[u0]];
            const bool solo_large = (int64_t) h_cnt_[(size_t) used[u0]] > (int64_t) kLaunchRows;
            size_t u1 = u0;
            int64_t batch_rows = 0;
            if (solo_large) {
                batch_rows = (int64_t) h_cnt_[(size_t) used[u0]];
                u1 = u0 + 1;
            } else {
                while (u1 < used.size()) {
                    const int e_next = used[u1];
                    const int64_t ne_next = (int64_t) h_cnt_[(size_t) e_next];
                    if (ne_next > (int64_t) kLaunchRows) break;
                    if (u1 > u0 && batch_rows + ne_next > (int64_t) kLaunchRows) break;
                    batch_rows += ne_next;
                    ++u1;
                }
            }
            MmqStage& BT = big_.stage[big_.stq_launch_seq++ & 1];
            if (!solo_large) {
                cudaMemcpyAsync(BT.tok, tok_h + batch_off, (size_t) batch_rows * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st);
            }

            for (size_t i = u0; i < u1; ++i) {
                const int e = used[i];
                const int64_t epos = h_off_[(size_t) e];
                const int64_t local_off = epos - batch_off;
                const int64_t ne = (int64_t) h_cnt_[(size_t) e];
                const kernels::NativeExpertLayout Lb =
                    kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), L, F);
                if (Lb.bytes != el.blob_size(e)) {
                    err = "ernie55: layer " + std::to_string(l) + " expert " + std::to_string(e) +
                          " blob size does not match STQ layout";
                    return false;
                }
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                const void* blob_dev = nullptr;
                MmqStage* staged = nullptr;
                if (src.dev) {
                    blob_dev = src.dev;
                    ++n_prompt_dev_;
                } else {
                    const size_t sslot = (size_t) (big_.stq_stage_seq++ & 1);
                    MmqStage& B = big_.stage[sslot];
                    staged = &B;
                    cudaStreamWaitEvent(copy_stream_, B.done, 0);
                    const size_t bsz = (size_t) el.blob_size(e);
                    if (src.pinned) {
                        cudaMemcpyAsync(B.blobs, src.pinned, bsz, cudaMemcpyHostToDevice, copy_stream_);
                        ++n_prompt_bus_;
                    } else {
                        // Host-fence prior H2D from stq_stage_host[sslot] before pread overwrites it.
                        if (!ck(cudaEventSynchronize(B.copied), "moe_prompt_stq stage sync", err)) return false;
                        const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                        if (!platform::pread_all(m_.fd(), big_.stq_stage_host[sslot], bsz, off)) {
                            err = "ernie55: failed to read STQ expert " + std::to_string(e) + " of layer " +
                                  std::to_string(l);
                            return false;
                        }
                        cudaMemcpyAsync(B.blobs, big_.stq_stage_host[sslot], bsz, cudaMemcpyHostToDevice, copy_stream_);
                        ++n_prompt_file_;
                    }
                    cudaEventRecord(B.copied, copy_stream_);
                    blob_dev = B.blobs;
                }
                if (ne <= kStqFusedRows) {
                    if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
                    const size_t pslot = (size_t) buf * (size_t) NE + (size_t) e;
                    StqFusedPlan& hp = big_.h_stq_fused_plan[pslot];
                    hp.ptr = (unsigned long long) blob_dev;
                    hp.start[0] = 0;
                    hp.start[1] = (int32_t) ne;
                    hp.ng = 1;
                    StqFusedPlan* dp = big_.stq_fused_plan + pslot;
                    cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
                    kernels::exl3_expert_grouped(Lb, &dp->ptr, dp->start, &dp->ng, big_.pair_ident + epos,
                                                 BT.tok + local_off, 1, ne, x_lat, big_.stq_fused_scr, big_.pair_rows,
                                                 st, 1, 0.f, g_.gate_softcap, g_.up_softcap);
                    if (staged) cudaEventRecord(staged->done, st);
                    continue;
                }
                const int d = (int) (big_.stq_dq_seq++ & 1);
                if (staged) cudaStreamWaitEvent(big_.stq_dq_stream, staged->copied, 0);
                cudaStreamWaitEvent(big_.stq_dq_stream, big_.stq_dq_free[d], 0);
                kernels::exl3_dequant_gu_f16(Lb, blob_dev, big_.stq_dq_gu[d], big_.stq_dq_stream);
                kernels::exl3_dequant_down_f16(Lb, blob_dev, big_.stq_dq_dn[d], big_.stq_dq_stream);
                cudaEventRecord(big_.stq_dq_done[d], big_.stq_dq_stream);
                if (staged) cudaEventRecord(staged->done, big_.stq_dq_stream);
                cudaStreamWaitEvent(st, big_.stq_dq_done[d], 0);
                for (int64_t r0 = 0; r0 < ne; r0 += kStqChunkRows) {
                    const int nc = (int) std::min<int64_t>(kStqChunkRows, ne - r0);
                    const int32_t* chunk_tok = BT.tok + local_off + r0;
                    if (solo_large) {
                        cudaMemcpyAsync(BT.tok, tok_h + epos + r0, (size_t) nc * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st);
                        chunk_tok = BT.tok;
                    }
                    gather_f32_to_f16(x_lat, chunk_tok, x_f16, nc, L, st);
                    if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, nc, L, &one, big_.stq_dq_gu[d],
                                     CUDA_R_16F, L, x_f16, CUDA_R_16F, L, &zero, big_.gu, CUDA_R_32F, 2 * F,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        err = "ernie55: cuBLAS gate/up GEMM failed in STQ prompt";
                        return false;
                    }
                    situ_glu_interleaved_f16((const float*) big_.gu, h_f16, nc, F, g_.gate_softcap, g_.up_softcap, st);
                    if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, L, nc, F, &one, big_.stq_dq_dn[d], CUDA_R_16F,
                                     F, h_f16, CUDA_R_16F, F, &zero,
                                     big_.pair_rows + (size_t) (epos + r0) * (size_t) L, CUDA_R_32F, L,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                        err = "ernie55: cuBLAS down GEMM failed in STQ prompt";
                        return false;
                    }
                }
                cudaEventRecord(big_.stq_dq_free[d], st);
            }
            u0 = u1;
        }

        cudaMemcpyAsync(big_.pair_map, map_h, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(big_.ev_map, st);
        if (big_.stq_h_done[buf]) cudaEventRecord(big_.stq_h_done[buf], st);
        weighted_sum_mapped_f32(big_.pair_rows, big_.pair_map, exp_w, T, K, L, lat_sum, st);
        t_prompt_moe_ms_ += now_ms() - t0;
        return true;
    }

    bool moe_prompt(int l, int moe_l, int T, const float* x_lat, const float* exp_w, float* lat_sum,
                    std::string& err) {
        if (layer_is_exl3(m_.pack().experts[(size_t) l]))
            return moe_prompt_stq(l, moe_l, T, x_lat, exp_w, lat_sum, err);
        namespace mmq = prefill::mmq;
        core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
        if (!tier) { err = "ernie55: expert tier not prepared"; return false; }

        const double t0 = now_ms();
        const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, L, F);

        const size_t n_pairs = (size_t) T * K;
        if (!ck(cudaEventSynchronize(big_.ev_ids), "moe_prompt ids sync", err)) return false;

        // Flat CSR counting-sort bucketing (zero heap allocations per layer, identical ascending pair order)
        h_cnt_.assign((size_t) NE, 0);
        for (size_t p = 0; p < n_pairs; ++p) {
            const int32_t e = big_.h_ids[p];
            if (e < 0 || e >= NE) {
                err = "ernie55: router returned out-of-range expert " + std::to_string(e);
                return false;
            }
            ++h_cnt_[(size_t) e];
        }
        h_off_.resize((size_t) NE + 1);
        h_off_[0] = 0;
        for (int e = 0; e < NE; ++e) h_off_[(size_t) e + 1] = h_off_[(size_t) e] + h_cnt_[(size_t) e];
        h_cur_.assign(h_off_.begin(), h_off_.begin() + NE);
        if (h_pairs_.size() < n_pairs) h_pairs_.resize(n_pairs);
        for (size_t p = 0; p < n_pairs; ++p) {
            const int32_t e = big_.h_ids[p];
            h_pairs_[(size_t) h_cur_[(size_t) e]++] = (int32_t) p;
        }

        // Join this layer's prefill expert ring BEFORE the PeerShare split so experts already copied into GPU 0's
        // ring stay on GPU 0 (counted with 0 remaining bus bytes) instead of being reassigned and copied again to GPU 1.
        const bool ringed = ring_ && T >= kRingRows && ring_ready(moe_l);
        const std::vector<int32_t>* rpos_ptr = ringed ? &ring_pos_[moe_l & 1] : nullptr;

        // Plan GPU 1 (PeerShare) split: GPU 1 takes its own resident experts + balanced RAM share via peer_take.
        // Interleave heavy and light RAM experts so every prefix [0..k) has the same average row density as the
        // remaining suffix, letting peer_take balance BOTH compute rows and PCIe blob bytes 50/50 across both GPUs.
        prefill::PeerShare* share = active_share(moe_l, tier);
        const bool had_prepared = (share != nullptr && peer_prepared_ == moe_l);
        peer_prepared_ = -1;
        std::vector<uint8_t> away((size_t) NE, 0);
        if (share) {
            std::vector<int> ram_all;
            int64_t main_rows = 0, peer_rows = 0;
            double main_bytes = 0;
            for (int e = NE - 1; e >= 0; --e) {
                const int64_t nr = h_cnt_[(size_t) e];
                if (nr == 0) continue;
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                const bool in_ring = rpos_ptr && (size_t) e < rpos_ptr->size() && (*rpos_ptr)[(size_t) e] >= 0;
                if (src.peer) {
                    away[(size_t) e] = 1;
                    peer_rows += nr;
                } else if (src.pinned && !src.dev && !in_ring) {
                    ram_all.push_back(e);
                } else {
                    main_rows += nr;
                    if (!src.dev && !in_ring) main_bytes += (double) el.blob_bytes;
                }
            }
            std::sort(ram_all.begin(), ram_all.end(),
                      [&](int a, int b) { return h_cnt_[(size_t) a] > h_cnt_[(size_t) b]; });
            std::vector<int> ram;
            std::vector<int64_t> ram_rows;
            ram.reserve(ram_all.size());
            ram_rows.reserve(ram_all.size());
            size_t lo = 0, hi = ram_all.size();
            while (lo < hi) {
                const int e_hi = ram_all[lo++];
                ram.push_back(e_hi);
                ram_rows.push_back((int64_t) h_cnt_[(size_t) e_hi]);
                if (lo < hi) {
                    const int e_lo = ram_all[--hi];
                    ram.push_back(e_lo);
                    ram_rows.push_back((int64_t) h_cnt_[(size_t) e_lo]);
                }
            }
            const int take = share_peer_take(moe_l, tier, ram_rows, main_rows, main_bytes, peer_rows);
            for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
        }

        // Order peer experts with GPU-1 resident experts FIRST (ascending id) to match PeerShare::prepare() prefix,
        // followed by peer_take RAM experts.
        std::vector<int> used, peer;
        used.reserve((size_t) NE);
        peer.reserve((size_t) NE);
        if (share) {
            for (int e = 0; e < NE; ++e) {
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                if (src.peer && (h_cnt_[(size_t) e] > 0 || had_prepared)) peer.push_back(e);
            }
            for (int e = 0; e < NE; ++e) {
                if (h_cnt_[(size_t) e] == 0) continue;
                if (away[(size_t) e]) {
                    if (!tier->locate(moe_l, e).peer) peer.push_back(e);
                } else {
                    used.push_back(e);
                }
            }
        } else {
            for (int e = 0; e < NE; ++e)
                if (h_cnt_[(size_t) e] > 0) used.push_back(e);
        }

        // Optional CPU helper ONLY for short prompts (T <= 256): offload 1..4-row RAM experts in parallel
        struct CpuWork {
            std::vector<kernels::cpu::ExpertJobMulti> jobs;
            std::vector<int32_t> pair, act_tok;
            int64_t at = 0;
            std::thread th;
            void join() { if (th.joinable()) th.join(); }
            ~CpuWork() { join(); }
        } cpu;

        if (T <= kCpuShortLimit && tier->pool()) {
            int bus = 0;
            for (int e : used) {
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                bus += (src.pinned && !src.dev);
            }
            if (bus > 2) {
                if (!cpu_rows_) {
                    if (cudaMallocHost((void**) &cpu_rows_, (size_t) kCpuMaxRows * L * sizeof(float)) != cudaSuccess ||
                        cudaMallocHost((void**) &cpu_x_, (size_t) kCpuShortLimit * L * sizeof(float)) != cudaSuccess ||
                        !(cpu_act_ = (uint8_t*) platform::alloc_aligned((size_t) kCpuShortLimit * kernels::cpu::kNativeActBytes, 64))) {
                        err = "ernie55: out of host memory for short-prompt CPU share";
                        return false;
                    }
                }
                std::vector<int> cand, cand_rows;
                int crow = 0;
                for (int c = 1; c <= kCpuMaxRowPerExp; ++c) {
                    for (int e : used) {
                        const core::ExpertTier::Source src = tier->locate(moe_l, e);
                        if (!src.pinned || src.dev || h_cnt_[(size_t) e] != c || crow + c > kCpuMaxRows) continue;
                        cand.push_back(e);
                        cand_rows.push_back(c);
                        crow += c;
                    }
                }
                int take = 0, rsum = 0;
                while (take < (int) cand.size() && rsum + cand_rows[(size_t) take] <= bus - take - 1)
                    rsum += cand_rows[(size_t) take++];
                if (take > 0) {
                    std::vector<uint8_t> taken((size_t) NE, 0);
                    std::vector<int32_t> tok_slot((size_t) T, -1);
                    int out_row = 0;
                    for (int ci = 0; ci < take; ++ci) {
                        const int e = cand[(size_t) ci], c = cand_rows[(size_t) ci];
                        const core::ExpertTier::Source src = tier->locate(moe_l, e);
                        kernels::cpu::ExpertJobMulti j;
                        j.blob = src.pinned;
                        j.nt = c;
                        const int32_t* ep = h_pairs_.data() + h_off_[(size_t) e];
                        for (int i = 0; i < c; ++i) {
                            const int32_t p = ep[i], t = p / K;
                            if (tok_slot[(size_t) t] < 0) {
                                tok_slot[(size_t) t] = (int32_t) cpu.act_tok.size();
                                cpu.act_tok.push_back(t);
                            }
                            j.nact[i] = cpu_act_ + (size_t) tok_slot[(size_t) t] * kernels::cpu::kNativeActBytes;
                            j.out[i] = cpu_rows_ + (size_t) out_row * L;
                            cpu.pair.push_back(p);
                            ++out_row;
                        }
                        cpu.jobs.push_back(j);
                        taken[(size_t) e] = 1;
                    }
                    used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return taken[(size_t) e] != 0; }),
                               used.end());
                    cudaStreamWaitEvent(copy_stream_, big_.ev_xlat, 0);
                    cudaMemcpyAsync(cpu_x_, x_lat, (size_t) T * L * sizeof(float), cudaMemcpyDeviceToHost, copy_stream_);
                    if (!ck(cudaStreamSynchronize(copy_stream_), "moe_prompt cpu_x sync", err)) return false;
                    n_prompt_cpu_ += (int64_t) cpu.jobs.size();
                    n_prompt_cpu_rows_ += (int64_t) cpu.pair.size();
                    cpu.th = std::thread([this, tier, moe_l, &cpu, L] {
                        const kernels::cpu::NativeFmt& f = tier->fmt(moe_l);
                        for (size_t i = 0; i < cpu.act_tok.size(); ++i)
                            kernels::cpu::native_quant_act(f, cpu_x_ + (size_t) cpu.act_tok[i] * L,
                                                           cpu_act_ + i * kernels::cpu::kNativeActBytes);
                        tier->pool()->run_split_multi_native(f, cpu.jobs.data(), (int) cpu.jobs.size());
                    });
                }
            }
        }

        // Ensure previous layer's async H2D of h_pair_map / h_launch_tok / h_launch_bounds finished before overwriting
        if (!ck(cudaEventSynchronize(big_.ev_map), "moe_prompt map sync", err)) return false;

        // Compute row layout in big_.pair_rows: [GPU 0 used rows | GPU 1 peer rows | CPU rows]
        int64_t main_total = 0, peer_total = 0;
        for (int e : used) main_total += h_cnt_[(size_t) e];
        for (int e : peer) peer_total += h_cnt_[(size_t) e];
        int32_t* map_h = big_.h_pair_map;

        if (!cpu.jobs.empty()) {
            cpu.at = main_total + peer_total;
            for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (cpu.at + (int64_t) i);
        }

        // Launch GPU 1 PeerShare asynchronously while GPU 0 runs its double-buffered MMQ groups
        if (!peer.empty()) {
            peer_tok_flat_.clear();
            peer_tok_flat_.reserve((size_t) peer_total);
            std::vector<prefill::PeerShare::Expert> ex;
            ex.reserve(peer.size());
            int64_t end = main_total;
            for (size_t i = 0; i < peer.size(); ++i) {
                const int e = peer[i];
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                const size_t tok_off = peer_tok_flat_.size();
                const int32_t cnt = h_cnt_[(size_t) e];
                const int32_t* ep = h_pairs_.data() + h_off_[(size_t) e];
                for (int32_t j = 0; j < cnt; ++j) {
                    const int32_t p = ep[j];
                    peer_tok_flat_.push_back(p / K);
                    map_h[(size_t) p] = (int32_t) end++;
                }
                prefill::PeerShare::Expert x1;
                x1.blob = src.peer ? src.peer : src.pinned;
                x1.on_peer = src.peer != nullptr;
                x1.tok = cnt > 0 ? peer_tok_flat_.data() + tok_off : nullptr;
                x1.n = cnt;
                ex.push_back(x1);
            }
            if (!share->run(make_share_layer(moe_l), x_lat, T, ex, big_.pair_rows + (size_t) main_total * L, stream_, err))
                return false;
            n_prompt_peer_ += (int64_t) peer.size();
            n_prompt_peer_rows_ += peer_total;
        }

        // Quantize x_lat ONCE for all T rows on stream_, then gather per GPU-0 launch via mmq::gather_q8
        if (!used.empty()) mmq::quantize(x_lat, nullptr, big_.xq_lat, el.gu_type, L, L, T, stream_);

        // The pre-packed launch tables and the double-buffered stage alternate from counters the ring's direct
        // launches and the staged overflow experts share, so the two paths continue seamlessly into each other.
        int32_t tok_cur = 0, bnd_cur = 0;
        int64_t pos_cur = 0;
        int launch_idx = 0;

        // A prompt chunk of >= kRingRows rows routes to (almost) every expert: those whose blobs the ring already
        // packed on ring_stream_ (while earlier layers computed) launch their MMQ straight from the ring slot; the
        // overflow experts keep the copy_stream_ staging below. Bit-identical either way: the same blob bytes at the
        // same stride, the same tok/bounds row layout (a gap between packed slots runs as empty bounds entries), the
        // same row mapping and weighted sum.
        if (ringed && moe_l + 1 < m_.tier_n(card_) && ring_layer_[(moe_l + 1) & 1] != moe_l + 1)
            ring_start(moe_l + 1);   // the next layer's copies queue on ring_stream_ while this layer's MMQ runs
        if (ringed) {
            const int slot = moe_l & 1;
            cudaStreamWaitEvent(stream_, ring_copied_[slot], 0);
            const uint8_t* rbase = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
            const std::vector<int32_t>& rpos = ring_pos_[slot];
            std::vector<int> in_ring, rest;
            in_ring.reserve(used.size());
            rest.reserve(used.size());
            for (int e : used) {
                if ((size_t) e < rpos.size() && rpos[(size_t) e] >= 0) in_ring.push_back(e);
                else rest.push_back(e);
            }
            used = std::move(rest);
            n_prompt_ring_ += (int64_t) in_ring.size();
            // ascending packed slot: every launch walks the ring from a low position to strictly higher ones
            std::sort(in_ring.begin(), in_ring.end(),
                      [&](int a, int b) { return rpos[(size_t) a] < rpos[(size_t) b]; });

            // Flatten the ringed experts into slices of <= kLaunchRows just like the staged path below
            struct RingSlice {
                int e;
                int32_t off;
                int32_t n;
            };
            std::vector<RingSlice> rslices;
            rslices.reserve(in_ring.size());
            for (int e : in_ring) {
                const int32_t total_c = h_cnt_[(size_t) e];
                for (int32_t off = 0; off < total_c; off += kLaunchRows)
                    rslices.push_back({e, off, std::min<int32_t>(kLaunchRows, total_c - off)});
            }
            for (size_t rb0 = 0; rb0 < rslices.size();) {
                const int p0 = rpos[(size_t) rslices[rb0].e];
                size_t rb1 = rb0;
                int64_t rows = 0, max_rows = 0;
                while (rb1 < rslices.size() && rpos[(size_t) rslices[rb1].e] < p0 + kStageExperts) {
                    if (rb1 > rb0 && rslices[rb1].e == rslices[rb1 - 1].e) break;
                    const int64_t c = rslices[rb1].n;
                    if (rb1 > rb0 && rows + c > kLaunchRows) break;
                    rows += c;
                    max_rows = std::max(max_rows, c);
                    ++rb1;
                }
                const int nb = rpos[(size_t) rslices[rb1 - 1].e] - p0 + 1;   // packed slots, gaps included
                const int32_t tok_off = tok_cur, bnd_off = bnd_cur;
                int32_t ntok = 0;
                if (!bounds_fit(big_, bnd_cur, nb, err)) return false;   // the launch writes 1 + nb entries here
                big_.h_launch_bounds[bnd_cur++] = 0;
                size_t cur = rb0;
                for (int q = 0; q < nb; ++q) {
                    if (cur < rb1 && rpos[(size_t) rslices[cur].e] == p0 + q) {   // a gap expert keeps empty bounds
                        const RingSlice& sl = rslices[cur];
                        const int32_t* ep = h_pairs_.data() + h_off_[(size_t) sl.e] + sl.off;
                        for (int32_t j = 0; j < sl.n; ++j) {
                            const int32_t p = ep[j];
                            map_h[(size_t) p] = (int32_t) (pos_cur + ntok);
                            big_.h_launch_tok[tok_cur++] = p / K;
                            ++ntok;
                        }
                        ++cur;
                    }
                    big_.h_launch_bounds[bnd_cur++] = ntok;
                }

                // The tok/bounds tables ride stream_ (which owns them); the blobs are already on the card, so this
                // launch reads them straight from its ring slot instead of a stage_[2] blob buffer.
                MmqStage& B = big_.stage[launch_idx++ & 1];
                cudaMemcpyAsync(B.tok, big_.h_launch_tok + tok_off, (size_t) rows * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
                cudaMemcpyAsync(B.bounds, big_.h_launch_bounds + bnd_off, (size_t) (nb + 1) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_);
                mmq::gather_q8(big_.xq_lat, T, B.tok, big_.xq1, rows, L, stream_);
                const uint8_t* w = rbase + (size_t) p0 * stride_;
                mmq::Product p;
                p.w = w;
                p.type = el.gu_type;
                p.w_rows = 2 * (int64_t) F;
                p.w_cols = L;
                p.expert_bytes = stride_;
                p.n = nb;
                p.xq = big_.xq1;
                p.bounds = B.bounds;
                p.ids = big_.pair_ident;
                p.total_rows = rows;
                p.max_rows = max_rows;
                p.dst = big_.gu;
                p.ld_dst = p.w_rows;
                mmq_->run(p, stream_);

                mmq::swiglu(big_.gu, big_.h, rows, F, /*interleaved=*/false, stream_, nullptr, nullptr, 0,
                            mmq::SwigluForm{g_.gate_softcap, g_.up_softcap});

                mmq::quantize(big_.h, nullptr, big_.xq2, el.d_type, F, F, rows, stream_);
                mmq::Product d;
                d.w = w + lay.down_off;
                d.type = el.d_type;
                d.w_rows = L;
                d.w_cols = F;
                d.expert_bytes = stride_;
                d.n = nb;
                d.xq = big_.xq2;
                d.bounds = B.bounds;
                d.ids = big_.pair_ident + pos_cur;
                d.total_rows = rows;
                d.max_rows = max_rows;
                d.dst = big_.pair_rows;
                d.ld_dst = L;
                mmq_->run(d, stream_);
                cudaEventRecord(B.done, stream_);   // the overflow staging may recycle B only once its MMQ is done
                pos_cur += rows;
                rb0 = rb1;
            }
            cudaEventRecord(ring_done_[slot], stream_);   // the slot's ring bytes are read: it may be refilled
        }

        // Flatten GPU-0 experts into slices of <= kLaunchRows so even a single super-hot expert at wide chunks never overruns
        struct UsedSlice {
            int e;
            int32_t off;
            int32_t n;
        };
        std::vector<UsedSlice> slices;
        slices.reserve(used.size());
        for (int e : used) {
            const int32_t total_c = h_cnt_[(size_t) e];
            for (int32_t off = 0; off < total_c; off += kLaunchRows) {
                slices.push_back({e, off, std::min<int32_t>(kLaunchRows, total_c - off)});
            }
        }

        // Pre-pack all GPU-0 launch tok/bounds into pinned host tables once so the staging loop needs ZERO host syncs
        struct LaunchPlan {
            size_t b0;
            int nb;
            int64_t rows, max_rows, pos;
            int32_t tok_off, bnd_off;
        };
        std::vector<LaunchPlan> plans;
        plans.reserve((slices.size() + kStageExperts - 1) / kStageExperts + 4);
        for (size_t b0 = 0; b0 < slices.size();) {
            int nb = 0;
            int64_t rows = 0, max_rows = 0;
            while (b0 + (size_t) nb < slices.size() && nb < kStageExperts) {
                const int64_t c = slices[b0 + (size_t) nb].n;
                if (nb > 0 && rows + c > kLaunchRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++nb;
            }
            const int32_t tok_off = tok_cur, bnd_off = bnd_cur;
            int32_t ntok = 0;
            if (!bounds_fit(big_, bnd_cur, nb, err)) return false;   // the launch writes 1 + nb entries here
            big_.h_launch_bounds[bnd_cur++] = 0;
            for (int q = 0; q < nb; ++q) {
                const UsedSlice& sl = slices[b0 + (size_t) q];
                const int32_t* ep = h_pairs_.data() + h_off_[(size_t) sl.e] + sl.off;
                for (int32_t j = 0; j < sl.n; ++j) {
                    const int32_t p = ep[j];
                    map_h[(size_t) p] = (int32_t) (pos_cur + ntok);
                    big_.h_launch_tok[tok_cur++] = p / K;
                    ++ntok;
                }
                big_.h_launch_bounds[bnd_cur++] = ntok;
            }
            plans.push_back({b0, nb, rows, max_rows, pos_cur, tok_off, bnd_off});
            pos_cur += rows;
            b0 += (size_t) nb;
        }

        // GPU 0 double-buffered staging on copy_stream_ overlapped with Blackwell Tensor-Core MMQ on stream_
        // (and 8-thread parallel file prefetch overlapped with PCIe H2D + GPU MMQ when spilled experts exist).
        const uint64_t layer_file_off = m_.pack().experts_range.offset + el.offset;
        bool bounce_busy[2] = {false, false};
        struct BounceDrain {
            PromptFileReader& reader;
            PromptBufs& bufs;
            bool (&busy)[2];
            ~BounceDrain() {
                std::string ign;
                (void) reader.wait(ign);
                for (int s = 0; s < 2; ++s) {
                    if (busy[s] && bufs.stage[s].copied) (void) cudaEventSynchronize(bufs.stage[s].copied);
                }
            }
        } bounce_drain{file_reader_, big_, bounce_busy};
        auto collect_file_jobs = [&](const LaunchPlan& lp, PromptFileReader::Job out_jobs[kStageExperts]) -> int {
            int nf = 0;
            for (int q = 0; q < lp.nb; ++q) {
                const int e = slices[lp.b0 + (size_t) q].e;
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                if (!src.dev && !src.pinned && !src.peer) out_jobs[nf++] = {e, q};
            }
            return nf;
        };
        auto start_file_prefetch = [&](int slot, const LaunchPlan& lp) -> bool {
            PromptFileReader::Job fjobs[kStageExperts];
            const int nf = collect_file_jobs(lp, fjobs);
            if (nf == 0) return true;
            if (!ensure_file_bounce(err)) return false;
            if (bounce_busy[slot]) {
                if (!ck(cudaEventSynchronize(big_.stage[slot].copied), "file bounce wait", err)) return false;
                bounce_busy[slot] = false;
            }
            file_reader_.start(m_.fd(), layer_file_off, el.blob_bytes, stride_, file_bounce_[slot], fjobs, nf);
            return true;
        };

        if (!plans.empty() && !start_file_prefetch(launch_idx & 1, plans[0])) return false;

        for (size_t li = 0; li < plans.size(); ++li) {
            const LaunchPlan& lp = plans[li];
            const int cur = launch_idx++ & 1;
            const int nxt = cur ^ 1;
            MmqStage& B = big_.stage[cur];

            if (!file_reader_.wait(err)) return false;

            cudaStreamWaitEvent(copy_stream_, B.done, 0);
            bool used_bounce = false;
            for (int q = 0; q < lp.nb; ++q) {
                const int e = slices[lp.b0 + (size_t) q].e;
                uint8_t* dst = B.blobs + (size_t) q * stride_;
                const core::ExpertTier::Source src = tier->locate(moe_l, e);
                if (src.dev) {
                    cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_stream_);
                    ++n_prompt_dev_;
                } else if (src.pinned) {
                    cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_stream_);
                    ++n_prompt_bus_;
                } else if (src.peer) {
                    core::PeerExperts* pe = tier->peer_for(moe_l);
                    cudaMemcpyPeerAsync(dst, dev_, src.peer, pe->device(), el.blob_bytes, copy_stream_);
                } else {
                    uint8_t* b = file_bounce_[cur] + (size_t) q * stride_;
                    cudaMemcpyAsync(dst, b, el.blob_bytes, cudaMemcpyHostToDevice, copy_stream_);
                    ++n_prompt_file_;
                    used_bounce = true;
                }
            }
            cudaEventRecord(B.copied, copy_stream_);
            if (used_bounce) bounce_busy[cur] = true;

            cudaStreamWaitEvent(stream_, B.copied, 0);
            cudaMemcpyAsync(B.tok, big_.h_launch_tok + lp.tok_off, (size_t) lp.rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.bounds, big_.h_launch_bounds + lp.bnd_off, (size_t) (lp.nb + 1) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);

            mmq::gather_q8(big_.xq_lat, T, B.tok, big_.xq1, lp.rows, L, stream_);
            mmq::Product p;
            p.w = B.blobs;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) F;
            p.w_cols = L;
            p.expert_bytes = stride_;
            p.n = lp.nb;
            p.xq = big_.xq1;
            p.bounds = B.bounds;
            p.ids = big_.pair_ident;
            p.total_rows = lp.rows;
            p.max_rows = lp.max_rows;
            p.dst = big_.gu;
            p.ld_dst = p.w_rows;
            mmq_->run(p, stream_);

            mmq::swiglu(big_.gu, big_.h, lp.rows, F, /*interleaved=*/false, stream_, nullptr, nullptr, 0,
                        mmq::SwigluForm{g_.gate_softcap, g_.up_softcap});

            mmq::quantize(big_.h, nullptr, big_.xq2, el.d_type, F, F, lp.rows, stream_);
            mmq::Product d;
            d.w = B.blobs + lay.down_off;
            d.type = el.d_type;
            d.w_rows = L;
            d.w_cols = F;
            d.expert_bytes = stride_;
            d.n = lp.nb;
            d.xq = big_.xq2;
            d.bounds = B.bounds;
            d.ids = big_.pair_ident + lp.pos;
            d.total_rows = lp.rows;
            d.max_rows = lp.max_rows;
            d.dst = big_.pair_rows;
            d.ld_dst = L;
            mmq_->run(d, stream_);
            cudaEventRecord(B.done, stream_);

            if (li + 1 < plans.size() && !start_file_prefetch(nxt, plans[li + 1])) return false;
        }
        for (int s = 0; s < 2; ++s) {
            if (bounce_busy[s]) {
                bounce_busy[s] = false;
                if (!ck(cudaEventSynchronize(big_.stage[s].copied), "file bounce drain", err)) return false;
            }
        }

        const double tw0 = now_ms();
        if (!peer.empty() && !share->join(stream_, err)) return false;
        t_prompt_peer_wait_ms_ += now_ms() - tw0;
        if (T >= kPeerPrepareRows && l + 1 < g_.n_layers) prepare_peer(moe_l + 1, tier);

        if (!cpu.jobs.empty()) {
            cpu.join();
            cudaMemcpyAsync(big_.pair_rows + (size_t) cpu.at * L, cpu_rows_,
                            cpu.pair.size() * (size_t) L * sizeof(float), cudaMemcpyHostToDevice, stream_);
        }

        cudaMemcpyAsync(big_.pair_map, map_h, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaEventRecord(big_.ev_map, stream_);
        weighted_sum_mapped_f32(big_.pair_rows, big_.pair_map, exp_w, T, K, L, lat_sum, stream_);
        t_prompt_moe_ms_ += now_ms() - t0;
        return true;
    }

    // Lazily allocates double-buffered portable pinned host staging for spilled prompt experts.
    bool ensure_file_bounce(std::string& err) {
        for (int i = 0; i < 2; ++i) {
            if (!file_bounce_[i] &&
                !ck(cudaHostAlloc((void**) &file_bounce_[i], (size_t) kStageExperts * stride_, cudaHostAllocPortable),
                    "file bounce", err))
                return false;
        }
        return true;
    }

    // ---- Decode MoE (1..8 rows via core::ExpertTier LRU + PeerExperts + CPU pool) ----

    bool run_moe_experts_decode(int moe_l, int T, const float* x_lat, const int32_t* exp_ids, std::string& err) {
        auto& st = m_.shared_tier(card_);
        core::ExpertTier* tier = st.tier.get();
        if (!tier) { err = "ernie55: expert tier not prepared"; return false; }

        const int K = g_.n_used;
        const int Ldim = g_.n_latent;
        const int global_l = moe_l + m_.tier_lo(card_);
        const ExpertLayer& el = m_.pack().experts[(size_t) global_l];
        const bool exl3 = layer_is_exl3(el);
        const auto L = [&]() {
            auto lay = exl3 ? kernels::NativeExpertLayout{}
                            : kernels::native_expert_layout(kTypeMXFP4, kTypeMXFP4, Ldim, g_.n_ff_exp, 0.0f);
            lay.gate_softcap = g_.gate_softcap;
            lay.up_softcap = g_.up_softcap;
            return lay;
        }();

        for (int t0 = 0; t0 < T; t0 += kMaxDecodeWindow) {
            const int tw = std::min(kMaxDecodeWindow, T - t0);
            const int entries = tw * K;
            const float* x_lat_w = x_lat + (size_t) t0 * (size_t) Ldim;
            const int32_t* ids_w = exp_ids + (size_t) t0 * (size_t) K;
            float* exp_out_w = d_exp_out_ + (size_t) t0 * (size_t) K * (size_t) Ldim;

            cudaMemcpyAsync(h_ids_.data(), ids_w, (size_t) entries * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
            cudaMemcpyAsync(st.h_x, x_lat_w, (size_t) tw * (size_t) Ldim * sizeof(float), cudaMemcpyDeviceToHost,
                            stream_);
            if (!ck(core::window_sync::host_sync(stream_), "moe sync", err)) return false;

            tier->begin_token(tw);
            std::vector<int32_t> uniq;
            std::vector<core::ExpertTier::Use> uses;
            uniq.reserve((size_t) entries);
            uses.reserve((size_t) entries);
            for (int idx = 0; idx < entries; ++idx) {
                const int32_t eid = h_ids_[(size_t) idx];
                if (eid < 0) continue;   // dropped by --route-tail-skip (weight is 0.0)
                const int tok = idx / K;
                int found = -1;
                for (int u = 0; u < (int) uniq.size(); ++u) {
                    if (uniq[(size_t) u] == eid) { found = u; break; }
                }
                if (found < 0) {
                    found = (int) uniq.size();
                    uniq.push_back(eid);
                    uses.push_back(core::ExpertTier::Use{});
                }
                auto& u = uses[(size_t) found];
                u.tok[u.nt] = tok;
                u.row[u.nt] = idx;
                ++u.nt;
            }

            if (!exl3) kernels::native_quantize_q8_1(x_lat_w, d_xq_, Ldim, tw, stream_);

            std::vector<int> cpu_rows;
            cpu_rows.reserve((size_t) entries);

            int offset = 0;
            core::PeerExperts* peer = exl3 ? nullptr : tier->peer_for(moe_l);
            while (offset < (int) uniq.size()) {
                const int batch = std::min((int) uniq.size() - offset, core::ExpertTier::kMaxK);
                if (peer && !peer->arm(L, st.h_x, tw, K, 8, err)) return false;
                core::ExpertTier::Lookup lk;
                if (!tier->lookup(moe_l, uniq.data() + offset, batch, lk, err)) return false;
                tier->fetch(moe_l, lk, uses.data() + offset);

                if (peer) {
                    std::vector<int32_t> p_ids((size_t) entries, 0), p_kind((size_t) entries, 0);
                    for (int i = 0; i < batch; ++i) {
                        if (!lk.peer[i]) continue;
                        const int kind_v = lk.fetched[i] ? 3 : 2;
                        const auto& u = uses[(size_t) (offset + i)];
                        for (int j = 0; j < u.nt; ++j) {
                            p_ids[(size_t) u.row[j]] = uniq[(size_t) (offset + i)];
                            p_kind[(size_t) u.row[j]] = kind_v;
                            cpu_rows.push_back(u.row[j]);
                        }
                    }
                    if (!peer->raise(moe_l, p_ids.data(), p_kind.data(), err)) return false;
                }

                bool any_cpu = false;
                for (int i = 0; i < batch; ++i) {
                    if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i] && !lk.reading[i]) {
                        any_cpu = true;
                        const auto& u = uses[(size_t) (offset + i)];
                        for (int j = 0; j < u.nt; ++j) cpu_rows.push_back(u.row[j]);
                    }
                }
                struct CpuJoin {
                    core::ExpertTier* t = nullptr;
                    void join() {
                        if (t) {
                            t->finish_cpu();
                            t = nullptr;
                        }
                    }
                    ~CpuJoin() { join(); }
                } cpu_join;
                if (any_cpu) {
                    tier->start_cpu_window(moe_l, st.h_x, lk, uses.data() + offset, st.h_rows, false);
                    cpu_join.t = tier;
                }

                int n_gpu_grp = 0, n_gpu_ent = 0;
                for (int i = 0; i < batch; ++i) {
                    if (!lk.dev[i]) continue;
                    h_grp_ptr_[(size_t) n_gpu_grp] = (unsigned long long) lk.dev[i];
                    h_grp_start_[(size_t) n_gpu_grp] = n_gpu_ent;
                    const auto& u = uses[(size_t) (offset + i)];
                    for (int j = 0; j < u.nt; ++j) {
                        h_ent_dst_[(size_t) n_gpu_ent] = u.row[j];
                        h_ent_tok_[(size_t) n_gpu_ent] = u.tok[j];
                        ++n_gpu_ent;
                    }
                    ++n_gpu_grp;
                }
                h_grp_start_[(size_t) n_gpu_grp] = n_gpu_ent;
                if (n_gpu_grp > 0) {
                    tier->await_fetch(stream_);
                    if (exl3) {
                        uint32_t words[kMaxV8Words];
                        unsigned long long ptr[kLookupK];
                        int32_t gstart[kLookupK + 1];
                        uint32_t vec_off[kLookupK], dn_off[kLookupK];
                        int gu_t_of[kLookupK], d_t_of[kLookupK];
                        size_t up_off_of[kLookupK];
                        int ng = 0, ne = 0;
                        for (int i = 0; i < batch; ++i) {
                            if (!lk.dev[i]) continue;
                            const int e = uniq[(size_t) (offset + i)];
                            const int gut = el.gu_type_of(e), dt = el.d_type_of(e);
                            const kernels::NativeExpertLayout Lb =
                                kernels::exl3_expert_layout(gut, dt, Ldim, g_.n_ff_exp);
                            ptr[ng] = (unsigned long long) lk.dev[i];
                            gstart[ng] = ne;
                            vec_off[ng] = (uint32_t) (Lb.bytes - kernels::cpu::exl3_vec_bytes(Ldim, g_.n_ff_exp));
                            dn_off[ng] = (uint32_t) Lb.down_off;
                            gu_t_of[ng] = gut;
                            d_t_of[ng] = dt;
                            up_off_of[ng] = Lb.up_off;
                            ne += uses[(size_t) (offset + i)].nt;
                            ++ng;
                        }
                        gstart[ng] = ne;
                        int32_t gu_idx[kLookupK], d_idx[kLookupK];
                        kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
                        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                        bool gdone[kLookupK] = {}, ddone[kLookupK] = {};
                        for (int g0i = 0; g0i < ng; ++g0i) {
                            if (!gdone[g0i]) {
                                const int t = gu_t_of[g0i], off = gpos;
                                for (int g = g0i; g < ng; ++g)
                                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0i]};
                            }
                            if (!ddone[g0i]) {
                                const int t = d_t_of[g0i], off = dpos;
                                for (int g = g0i; g < ng; ++g)
                                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                                d_b[n_d++] = {t, off, dpos - off, 0};
                            }
                        }
                        const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1,
                                  off_tok = off_dst + ne, off_vec = off_tok + ne, off_dn = off_vec + ng,
                                  off_gui = off_dn + ng, off_di = off_gui + ng, total_words = off_di + ng;
                        std::memcpy(words, ptr, (size_t) ng * 8);
                        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                        words[off_ng] = (uint32_t) ng;
                        std::memcpy(words + off_dst, h_ent_dst_.data(), (size_t) ne * 4);
                        std::memcpy(words + off_tok, h_ent_tok_.data(), (size_t) ne * 4);
                        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                        put_words_chunked(words, d_v8_plan_, total_words, stream_);
                        auto* dp = (uint32_t*) d_v8_plan_;
                        kernels::exl3_expert_grouped_v8(
                            Ldim, g_.n_ff_exp, (const unsigned long long*) dp, (const int32_t*) (dp + off_start),
                            (const int32_t*) (dp + off_ng), (const int32_t*) (dp + off_dst),
                            (const int32_t*) (dp + off_tok), dp + off_vec, dp + off_dn,
                            (const int32_t*) (dp + off_gui), gu_b, n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ne,
                            x_lat_w, d_exp_scratch_, exp_out_w, stream_, 0.f, g_.gate_softcap, g_.up_softcap);
                    } else {
                        cudaMemcpyAsync(d_grp_ptr_, h_grp_ptr_.data(), (size_t) n_gpu_grp * sizeof(unsigned long long),
                                        cudaMemcpyHostToDevice, stream_);
                        cudaMemcpyAsync(d_grp_start_, h_grp_start_.data(), (size_t) (n_gpu_grp + 1) * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_);
                        cudaMemcpyAsync(d_n_groups_, &n_gpu_grp, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                        cudaMemcpyAsync(d_ent_dst_, h_ent_dst_.data(), (size_t) n_gpu_ent * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_);
                        cudaMemcpyAsync(d_ent_tok_, h_ent_tok_.data(), (size_t) n_gpu_ent * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, stream_);
                        kernels::native_expert_grouped(L, d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_, d_ent_tok_,
                                                       n_gpu_grp, n_gpu_ent, d_xq_, d_exp_scratch_, exp_out_w, stream_);
                    }
                    tier->release_fetch(stream_);
                }
                if (peer && !peer->run_fetched(err)) return false;

                cpu_join.join();
                if (peer) {
                    if (!peer->finish(st.h_rows, err)) return false;
                    cudaSetDevice(dev_);
                }

                bool any_read = false;
                for (int i = 0; i < batch; ++i) {
                    if (lk.reading[i]) {
                        any_read = true;
                        const auto& u = uses[(size_t) (offset + i)];
                        for (int j = 0; j < u.nt; ++j) cpu_rows.push_back(u.row[j]);
                    }
                }
                if (any_read) {
                    if (!tier->await_reads(err)) return false;
                    tier->start_cpu_window(moe_l, st.h_x, lk, uses.data() + offset, st.h_rows, true);
                    tier->finish_cpu();
                }

                tier->promote(moe_l, lk);

                for (int row : cpu_rows) {
                    cudaMemcpyAsync(exp_out_w + (size_t) row * Ldim, st.h_rows + (size_t) row * Ldim,
                                    (size_t) Ldim * sizeof(float), cudaMemcpyHostToDevice, stream_);
                }
                cpu_rows.clear();
                offset += batch;
            }
        }
        return true;
    }

    // ---- split decode windows: the graphs' doorbell, the host's placement, the joiner ---------------------------
    //
    // A decode layer of a card that has a tier runs as two CUDA graphs with the host's expert placement between them.
    // Graph 0 is everything up to the shared expert: its last kernels copy the window's latent rows and the router's
    // ids into mapped memory and bump word [0] (the doorbell), so the host has the ids while the card still works. The
    // host then asks the tier for the experts, queues the card's own share and the fetched ones, sends the second card
    // its share and starts the pool's, and writes every routed row's address - the card's own output rows, the mapped
    // rows the pool and the second card fill, or the zero row of a dropped pair - into the plan beside the hits, so no
    // row is copied about: the sum reads them where they stand. Graph 1 is routed_up and the FFN's update. A card
    // without a tier, a prompt and graphs off run the very same launches one by one.

    // The published ids have landed in the mapped staging (the stream goes on meanwhile); a launch that failed never
    // writes them.
    bool await_ids(std::string& err) {
        const volatile uint32_t* seq = h_words_;
        if (*seq == seq_want_) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        }
        (void) cudaStreamQuery(stream_);   // flush the driver queue before spinning
        {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
            core::window_sync::HostSpin spin;
            for (int s = 0; s < (1 << 22); ++s) {
                if (*seq == seq_want_) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    return true;
                }
                platform::cpu_relax();
            }
        }
        core::window_sync::host_sync(stream_);
        if (*seq == seq_want_) return true;
        err = "ernie55: the router's ids did not arrive";
        seq_want_ = *seq;
        return false;
    }

    // While a layer's sum waits for the pool's and the second card's rows the card's memory idles once its own experts
    // are queued: the next layer's widest products, or the output head where the layer is the card's last, are read
    // into L2 meanwhile, so those products read L2 instead of memory. The requests start behind the card's experts and
    // stop once the wait is over; they change no result. At most 7/12 of the card's L2, so their tail does not evict
    // their own head.
    void read_ahead(int l, uint32_t word, cudaStream_t st) {
        if (ra_.empty()) {   // every layer's ranges, once
            int l2 = 0;
            uint64_t cap = kL2Prefetch;
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev_) == cudaSuccess && l2 > 0)
                cap = std::min<uint64_t>(kL2Prefetch, ((uint64_t) l2 * 7 / 12) & ~15ull);
            ra_.resize((size_t) g_.n_layers);
            for (int k = 0; k < g_.n_layers; ++k) {
                L2Ranges& r = ra_[(size_t) k];
                uint64_t left = cap;
                int n = 0;
                const auto add = [&](const DevTensor* t) {
                    if (t == nullptr || n == kL2Ranges || ((uintptr_t) t->ptr & 15) != 0) return;
                    r.p[n] = t->ptr;
                    r.n[n] = std::min<uint64_t>(t->bytes, left) & ~15ull;
                    left -= r.n[n];
                    n += r.n[n] > 0;
                };
                if (k + 1 < g_.n_layers && m_.card_of(k + 1) == m_.card_of(k)) {
                    // the layer's two widest products, in the order its kernels read them
                    const bool dsa = g_.is_dsa(k + 1);
                    static constexpr const char* kHca[] = {"attn_q_b.weight", "attn_output_b.weight"};
                    static constexpr const char* kDsa[] = {"attn_kv_b.weight", "attn_output.weight"};
                    for (const char* name : dsa ? kDsa : kHca) add(m_.tensor(k + 1, name));
                } else if (k + 1 == g_.n_layers && m_.card_of(k) == m_.head_card()) {
                    add(m_.tensor("output.weight"));
                }
            }
        }
        if (ra_[(size_t) l].n[0] == 0) return;
        cudaEventRecord(ra_ev_, st);
        cudaStreamWaitEvent(ra_stream_, ra_ev_, 0);
        l2_read_ahead(ra_[(size_t) l], ra_mark_, word, ra_stream_);
    }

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

    // The routed experts of one decode layer, the tier placing them: the second card's share goes out first (its
    // kernels wait on the card for the plan), the pool starts on the RAM experts while the card's share launches, and
    // the word that ends the sum's wait is written by join_moe - on the joiner thread, while this one queues the next
    // layer's work, so the card goes on as soon as the rows are in. `lat_norm` is the latent's RMS weight: the sum,
    // the norm and its quantization read every routed row through the plan's row pointers.
    bool moe_group(int l, int moe_l, int T, const float* lat_norm, std::string& err) {
        auto& st = m_.shared_tier(card_);
        core::ExpertTier* tier = st.tier.get();
        const int K = g_.n_used, L = g_.n_latent;
        const int entries = T * K;
        if (!join_moe(err)) return false;   // the layer before this one's rows land before its expert slots are reused
        pend_ = Pending{};
        pend_.on = true;
        pend_card_ = card_;
        pend_.tl = moe_l;
        pend_.tier = tier;
        pend_.stream = stream_;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const bool exl3 = layer_is_exl3(el);
        core::PeerExperts* peer = exl3 ? nullptr : tier->peer_for(moe_l);
        if (peer) {
            if (!peer->prepare_for_copy_pump(err)) return false;
            tier->pump(moe_l, 2 + T);
            if (!peer->arm(dec_layout_, st.h_x, T, K, core::policy::peer_groups(T), err)) return false;
            pend_.peer = peer;
        } else {
            tier->pump(moe_l, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
        }
        if (!await_ids(err)) return false;
        int32_t uniq[kLookupK];
        int uidx[kLookupK];   // a pair's distinct expert, -1 for a pair the routing dropped
        int nu = 0;
        core::ExpertTier::Use* use = pend_.use;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_dec_[(size_t) t * K + k];
                const int r = t * K + k;
                int u = -1;
                if (e >= 0) {
                    if (e >= g_.n_expert) {
                        err = "ernie55: the router picked expert " + std::to_string(e);
                        return false;
                    }
                    u = 0;
                    while (u < nu && uniq[u] != e) ++u;
                    if (u == nu) {
                        uniq[nu++] = e;
                        use[u] = core::ExpertTier::Use{};
                    }
                    use[u].tok[use[u].nt] = t;
                    use[u].row[use[u].nt] = r;
                    ++use[u].nt;
                }   // id -1: --route-tail-skip dropped the pair (its weight is 0), so nothing computes it
                uidx[r] = u;
            }
        core::ExpertTier::Lookup& lk = pend_.lk;
        if (!tier->lookup(moe_l, uniq, nu, lk, err)) return false;
        const int n_fetched = tier->fetch(moe_l, lk, use);
        if (peer) {   // the second card's plan first: its rows are the last of the two cards' to land
            int32_t kind[kLookupK] = {};
            for (int r = 0; r < entries; ++r)
                kind[r] = uidx[r] < 0 || !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
            if (!peer->raise(moe_l, h_ids_dec_, kind, err)) return false;
            pend_.peer_raised = true;
        }
        bool on_peer = false;
        for (int i = 0; i < nu; ++i) {
            pend_.cpu = pend_.cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            pend_.reading = pend_.reading || lk.reading[i];
            on_peer = on_peer || lk.peer[i];
        }
        if (pend_.cpu || pend_.reading || on_peer) {   // the sum waits for the rows the host brings
            pend_.word = ++join_seq_;
            pend_.word_at = h_words_ + 1;
        }
        // a promotion only queues its copies (a later pump sends them), so it is decided now and they start behind
        // this layer's sum; experts still being read from the file are decided once they landed
        if (pend_.cpu && !pend_.reading) tier->promote(moe_l, lk);
        if (pend_.cpu) tier->start_cpu_window(moe_l, st.h_x, lk, use, st.h_rows);   // it takes longest
        // the card's share: the experts its slots hold, then the fetched ones once their copies landed; the plans
        // travel in kernel parameters, in stream order, to buffers of their own
        const auto make_plan = [&](WindowPlan& p, bool fetched, int& ne) {
            int ng = 0;
            ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                p.ptr[ng] = (unsigned long long) lk.dev[i];
                p.start[ng] = ne;
                for (int j = 0; j < use[i].nt; ++j) {
                    p.dst[ne] = use[i].row[j];
                    p.tok[ne] = use[i].tok[j];
                    ++ne;
                }
                ++ng;
            }
            p.start[ng] = ne;
            p.ng[0] = ng;
            return ng;
        };
        const auto launch = [&](void* dev, int ng, int ne) {
            const WindowPlan* dp = (const WindowPlan*) dev;
            kernels::native_expert_grouped(dec_layout_, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ng, ne, d_xq_lat_,
                                           d_exp_scratch_, d_exp_out_, stream_);
        };
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan) {
            uint32_t words[kMaxV8Words];
            unsigned long long ptr[kLookupK];
            int32_t gstart[kLookupK + 1];
            uint32_t vec_off[kLookupK], dn_off[kLookupK];
            int gu_t_of[kLookupK], d_t_of[kLookupK];
            size_t up_off_of[kLookupK];
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                const int e = uniq[i];
                const int gut = el.gu_type_of(e), dt = el.d_type_of(e);
                const kernels::NativeExpertLayout Lb = kernels::exl3_expert_layout(gut, dt, L, g_.n_ff_exp);
                ptr[ng] = (unsigned long long) lk.dev[i];
                gstart[ng] = ne;
                vec_off[ng] = (uint32_t) (Lb.bytes - kernels::cpu::exl3_vec_bytes(L, g_.n_ff_exp));
                dn_off[ng] = (uint32_t) Lb.down_off;
                gu_t_of[ng] = gut;
                d_t_of[ng] = dt;
                up_off_of[ng] = Lb.up_off;
                ne += use[i].nt;
                ++ng;
            }
            if (ng == 0) return;
            gstart[ng] = ne;
            int32_t gu_idx[kLookupK], d_idx[kLookupK];
            kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            bool gdone[kLookupK] = {}, ddone[kLookupK] = {};
            for (int g0i = 0; g0i < ng; ++g0i) {
                if (!gdone[g0i]) {
                    const int t = gu_t_of[g0i], off = gpos;
                    for (int g = g0i; g < ng; ++g)
                        if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                    gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0i]};
                }
                if (!ddone[g0i]) {
                    const int t = d_t_of[g0i], off = dpos;
                    for (int g = g0i; g < ng; ++g)
                        if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1, off_tok = off_dst + ne,
                      off_vec = off_tok + ne, off_dn = off_vec + ng, off_gui = off_dn + ng, off_di = off_gui + ng,
                      total_words = off_di + ng;
            std::memcpy(words, ptr, (size_t) ng * 8);
            std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
            words[off_ng] = (uint32_t) ng;
            {
                auto* dst = (int32_t*) (words + off_dst);
                auto* tok_i = (int32_t*) (words + off_tok);
                int idx = 0;
                for (int i = 0; i < nu; ++i) {
                    if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                    for (int j = 0; j < use[i].nt; ++j) {
                        dst[idx] = use[i].row[j];
                        tok_i[idx] = use[i].tok[j];
                        ++idx;
                    }
                }
            }
            std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
            std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
            std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
            std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
            put_words_chunked(words, dev_plan, total_words, stream_);
            auto* dp = (uint32_t*) dev_plan;
            kernels::exl3_expert_grouped_v8(L, g_.n_ff_exp, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                            dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, ne, d_x_lat_, d_exp_scratch_,
                                            d_exp_out_, stream_, 0.f, g_.gate_softcap, g_.up_softcap);
        };
        WindowPut put;
        int ne = 0;
        for (int r = 0; r < entries; ++r)
            put.rows[r] = (unsigned long long) (uidx[r] < 0 || lk.dropped[uidx[r]]
                                                    ? tier->zero_row()
                                                    : lk.dev[uidx[r]] ? d_exp_out_ + (size_t) r * L
                                                                      : d_rows_ + (size_t) r * L);
        if (exl3) {
            put_words_chunked(put.rows, d_rowptr_, entries * 2, stream_);
            dispatch_v8(false, d_v8_plan_);
        } else {
            const int nhits = make_plan(put.plan, false, ne);
            put_words(&put, d_ex_plan_, (int) ((offsetof(WindowPut, rows) + (size_t) entries * 8) / 4), stream_);
            if (nhits) launch(d_ex_plan_, nhits, ne);
        }
        if (pend_.word) read_ahead(l, pend_.word, stream_);
        if (n_fetched) {
            if (exl3) {
                tier->await_fetch(stream_);
                dispatch_v8(true, d_v8_plan2_);
                tier->release_fetch(stream_);
            } else {
                WindowPlan p2;
                const int ng = make_plan(p2, true, ne);
                if (ng > 0) {
                    tier->await_fetch(stream_);
                    put_words(&p2, d_ex_plan2_, (int) (sizeof(WindowPlan) / 4), stream_);
                    launch(d_ex_plan2_, ng, ne);
                    tier->release_fetch(stream_);
                }
            }
        }
        if (peer && !peer->run_fetched(err)) return false;   // theirs run once their copies land, long after these
        if (pend_.word) wait_word_mark(d_words_ + 1, pend_.word, ra_mark_, stream_);
        after_join();   // the sum starts plainly: it follows a wait for another thread's writes
        const float* const* rows =
            exl3 ? (const float* const*) d_rowptr_
                 : (const float* const*) ((uint8_t*) d_ex_plan_ + offsetof(WindowPut, rows));
        rms_norm_q8_ptrs(rows, lat_norm, T, L, g_.rms_eps, nullptr, d_xq_, stream_, d_exp_w_, K);
        if (!peer && !pend_.reading) {   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
            tier->mark_gap(stream_);
            tier->pump(-1, 2 + T);
        }
        // the rows land and the word is written on the joiner thread while this one queues the next layer's work; a
        // layer with experts still being read from the file is joined here, once the next layer's graphs are out
        if (use_joiner_ && pend_.word && !pend_.reading) {
            if (!joiner_.joinable()) joiner_ = std::thread([this] { joiner_loop(); });
            {
                std::lock_guard<std::mutex> g(jm_);
                jwork_ = true;
                jdone_.store(false, std::memory_order_relaxed);
            }
            pend_.jdispatched = true;
            jcv_.notify_one();
        }
        return true;
    }

    void joiner_loop() {
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(jm_);
                jcv_.wait(lk, [this] { return jwork_ || jstop_; });
                if (jstop_ && !jwork_) return;
                jwork_ = false;
            }
            cudaSetDevice(m_.card_device(pend_card_));   // the pending layer's card (the split runs layers on both)
            std::string e;
            jok_ = join_body(e);
            jerr_ = e;
            jdone_.store(true, std::memory_order_release);
        }
    }

    // The pool's and the second card's share placed: the pool's rows land, the experts read from the file run, the
    // second card's rows land, and the word the sum waits for is written. On every way out, so a stream never waits
    // for good.
    bool join_body(std::string& err) {
        const core::OnDevice here(m_.card_device(pend_card_));   // restore caller's device when run synchronously
        Pending& pd = pend_;
        core::ExpertTier& tier = *pd.tier;   // the layer's tier and stream, as moe_group found them
        cudaStream_t st = pd.stream;
        float* h_rows = m_.shared_tier(pend_card_).h_rows;
        bool ok = true;
        if (pd.cpu) tier.finish_cpu();
        if (pd.reading) {
            if (tier.await_reads(err)) {
                tier.start_cpu_window(pd.tl, m_.shared_tier(pend_card_).h_x, pd.lk, pd.use, h_rows, /*reading=*/true);
                tier.finish_cpu();
            } else {
                ok = false;
            }
            tier.promote(pd.tl, pd.lk);
        }
        std::string pe;
        if (pd.peer && pd.peer_raised && !pd.peer->finish(nullptr, pe)) ok = false;
        if (pd.peer && !pd.peer_raised) pd.peer->raise(0, nullptr, nullptr, pe);   // the armed share goes out empty
        cudaSetDevice(m_.card_device(pend_card_));   // the peer's calls may have left its card current before mark_gap
        if (!pe.empty() && err.empty()) err = pe;
        if (pd.word) {
            std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
            *pd.word_at = pd.word;
        }
        if (pd.reading) tier.mark_gap(st);
        return ok;
    }

    bool join_moe(std::string& err) {
        if (!pend_.on) return true;
        if (pend_.jdispatched) {   // the joiner's result
            while (!jdone_.load(std::memory_order_acquire)) platform::cpu_relax();
            pend_.on = false;
            pend_.jdispatched = false;
            if (!jok_ && err.empty()) err = jerr_;
            return jok_;
        }
        const bool ok = join_body(err);
        pend_.on = false;
        return ok;
    }

    // A decode window's positions and embedding rows into the row buffers (pinned staging), outside its graph.
    bool stage_rows(const int32_t* tokens, int64_t pos0, int T, std::string& err) {
        const int H = g_.n_embd;
        if (!h_stage_pos_ && (!ck(cudaMallocHost(&h_stage_pos_, kMaxDecodeWindow * sizeof(int32_t)), "stage pos", err) ||
                              !ck(cudaMallocHost(&h_stage_emb_, (size_t) kMaxDecodeWindow * H * sizeof(float)), "stage emb", err)))
            return false;
        for (int t = 0; t < T; ++t) {
            h_stage_pos_[t] = (int32_t) (pos0 + t);
            if (!m_.embedding_row(tokens[t], h_stage_emb_ + (size_t) t * H)) {
                err = "ernie55: token id out of vocabulary range";
                return false;
            }
        }
        cudaMemcpyAsync(d_pos_, h_stage_pos_, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(d_x_in_, h_stage_emb_, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, stream_);
        if (split_) {   // the head card's layers read the same positions; its rows cross on hand_off
            ToCard there{*this, 1};
            cudaMemcpyAsync(d_pos_, h_stage_pos_, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        }
        return true;
    }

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

    // One forward of T rows across the whole cut: card 0 runs layers [0, cut_), the rows cross on hand_off, the head
    // card runs the rest (and the logits). Without a split it is the single part it always was.
    bool forward_rows(const int32_t* tokens, int64_t pos0, int T, bool want_logits, bool use_prompt_moe,
                      std::string& err) {
        if (!split_) return forward_part(tokens, pos0, T, want_logits, use_prompt_moe, 0, g_.n_layers, err);
        if (!forward_part(tokens, pos0, T, /*want_logits=*/false, use_prompt_moe, 0, cut_, err)) return false;
        if (!hand_off(T, err)) return false;
        set_card(1);
        const bool ok = forward_part(tokens, pos0, T, want_logits, use_prompt_moe, cut_, g_.n_layers, err);
        set_card(0);
        return ok;
    }

    // `T` rows at pos0.., layers [l0, l1), on the current card: its row buffers, its caches, its tier, its ring.
    bool forward_part(const int32_t* tokens, int64_t pos0, int T, bool want_logits, bool use_prompt_moe, int l0,
                      int l1, std::string& err) {
        const int H = g_.n_embd;
        const bool fp8 = m_.cache_fp8();

        // Select row buffers (temporary PromptBufs when T > kAttRows, else permanent kAttRows buffers)
        const bool big = big_.ready && big_.own_row_bufs && T > kAttRows;
        int32_t* p_pos = big ? big_.pos : d_pos_;
        float* p_res_a = big ? big_.res_a : d_res_a_;
        float* p_res_b = big ? big_.res_b : d_res_b_;
        float* p_x_in = big ? big_.x_in : d_x_in_;
        float* p_x_norm = big ? big_.x_norm : d_x_norm_;
        float* p_sub_out = big ? big_.sub_out : d_sub_out_;
        float* p_mhc_ws = big ? big_.mhc_ws : d_mhc_ws_;
        float* p_mhc_coef = big ? big_.mhc_coef : d_mhc_coef_;
        float* p_ff_g = big ? big_.ff_g : d_ff_g_;
        float* p_ff_u = big ? big_.ff_u : d_ff_u_;
        float* p_ff_h = big ? big_.ff_h : d_ff_h_;
        float* p_rlogits = big ? big_.rlogits : d_rlogits_;
        int32_t* p_exp_ids = big ? big_.exp_ids : d_exp_ids_;
        float* p_exp_w = big ? big_.exp_w : d_exp_w_;
        float* p_x_lat = big ? big_.x_lat : d_x_lat_;
        float* p_lat_sum = big ? big_.lat_sum : d_lat_sum_;
        float* p_lat_norm = big ? big_.lat_norm : d_lat_norm_;
        float* p_routed_out = big ? big_.routed_out : d_routed_out_;

        if (!staged_ && l0 == 0) {   // a decode window stages its rows before its graph (stage_rows)
            if ((int) h_pos_.size() < T) h_pos_.resize(T);
            if ((int) h_emb_.size() < T * H) h_emb_.resize((size_t) T * H);
            for (int t = 0; t < T; ++t) {
                h_pos_[(size_t) t] = (int32_t) (pos0 + t);
                if (!m_.embedding_row(tokens[t], h_emb_.data() + (size_t) t * H)) {
                    err = "ernie55: token id out of vocabulary range";
                    return false;
                }
            }
            cudaMemcpyAsync(p_pos, h_pos_.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(p_x_in, h_emb_.data(), (size_t) T * (size_t) H * sizeof(float), cudaMemcpyHostToDevice,
                            stream_);
        } else if (!staged_) {   // the rows came over the cut already: this card's part only needs its positions
            cudaMemcpyAsync(p_pos, h_pos_.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        }
        if (l0 == 0)   // the mHC streams start in the embedding; a later part reads the rows that crossed the cut
            broadcast_streams(p_x_in, T, H, p_res_a, stream_);

        core::ExpertTier* tier_ptr = m_.shared_tier(card_).tier.get();
        const bool lossy_route = (want_logits || staged_) && !use_prompt_moe && tier_ptr && tier_ptr->route_lossy();
        if (lossy_route && !staged_) {
            tier_ptr->publish_held(stream_);
            after_join();
        }

        float* res = p_res_a;
        float* res_next = p_res_b;

        peer_prepared_ = -1;
        if (use_prompt_moe && ring_ && T >= kRingRows) {   // a ring outlives one chunk: start the layer slots fresh
            ring_join();
            ring_layer_[0] = ring_layer_[1] = -1;
        }
        // A split decode window's graphs, opened and closed around the launches below (which are the same whether
        // they are captured or replayed): the dense layers of this card's range hold no host work at all and run as
        // one graph of theirs, and every MoE layer runs as two with the host's expert placement between them. A card
        // whose tier is not there (graphs_ off) and a window too wide for the host's plan stay on the plain path.
        const bool dec_moe = graphs_ && dec_window_ && !use_prompt_moe && T <= kMaxDecodeWindow &&
                             (int64_t) T * g_.n_used <= kLookupK;
        GraphPart dense_part, head_part;
        bool dense_open = false;
        for (int l = l0; l < l1; ++l) {
            const bool moe_layer = dec_moe && l >= g_.n_dense;
            GraphPart moe0, moe1;
            if (dec_moe && l < g_.n_dense) {   // the dense prefix holds no host work: one graph for the rows
                if (!dense_open) {
                    dense_part.start(*this, &gx_dense_[(size_t) T - 1], err);
                    if (!dense_part.ok()) return false;
                    dense_open = true;
                }
                if (dense_part.replayed()) continue;   // graph already executed all dense layers (res stays res_a)
            } else if (dense_open) {   // the last dense layer's graph goes out before the first MoE layer's work
                if (!dense_part.stop(err)) return false;
                dense_open = false;
            }
            if (moe_layer) {
                moe0.start(*this, &gx_moe_layer(l, T, 0), err);
                if (!moe0.ok()) return false;
                if (moe0.replayed()) {
                    std::swap(res, res_next);   // Part 0 wrote attention mhc_post into res_next
                    ++seq_want_;                // Part 0 rang the doorbell once on the card
                    const DevTensor* ln = req_t(l, "ffn_latent_norm.weight", err);
                    if (!ln) return false;
                    if (!moe_group(l, l - m_.tier_lo(card_), T, (const float*) ln->ptr, err)) return false;
                    moe1.start(*this, &gx_moe_layer(l, T, 1), err);
                    if (!moe1.ok()) return false;
                    if (moe1.replayed()) {
                        std::swap(res, res_next);   // Part 1 wrote FFN mhc_post back into res_a
                        continue;
                    }
                    const DevTensor* lu = req_t(l, "ffn_routed_up.weight", err);
                    if (!lu) return false;
                    const Q8xMat mlu{lu->ptr, d_xq_, p_routed_out, H};
                    q8_run(&mlu, 1, g_.n_latent, T);
                    mhc_post(p_sub_out, res, p_mhc_coef, kHcCoef, T, H, res_next, stream_, p_routed_out);
                    std::swap(res, res_next);
                    if (drafter_ && card_ == m_.head_card()) {
                        const int slot = drafter_->feature_slot(l);
                        if (slot >= 0) {
                            const int tap = std::min(T, kDsparkWindow);
                            const int t0 = T - tap;
                            mhc_stream_mean(res + (size_t) t0 * kHcMult * H, tap, H, d_feat_ + (size_t) slot * H,
                                            drafter_->feature_floats(), stream_);
                        }
                    }
                    if (!moe1.stop(err)) return false;
                    continue;
                }
            }
            if (use_prompt_moe) {
                // Keep Basalt's 60s serve stall watchdog informed during large prompt chunks (e.g. 8K tokens @ 130K+ ctx)
                core::progress_beat();
                core::progress_tick();
                core::progress_at("ernie55 prompt chunk: layer", l, pos0);
                if (l == m_.tier_lo(card_) && T >= kPeerPrepareRows) prepare_peer(0, tier_ptr);
                // this card's first layer kicks its tier's MoE layer 0 onto the ring stream (global layer 0 elsewhere)
                if (l == l0) ring_ahead(T);
            }
            // ---- Attention sublayer (mHC on full T; attention itself sliced to <= kAttRows = 128) ----
            const DevTensor *hc_fn = req_t(l, "hc_attn_fn.weight", err),
                            *hc_sc = req_t(l, "hc_attn_scale.weight", err),
                            *hc_bs = req_t(l, "hc_attn_base.weight", err),
                            *anorm = req_t(l, "attn_norm.weight", err),
                            *vha_m = req_t(l, "attn_vha_mix.weight", err),
                            *agate = req_t(l, "attn_gate.weight", err),
                            *asink = req_t(l, "attn_sinks.weight", err);
            if (!hc_fn || !hc_sc || !hc_bs || !anorm || !vha_m || !agate || !asink) return false;

            // a window (T <= 8) takes the fused launches (kernels.hpp: the same bits as the sequences they replace)
            const bool fuse = T <= kMaxDecodeWindow;
            if (fuse) {   // x_norm and its Q8_1 in d_xq_
                mhc_pre_norm(res, (const float*) hc_fn->ptr, (const float*) hc_sc->ptr, (const float*) hc_bs->ptr, T, H,
                             g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, (const float*) anorm->ptr, g_.rms_eps, p_mhc_ws,
                             d_mhc_cnt_, p_mhc_coef, p_x_norm, d_xq_, stream_);
            } else {
                mhc_mixes(res, (const float*) hc_fn->ptr, (const float*) hc_sc->ptr, (const float*) hc_bs->ptr, T, H,
                          g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, p_mhc_ws, p_mhc_coef, stream_);
                mhc_pre(res, p_mhc_coef, kHcCoef, T, H, p_x_in, stream_);
                kernels::rms_norm_rows(p_x_in, (const float*) anorm->ptr, T, H, g_.rms_eps, p_x_norm, stream_);
            }

            if (!g_.is_dsa(l)) {
                const DevTensor *qa = req_t(l, "attn_q_a.weight", err), *qan = req_t(l, "attn_q_a_norm.weight", err),
                                *qb = req_t(l, "attn_q_b.weight", err), *wkv = req_t(l, "attn_kv.weight", err),
                                *kvn = req_t(l, "attn_kv_a_norm.weight", err), *oa = req_t(l, "attn_output_a.weight", err),
                                *ob = req_t(l, "attn_output_b.weight", err), *cape = req_t(l, "attn_compressor_ape.weight", err),
                                *ckv = req_t(l, "attn_compressor_kv.weight", err), *cg = req_t(l, "attn_compressor_gate.weight", err),
                                *cn = req_t(l, "attn_compressor_norm.weight", err);
                if (!qa || !qan || !qb || !wkv || !kvn || !oa || !ob || !cape || !ckv || !cg || !cn) return false;

                auto& hs = hca_[(size_t) l];
                const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
                const int hpg = g_.hca_heads / g_.hca_o_groups;
                const int gin = hpg * g_.hca_head_dim;
                const int gout = g_.hca_o_lora;
                const int gate_w = g_.hca_o_groups * g_.hca_o_lora;
                const size_t oa_grp_bytes = (size_t) gout * (size_t) (gin / 32) * 34;

                const bool hca_full_t = use_prompt_moe && big &&
                                        2 * gate_w <= g_.n_used * g_.n_latent &&
                                        g_.hca_q_lora <= std::max(g_.n_ff_exp, 2 * g_.n_expert) &&
                                        g_.hca_head_dim <= std::max(g_.n_ff_exp, g_.n_latent) &&
                                        2 * g_.hca_head_dim <= H;
                if (hca_full_t) {
                    // Full-T HCA prefill: run qa, wkv, ckv, cg, parallel hca_compress, agate, and ob over full chunk
                    // (reusing idle MoE PromptBufs: ff_g, ff_u, x_in, pair_rows) instead of 64x 128-row weight re-reads!
                    float* p_qr_full = big_.ff_g;
                    float* p_kv_full = big_.ff_u;
                    float* p_ckv_full = big_.x_in;
                    float* p_cg_full = big_.x_in + (size_t) T * g_.hca_head_dim;
                    uint16_t* p_bf16_full = reinterpret_cast<uint16_t*>(big_.pair_rows);

                    prefill::mmq::quantize(p_x_norm, nullptr, big_.xq1, kTypeQ8_0, H, H, T, stream_);
                    matmul_q8_prequant(qa, big_.xq1, p_qr_full, H, g_.hca_q_lora, T);
                    matmul_q8_prequant(wkv, big_.xq1, p_kv_full, H, g_.hca_head_dim, T);
                    kernels::rms_norm_rows(p_qr_full, (const float*) qan->ptr, T, g_.hca_q_lora, g_.rms_eps, p_qr_full,
                                           stream_);
                    hca_kv_norm_rope(p_kv_full, (const float*) kvn->ptr, p_pos, T, g_.hca_head_dim, g_.rms_eps,
                                     hca_rope_, p_kv_full, stream_);

                    kernels::f32_to_bf16_bulk(p_x_norm, p_bf16_full, (int64_t) T * H, stream_);
                    matmul_bf16_preconv(ckv, p_bf16_full, p_ckv_full, H, g_.hca_head_dim, T);
                    matmul_bf16_preconv(cg, p_bf16_full, p_cg_full, H, g_.hca_head_dim, T);
                    hca_compress(p_ckv_full, p_cg_full, (const float*) cape->ptr, (const float*) cn->ptr, p_pos, T,
                                 ratio, g_.hca_head_dim, g_.rms_eps, hca_rope_, hs.state_kv, hs.state_score,
                                 hs.comp_cache, fp8, stream_, pos0);

                    float* p_gate_full = big_.pair_rows;
                    float* p_z_full = big_.pair_rows + (size_t) T * gate_w;
                    prefill::mmq::quantize(p_qr_full, nullptr, big_.xq2, kTypeQ8_0, g_.hca_q_lora, g_.hca_q_lora, T,
                                           stream_);
                    matmul_q8_prequant(agate, big_.xq2, p_gate_full, g_.hca_q_lora, gate_w, T);

                    for (int a0 = 0; a0 < T; a0 += kAttRows) {
                        const int A = std::min(kAttRows, T - a0);
                        const int32_t* pos_s = p_pos + a0;
                        const float* qr_s = p_qr_full + (size_t) a0 * g_.hca_q_lora;
                        const float* kv_s = p_kv_full + (size_t) a0 * g_.hca_head_dim;
                        float* z_s = p_z_full + (size_t) a0 * gate_w;

                        quantize_q8_input(qr_s, d_xq_, g_.hca_q_lora, A);
                        matmul_q8_prequant(qb, d_xq_, d_q_, g_.hca_q_lora, g_.hca_heads * g_.hca_head_dim, A);
                        hca_q_rope(d_q_, pos_s, A, g_.hca_heads, g_.hca_head_dim, g_.rms_eps, hca_rope_, stream_);
                        hca_attention(d_q_, hs.comp_cache, hs.win_cache, kv_s, (const float*) asink->ptr, pos_s, A,
                                      g_.hca_heads, g_.hca_head_dim, g_.window, ratio, fp8, d_attn_o_, stream_,
                                      win_cap_);
                        hca_win_commit(kv_s, pos_s, A, g_.hca_head_dim, g_.window, hs.win_cache, fp8, stream_,
                                       win_cap_);
                        vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.hca_heads, g_.hca_head_dim,
                                        d_attn_o2_, stream_);
                        hca_inv_rope(d_attn_o2_, pos_s, A, g_.hca_heads, g_.hca_head_dim, hca_rope_, stream_);

                        if (A > kMaxDecodeWindow) {
                            ensure_oa_plan(A);
                            if (loaded_mmq_.insert({kTypeQ8_0, gout}).second) prefill::mmq::load(kTypeQ8_0, gout);
                            prefill::mmq::quantize(d_attn_o2_, big_.oa_ids, big_.xq1, kTypeQ8_0, gin, gin,
                                                   (int64_t) g_.hca_o_groups * A, stream_);
                            prefill::mmq::Product op;
                            op.w = oa->ptr;
                            op.type = kTypeQ8_0;
                            op.w_rows = gout;
                            op.w_cols = gin;
                            op.expert_bytes = oa_grp_bytes;
                            op.n = g_.hca_o_groups;
                            op.xq = big_.xq1;
                            op.bounds = big_.oa_bounds;
                            op.ids = big_.oa_ids;
                            op.total_rows = (int64_t) g_.hca_o_groups * A;
                            op.max_rows = A;
                            op.dst = z_s;
                            op.ld_dst = gout;
                            mmq_->run(op, stream_);
                        } else {
                            for (int grp = 0; grp < g_.hca_o_groups; ++grp) {
                                DevTensor sub_w{(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, kTypeQ8_0,
                                                oa_grp_bytes, {}};
                                hca_group_split_f32(d_attn_o2_, A, g_.hca_o_groups, grp, gin, d_x_in_, stream_);
                                matmul_q8(&sub_w, d_x_in_, d_ff_h_, gin, gout, A);
                                hca_group_merge_f32(d_ff_h_, A, g_.hca_o_groups, grp, gout, z_s, stream_);
                            }
                        }
                    }

                    sigmoid_gate_mul_f32(p_z_full, p_gate_full, (int64_t) T * gate_w, stream_);
                    const int ob_chunk = std::max(kAttRows, big_.rows / 2);
                    for (int a0 = 0; a0 < T; a0 += ob_chunk) {
                        const int tw = std::min(ob_chunk, T - a0);
                        if (tw <= kMaxDecodeWindow) {
                            matmul_q8(ob, p_z_full + (size_t) a0 * gate_w, p_sub_out + (size_t) a0 * H, gate_w, H, tw);
                        } else {
                            prefill::mmq::quantize(p_z_full + (size_t) a0 * gate_w, nullptr, big_.xq1, kTypeQ8_0,
                                                   gate_w, gate_w, tw, stream_);
                            matmul_q8_prequant(ob, big_.xq1, p_sub_out + (size_t) a0 * H, gate_w, H, tw);
                        }
                    }
                } else {
                for (int a0 = 0; a0 < T; a0 += kAttRows) {
                    const int A = std::min(kAttRows, T - a0);
                    const float* x_s = p_x_norm + (size_t) a0 * H;
                    const int32_t* pos_s = p_pos + a0;
                    float* out_s = p_sub_out + (size_t) a0 * H;

                    const bool win = A <= kMaxDecodeWindow;
                    if (win) {
                        if (!fuse) quant8(x_s, H, A);
                        q8_products({{qa, d_qr_}, {wkv, d_kv_}}, {g_.hca_q_lora, g_.hca_head_dim}, H, A);
                    } else {
                        quantize_q8_input(x_s, d_xq_, H, A);
                        matmul_q8_prequant(qa, d_xq_, d_qr_, H, g_.hca_q_lora, A);
                        matmul_q8_prequant(wkv, d_xq_, d_kv_, H, g_.hca_head_dim, A);
                    }
                    if (win) {
                        rms_norm_q8(d_qr_, (const float*) qan->ptr, A, g_.hca_q_lora, g_.rms_eps, nullptr, d_xq_, stream_);
                        q8_products({{qb, d_q_}, {agate, d_gate_}},
                                    {g_.hca_heads * g_.hca_head_dim, g_.hca_o_groups * g_.hca_o_lora}, g_.hca_q_lora, A);
                    } else {
                        kernels::rms_norm_rows(d_qr_, (const float*) qan->ptr, A, g_.hca_q_lora, g_.rms_eps, d_qr_, stream_);
                        quantize_q8_input(d_qr_, d_xq_, g_.hca_q_lora, A);
                        matmul_q8_prequant(qb, d_xq_, d_q_, g_.hca_q_lora, g_.hca_heads * g_.hca_head_dim, A);
                        matmul_q8_prequant(agate, d_xq_, d_gate_, g_.hca_q_lora, g_.hca_o_groups * g_.hca_o_lora, A);
                    }
                    // a window commits its rows before the attention when the ring keeps them apart from the ones it reads
                    const bool commit_early = win && win_cap_ >= g_.window + kMaxDecodeWindow;
                    if (commit_early) {
                        hca_qkv_rope_commit(d_q_, d_kv_, (const float*) kvn->ptr, pos_s, A, g_.hca_heads, g_.hca_head_dim,
                                            g_.rms_eps, hca_rope_, d_kv_, win_cap_, hs.win_cache, fp8, stream_);
                    } else {
                        hca_q_rope(d_q_, pos_s, A, g_.hca_heads, g_.hca_head_dim, g_.rms_eps, hca_rope_, stream_);
                        hca_kv_norm_rope(d_kv_, (const float*) kvn->ptr, pos_s, A, g_.hca_head_dim, g_.rms_eps, hca_rope_,
                                         d_kv_, stream_);
                    }

                    if (win) {
                        matmul_bf16(ckv, x_s, d_ckv_, H, g_.hca_head_dim, A);
                        matmul_bf16(cg, x_s, d_cscore_, H, g_.hca_head_dim, A);
                    } else {
                        kernels::f32_to_bf16_bulk(x_s, d_bf16_x_, (int64_t) A * H, stream_);
                        matmul_bf16_preconv(ckv, d_bf16_x_, d_ckv_, H, g_.hca_head_dim, A);
                        matmul_bf16_preconv(cg, d_bf16_x_, d_cscore_, H, g_.hca_head_dim, A);
                    }
                    hca_compress(d_ckv_, d_cscore_, (const float*) cape->ptr, (const float*) cn->ptr, pos_s, A, ratio,
                                 g_.hca_head_dim, g_.rms_eps, hca_rope_, hs.state_kv, hs.state_score, hs.comp_cache,
                                 fp8, stream_, win ? -1 : (pos0 + a0));

                    if (A <= kMaxDecodeWindow && g_.hca_head_dim == 512)
                        hca_attention_split(d_q_, hs.comp_cache, hs.win_cache, d_kv_, (const float*) asink->ptr, pos_s,
                                            A, g_.hca_heads, g_.window, ratio, fp8, d_attn_o_, d_attn_part_, stream_,
                                            win_cap_);
                    else
                        hca_attention(d_q_, hs.comp_cache, hs.win_cache, d_kv_, (const float*) asink->ptr, pos_s, A,
                                      g_.hca_heads, g_.hca_head_dim, g_.window, ratio, fp8, d_attn_o_, stream_, win_cap_);
                    if (!commit_early)
                        hca_win_commit(d_kv_, pos_s, A, g_.hca_head_dim, g_.window, hs.win_cache, fp8, stream_, win_cap_);

                    if (win) {   // the groups side by side: the mix, rotation, split and quantization in one launch, a
                                 // matmul a group, then the merge, gate and quantization in one launch
                        const int G = g_.hca_o_groups;
                        const size_t col = kernels::native_q8_1_bytes(gin, 1);
                        hca_post_rope_q8(d_attn_o_, (const float*) vha_m->ptr, pos_s, A, g_.hca_heads, g_.hca_head_dim, hpg,
                                         hca_rope_, d_xq_, stream_);
                        Q8xMat og[kQ8xMats];
                        for (int grp = 0; grp < G; ++grp)
                            og[grp] = {(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, (uint8_t*) d_xq_ + (size_t) grp * A * col,
                                       d_ff_h_ + (size_t) grp * A * gout, gout};
                        q8_run(og, G, gin, A);
                        merge_gate_q8(d_ff_h_, d_gate_, A, G, gout, d_xq_, stream_);
                        const Q8xMat o{ob->ptr, d_xq_, out_s, H};
                        q8_run(&o, 1, G * gout, A);
                    } else {
                        vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.hca_heads, g_.hca_head_dim, d_attn_o2_,
                                        stream_);
                        hca_inv_rope(d_attn_o2_, pos_s, A, g_.hca_heads, g_.hca_head_dim, hca_rope_, stream_);
                        if (big_.ready) {
                            ensure_oa_plan(A);
                            if (loaded_mmq_.insert({kTypeQ8_0, gout}).second) prefill::mmq::load(kTypeQ8_0, gout);
                            prefill::mmq::quantize(d_attn_o2_, big_.oa_ids, big_.xq1, kTypeQ8_0, gin, gin,
                                                   (int64_t) g_.hca_o_groups * A, stream_);
                            prefill::mmq::Product op;
                            op.w = oa->ptr;
                            op.type = kTypeQ8_0;
                            op.w_rows = gout;
                            op.w_cols = gin;
                            op.expert_bytes = oa_grp_bytes;
                            op.n = g_.hca_o_groups;
                            op.xq = big_.xq1;
                            op.bounds = big_.oa_bounds;
                            op.ids = big_.oa_ids;
                            op.total_rows = (int64_t) g_.hca_o_groups * A;
                            op.max_rows = A;
                            op.dst = d_z_;
                            op.ld_dst = gout;
                            mmq_->run(op, stream_);
                        } else {
                            for (int grp = 0; grp < g_.hca_o_groups; ++grp) {
                                DevTensor sub_w{(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, kTypeQ8_0, oa_grp_bytes, {}};
                                hca_group_split_f32(d_attn_o2_, A, g_.hca_o_groups, grp, gin, d_x_in_, stream_);
                                matmul_q8(&sub_w, d_x_in_, d_ff_h_, gin, gout, A);
                                hca_group_merge_f32(d_ff_h_, A, g_.hca_o_groups, grp, gout, d_z_, stream_);
                            }
                        }
                        sigmoid_gate_mul_f32(d_z_, d_gate_, (int64_t) A * g_.hca_o_groups * g_.hca_o_lora, stream_);
                        matmul_q8(ob, d_z_, out_s, g_.hca_o_groups * g_.hca_o_lora, H, A);
                    }
                }
                }
            } else {
                const DevTensor *qa = req_t(l, "attn_q_a.weight", err), *qan = req_t(l, "attn_q_a_norm.weight", err),
                                *qb = req_t(l, "attn_q_b.weight", err), *kva = req_t(l, "attn_kv_a_mqa.weight", err),
                                *kvn = req_t(l, "attn_kv_a_norm.weight", err), *kvb = req_t(l, "attn_kv_b.weight", err),
                                *wo = req_t(l, "attn_output.weight", err), *iqb = req_t(l, "indexer.attn_q_b.weight", err),
                                *ikw = req_t(l, "indexer.attn_k.weight", err), *iknw = req_t(l, "indexer.k_norm.weight", err),
                                *iknb = req_t(l, "indexer.k_norm.bias", err), *ipr = req_t(l, "indexer.proj.weight", err);
                if (!qa || !qan || !qb || !kva || !kvn || !kvb || !wo || !iqb || !ikw || !iknw || !iknb || !ipr)
                    return false;

                auto& ds = dsa_[(size_t) l];
                const int sel_w = g_.idx_top_k + g_.window;
                const bool use_f16_kvb = big_.ready && T > kMaxDecodeWindow &&
                                         g_.mla_kv_lora == 512 && g_.mla_qk_rope == 64;
                if (use_f16_kvb) {
                    const int64_t kvb_blocks = (int64_t) g_.mla_heads * (g_.mla_qk_nope + g_.mla_v_dim) *
                                               (g_.mla_kv_lora / 32);
                    dequant_q8_0_to_f16(kvb->ptr, big_.kvb_f16, kvb_blocks, stream_);
                }
                const bool dsa_full_t = use_prompt_moe && big &&
                                        g_.mla_q_lora <= std::max(g_.n_ff_exp, 2 * g_.n_expert) &&
                                        (g_.mla_kv_lora + g_.mla_qk_rope) <= std::max(g_.n_ff_exp, g_.n_latent) &&
                                        (g_.idx_dim + g_.idx_heads) <= H;
                float* p_qr_full = big_.ff_g;
                float* p_kv_full = big_.ff_u;
                float* p_ik_full = big_.x_in;
                float* p_iw_full = big_.x_in + (size_t) T * g_.idx_dim;
                if (dsa_full_t) {
                    prefill::mmq::quantize(p_x_norm, nullptr, big_.xq1, kTypeQ8_0, H, H, T, stream_);
                    matmul_q8_prequant(qa, big_.xq1, p_qr_full, H, g_.mla_q_lora, T);
                    matmul_q8_prequant(kva, big_.xq1, p_kv_full, H, g_.mla_kv_lora + g_.mla_qk_rope, T);
                    kernels::rms_norm_rows(p_qr_full, (const float*) qan->ptr, T, g_.mla_q_lora, g_.rms_eps, p_qr_full,
                                           stream_);
                    uint16_t* p_bf16_full = reinterpret_cast<uint16_t*>(big_.pair_rows);
                    kernels::f32_to_bf16_bulk(p_x_norm, p_bf16_full, (int64_t) T * H, stream_);
                    matmul_bf16_preconv(ikw, p_bf16_full, p_ik_full, H, g_.idx_dim, T);
                    matmul_bf16_preconv(ipr, p_bf16_full, p_iw_full, H, g_.idx_heads, T);
                }
                for (int a0 = 0; a0 < T; a0 += kAttRows) {
                    const int A = std::min(kAttRows, T - a0);
                    const float* x_s = p_x_norm + (size_t) a0 * H;
                    const int32_t* pos_s = p_pos + a0;
                    float* out_s = p_sub_out + (size_t) a0 * H;

                    const bool win = A <= kMaxDecodeWindow;
                    const float* qr_s = dsa_full_t ? (p_qr_full + (size_t) a0 * g_.mla_q_lora) : d_qr_;
                    const float* kv_s = dsa_full_t ? (p_kv_full + (size_t) a0 * (g_.mla_kv_lora + g_.mla_qk_rope)) : d_kv_;
                    float* ik_s = dsa_full_t ? (p_ik_full + (size_t) a0 * g_.idx_dim) : d_ik_;
                    const float* iw_s = dsa_full_t ? (p_iw_full + (size_t) a0 * g_.idx_heads) : d_iw_;

                    if (!dsa_full_t) {
                        if (win) {
                            if (!fuse) quant8(x_s, H, A);
                            q8_products({{qa, d_qr_}, {kva, d_kv_}}, {g_.mla_q_lora, g_.mla_kv_lora + g_.mla_qk_rope}, H, A);
                        } else {
                            quantize_q8_input(x_s, d_xq_, H, A);
                            matmul_q8_prequant(qa, d_xq_, d_qr_, H, g_.mla_q_lora, A);
                            matmul_q8_prequant(kva, d_xq_, d_kv_, H, g_.mla_kv_lora + g_.mla_qk_rope, A);
                        }
                    }
                    if (win && !dsa_full_t) {
                        rms_norm_q8(d_qr_, (const float*) qan->ptr, A, g_.mla_q_lora, g_.rms_eps, nullptr, d_xq_, stream_);
                        q8_products({{agate, d_gate_}, {qb, d_q_}, {iqb, d_iq_}},
                                    {g_.mla_heads * g_.mla_v_dim, g_.mla_heads * (g_.mla_qk_nope + g_.mla_qk_rope),
                                     g_.idx_heads * g_.idx_dim}, g_.mla_q_lora, A);
                    } else {
                        if (!dsa_full_t)
                            kernels::rms_norm_rows(d_qr_, (const float*) qan->ptr, A, g_.mla_q_lora, g_.rms_eps, d_qr_, stream_);
                        quantize_q8_input(qr_s, d_xq_, g_.mla_q_lora, A);
                        matmul_q8_prequant(agate, d_xq_, d_gate_, g_.mla_q_lora, g_.mla_heads * g_.mla_v_dim, A);
                        matmul_q8_prequant(qb, d_xq_, d_q_, g_.mla_q_lora, g_.mla_heads * (g_.mla_qk_nope + g_.mla_qk_rope), A);
                        matmul_q8_prequant(iqb, d_xq_, d_iq_, g_.mla_q_lora, g_.idx_heads * g_.idx_dim, A);
                    }

                    dsa_qkv_rope_and_store(d_q_, kv_s, (const float*) kvn->ptr, pos_s, A, g_.mla_heads, g_.mla_qk_nope,
                                           g_.mla_qk_rope, g_.mla_kv_lora, g_.rms_eps, dsa_rope_, ds.kv_cache, fp8,
                                           stream_);

                    if (!dsa_full_t) {
                        if (win) {
                            matmul_bf16(ikw, x_s, d_ik_, H, g_.idx_dim, A);
                            matmul_bf16(ipr, x_s, d_iw_, H, g_.idx_heads, A);
                        } else {
                            kernels::f32_to_bf16_bulk(x_s, d_bf16_x_, (int64_t) A * H, stream_);
                            matmul_bf16_preconv(ikw, d_bf16_x_, d_ik_, H, g_.idx_dim, A);
                            matmul_bf16_preconv(ipr, d_bf16_x_, d_iw_, H, g_.idx_heads, A);
                        }
                    }
                    dsa_indexer_prepare(d_iq_, ik_s, (const float*) iknw->ptr, (const float*) iknb->ptr, pos_s, A,
                                        g_.idx_heads, g_.idx_dim, g_.mla_qk_rope, g_.rms_eps, dsa_rope_, ds.idx_k_cache,
                                        fp8, stream_);
                    const bool use_tc_indexer = big_.ready && A > kMaxDecodeWindow && g_.idx_dim == 128 &&
                                                g_.idx_heads <= 64 && big_.idx_q_bf16 && big_.idx_k_bf16 &&
                                                big_.idx_dots;
                    if (use_tc_indexer) {
                        const int64_t slice_older = std::max<int64_t>(0, (pos0 + a0 + A - 1) + 1 - g_.window);
                        if (slice_older > g_.idx_top_k) {
                            kernels::f32_to_bf16_bulk(d_iq_, big_.idx_q_bf16,
                                                      (int64_t) A * g_.idx_heads * g_.idx_dim, stream_);
                        }
                        const float alpha = 1.0f, beta = 0.0f;
                        // Reuse idle big_.pair_rows (unused during the DSA attention loop) to batch up to all A = 128
                        // query tokens per k0 pass, cutting idx_k_cache FP4->BF16 dequantization by up to 16x and
                        // widening the Tensor-Core GEMM N dimension from 512 to 8192.
                        const size_t pair_floats = big_.pair_rows
                                                       ? (size_t) big_.rows * (size_t) g_.n_used * (size_t) g_.n_latent
                                                       : 0;
                        const int score_stride =
                            (int) std::max<int64_t>(1, std::min<int64_t>(m_.context(), pos0 + a0 + A));
                        const size_t per_tok_floats =
                            (size_t) g_.idx_heads * (size_t) kIdxKeyTile + (size_t) score_stride;
                        const int idx_step = (per_tok_floats > 0 &&
                                              pair_floats / per_tok_floats > (size_t) kMaxDecodeWindow)
                                                 ? std::min(A, (int) (pair_floats / per_tok_floats))
                                                 : kMaxDecodeWindow;
                        const bool use_pair_idx = idx_step > kMaxDecodeWindow;
                        float* idx_dots_buf = use_pair_idx ? big_.pair_rows : big_.idx_dots;
                        float* idx_scores_buf =
                            use_pair_idx
                                ? (big_.pair_rows + (size_t) idx_step * (size_t) g_.idx_heads * (size_t) kIdxKeyTile)
                                : d_idx_scores_;
                        const int idx_scores_stride = use_pair_idx ? score_stride : (int) m_.context();
                        for (int t0 = 0; t0 < A; t0 += idx_step) {
                            const int tw = std::min(idx_step, A - t0);
                            const int tw_older =
                                (int) std::max<int64_t>(0, (pos0 + a0 + t0 + tw - 1) + 1 - g_.window);
                            if (tw_older > g_.idx_top_k) {
                                const uint16_t* q_bf16 = big_.idx_q_bf16 + (size_t) t0 * g_.idx_heads * g_.idx_dim;
                                for (int k0 = 0; k0 < tw_older; k0 += kIdxKeyTile) {
                                    const int kn = std::min(kIdxKeyTile, tw_older - k0);
                                    dsa_dequant_idx_k_bf16(ds.idx_k_cache, k0, kn, g_.idx_dim, fp8, big_.idx_k_bf16,
                                                           stream_);
                                    cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, kn, tw * g_.idx_heads, g_.idx_dim,
                                                 &alpha, big_.idx_k_bf16, CUDA_R_16BF, g_.idx_dim, q_bf16, CUDA_R_16BF,
                                                 g_.idx_dim, &beta, idx_dots_buf, CUDA_R_32F, kn, CUBLAS_COMPUTE_32F,
                                                 CUBLAS_GEMM_DEFAULT);
                                    dsa_indexer_reduce_tile(idx_dots_buf, iw_s + (size_t) t0 * g_.idx_heads, pos_s + t0,
                                                            tw, g_.idx_heads, g_.idx_dim, g_.idx_top_k, g_.window, k0,
                                                            kn, idx_scores_buf, idx_scores_stride, stream_);
                                }
                            }
                            dsa_indexer_select_cached(idx_scores_buf, idx_scores_stride, pos_s + t0, tw, g_.idx_top_k,
                                                      g_.window, d_sel_idx_ + (size_t) t0 * sel_w, stream_);
                        }
                    } else {
                        for (int t0 = 0; t0 < A; t0 += kMaxDecodeWindow) {
                            const int tw = std::min(kMaxDecodeWindow, A - t0);
                            dsa_indexer_topk_merge(d_iq_ + (size_t) t0 * g_.idx_heads * g_.idx_dim,
                                                   iw_s + (size_t) t0 * g_.idx_heads, ds.idx_k_cache, pos_s + t0, tw,
                                                   g_.idx_heads, g_.idx_dim, g_.idx_top_k, g_.window, fp8,
                                                   d_sel_idx_ + (size_t) t0 * sel_w, stream_, d_idx_scores_,
                                                   (int) m_.context(), d_idx_sel_ws_);
                        }
                    }

                    if (use_f16_kvb && A > kMaxDecodeWindow) {
                        // Tensor-Core batched FP16 W_UK^T -> pure pre-absorbed sparse attention -> batched FP16 W_UV
                        dsa_pack_q_nope_f16(d_q_, big_.q_nope_f16, A, g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope,
                                            stream_);
                        const float alpha = 1.0f, beta = 0.0f;
                        const long long stride_kvb = (long long) (g_.mla_qk_nope + g_.mla_v_dim) * g_.mla_kv_lora;
                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_N, CUBLAS_OP_N, g_.mla_kv_lora, A, g_.mla_qk_nope, &alpha, big_.kvb_f16,
                            CUDA_R_16F, g_.mla_kv_lora, stride_kvb, big_.q_nope_f16, CUDA_R_16F, g_.mla_qk_nope,
                            (long long) A * g_.mla_qk_nope, &beta, d_attn_o_, CUDA_R_32F, g_.mla_kv_lora,
                            (long long) A * g_.mla_kv_lora, g_.mla_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        dsa_mla_attention_preabsorbed(d_attn_o_, d_q_, ds.kv_cache, (const float*) asink->ptr,
                                                      d_sel_idx_, A, g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope,
                                                      g_.mla_kv_lora, sel_w, fp8, big_.o_lat_f16, stream_);
                        const uint16_t* w_uv_f16 = big_.kvb_f16 + (size_t) g_.mla_qk_nope * g_.mla_kv_lora;
                        cublasGemmStridedBatchedEx(
                            cublas_, CUBLAS_OP_T, CUBLAS_OP_N, g_.mla_v_dim, A, g_.mla_kv_lora, &alpha, w_uv_f16,
                            CUDA_R_16F, g_.mla_kv_lora, stride_kvb, big_.o_lat_f16, CUDA_R_16F, g_.mla_kv_lora,
                            (long long) A * g_.mla_kv_lora, &beta, d_attn_o_, CUDA_R_32F, g_.mla_v_dim,
                            (long long) A * g_.mla_v_dim, g_.mla_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                        vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.mla_heads, g_.mla_v_dim, d_attn_o2_,
                                        stream_, /*head_major=*/true);
                    } else {
                        if (A > kMaxDecodeWindow ||
                            !dsa_mla_attention_split(d_q_, ds.kv_cache, kvb->ptr, (const float*) asink->ptr, d_sel_idx_, pos_s, A,
                                                     g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope, g_.mla_kv_lora,
                                                     g_.mla_v_dim, sel_w, fp8, d_attn_o_, d_attn_part_, d_attn_qlat_, stream_))
                            dsa_mla_attention(d_q_, ds.kv_cache, kvb->ptr, (const float*) asink->ptr, d_sel_idx_, A,
                                              g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope, g_.mla_kv_lora, g_.mla_v_dim,
                                              sel_w, fp8, d_attn_o_, stream_);
                        vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.mla_heads, g_.mla_v_dim, d_attn_o2_,
                                        stream_);
                    }
                    if (win) {   // the gate and the quantization in one launch
                        merge_gate_q8(d_attn_o2_, d_gate_, A, 1, g_.mla_heads * g_.mla_v_dim, d_xq_, stream_);
                        const Q8xMat o{wo->ptr, d_xq_, out_s, H};
                        q8_run(&o, 1, g_.mla_heads * g_.mla_v_dim, A);
                    } else {
                        sigmoid_gate_mul_f32(d_attn_o2_, d_gate_, (int64_t) A * g_.mla_heads * g_.mla_v_dim, stream_);
                        matmul_q8(wo, d_attn_o2_, out_s, g_.mla_heads * g_.mla_v_dim, H, A);
                    }
                }
            }

            mhc_post(p_sub_out, res, p_mhc_coef, kHcCoef, T, H, res_next, stream_);
            std::swap(res, res_next);

            // ---- FFN / Latent MoE sublayer ----
            const DevTensor *fh_fn = req_t(l, "hc_ffn_fn.weight", err),
                            *fh_sc = req_t(l, "hc_ffn_scale.weight", err),
                            *fh_bs = req_t(l, "hc_ffn_base.weight", err),
                            *fnorm = req_t(l, "ffn_norm.weight", err);
            if (!fh_fn || !fh_sc || !fh_bs || !fnorm) return false;

            if (fuse) {   // x_norm and its Q8_1 in d_xq_
                mhc_pre_norm(res, (const float*) fh_fn->ptr, (const float*) fh_sc->ptr, (const float*) fh_bs->ptr, T, H,
                             g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, (const float*) fnorm->ptr, g_.rms_eps, p_mhc_ws,
                             d_mhc_cnt_, p_mhc_coef, p_x_norm, d_xq_, stream_);
            } else {
                mhc_mixes(res, (const float*) fh_fn->ptr, (const float*) fh_sc->ptr, (const float*) fh_bs->ptr, T, H,
                          g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, p_mhc_ws, p_mhc_coef, stream_);
                mhc_pre(res, p_mhc_coef, kHcCoef, T, H, p_x_in, stream_);
                kernels::rms_norm_rows(p_x_in, (const float*) fnorm->ptr, T, H, g_.rms_eps, p_x_norm, stream_);
            }

            if (l < g_.n_dense) {
                const DevTensor *fg = req_t(l, "ffn_gate.weight", err),
                                *fu = req_t(l, "ffn_up.weight", err),
                                *fd = req_t(l, "ffn_down.weight", err);
                if (!fg || !fu || !fd) return false;
                for (int a0 = 0; a0 < T; a0 += kAttRows) {
                    const int A = std::min(kAttRows, T - a0);
                    matmul_q8(fg, p_x_norm + (size_t) a0 * H, d_ff_g_, H, g_.n_ff, A);
                    matmul_q8(fu, p_x_norm + (size_t) a0 * H, d_ff_u_, H, g_.n_ff, A);
                    situ_glu_f32(d_ff_g_, d_ff_u_, A, g_.n_ff, g_.gate_softcap, g_.up_softcap, d_ff_h_, stream_);
                    matmul_q8(fd, d_ff_h_, p_sub_out + (size_t) a0 * H, g_.n_ff, H, A);
                }
            } else {
                const DevTensor *rg = req_t(l, "ffn_gate_inp.weight", err),
                                *rb = req_t(l, "exp_probs_b.bias", err),
                                *rs = req_t(l, "exp_probs_scale.weight", err),
                                *ld = req_t(l, "ffn_routed_down.weight", err),
                                *ln = req_t(l, "ffn_latent_norm.weight", err),
                                *lu = req_t(l, "ffn_routed_up.weight", err),
                                *sg = req_t(l, "ffn_gate_shexp.weight", err),
                                *su = req_t(l, "ffn_up_shexp.weight", err),
                                *sd = req_t(l, "ffn_down_shexp.weight", err);
                if (!rg || !rb || !rs || !ld || !ln || !lu || !sg || !su || !sd) return false;

                // Split-feature routing (with optional decode-only --route-prior / --route-tail-skip)
                const int moe_l = l - m_.tier_lo(card_);
                router_logits(rg, p_x_norm, p_rlogits, T);
                kernels::ResidentTabs held{};
                float prior = 0.0f;
                if (lossy_route) {
                    held = tier_ptr->held_tabs(moe_l);
                    prior = tier_ptr->route_prior();
                }
                split_sigmoid_route(p_rlogits, (const float*) rb->ptr, (const float*) rs->ptr, T, g_.n_expert,
                                    g_.n_used, g_.norm_topk_prob, p_exp_ids, p_exp_w, stream_, held, prior);
                if (lossy_route && tier_ptr->route_tail_skip() > 0) {
                    for (int g0 = 0; g0 < T; g0 += kMaxDecodeWindow) {
                        const int tw = std::min(kMaxDecodeWindow, T - g0);
                        kernels::route_tail_skip(p_exp_ids + (size_t) g0 * g_.n_used,
                                                 p_exp_w + (size_t) g0 * g_.n_used, held, tw * g_.n_used, g_.n_used,
                                                 tier_ptr->route_tail_skip(), g_.n_expert, tier_ptr->route_counts(),
                                                 stream_);
                    }
                }

                // Routed experts in latent space. A decode layer rings the doorbell with the window's latent rows and
                // the router's ids, runs the shared expert while the host reads them, and places the experts there;
                // a prompt chunk streams the ids to the host and runs its rows through the experts by expert.
                if (use_prompt_moe) {
                    // Kick async D2H of routed expert IDs on copy_stream_ immediately after split_sigmoid_route
                    const size_t n_pairs = (size_t) T * (size_t) g_.n_used;
                    cudaEventRecord(big_.ev_route, stream_);
                    cudaStreamWaitEvent(copy_stream_, big_.ev_route, 0);
                    cudaMemcpyAsync(big_.h_ids, p_exp_ids, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                    copy_stream_);
                    cudaEventRecord(big_.ev_ids, copy_stream_);

                    // Quantize p_x_norm ONCE for full T, then run ld + shared expert (sg, su, sd) on stream_
                    // while IDs transfer and moe_prompt buckets + starts GPU-0/GPU-1 PCIe staging in parallel.
                    prefill::mmq::quantize(p_x_norm, nullptr, big_.xq1, kTypeQ8_0, H, H, T, stream_);
                    matmul_q8_prequant(ld, big_.xq1, p_x_lat, H, g_.n_latent, T);
                    cudaEventRecord(big_.ev_xlat, stream_);
                    matmul_q8_prequant(sg, big_.xq1, p_ff_g, H, g_.n_ff_exp, T);
                    matmul_q8_prequant(su, big_.xq1, p_ff_u, H, g_.n_ff_exp, T);
                    situ_glu_f32(p_ff_g, p_ff_u, T, g_.n_ff_exp, g_.gate_softcap, g_.up_softcap, p_ff_h, stream_);
                    prefill::mmq::quantize(p_ff_h, nullptr, big_.xq2, kTypeQ8_0, g_.n_ff_exp, g_.n_ff_exp, T, stream_);
                    matmul_q8_prequant(sd, big_.xq2, p_sub_out, g_.n_ff_exp, H, T);

                    if (!moe_prompt(l, moe_l, T, p_x_lat, p_exp_w, p_lat_sum, err)) return false;
                    kernels::rms_norm_rows(p_lat_sum, (const float*) ln->ptr, T, g_.n_latent, g_.rms_eps, p_lat_norm, stream_);
                    matmul_q8(lu, p_lat_norm, p_routed_out, g_.n_latent, H, T);
                    add_f32(p_sub_out, p_routed_out, (int64_t) T * H, stream_);
                } else if (moe_layer) {
                    // routed_down and the shared expert's gate and up read one quantization; the doorbell is the
                    // layer's first graph's last work, so the host has the ids while the card still has the expert
                    // products to run
                    if (!fuse) quant8(p_x_norm, H, T);
                    q8_products({{ld, p_x_lat}}, {g_.n_latent}, H, T);
                    kernels::doorbell_publish(p_x_lat, p_exp_ids, nullptr, (int64_t) T * g_.n_latent,
                                              (int64_t) T * g_.n_used, d_x_, d_ids_dec_, nullptr, d_words_, stream_);
                    q8_products({{sg, p_ff_g}, {su, p_ff_u}}, {g_.n_ff_exp, g_.n_ff_exp}, H, T);
                    situ_glu_q8(p_ff_g, p_ff_u, T, g_.n_ff_exp, g_.gate_softcap, g_.up_softcap, d_xq_, stream_);
                    const Q8xMat msh{sd->ptr, d_xq_, p_sub_out, H};
                    q8_run(&msh, 1, g_.n_ff_exp, T);
                    if (!layer_is_exl3(m_.pack().experts[(size_t) l]))
                        kernels::native_quantize_q8_1(p_x_lat, d_xq_lat_, g_.n_latent, T, stream_);
                    if (!moe0.stop(err)) return false;   // the graph is out; its doorbell rings once, on the card
                    ++seq_want_;   // the ids of this ring are the ones the host reads now, captured or replayed
                    // the experts, the tier placing them, and their sum behind the word the host's join writes
                    if (!moe_group(l, moe_l, T, (const float*) ln->ptr, err)) return false;
                    moe1.start(*this, &gx_moe_layer(l, T, 1), err);   // routed_up and the update, in the second graph
                    if (!moe1.ok()) return false;
                    if (moe1.replayed()) {
                        std::swap(res, res_next);
                        continue;
                    }
                    const Q8xMat mlu{lu->ptr, d_xq_, p_routed_out, H};
                    q8_run(&mlu, 1, g_.n_latent, T);
                } else {
                    matmul_q8(ld, p_x_norm, p_x_lat, H, g_.n_latent, T);
                    matmul_q8(sg, p_x_norm, p_ff_g, H, g_.n_ff_exp, T);
                    matmul_q8(su, p_x_norm, p_ff_u, H, g_.n_ff_exp, T);
                    situ_glu_f32(p_ff_g, p_ff_u, T, g_.n_ff_exp, g_.gate_softcap, g_.up_softcap, p_ff_h, stream_);
                    matmul_q8(sd, p_ff_h, p_sub_out, g_.n_ff_exp, H, T);
                    if (!run_moe_experts_decode(moe_l, T, p_x_lat, p_exp_ids, err)) return false;
                    weighted_sum_f32(d_exp_out_, p_exp_w, T, g_.n_used, g_.n_latent, p_lat_sum, stream_);
                    kernels::rms_norm_rows(p_lat_sum, (const float*) ln->ptr, T, g_.n_latent, g_.rms_eps, p_lat_norm, stream_);
                    matmul_q8(lu, p_lat_norm, p_routed_out, g_.n_latent, H, T);
                    add_f32(p_sub_out, p_routed_out, (int64_t) T * H, stream_);
                }
            }

            // the decode layer's routed output joins the shared expert's in the update (add_f32's sum)
            mhc_post(p_sub_out, res, p_mhc_coef, kHcCoef, T, H, res_next, stream_,
                     moe_layer ? p_routed_out : nullptr);
            std::swap(res, res_next);

            // DSpark feature tap: stream-averaged mHC OUTPUT of each target layer [40, 41, 42] (all on the head card)
            if (drafter_ && card_ == m_.head_card()) {
                const int slot = drafter_->feature_slot(l);
                if (slot >= 0) {
                    const int tap = std::min(T, kDsparkWindow);
                    const int t0 = T - tap;
                    mhc_stream_mean(res + (size_t) t0 * kHcMult * H, tap, H, d_feat_ + (size_t) slot * H,
                                    drafter_->feature_floats(), stream_);
                }
            }
            if (moe_layer && !moe1.stop(err)) return false;   // the layer's second graph goes out here
        }
        if (dense_open && !dense_part.stop(err)) return false;   // the dense prefix's graph, last of the layers here

        // The output head: the last layer leaves its rows in res_a, so the head is the same launches every window of
        // these rows and runs as a graph of its own on the card that samples.
        if (want_logits) {
            head_part.start(*this, (graphs_ && T <= kMaxDecodeWindow) ? &gx_head_[(size_t) T - 1] : nullptr, err);
            if (!head_part.ok()) return false;
            if (!head_part.replayed()) {
                const DevTensor *hfn = req_t("hc_head_fn.weight", err),
                                *hsc = req_t("hc_head_scale.weight", err),
                                *hbs = req_t("hc_head_base.weight", err),
                                *onorm = req_t("output_norm.weight", err),
                                *head = req_t("output.weight", err),
                                *mmr = req_t("output_multimax_ranges", err),
                                *mmt = req_t("output_multimax_ts", err);
                if (!hfn || !hsc || !hbs || !onorm || !head || !mmr || !mmt) return false;

                mhc_contract(res, (const float*) hfn->ptr, (const float*) hsc->ptr, (const float*) hbs->ptr, T, H,
                             g_.rms_eps, g_.hc_eps, p_mhc_ws, p_mhc_coef, p_x_in, stream_);
                if (head->type == kTypeQ8_0 && T <= kMaxDecodeWindow) {   // one norm+quantize, then the head reads it (the
                    rms_norm_q8(p_x_in, (const float*) onorm->ptr, T, H, g_.rms_eps, nullptr, d_xq_, stream_);
                    const Q8xMat m{head->ptr, d_xq_, d_logits_, g_.n_vocab};   // same bits as quantize + matmul_q8's MMVQ
                    q8_run(&m, 1, H, T);
                } else {
                    kernels::rms_norm_rows(p_x_in, (const float*) onorm->ptr, T, H, g_.rms_eps, p_x_norm, stream_);
                    if (head->type == kTypeQ8_0) matmul_q8(head, p_x_norm, d_logits_, H, g_.n_vocab, T);
                    else matmul_bf16(head, p_x_norm, d_logits_, H, g_.n_vocab, T);
                }
                multimax_f32(d_logits_, (const float*) mmr->ptr, (const float*) mmt->ptr, T, g_.n_vocab, stream_);
                if (!head_part.stop(err)) return false;
            }
        }
        return true;
    }

    void release() {
        release_prompt();   // each card's prompt buffers, ring and tier lend, on that card
        // the joiner thread reads the pending layer's tier, stream and word: ended, and every pending join landed,
        // before the cards' streams and the windows' graphs go away
        std::string ignore;
        join_moe(ignore);
        if (joiner_.joinable()) {
            {
                std::lock_guard<std::mutex> g(jm_);
                jstop_ = true;
            }
            jcv_.notify_one();
            joiner_.join();
        }
        close_split_shares();
        for (int c = 0; c < nc_; ++c) {
            set_card(c);   // the card's state stands in the members, its device is current
            ring_close();  // belt and braces: the ring and its threads die before the streams they use
            if (ra_stream_) cudaStreamSynchronize(ra_stream_);   // no read ahead may outlive its mark
            for (cudaGraphExec_t& ex : gx_moe_)
                if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
            for (cudaGraphExec_t& ex : gx_dense_)
                if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
            for (cudaGraphExec_t& ex : gx_head_)
                if (ex) { cudaGraphExecDestroy(ex); ex = nullptr; }
            dfree(d_pos_); dfree(d_res_a_); dfree(d_res_b_); dfree(d_x_in_); dfree(d_x_norm_); dfree(d_sub_out_);
            dfree(d_mhc_ws_); dfree(d_mhc_coef_); dfree(d_mhc_cnt_); dfree(d_qr_); dfree(d_q_); dfree(d_kv_);
            dfree(d_ckv_); dfree(d_cscore_);
            dfree(d_attn_o_); dfree(d_attn_o2_); dfree(d_gate_); dfree(d_z_); dfree(d_iq_); dfree(d_ik_); dfree(d_iw_);
            dfree(d_sel_idx_); dfree(d_idx_scores_); dfree(d_idx_sel_ws_); dfree(d_ff_g_); dfree(d_ff_u_); dfree(d_ff_h_);
            dfree(d_rlogits_); dfree(d_exp_ids_);
            dfree(d_exp_w_); dfree(d_x_lat_); dfree(d_lat_sum_); dfree(d_lat_norm_); dfree(d_routed_out_);
            dfree(d_exp_out_);
            dfree(d_logits_); dfree(d_picks_); dfree(d_lp_scratch_); dfree(d_lp_out_); dfree(d_mmq_bounds_);
            dfree(d_mmq_iota_);
            dfree(d_bias_); dfree(d_resample_bias_); dfree(d_mask_); dfree(d_hist_); d_hist_cap_ = 0;
            dfree(d_attn_part_); dfree(d_attn_qlat_); dfree(d_bf16_x_);
            dfree(d_xq_); dfree(d_xq_lat_); dfree(d_exp_scratch_); dfree(d_grp_ptr_); dfree(d_grp_start_);
            dfree(d_n_groups_);
            dfree(d_ent_dst_); dfree(d_ent_tok_); dfree(d_feat_);
            dfree(ra_mark_); dfree(d_ex_plan_); dfree(d_ex_plan2_);
            dfree(d_v8_plan_); dfree(d_v8_plan2_); dfree(d_rowptr_);
            // the doorbell's mapped staging (d_words_ and d_ids_dec_ are its device mirrors, d_x_ and d_rows_ the
            // model's SharedTier staging as this card addresses them: the model frees those)
            if (h_words_) { cudaFreeHost(h_words_); h_words_ = nullptr; }
            d_words_ = nullptr;
            if (h_ids_dec_) { cudaFreeHost(h_ids_dec_); h_ids_dec_ = nullptr; }
            d_ids_dec_ = nullptr;
            d_x_ = nullptr;
            d_rows_ = nullptr;
            ra_.clear();
            gx_moe_.clear();
            gx_dense_.clear();
            mmq_own_.reset();
            mmq_ = nullptr;
            loaded_mmq_.clear();
            if (cublas_) { cublasDestroy(cublas_); cublas_ = nullptr; }
            if (cublas_ws_) { cudaFree(cublas_ws_); cublas_ws_ = nullptr; }
            if (copy_stream_) { cudaStreamDestroy(copy_stream_); copy_stream_ = nullptr; }
            if (ring_stream_) { cudaStreamDestroy(ring_stream_); ring_stream_ = nullptr; }
            if (ra_ev_) { cudaEventDestroy(ra_ev_); ra_ev_ = nullptr; }
            if (ra_stream_) { cudaStreamDestroy(ra_stream_); ra_stream_ = nullptr; }
            if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
        }
        set_card(0);
        if (cut_ev_) { cudaEventDestroy(cut_ev_); cut_ev_ = nullptr; }
        // the caches: each layer's buffers stand on the card that runs the layer
        for (auto& s : hca_) {
            const core::OnDevice here(m_.card_device(m_.card_of((int) (&s - hca_.data()))));
            dfree(s.win_cache); dfree(s.comp_cache); dfree(s.state_kv); dfree(s.state_score);
        }
        for (auto& s : dsa_) {
            const core::OnDevice here(m_.card_device(m_.card_of((int) (&s - dsa_.data()))));
            s.kv_ea.reset();
            s.idx_ea.reset();
            s.kv_cache = nullptr;
            s.idx_k_cache = nullptr;
        }
        if (cpu_rows_) { cudaFreeHost(cpu_rows_); cpu_rows_ = nullptr; }
        if (cpu_x_) { cudaFreeHost(cpu_x_); cpu_x_ = nullptr; }
        if (cpu_act_) { platform::free_aligned(cpu_act_); cpu_act_ = nullptr; }
        file_reader_.shutdown();
        for (int i = 0; i < 2; ++i) {
            if (file_bounce_[i]) { cudaFreeHost(file_bounce_[i]); file_bounce_[i] = nullptr; }
        }
        if (h_stage_pos_) { cudaFreeHost(h_stage_pos_); h_stage_pos_ = nullptr; }
        if (h_stage_emb_) { cudaFreeHost(h_stage_emb_); h_stage_emb_ = nullptr; }
        if (cut_host_) { cudaFreeHost(cut_host_); cut_host_ = nullptr; }
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (!dev && !ck(cudaMalloc(&dev, bytes), "logit bias", err)) return false;
        return ck(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_), "logit bias copy", err);
    }

    bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
        const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
        if (!dev && !ck(cudaMalloc(&dev, bytes), "grammar mask", err)) return false;
        return ck(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_), "grammar mask copy", err);
    }

    bool ensure_hist(size_t elems, std::string& err) {
        if (elems <= d_hist_cap_) return true;
        const size_t cap = std::max(elems, d_hist_cap_ * 2);
        int32_t* next = nullptr;
        if (!ck(cudaMalloc(&next, cap * sizeof(int32_t)), "history", err)) return false;
        dfree(d_hist_);
        d_hist_ = next;
        d_hist_cap_ = cap;
        return true;
    }

    bool flush_features(int64_t upto, std::string& err) {
        if (!drafter_ || feat_n_ <= 0) return true;
        const ToCard head{*this, m_.head_card()};   // the tap's rows and the drafter's stream stand on the head card
        const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
        feat_n_ = 0;
        if (q <= 0) return true;
        return drafter_->inject_device(dwin_, feat_pos0_, q, d_feat_, stream_, err);
    }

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
    int64_t kv_bytes_ = 0;   ///< fixed HCA KV + compressor state bytes (DSA elastic bytes added live in kv_bytes())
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
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(ErnieModel& model, std::string& err) {
    auto s = std::make_unique<ErnieSession>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::ernie55
