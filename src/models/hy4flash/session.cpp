// src/models/hy4flash/session.cpp - one conversation of Hy4-flash: its latent caches, indexer rows and pooled keys, and the
// forward of a run of rows that every decode window (up to 8 rows) and every prompt chunk (up to kMaxChunk) goes through.
//
// Per layer: the Engram step (on its layers), the attention's hyper-connection pre-mix and norm, the absorbed MLA over the
// shared latent (a ring on the window layers, the indexer's selection on the others), the gate, the output projection and its
// post-norm, the stream expansion, and the same for the FFN: the dense MLP, or the latent MoE (router, routed_down, the experts
// the tier places in groups of up to 8 rows beside the shared expert, routed_up). A row's result does not depend on the other
// rows of its call: the dense products take 8 rows at most per launch with the single-row kernels' reduction order, the
// attention kernels take a block per row, and the experts are run per row.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/core/file_reads.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/prefill/cpu_split.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "models/hy4flash/context_policy.hpp"
#include "models/hy4flash/dfly.hpp"   // DFLY HOOK
#include "models/hy4flash/engram.hpp"
#include "models/hy4flash/model.hpp"
#include "models/hy4flash/vision_encoder.hpp"   // [vision]

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <cstring>
#include <deque>
#include <memory>
#include <set>
#include <utility>
#include <string>
#include <thread>
#include <vector>
#include <condition_variable>
#include <mutex>

namespace basalt::models::hy4flash {
namespace {

namespace bk = basalt::kernels;

constexpr int kRowWidth = 576;                 // a cache row: 512 latent values and 64 rotated
constexpr int kAttRows = 2048;                 // rows of one attention step inside a chunk (the rings are sized for it)
constexpr int kStageExperts = 16;              // experts of one prompt launch (a blob each in staging, or pointer array on VRAM)
constexpr int kZeroCopyRows = 6144;            // row cap per zero-copy launch so xq1_/xq2_ (~11 MB) stay L2-resident across MMQ tiles
constexpr int kMmqTile = 128;                  // the widest column tile of an MMQ product
constexpr int kLaunchRows = 32768;              // most (row, expert) pairs of one prompt launch
constexpr int kFp4MinRows = 256;                // shortest prompt chunk routed to 2-term FP4 MoE
constexpr int kSwaStep = 256;                  // a ring's rows written, then read, at a time: a prompt step's in pieces (the rings' room)
constexpr int kRawRing = kSwaStep + 16;        // the indexer's rows of the last positions (a multiple of the pool size)
constexpr uint64_t kModuleRoom = 4ull << 27;   // kernel modules + graphs still to load when the tier opens (512 MiB)
constexpr uint64_t kPromptRoom = 5ull << 29;   // the prompt path's workspaces beside the homes
constexpr int kMaxUsed = 16;                   // routed experts of a row at most (checked at the session's start)
constexpr int kSoloK = kMaxWindow * kMaxUsed;  // entries of a session's own decode window (its rows times their experts)
constexpr int kLookupK = kBatchRows * kMaxUsed;   // entries of the widest batch window
constexpr int kTypeNvfp4 = 40;                 // ggml's NVFP4: blobs end in the FP32 scales {s_gate, s_up, s_down, 0}

// One group's GPU plan for the grouped expert kernel, uploaded with a single copy: `G` experts at most over `N` entries.
template <int G, int N>
struct PlanOf {
    static constexpr int kGroups = G, kEntries = N;
    unsigned long long ptr[G];
    int32_t start[G + 2];
    int32_t ng[4];
    int32_t dst[N];
    int32_t tok[N];
};
// The hits' plan and every routed row's pointer (a slot's output or the CPU's mapped row), put in one launch.
template <int G, int N>
struct PutOf {
    PlanOf<G, N> plan;
    unsigned long long rows[N];
};
using WindowPlan = PlanOf<kSoloK, kSoloK>;   // a session's own window: its plan stays one put_words launch
using WindowPut = PutOf<kSoloK, kSoloK>;
using WidePlan = PlanOf<core::ExpertTier::kMaxK, kLookupK>;   // a batch window's
using WidePut = PutOf<core::ExpertTier::kMaxK, kLookupK>;
static_assert(sizeof(WindowPut) <= 4 * kPutWords, "a window's plan fits put_words");
static_assert(sizeof(WidePut) <= 4 * 4 * kPutWordsWide, "a batch window's plan fits a few wide put_words launches");

// The buffers that scale with the rows of a call: a decode window's, or a prompt chunk's (opened while a prompt runs, with the tier's
// slots lent to them).
struct Bufs {
    int rows = 0, arows = 0, steps = 0;   // the chunk's rows, the rows of an attention step, and the steps of a chunk
    std::vector<void*> dev, host;
    float *X = nullptr, *Xn = nullptr, *coef = nullptr, *hcws = nullptr, *e = nullptr, *cur = nullptr, *xn = nullptr, *attn = nullptr,
          *attn_raw = nullptr, *mlp = nullptr, *mlp2 = nullptr, *qa = nullptr, *qan = nullptr, *q = nullptr, *kvraw = nullptr,
          *qabs = nullptr, *qcur = nullptr, *olat = nullptr, *vout = nullptr, *gate = nullptr, *ik = nullptr, *ikn = nullptr,
          *ivt = nullptr, *igt = nullptr, *iq = nullptr, *iw = nullptr, *gu = nullptr, *h = nullptr, *rlog = nullptr, *rw = nullptr,
          *xlat = nullptr, *lat_out = nullptr, *moe_out = nullptr, *sh = nullptr, *erows = nullptr, *ekv = nullptr, *evalid = nullptr,
          *pair_rows = nullptr, *h_e = nullptr, *h_evalid = nullptr, *d_e = nullptr, *d_evalid = nullptr;
    uint8_t *eraw = nullptr, *h_eraw = nullptr, *d_eraw = nullptr;
    int32_t *icells = nullptr, *meta_d = nullptr, *meta_h = nullptr, *ids = nullptr, *pair_map = nullptr, *pair_ident = nullptr,
            *mmq_ident = nullptr;
    void *mmq_xq = nullptr, *xq_lat = nullptr, *xq_xn = nullptr;
    uint16_t* q8_sc_t = nullptr;
    size_t q8_sc_cap = 0, q8_act_bytes = 0;
    int32_t *hid_pin = nullptr;
    int32_t *h_tok[2] = {nullptr, nullptr}, *h_bnd[2] = {nullptr, nullptr}, *h_map[2] = {nullptr, nullptr};
    const void **h_w_gu[2] = {nullptr, nullptr}, **h_w_dn[2] = {nullptr, nullptr};
    size_t gu_bytes = 0, h_bytes = 0, pair_rows_bytes = 0;
    int32_t *fp4_bounds = nullptr, *fp4_tile_off = nullptr, *fp4_blk_off = nullptr;
    int32_t *fp4_tok = nullptr, *fp4_dst = nullptr, *fp4_exp = nullptr;
    void* fp4_sort_scr = nullptr;
    float *fp4_gsx = nullptr, *fp4_gsh = nullptr;
    unsigned long long *fp4_blobs[2] = {nullptr, nullptr}, *h_fp4_blobs[2] = {nullptr, nullptr};
    void release() {
        for (void* p : dev) cudaFree(p);
        for (void* p : host) cudaFreeHost(p);
        *this = Bufs();
    }
};

// The forward scratch every session of a model shares (docs/architecture/batching.md, "Per-slot state and shared scratch"): the row
// buffers of a decode window, the experts' staging and the products' workspaces. The engine runs one call at a time and each call
// syncs its stream before it returns, so one set serves every session; only a conversation's own state is per session.
struct Scratch {
    int device = -1;
    Bufs dec;
    // a batch window's row buffers, its head's rows and logits: made at the first window wider than a session's own
    Bufs wide;
    float *wide_fin = nullptr, *wide_logits = nullptr;
    std::vector<cudaGraphExec_t> gbx;   // a batch window's graphs by layer and row bucket (layer_batched): they hold no session's state
    // the doorbell (mapped): the router's ids and [0] the ids' sequence word, [1] the word a weighted sum waits for; a card's
    // windows and graphs ring it whatever session runs them
    int32_t *h_ids = nullptr, *d_ids = nullptr;
    uint32_t *h_words = nullptr, *d_words = nullptr;
    uint32_t seq_want = 0, join_seq = 0;
    // the mapped staging of a prompt chunk's small inputs (prompts read one at a time)
    int32_t *stage_h = nullptr, *stage_d = nullptr;
    size_t stage_at = 0;
    std::vector<void*> dev, pinned;
    float *iscore = nullptr, *ex_rows = nullptr;
    int32_t *iidx_meta = nullptr, *pos_d = nullptr, *pos_h = nullptr, *heads_ids = nullptr, *heads_bounds = nullptr, *bounds_tab = nullptr;
    void *attw = nullptr, *q8 = nullptr, *xq_n = nullptr, *ex_xq = nullptr, *ex_scr = nullptr, *ex_plan = nullptr, *ex_plan2 = nullptr;
    void *xq1 = nullptr, *xq2 = nullptr;
    struct Staged {
        uint8_t* blobs = nullptr;
        int32_t *tok = nullptr, *bounds = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
    } stage[2];
    const float** rowptr_d = nullptr;
    const float** h_rowptr = nullptr;
    void* h_plan = nullptr;
    ~Scratch() {
        const core::OnDevice on(device);
        for (cudaGraphExec_t& g : gbx)
            if (g) cudaGraphExecDestroy(g);
        dec.release();
        wide.release();
        for (void* p : dev) cudaFree(p);
        for (void* p : pinned) cudaFreeHost(p);
    }
};

class Session final : public model::BatchSession {
public:
    explicit Session(Hy4Model& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        const core::OnDevice on(m_.device());
        settle_early();
        ring_join();
        drain_prefetch();
        drain_next_engram();
        std::string e;
        join_moe(e);
        if (joiner_.joinable()) {   // its thread reads the pending layer's tier and streams: stopped before the swap
            {
                std::lock_guard<std::mutex> g(jm_);
                jstop_ = true;
            }
            jcv_.notify_one();
            joiner_.join();
        }
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {   // the card-bound products, each on its own card: the chunk buffers
            set_card(c);                              // and ring, the slot state and graphs, the streams and events
            if (copy_) cudaStreamSynchronize(copy_);
            if (ids_st_) cudaStreamSynchronize(ids_st_);
            if (stream_) cudaStreamSynchronize(stream_);
            if (ra_st_) cudaStreamSynchronize(ra_st_);
            ring_close();
            if (big_.rows) big_.release();
            if (tier_ && tier_->pool()) tier_->pool()->warm_stop();
            release_slot_state();
            for (Stage& b : stage_) {
                if (b.copied) cudaEventDestroy(b.copied);
                if (b.done) cudaEventDestroy(b.done);
            }
            for (int i = 0; i < 2; ++i)
                if (h_done_[i]) cudaEventDestroy(h_done_[i]);
            if (ids_ev_) cudaEventDestroy(ids_ev_);
            if (ids_done_) cudaEventDestroy(ids_done_);
            if (eng_ev_) cudaEventDestroy(eng_ev_);
            if (ev_) cudaEventDestroy(ev_);
            if (ra_ev_) cudaEventDestroy(ra_ev_);
            if (copy_) cudaStreamDestroy(copy_);
            if (ids_st_) cudaStreamDestroy(ids_st_);
            if (ra_st_) cudaStreamDestroy(ra_st_);
            if (stream_) cudaStreamDestroy(stream_);
            sc_.reset();
        }
        set_card(0);
        file_close();
        platform::free_aligned(cpu_act_);
        cpu_act_ = nullptr;
        for (void* p : bufs_) cudaFree(p);
        if (d_hist_) cudaFree(d_hist_);   // the sampler's buffers: card 1's while split (the head card is current at use)
        if (split_ && cs_[1].d_hist) cudaFree(cs_[1].d_hist);
        for (void* p : pinned_) cudaFreeHost(p);
        if (hand_.h[0]) cudaFreeHost(hand_.h[0]);
        if (hand_.h[1]) cudaFreeHost(hand_.h[1]);
        if (rope_pin_) cudaFreeHost(rope_pin_);
        std::vector<void*>& owners = m_.solo_graph_owners();
        owners.erase(std::remove(owners.begin(), owners.end(), (void*) this), owners.end());
    }

    bool init(std::string& err) {
        const core::OnDevice on(m_.device());
        if (g_.n_used > kMaxUsed) {
            err = "the pack routes " + std::to_string(g_.n_used) + " experts a token, more than the windows hold";
            return false;
        }
        if (g_.idx_dim * 2 % g_.idx_pool != 0) {
            err = "the indexer's pooled keys do not divide into positions";
            return false;
        }
        split_ = m_.cards() > 1;
        cut_ = m_.split_at();
        // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second builds
        // card 1's, and the session is back on card 0 when they are done.
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            if (c) set_card(c);
            if (!init_card(c, err)) return false;
        }
        set_card(0);
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {   // the slots made once the tier is placed share it from the start
            if (!m_.shared_tier(c).tier) continue;
            ToCard tc(*this, c);
            if (!ensure_tier(err)) return false;
        }
        return true;
    }

    // One card's own state: its streams and events, the head card's window products, the rotary table, the forward
    // scratch, the mapped staging, and the caches of the layers it runs.
    bool init_card(int card, std::string& err) {
        const int head = m_.head_card();
        tier_lo_c_ = m_.tier_lo(card);
        tier_n_c_ = m_.tier_layers(card);
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ra_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a stream";
            return false;
        }
        if (card == 1) mmq1_ = std::make_unique<basalt::prefill::mmq::Context>();   // bound to the card that is current
        mmq_ = card == 1 ? mmq1_.get() : &mmq0_;
        const int64_t E = g_.n_embd, ctx = m_.context();
        (void) E;
        int max_heads = 0;
        for (int h : g_.heads) max_heads = std::max(max_heads, h);
        bool ok = true;
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
        auto pin = [&](size_t n) {
            void* p = nullptr;
            if (cudaMallocHost(&p, n * 4) != cudaSuccess) ok = false;
            else pinned_.push_back(p);
            return (float*) p;
        };
        if (card == head) fin_ = f(kMaxWindow * E);
        ra_mark_ = (uint32_t*) alloc(8, ok);
        if (ra_mark_) cudaMemset(ra_mark_, 0, 8);
        cells_stride_ = g_.idx_top_k + 2 * g_.idx_pool;
        max_heads_ = max_heads;
        if (card == head) {
            pick_ = (int32_t*) alloc(4 * 32, ok);
            pick_h_ = (int32_t*) pin(kMaxWindow);
        }
        stride_ = m_.expert_stride();
        for (Stage& b : stage_)
            if (cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess) ok = false;
        if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
        int lo_prio = 0, hi_prio = 0;
        cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        if (cudaStreamCreateWithPriority(&ids_st_, cudaStreamNonBlocking, hi_prio) != cudaSuccess ||
            cudaEventCreateWithFlags(&ids_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ids_done_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&h_done_[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&h_done_[1], cudaEventDisableTiming) != cudaSuccess)
            ok = false;
        // the forward scratch: the first session of a card allocates it, the rest share it
        if (ok) {
            std::shared_ptr<void>& slot = m_.forward_scratch(card);
            if (!slot) {
                auto sc = std::make_shared<Scratch>();
                sc->device = m_.card_device(card);
                if (!build_scratch(*sc, err)) return false;
                slot = sc;
            }
            sc_ = std::static_pointer_cast<Scratch>(slot);
            adopt(*sc_);
        }
        if (card == 0) {
            cache_.assign((size_t) g_.n_layers, nullptr);
            ival_.assign((size_t) g_.n_layers, nullptr);
            igate_.assign((size_t) g_.n_layers, nullptr);
            ipool_.assign((size_t) g_.n_layers, nullptr);
        }
        // the conversation's memory on this card, from its KV pool (continuous.md): each sparse layer's latent rows and pooled
        // keys over the whole context, backed as the conversation grows, and the slot's state (the window layers' rings, the
        // indexer's rows of the last positions, on the head card its logits) as one region backed with its first position
        core::PooledKv& pk = pk_[(size_t) card];
        for (int l = 0; ok && l < g_.n_layers; ++l) {
            if (m_.card_of(l) != card || g_.swa[(size_t) l]) continue;
            cache_[(size_t) l] = (uint8_t*) pk.add((uint64_t) sparse_row_bytes(), ctx, err);
            ipool_[(size_t) l] = (uint16_t*) pk.add(pool_cell(), ctx, err);
            if (!cache_[(size_t) l] || !ipool_[(size_t) l]) return false;
        }
        {
            const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
            uint64_t bytes = 0;
            for (int l = 0; l < g_.n_layers; ++l)
                if (m_.card_of(l) == card) bytes += g_.swa[(size_t) l] ? aligned(ring_bytes()) : 2 * aligned(raw_bytes());
            const uint64_t logits_b = card == head ? aligned((uint64_t) kMaxWindow * g_.n_vocab * 4) : 0;
            const uint64_t lp_b = card == head ? aligned(((uint64_t) bk::row_logprobs_scratch_floats(kMaxWindow, (int) g_.n_vocab) +
                                                          (uint64_t) kMaxWindow * (bk::kLogprobStride + 1)) * 4) : 0;
            uint8_t* at = (uint8_t*) pk.add_fixed(bytes + logits_b + lp_b, err);
            if (!at) return false;
            for (int l = 0; l < g_.n_layers; ++l) {
                if (m_.card_of(l) != card) continue;
                if (g_.swa[(size_t) l]) {
                    cache_[(size_t) l] = at;
                    at += aligned(ring_bytes());
                } else {
                    ival_[(size_t) l] = (float*) at;
                    igate_[(size_t) l] = (float*) (at + aligned(raw_bytes()));
                    at += 2 * aligned(raw_bytes());
                }
            }
            if (card == head) {
                logits_ = (float*) at;
                lp_ = (float*) (at + logits_b);
            }
        }
        if (!ok) {
            err = "out of device memory for the session";
            return false;
        }
        use(sc_->dec);
        return true;
    }

    // The shared forward scratch, allocated once (alloc and pin put it in `sc`, which frees it with the last session).
    bool build_scratch(Scratch& sc, std::string& err) {
        const int64_t ctx = m_.context();
        namespace mmq = basalt::prefill::mmq;
        bool ok = true;
        alloc_to_ = &sc.dev;
        pin_to_ = &sc.pinned;
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
        const int64_t pools = ctx / g_.idx_pool + 1;
        sc.iscore = f(pools * kIdxRows);
        sc.iidx_meta = (int32_t*) alloc((size_t) kIdxRows * 3 * 4, ok);
        sc.pos_d = (int32_t*) alloc(16, ok);
        if (ok && cudaMallocHost((void**) &sc.pos_h, 16) == cudaSuccess) sc.pinned.push_back(sc.pos_h);
        else ok = false;
        size_t attw = 0;   // the chunked attention's workspace: the largest a layer needs; zero from the start
        for (int l = 0; l < g_.n_layers; ++l) attw = std::max(attw, mla_attend_work_bytes(g_.heads[(size_t) l], max_cells(l), kMaxWindow));
        sc.attw = alloc(attw, ok);
        if (ok) cudaMemset(sc.attw, 0, attw);
        sc.q8 = alloc(std::max<size_t>(bk::native_q8_1_bytes(16384, kMaxWindow), 1 << 16), ok);
        const int rows = m_.batch_rows();
        sc.xq_n = alloc(bk::native_q8_1_bytes(g_.n_embd, rows), ok);
        sc.ex_xq = alloc(bk::native_q8_1_bytes(g_.n_latent, rows), ok);
        sc.ex_scr = alloc(bk::native_expert_scratch_bytes(rows * kMaxUsed, g_.n_ff_exp), ok);
        sc.ex_rows = f((int64_t) rows * kMaxUsed * g_.n_latent);
        sc.ex_plan = alloc(sizeof(WidePut), ok);
        sc.ex_plan2 = alloc(sizeof(WidePlan), ok);
        // the doorbell: the router's ids reach the host through mapped memory behind a sequence word; the weighted sum waits
        // for a word the host writes once the CPU's and the second card's rows landed
        {
            constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
            if (cudaHostAlloc((void**) &sc.h_ids, (size_t) kLookupK * 4, kMapped) != cudaSuccess) ok = false;
            else {
                sc.pinned.push_back(sc.h_ids);
                if (cudaHostGetDevicePointer((void**) &sc.d_ids, sc.h_ids, 0) != cudaSuccess) ok = false;
            }
            if (cudaHostAlloc((void**) &sc.h_words, 64, kMapped) != cudaSuccess) ok = false;
            else {
                sc.pinned.push_back(sc.h_words);
                sc.h_words[0] = sc.h_words[1] = 0;
                if (cudaHostGetDevicePointer((void**) &sc.d_words, sc.h_words, 0) != cudaSuccess) ok = false;
            }
            if (cudaHostAlloc((void**) &sc.stage_h, kStageInts * 4, kMapped) != cudaSuccess) ok = false;
            else {
                sc.pinned.push_back(sc.stage_h);
                if (cudaHostGetDevicePointer((void**) &sc.stage_d, sc.stage_h, 0) != cudaSuccess) ok = false;
            }
        }
        // the prompt path's experts: two staged launches (blobs, rows and bounds), the pairs' outputs, and the quantised rows
        const size_t stride = m_.expert_stride();
        for (Scratch::Staged& b : sc.stage) {
            b.blobs = (uint8_t*) alloc(stride * kStageExperts + expert_past(), ok);
            if (ok) cudaMemset(b.blobs + stride * kStageExperts, 0, expert_past());
            b.tok = (int32_t*) alloc((size_t) kLaunchRows * 4, ok);
            b.bounds = (int32_t*) alloc((kStageExperts + 1) * 4, ok);
            b.w_gu = (const void**) alloc((size_t) kStageExperts * sizeof(void*), ok);
            b.w_dn = (const void**) alloc((size_t) kStageExperts * sizeof(void*), ok);
        }
        sc.xq1 = alloc(mmq::q8_bytes(kLaunchRows, g_.n_latent), ok);
        sc.xq2 = alloc(mmq::q8_bytes(kLaunchRows, g_.n_ff_exp), ok);
        sc.heads_ids = (int32_t*) alloc(((size_t) max_heads_ * kAttRows + kMmqTile) * 4, ok);
        sc.heads_bounds = (int32_t*) alloc((size_t) (max_heads_ + 1) * 4, ok);
        sc.rowptr_d = (const float**) alloc(kLookupK * sizeof(void*), ok);
        {
            void* q = nullptr;
            if (ok && cudaMallocHost(&q, kLookupK * 2 * 4) == cudaSuccess) { sc.pinned.push_back(q); sc.h_rowptr = (const float**) q; }
            else ok = false;
        }
        // MMQ's row bounds {0, n} of a product of n rows, for every n of an attention step
        sc.bounds_tab = (int32_t*) alloc((size_t) 2 * (kAttRows + 1) * 4, ok);
        if (ok) {
            std::vector<int32_t> tab((size_t) 2 * (kAttRows + 1));
            for (int n = 0; n <= kAttRows; ++n) tab[(size_t) 2 * n + 1] = n;
            basalt::core::device_copy(sc.bounds_tab, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
        }
        if (cudaHostAlloc(&sc.h_plan, sizeof(WindowPlan), cudaHostAllocPortable) != cudaSuccess) ok = false;
        else sc.pinned.push_back(sc.h_plan);
        alloc_to_ = &bufs_;
        pin_to_ = &pinned_;
        if (!ok) {
            err = "out of device memory for the forward scratch";
            return false;
        }
        return make_bufs(sc.dec, kMaxWindow, err);
    }

    // The session's pointers into the shared scratch.
    void adopt(Scratch& sc) {
        iscore_ = sc.iscore; iidx_meta_ = sc.iidx_meta; pos_d_ = sc.pos_d; pos_h_ = sc.pos_h; attw_ = sc.attw; q8_ = sc.q8;
        xq_n_ = sc.xq_n; ex_xq_ = sc.ex_xq; ex_scr_ = sc.ex_scr; ex_rows_ = sc.ex_rows; ex_plan_ = sc.ex_plan; ex_plan2_ = sc.ex_plan2;
        for (int i = 0; i < 2; ++i) {
            stage_[i].blobs = sc.stage[i].blobs;
            stage_[i].tok = sc.stage[i].tok;
            stage_[i].bounds = sc.stage[i].bounds;
            stage_[i].w_gu = sc.stage[i].w_gu;
            stage_[i].w_dn = sc.stage[i].w_dn;
        }
        xq1_ = sc.xq1; xq2_ = sc.xq2; heads_ids_ = sc.heads_ids; heads_bounds_ = sc.heads_bounds; rowptr_d_ = sc.rowptr_d;
        h_rowptr_ = sc.h_rowptr; bounds_tab_ = sc.bounds_tab; h_plan_ = (WindowPlan*) sc.h_plan;
        h_ids_ = sc.h_ids; d_ids_ = sc.d_ids; h_words_ = sc.h_words; d_words_ = sc.d_words; stage_h_ = sc.stage_h; stage_d_ = sc.stage_d;
    }

    // The buffers for `R` rows; false (with nothing left allocated) when the card has no room. With `count` it allocates nothing and
    // adds up the device bytes they would take (each rounded up to the driver's 2 MiB pages, an upper bound).
    bool make_bufs(Bufs& b, int R, std::string& err, uint64_t* count = nullptr) {
        const int64_t E = g_.n_embd;
        bool ok = true;
        static float counted[4];   // a stand-in address the count mode hands out (nothing reads it)
        auto f = [&](int64_t n) {
            void* p = nullptr;
            if (count) {
                *count += (std::max<uint64_t>((uint64_t) n * 4, 16) + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20);
                return counted;
            }
            if (!ok || cudaMalloc(&p, std::max<size_t>((size_t) n * 4, 16)) != cudaSuccess) {
                ok = false;
                return (float*) nullptr;
            }
            b.dev.push_back(p);
            return (float*) p;
        };
        auto pin = [&](int64_t n) {
            void* p = nullptr;
            if (count) return counted;
            if (!ok || cudaMallocHost(&p, (size_t) n * 4) != cudaSuccess) {
                ok = false;
                return (float*) nullptr;
            }
            b.host.push_back(p);
            return (float*) p;
        };
        auto map_pin = [&](int64_t n, float*& dev_out) {
            void* p = nullptr;
            void* dp = nullptr;
            if (count) {
                dev_out = counted;
                return counted;
            }
            constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
            if (!ok || cudaHostAlloc(&p, std::max<size_t>((size_t) n * 4, 16), kMapped) != cudaSuccess) {
                ok = false;
                dev_out = nullptr;
                return (float*) nullptr;
            }
            b.host.push_back(p);
            if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess) {
                ok = false;
                dev_out = nullptr;
                return (float*) nullptr;
            }
            dev_out = (float*) dp;
            return (float*) p;
        };
        const int A = std::min(R, kAttRows);
        b.rows = R;
        b.arows = A;
        b.X = f((int64_t) R * 4 * E); b.Xn = f((int64_t) R * 4 * E); b.coef = f((int64_t) R * bk::kHcCoef);
        b.hcws = f((int64_t) bk::hc_plain_workspace_floats(R));
        // Three [R, E] buffers cover all eight disjoint row-buffer lifetimes:
        //   cur  <- e (init only), cur (hc_pre scratch), sh (shared expert out, after hc_pre_rms_norm)
        //   xn   <- xn (normed attn/ffn in), moe_out (after xn is dead in moe_head), mlp2 (post-norm out)
        //   attn <- attn (attn out), mlp (ffn out, strictly after attn hc_post)
        b.cur = f((int64_t) R * E); b.xn = f((int64_t) R * E); b.attn = f((int64_t) R * E);
        b.e = b.cur; b.mlp = b.attn; b.mlp2 = b.xn;
        b.attn_raw = f((int64_t) A * E);
        b.qa = f((int64_t) A * g_.q_lora); b.qan = f((int64_t) A * g_.q_lora); b.q = f((int64_t) A * max_heads_ * g_.qk_dim);
        b.kvraw = f((int64_t) A * kRowWidth); b.qabs = f((int64_t) A * max_heads_ * g_.kv_lora);
        b.qcur = f((int64_t) A * max_heads_ * kRowWidth); b.olat = f((int64_t) A * max_heads_ * g_.kv_lora);
        b.vout = f((int64_t) A * max_heads_ * g_.v_dim); b.gate = f((int64_t) A * max_heads_ * g_.v_dim);
        b.ik = f((int64_t) A * g_.idx_dim); b.ikn = f((int64_t) A * g_.idx_dim); b.ivt = f((int64_t) A * g_.idx_dim);
        b.igt = f((int64_t) A * g_.idx_dim); b.iq = f((int64_t) A * g_.idx_heads * g_.idx_dim); b.iw = f((int64_t) A * g_.idx_heads);
        b.icells = (int32_t*) f((int64_t) A * cells_stride_);
        b.meta_d = (int32_t*) f(4 * (int64_t) A);
        // a layer's steps each have their own: the copy of step 0's spans is still queued when the host writes step 1's
        b.steps = (R + A - 1) / A;
        b.meta_h = (int32_t*) pin((int64_t) g_.n_layers * b.steps * 4 * A);
        // gate/up products of the dense layer (A rows of n_ff), of the shared expert (R rows of the expert width) and of a prompt
        // launch (up to kLaunchRows, never more than R * n_used pairs in this chunk); the SwiGLU outputs likewise
        const int64_t launch_rows = std::min<int64_t>(kLaunchRows, (int64_t) R * g_.n_used);
        int64_t gu_n = std::max<int64_t>({2 * (int64_t) A * g_.n_ff, 2 * (int64_t) R * g_.n_ff_exp, 2 * launch_rows * g_.n_ff_exp});
        const int64_t h_n = std::max<int64_t>({(int64_t) A * g_.n_ff, (int64_t) R * g_.n_ff_exp, launch_rows * g_.n_ff_exp});
        const bool fp4_geom = R >= kFp4MinRows && g_.n_expert <= 512 &&
                              (g_.n_latent == 1536 || g_.n_latent == 2048 || g_.n_latent == 2304 || g_.n_latent == 2816) &&
                              (g_.n_ff_exp == 512 || g_.n_ff_exp == 1152 || g_.n_ff_exp == 1536) &&
                              (g_.n_latent % 256) == 0 && ((2 * g_.n_ff_exp) % 256) == 0;
        const size_t pair_rows_b = (size_t) R * g_.n_used * g_.n_latent * 4;
        if (fp4_geom) {
            const int64_t np = (int64_t) R * g_.n_used;
            const size_t out_b = ((size_t) np * std::max(g_.n_ff_exp, g_.n_latent) * 2 + 255) & ~(size_t) 255;
            const size_t a4h_b = (basalt::prefill::fp4::a4_bytes(np, 2 * g_.n_ff_exp, g_.n_expert) + 255) & ~(size_t) 255;
            if (out_b + a4h_b > pair_rows_b) gu_n = std::max<int64_t>(gu_n, (int64_t) ((a4h_b + 3) / 4));
        }
        b.gu = f(gu_n); b.h = f(h_n);
        b.gu_bytes = (size_t) gu_n * 4;
        b.h_bytes = (size_t) h_n * 4;
        b.pair_rows_bytes = pair_rows_b;
        if (fp4_geom) {
            const int64_t np = (int64_t) R * g_.n_used;
            b.fp4_bounds = (int32_t*) f(g_.n_expert + 1);
            b.fp4_tile_off = (int32_t*) f(g_.n_expert + 1);
            b.fp4_blk_off = (int32_t*) f(g_.n_expert + 1);
            b.fp4_tok = (int32_t*) f(np);
            b.fp4_dst = (int32_t*) f(np);
            b.fp4_exp = (int32_t*) f(np);
            b.fp4_gsx = f(R);
            b.fp4_gsh = f((int64_t) basalt::prefill::fp4::scale_count(np, g_.n_expert));
            b.fp4_sort_scr = f((int64_t) ((bk::moe_sort_scratch((int) np, g_.n_expert) + 3) / 4));
            for (int i = 0; i < 2; ++i) {
                b.fp4_blobs[i] = (unsigned long long*) f((int64_t) g_.n_expert * (int64_t) (sizeof(unsigned long long) / 4));
                b.h_fp4_blobs[i] = (unsigned long long*) pin((int64_t) g_.n_expert * (int64_t) (sizeof(unsigned long long) / 4));
            }
        }
        b.rlog = f((int64_t) R * g_.n_expert); b.rw = f((int64_t) R * 16); b.ids = (int32_t*) f((int64_t) R * 16);
        b.xlat = f((int64_t) R * g_.n_latent); b.lat_out = f((int64_t) R * g_.n_latent); b.moe_out = b.xn; b.sh = b.cur;
        const int64_t eraw_row = m_.pack().engram.present ? (int64_t) m_.pack().engram.n_cols() * m_.pack().engram.row_values : 0;
        b.erows = f((int64_t) A * g_.n_embd); b.ekv = f((int64_t) A * 5 * E); b.evalid = f(A);
        b.eraw = eraw_row > 0 ? (uint8_t*) f(((int64_t) A * eraw_row + 3) / 4) : nullptr;
        b.pair_rows = f((int64_t) R * g_.n_used * g_.n_latent);
        b.pair_map = (int32_t*) f((int64_t) R * g_.n_used); // the identity maps are the ids of MMQ products: a tile reads the ids of its 128 columns, past the last row of the product
        b.pair_ident = (int32_t*) f((int64_t) R * g_.n_used + kMmqTile);
        b.mmq_ident = (int32_t*) f(A + kMmqTile);
        if (eraw_row > 0) {
            float* d_eraw_f = nullptr;
            b.h_eraw = (uint8_t*) map_pin(((int64_t) R * eraw_row + 3) / 4, d_eraw_f);
            b.d_eraw = (uint8_t*) d_eraw_f;
        }
        b.h_e = map_pin((int64_t) R * E, b.d_e);
        b.h_evalid = map_pin(R, b.d_evalid);
        // The pinned staging that reads the experts' VRAM pointers zero-copy only pays when every expert is on the main
        // card; with a RAM or peer tier the ring already stages them, and the pinned path stalls the layer behind its
        // router ids (measured: Hy4 16K prefill 4096 -> 2950 tok/s).
        const bool prompt_mmq = R > kMaxWindow && basalt::prefill::mmq::built() && tier_ && tier_->all_on_main();
        if (prompt_mmq) {
            const int64_t n_pairs = (int64_t) R * g_.n_used;
            const int64_t bnd_cap = (int64_t) 2 * g_.n_expert + 64;
            b.hid_pin = (int32_t*) pin(n_pairs);
            for (int i = 0; i < 2; ++i) {
                b.h_tok[i] = (int32_t*) pin(n_pairs);
                b.h_map[i] = (int32_t*) pin(n_pairs);
                b.h_bnd[i] = (int32_t*) pin(bnd_cap);
                b.h_w_gu[i] = (const void**) pin((int64_t) g_.n_expert * (int64_t) (sizeof(void*) / 4));
                b.h_w_dn[i] = (const void**) pin((int64_t) g_.n_expert * (int64_t) (sizeof(void*) / 4));
            }
        }
        const int64_t max_q8_in = std::max<int64_t>(
            {E, (int64_t) max_heads_ * g_.v_dim, g_.n_ff, g_.n_ff_exp, g_.n_latent, g_.q_lora, 16384});
        const size_t mmq_xq_b = std::max<size_t>({
            basalt::prefill::mmq::q8_bytes(A, 16384),
            basalt::prefill::mmq::q8_bytes((int64_t) A * max_heads_, std::max(g_.kv_lora, g_.qk_dim)),
            R > kMaxWindow ? basalt::prefill::q8::act_bytes(A, max_q8_in) : (size_t) 0});
        const size_t xq_xn_b = R > kMaxWindow
                                   ? std::max(basalt::prefill::mmq::q8_bytes(A, E), basalt::prefill::q8::act_bytes(A, E))
                                   : (size_t) 0;
        auto sc_al = [](int64_t rows_m, int64_t cols_m) -> size_t {
            return cols_m >= 64 && rows_m >= 2 ? ((basalt::prefill::q8::scale_plane_bytes(rows_m, cols_m) + 255u) & ~size_t(255)) : 0;
        };
        const size_t attn_sc_b = sc_al(g_.q_lora, E) + sc_al(kRowWidth, E) +
                                 sc_al((int64_t) max_heads_ * g_.qk_dim, g_.q_lora) +
                                 sc_al((int64_t) max_heads_ * g_.v_dim, E) +
                                 sc_al(E, (int64_t) max_heads_ * g_.v_dim) +
                                 sc_al(g_.idx_dim, E) + sc_al((int64_t) g_.idx_heads * g_.idx_dim, g_.q_lora);
        const size_t ffn_sc_b = sc_al(g_.n_latent, E) + 2 * sc_al(g_.n_ff_exp, E) +
                                sc_al(E, g_.n_ff_exp) + sc_al(E, g_.n_latent);
        const size_t dense_sc_b = 2 * sc_al(g_.n_ff, E) + sc_al(E, g_.n_ff);
        const size_t engram_sc_b = m_.pack().engram.present
                                       ? sc_al(5 * E, (int64_t) m_.pack().engram.n_cols() * m_.pack().engram.row_values) : 0;
        const size_t q8_sc_b = R > kMaxWindow ? std::max({attn_sc_b, ffn_sc_b, dense_sc_b, engram_sc_b}) : 0;
        if (count) {
            f((int64_t) ((mmq_xq_b + 3) / 4));
            if (xq_xn_b > 0) f((int64_t) ((xq_xn_b + 3) / 4));
            if (q8_sc_b > 0) f((int64_t) ((q8_sc_b + 3) / 4));
            if (prompt_mmq) f((int64_t) ((basalt::prefill::mmq::q8_bytes(R, g_.n_latent) + 3) / 4));
            b = Bufs();
            return true;
        }
        if (ok) {
            void* q = nullptr;
            if (cudaMalloc(&q, mmq_xq_b) != cudaSuccess) ok = false;
            else {
                b.dev.push_back(q);
                b.mmq_xq = q;
                b.q8_act_bytes = mmq_xq_b;
            }
        }
        if (ok && xq_xn_b > 0) {
            void* qx = nullptr;
            if (cudaMalloc(&qx, xq_xn_b) != cudaSuccess) ok = false;
            else {
                b.dev.push_back(qx);
                b.xq_xn = qx;
            }
        }
        if (ok && q8_sc_b > 0) {
            void* qsc = nullptr;
            if (cudaMalloc(&qsc, q8_sc_b) != cudaSuccess) ok = false;
            else {
                b.dev.push_back(qsc);
                b.q8_sc_t = (uint16_t*) qsc;
                b.q8_sc_cap = q8_sc_b;
            }
        }
        if (ok && prompt_mmq) {
            void* ql = nullptr;
            if (cudaMalloc(&ql, basalt::prefill::mmq::q8_bytes(R, g_.n_latent)) != cudaSuccess) ok = false;
            else {
                b.dev.push_back(ql);
                b.xq_lat = ql;
            }
        }
        if (!ok) {
            b.release();
            cudaGetLastError();   // a smaller try must not find this failed allocation as the last error of its first launch
            err = "out of device memory for " + std::to_string(R) + " rows";
            return false;
        }
        if (basalt::prefill::mmq::built()) {
            basalt::prefill::mmq::iota(b.mmq_ident, A + kMmqTile, nullptr);
            basalt::prefill::mmq::iota(b.pair_ident, (int64_t) R * g_.n_used + kMmqTile, nullptr);
        }
        cudaDeviceSynchronize();
        return true;
    }

    // The session's row buffers are `b`'s from here on.
    void use(const Bufs& b) {
        big_bufs_ = &b == &big_;
        rows_ = b.rows;
        arows_ = b.arows;
        steps_ = b.steps;
        X_ = b.X; Xn_ = b.Xn; coef_ = b.coef; hcws_ = b.hcws; e_ = b.e; cur_ = b.cur; xn_ = b.xn; attn_ = b.attn; attn_raw_ = b.attn_raw;
        mlp_ = b.mlp; mlp2_ = b.mlp2; qa_ = b.qa; qan_ = b.qan; q_ = b.q; kvraw_ = b.kvraw; qabs_ = b.qabs; qcur_ = b.qcur;
        olat_ = b.olat; vout_ = b.vout; gate_ = b.gate; ik_ = b.ik; ikn_ = b.ikn; ivt_ = b.ivt; igt_ = b.igt; iq_ = b.iq; iw_ = b.iw;
        icells_ = b.icells; meta_d_ = b.meta_d; meta_h_ = b.meta_h; gu_ = b.gu; h_ = b.h; rlog_ = b.rlog; rw_ = b.rw; ids_ = b.ids;
        xlat_ = b.xlat; lat_out_ = b.lat_out; moe_out_ = b.moe_out; sh_ = b.sh; erows_ = b.erows; ekv_ = b.ekv; evalid_ = b.evalid; eraw_ = b.eraw;
        pair_rows_ = b.pair_rows; pair_map_ = b.pair_map; pair_ident_ = b.pair_ident; mmq_ident_ = b.mmq_ident; mmq_xq_ = b.mmq_xq;
        xq_lat_ = b.xq_lat; xq_xn_ = b.xq_xn; hid_pin_ = b.hid_pin;
        q8_sc_t_ = b.q8_sc_t; q8_sc_cap_ = b.q8_sc_cap; q8_act_bytes_ = b.q8_act_bytes;
        q8_sc_reset();
        prompt_pinned_ = b.h_tok[0] != nullptr;
        for (int i = 0; i < 2; ++i) {
            h_tok_[i] = b.h_tok[i]; h_bnd_[i] = b.h_bnd[i]; h_map_[i] = b.h_map[i];
            h_w_gu_[i] = b.h_w_gu[i]; h_w_dn_[i] = b.h_w_dn[i];
        }
        gu_bytes_ = b.gu_bytes; h_bytes_ = b.h_bytes; pair_rows_bytes_ = b.pair_rows_bytes;
        fp4_bounds_ = b.fp4_bounds; fp4_tile_off_ = b.fp4_tile_off; fp4_blk_off_ = b.fp4_blk_off;
        fp4_tok_ = b.fp4_tok; fp4_dst_ = b.fp4_dst; fp4_exp_ = b.fp4_exp;
        fp4_sort_scr_ = b.fp4_sort_scr; fp4_gsx_ = b.fp4_gsx; fp4_gsh_ = b.fp4_gsh;
        for (int i = 0; i < 2; ++i) {
            fp4_blobs_[i] = b.fp4_blobs[i];
            h_fp4_blobs_[i] = b.h_fp4_blobs[i];
        }
        xq_n_type_ = -1;
        xq_n_q8p_ = false;
        h_eraw_ = b.h_eraw; h_e_ = b.h_e; h_evalid_ = b.h_evalid;
        d_eraw_ = b.d_eraw; d_e_ = b.d_e; d_evalid_ = b.d_evalid;
    }

    // A prompt of `total` rows and the row buffers of a chunk (up to kMaxChunk rows). A short prompt (below kRingRows: an agent
    // turn's new messages) keeps the card's expert slots, which its experts are staged from card to card, and makes its buffers
    // beside them: first in what the tier left free, then in the slots beside the base arena (shrink: the base keeps its
    // experts). A long prompt routes to every expert anyway: the tier lends all its slots for the chunk buffers and the ring.
    // With a split the second card opens with the first's row count (forced_rows): the chunk must run on both cards whole.
    bool open_prompt(int total, std::string& err, int forced_rows = 0, int max_rows = 0) {
        const double to = now_ms();
        struct L2 { double t; ~L2() { basalt::log::info("basalt hy4flash", "open_prompt %.0f ms", now_ms() - t); } } l2{to};
        // Decode promotions must land before prompt staging calls tier_->locate(): until then, an evicted VRAM home
        // holds neither its device slot nor its RAM slot and falls through to file reads.
        if (tier_) tier_->settle();
        if (big_.rows) {
            use(big_);
            return true;
        }
        const int floor_R = forced_rows;   // the row count this card must take, or 0: choose one
        cudaStreamSynchronize(stream_);
        n_peer_rows_ = n_cpu_rows_ = n_stage_dev_ = n_stage_bus_ = n_stage_peer_ = n_cpu_exp_ = 0;
        t_cpu_run_ms_ = 0;
        n_stage_file_ = 0;
        t_file_ms_ = 0;
        t_cpu_wait_ms_ = t_peer_wait_ms_ = t_gpu_wait_ms_ = 0;
        t_pre_ms_ = t_moe_ms_ = t_build_ms_ = t_issue_ms_ = t_att_ms_ = t_ffn_ms_ = 0;
        t_eng_ms_ = 0;
        t_eng_read_ms_ = t_eng_norm_ms_ = 0;
        t_ring_ms_ = 0;
        if (tier_ && total < kRingRows) {
            int want = floor_R ? floor_R : std::max(kMaxWindow, std::min(total, kShortChunk));
            if (!floor_R && max_rows > 0) want = std::min(want, max_rows);
            std::string e;
            // Try the full short chunk first (free VRAM, then spare slots beside the base arena). With partial_lend()
            // available, fall through to a small bounded lend instead of halving R into tiny chunks that re-stream
            // the RAM experts many times over PCIe.
            for (int pass = 0; pass < 2; ++pass) {
                if (pass == 1) tier_->shrink();
                if (make_bufs(big_, want, e)) {
                    use(big_);
                    lent_ = false;
                    return true;
                }
            }
            if (!tier_->partial_lend()) {
                for (int R = floor_R ? want : want / 2; R >= (floor_R ? want : std::min(want, 2 * kMaxWindow)); R /= 2)
                    if (make_bufs(big_, R, e)) {
                        use(big_);
                        lent_ = false;
                        return true;
                    }
            }
        }
        lent_ = true;
        int want = kMaxWindow;
        if (total < kRingRows) {
            want = std::max(kMaxWindow, total);
        } else {
            // 32k chunks at up to 128k tokens; above that the attention inside a chunk is the cost, and above
            // 262,144 per slot a ~15k-row chunk faults in the NVFP4 moe-down launch (8k there).
            const int cap = m_.context() > 262144 ? 8192 : (total > 131072 ? 16384 : kMaxChunk);
            while (want < total && want < cap) want *= 2;
            want = std::min(want, cap);
        }
        if (floor_R) want = floor_R;   // with a split: the chunk runs on both cards whole, so this card takes the other's size
        else if (max_rows > 0) want = std::min(want, max_rows);
        // When every expert is already on the main card and MMQ reads them zero-copy (no read-past padding), keep the expert
        // tier intact and skip the expert ring: zero D2D copies, zero lending, and zero post-prompt restore.
        if (tier_ && tier_->all_on_main() && all_layers_zero_copy()) {
            for (int R = want; R >= (floor_R ? want : std::min(want, 8192)); R /= 2) {
                std::string e;
                if (make_bufs(big_, R, e)) {
                    use(big_);
                    lent_ = false;
                    return true;
                }
            }
        }
        const bool ringed = total >= kRingRows && tier_ && !ring_;
        const int rcap = ringed ? ring_target_cap(want) : 0;
        // a bounded lend: the tier gives up only the slots the chunk's buffers and the ring need, and the rest keep their experts
        // (the ring stages those card to card, and the first turn after the prompt finds them); all of them when that is not enough
        if (tier_ && tier_->partial_lend()) {
            Bufs probe;
            uint64_t need = 0;
            std::string e;
            make_bufs(probe, want, e, &need);
            if (ringed) need += expert_ring_bytes(rcap);
            if ((tier_->lend(need) && make_bufs(big_, want, e)) ||
                (tier_->lend(need + kExpertLendSegment) && make_bufs(big_, want, e))) {
                if (!ringed || ring_open(rcap, false) ||
                    (tier_->lend(expert_ring_bytes(rcap) + kExpertLendSegment) && ring_open(rcap, false))) {
                    use(big_);
                    return true;
                }
                big_.release();
            }
        }
        if (tier_) tier_->lend_all();
        // Prefer a large ringed chunk (>= 8192 rows) over an unringed larger chunk, without shrinking to tiny chunks
        // whose repeated ring copies cost more than per-layer staging.
        const int min_ring_chunk = std::max(floor_R ? floor_R : kRingRows, 8192);
        if (ringed && want >= min_ring_chunk) {
            for (int R = want; R >= min_ring_chunk; R /= 2) {
                std::string e;
                if (!make_bufs(big_, R, e)) continue;
                if (ring_open(ring_target_cap(R), false)) {
                    use(big_);
                    return true;
                }
                big_.release();
            }
        }
        for (int R = want; R >= (floor_R ? floor_R : kMaxWindow); R /= 2)
            if (make_bufs(big_, R, err)) {
                use(big_);
                if (ringed && !ring_open(ring_target_cap(R), true))
                    basalt::log::info("basalt hy4flash", "cannot open the expert ring (%.1f GB): the prompt stages its experts per layer",
                                      (double) expert_ring_bytes(ring_target_cap(R)) / 1e9);
                return true;
            }
        if (tier_) {
            std::string e;
            tier_->reclaim(e);
            tier_->grow();
        }
        lent_ = false;
        return false;
    }

    // The prompt's buffers go back; the tier takes its slots again, with the experts they held (most recently used first), so
    // the turn's first tokens find the card as the last turn left it rather than refilling it a promotion at a time.
    bool open_prompt_both(int total, std::string& err) {
        if (!split_) {
            set_card(0);
            return open_prompt(total, err);
        }
        // Open the tighter card first (smallest free VRAM + lendable tier bytes) so it picks a chunk width the other
        // card can match on the first pass; if the second card still cannot fit that width, release and halve down to
        // kMaxWindow so both cards agree on a chunk that fits both.
        uint64_t avail[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            set_card(c);
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) avail[c] += free_b;
            if (tier_)
                for (const auto& sc : tier_->slots_by_card()) avail[c] += (uint64_t) sc.bytes;
        }
        const int first = avail[1] < avail[0] ? 1 : 0;
        const int second = 1 - first;
        int cap = 0;
        for (;;) {
            set_card(first);
            if (!open_prompt(total, err, /*forced_rows=*/0, cap)) {
                set_card(0);
                return false;
            }
            const int chosen = rows_;
            set_card(second);
            std::string e2;
            const bool ok = open_prompt(total, e2, chosen);
            set_card(0);
            if (ok) return true;
            release_prompt();   // closes what either card opened
            if (chosen <= kMaxWindow) {
                err = e2.empty() ? ("card " + std::to_string(second) + " cannot take the " + std::to_string(chosen) +
                                    "-row chunk: the split is unbalanced")
                                 : e2;
                return false;
            }
            cap = std::max(kMaxWindow, chosen / 2);
        }
    }
    void release_prompt() {
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            set_card(c);
            release_prompt_card();
        }
        set_card(0);
    }
    void release_prompt_card() {
        if (!big_.rows) return;
        ring_join();
        if (ids_st_) cudaStreamSynchronize(ids_st_);
        cudaStreamSynchronize(stream_);
        basalt::log::info("basalt hy4flash", "prompt time: %.0f ms queued ahead of the MoE (attention, dense), "
                          "%.0f ms in the MoE (%.0f ms sorting the pairs, %.0f ms issuing the launches), "
                          "%.0f ms in the Engram's host step (%.0f ms waiting for rows, %.0f ms normalizing); "
                          "host time in attention() %.0f ms, in ffn() %.0f ms, issuing the ring copies %.0f ms; "
                          "expert rows on the second card %lld, on the CPU %lld",
                          t_pre_ms_, t_moe_ms_, t_build_ms_, t_issue_ms_, t_eng_ms_, t_eng_read_ms_, t_eng_norm_ms_,
                          t_att_ms_, t_ffn_ms_, t_ring_ms_.load(), (long long) n_peer_rows_, (long long) n_cpu_rows_);
        basalt::log::info("basalt hy4flash", "prompt experts: staged from the card %lld, from RAM over the bus %lld, from the second card %lld, on the CPU %lld (its thread %.0f ms, waited for %.0f ms), second card's share waited for %.0f ms, the stream after the launches %.0f ms",
                          (long long) n_stage_dev_, (long long) n_stage_bus_, (long long) n_stage_peer_, (long long) n_cpu_exp_, t_cpu_run_ms_.load(), t_cpu_wait_ms_, t_peer_wait_ms_, t_gpu_wait_ms_);
        if (n_stage_file_ > 0)
            basalt::log::info("basalt hy4flash", "prompt experts read from the pack: %lld in %.0f ms", (long long) n_stage_file_.load(), t_file_ms_.load());
        use(sc_->dec);
        ring_close();
        big_.release();
        if (tier_) {
            std::string e;
            if (lent_ && !tier_->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt hy4flash", "the expert tier stays small: %s", e.c_str());
            tier_->grow();   // the slots beside the base arena, if a short prompt took them
        }
        lent_ = false;
    }

    void end_prompt() override {
        const core::OnDevice on(m_.device());
        release_prompt();
    }

    // The decode tier hits of the turn so far: the first kEarlyTokens tokens after a prompt and the rest, logged when the next
    // prompt starts (a turn that starts cold shows a low first share).
    static constexpr int kEarlyTokens = 32;
    int64_t turn_tokens_ = 0, turn_h0_ = 0, turn_l0_ = 0, early_h_ = 0, early_l_ = 0, late_h_ = 0, late_l_ = 0;
    void turn_count(int n) {
        if (!tier_) return;
        const int64_t h = tier_->hits(), lk = tier_->lookups();
        ((turn_tokens_ < kEarlyTokens) ? early_h_ : late_h_) += h - turn_h0_;
        ((turn_tokens_ < kEarlyTokens) ? early_l_ : late_l_) += lk - turn_l0_;
        turn_h0_ = h;
        turn_l0_ = lk;
        turn_tokens_ += n;
    }
    void turn_report() {
        if (early_l_ + late_l_ > 0)
            basalt::log::info("basalt hy4flash", "turn decode hits: first %d tokens %.1f%% (%lld lookups), later %.1f%% (%lld lookups)", kEarlyTokens,
                              early_l_ ? 100.0 * early_h_ / early_l_ : 0.0, (long long) early_l_, late_l_ ? 100.0 * late_h_ / late_l_ : 0.0,
                              (long long) late_l_);
        turn_tokens_ = early_h_ = early_l_ = late_h_ = late_l_ = 0;
        if (tier_) { turn_h0_ = tier_->hits(); turn_l0_ = tier_->lookups(); }
    }

    // DFLY HOOK: --spec sets the window (DeepSeek's rule: 0 or 1 is plain decode), and the drafter's calls (dfly.hpp)
    int max_window() const override { return std::clamp(m_.spec(), 1, kMaxWindow); }
    bool copy_drafts() const override { return max_window() > 1; }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        const core::OnDevice on(m_.device());
        set_card(m_.head_card());   // DFLY HOOK: the drafter reads the caches of the head card's layers
        const model::Result r = dfly_.draft_begin(anchor, pos, n, cache_, stream_, rope_on_ ? text_rope(pos) : pos);   // [vision]
        early_window(anchor, pos);   // while the card runs the block
        set_card(0);
        return r;
    }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        const core::OnDevice on(m_.device());
        set_card(m_.head_card());
        const model::Result r = dfly_.draft_end(ids, conf, max_n, n, stream_, need);
        set_card(0);
        return r;
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        const core::OnDevice on(m_.device());
        if (r.n_tokens < 1) return {model::Status::Error, "hy4flash: an empty window"};
        std::string err;
        struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
        release_prompt();
        if (!ensure_slot_active(err)) return {model::Status::Error, "hy4flash: " + err};
        // The lossy routing flags apply to decode windows only: prompts route as the model does. set_card swaps lossy_
        // with the active card's slot, so both slots must be cleared on exit no matter which card is current then.
        struct Lossy {
            Session& s;
            ~Lossy() { s.lossy_ = nullptr; if (s.split_) s.cs_[1].lossy = nullptr; }
        } lossy{*this};
        lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
        if (split_)   // card 1's layers use its own tier's routing: staged while it is not the active card
            cs_[1].lossy = cs_[1].tier && cs_[1].tier->route_lossy() ? cs_[1].tier.get() : nullptr;
        set_card(m_.head_card());   // the drafter runs there
        dfly_.begin_window(r.pos);   // DFLY HOOK
        for (int t0 = 0; t0 < r.n_tokens; t0 += kMaxWindow) {
            const int n = std::min(kMaxWindow, r.n_tokens - t0);
            dfly_.run(t0);   // DFLY HOOK
            const bool last = t0 + n == r.n_tokens;
            const bool want = r.row_tokens || (last && (r.next_token || r.logits));
            const int head = !want ? 0 : r.row_tokens ? n : 1;
            graphs_ = use_graphs_ && m_.diag_dump().empty() && !rope_on_ && n <= kMaxWindow && n <= arows_;
            const bool ran = run_rows(r.tokens + t0, n, r.pos + t0, head, err);
            graphs_ = false;
            if (!ran) return {model::Status::Error, "hy4flash: " + err};   // run_rows leaves the session on the head card
            dfly_.run(-1);   // DFLY HOOK
            if (!want) continue;
            if (!pick(r, t0, head, err)) return {model::Status::Error, "hy4flash: " + err};
            if (r.row_tokens)
                for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = picks_[(size_t) i];
            if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
            if (last && r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
        }
        if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "hy4flash: the window failed"};
        if (split_ && card_ != 0) cudaStreamSynchronize(cs_[0].stream);   // card 0's tail (idle by now) before the next call
        turn_count(r.n_tokens);
        return {};
    }

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its latent caches, rings, pooled keys, Engram history, drafter
    // context, logits and draws; the attention, the indexer and the Engram's lookups run per segment over its own state, the
    // rest over every row. The host places the experts between the layers' graphs, so the forward runs directly every window
    // (batch_captured false) and replays the card's graphs by row bucket. A window of more rows than a session's own runs on
    // the card's wide buffers, its experts asked of the tier once for all its rows.
    int batch_rows() const override { return m_.batch_rows(); }
    bool split_pipeline_draft_on_stage1() const override { return true; }

protected:
    const char* batch_name() const override { return "hy4flash"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    // The batch's head rows, logits, picks and draws live on the head card (card 1 in a split): the driver syncs this
    // stream at the window's end and queues each session's take/draw on it, so it must be that card's stream, not the
    // leader's card-0 one.
    cudaStream_t batch_stream() const override { return split_ ? cs_[(size_t) m_.head_card()].stream : stream_; }
    bool batch_captured() const override { return false; }
    bool batch_ready() const override { return !rope_on_ && m_.diag_dump().empty(); }   // [vision] a picture's rotary table: in turn
    bool batch_stage0_capable() const override {
        return split_ && m_.card_device(0) != m_.card_device(1) && active_state_ && !big_.rows && !cs_[1].big.rows &&
               (int64_t) hist_.size() + kMaxWindow <= backed_;
    }
    cudaStream_t batch_stream_stage0() const override { return split_ && card_ == 1 ? cs_[0].stream : stream_; }
    cudaStream_t batch_stream_stage1() const override {
        return split_ ? (card_ == m_.head_card() ? stream_ : cs_[(size_t) m_.head_card()].stream) : stream_;
    }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override {
        const core::OnDevice on(m_.device());
        struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
        release_prompt();
        if (!ensure_slot_active(err)) return false;
        if (r.pos > (int64_t) hist_.size()) {
            err = "position " + std::to_string(r.pos) + " does not follow the state's " + std::to_string(hist_.size());
            return false;
        }
        return ensure_positions(r.pos + r.n_tokens, err);
    }
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override {
        if (!active_state_ || big_.rows || cs_[1].big.rows) {
            err = "hy4flash: session not ready for split pipeline stage 0";
            return false;
        }
        if (r.pos > (int64_t) hist_.size()) {
            err = "position " + std::to_string(r.pos) + " does not follow the state's " + std::to_string(hist_.size());
            return false;
        }
        if (r.pos + r.n_tokens > backed_) {
            err = "hy4flash: position exceeds backed cache in stage 0";
            return false;
        }
        return true;
    }
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) override {
        for (const int32_t t : v.w.tokens)
            if (t < 0 || t >= g_.n_vocab) {
                err = "token " + std::to_string(t) + " is out of the vocabulary";
                return false;
            }
        return true;
    }
    bool batch_forward(const model::BatchView& v, std::string& err) override {
        const core::OnDevice on(m_.device());
        if (!use_wide(v.w.rows, err)) return false;
        bsegs_.clear();
        for (int i = 0; i < v.n; ++i) {
            Session* s = static_cast<Session*>(v.ss[i]);
            const model::DecodeRequest& r = v.reqs[i];
            const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
            bsegs_.push_back({s, sg.row0, sg.rows, r.pos, v.head[i]});
            s->hist_.resize((size_t) r.pos);   // a position before the end drops the rows after it
            s->hist_.insert(s->hist_.end(), r.tokens, r.tokens + r.n_tokens);
            s->place_rope(r.pos, r.n_tokens);   // [vision]
            ToCard hc(*s, s->m_.head_card());   // the drafter queues on the head card
            s->dfly_.begin_window(r.pos);   // DFLY HOOK
            s->dfly_.run(0);
        }
        struct Lossy {
            Session& s;
            ~Lossy() { s.lossy_ = nullptr; if (s.split_) s.cs_[1].lossy = nullptr; }
        } lossy{*this};
        lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
        if (split_)
            cs_[1].lossy = cs_[1].tier && cs_[1].tier->route_lossy() ? cs_[1].tier.get() : nullptr;
        graphs_ = use_graphs_;
        const bool ok = run_rows(v.w.tokens.data(), v.w.rows, v.reqs[0].pos, v.w.rows, err);
        graphs_ = false;
        // run_rows leaves the leader on the head card, where the head, logits and drafter live: every drafter's
        // last launch there must be queued while that card is current, on the batch's (head-card) stream.
        {
            ToCard hc(*this, m_.head_card());
            for (const Seg& sg : bsegs_) sg.s->dfly_.run(-1);   // DFLY HOOK
        }
        bsegs_.clear();
        return ok;
    }
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override {
        const core::OnDevice on(m_.card_device(0));
        set_card(0);
        if (!use_wide(v.w.rows, err)) return false;
        bsegs_.clear();
        for (int i = 0; i < v.n; ++i) {
            Session* s = static_cast<Session*>(v.ss[i]);
            const model::DecodeRequest& r = v.reqs[i];
            const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
            bsegs_.push_back({s, sg.row0, sg.rows, r.pos, v.head[i]});
            s->hist_.resize((size_t) r.pos);
            s->hist_.insert(s->hist_.end(), r.tokens, r.tokens + r.n_tokens);
            s->place_rope(r.pos, r.n_tokens);
        }
        lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
        graphs_ = use_graphs_;
        const bool ok = run_body_stage0(v.w.tokens.data(), v.w.rows, v.reqs[0].pos, err);
        lossy_ = nullptr;
        graphs_ = false;
        if (ok) {
            pipe_counted_ = true;
            for (int i = 0; i < v.n; ++i)
                static_cast<Session*>(v.ss[i])->turn_count(v.reqs[i].n_tokens);
        } else {
            pipe_counted_ = false;
            bsegs_.clear();
            cudaStreamSynchronize(stream_);
        }
        return ok;
    }
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override {
        const core::OnDevice on(m_.card_device(m_.head_card()));
        set_card(m_.head_card());
        for (int i = 0; i < v.n; ++i) {
            Session* s = static_cast<Session*>(v.ss[i]);
            const model::DecodeRequest& r = v.reqs[i];
            s->dfly_.begin_window(r.pos);   // DFLY HOOK (host state; tap copies run on head card)
            s->dfly_.run(0);
        }
        struct Lossy {
            Session& s;
            ~Lossy() { s.lossy_ = nullptr; }
        } lossy{*this};
        lossy_ = tier_ && tier_->route_lossy() ? tier_.get() : nullptr;
        graphs_ = use_graphs_;
        const bool ok = run_body_stage1(v.w.tokens.data(), v.w.rows, v.reqs[0].pos, v.w.rows, err);
        graphs_ = false;
        if (ok) {
            for (const Seg& sg : bsegs_) sg.s->dfly_.run(-1);   // DFLY HOOK on head card
        } else {
            cudaStreamSynchronize(stream_);
        }
        bsegs_.clear();
        return ok;
    }
    void batch_take(const model::BatchView& v, int i) override {
        const core::OnDevice on(m_.card_device(m_.head_card()));
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const Session* lead = static_cast<const Session*>(v.ss[0]);
        const int h = v.head[i];
        const size_t V = (size_t) g_.n_vocab;
        if (!lead->pipe_counted_) turn_count(r.n_tokens);
        last_rows_ = h;
        if (h == 0) return;
        // logits_ is the head card's product (cs_[head] in a split): queue the copies there, on the batch's stream,
        // and restore the card the engine is served from on exit.
        ToCard hc(*this, m_.head_card());
        // The leader's logits live in the head card's CardState; they are in tier_/logits_ only while that card is
        // active. Resolve the pointer the same way set_card would, without swapping the leader's run state here.
        const float* src = lead->bt_logits_ + (size_t) (sg.row0 + sg.rows - h) * V;   // the head card's rows the batch's head wrote
        // the leader's own rows first: its copy lands below every later segment's rows
        if (src != logits_) cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
        if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
    }
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        const core::OnDevice on(m_.card_device(m_.head_card()));
        ToCard hc(*this, m_.head_card());   // pick_ and the sampler's history live with the head card's logits
        if (!draw(v.reqs[i], 0, v.head[i], v.stream, err)) return nullptr;
        cudaMemcpyAsync(pick_h_, pick_, (size_t) v.head[i] * 4, cudaMemcpyDeviceToHost, v.stream);
        return pick_h_;
    }
    // run_rows leaves the leader on the head card, while a take/draw's ToCard restores the CUDA device to card 0.
    // End every batch (successful or early) with card_ and the current device back on card 0: the engine is served
    // from there and the next call on this session must not start with a stale card_/device pair.
    bool batch_end(std::optional<cudaError_t> synced) override {
        pipe_counted_ = false;
        bsegs_.clear();
        if (wide_bufs_) {   // back on the session's own window buffers, on each card
            wide_bufs_ = false;
            for (int c = 0; c < (split_ ? 2 : 1); ++c) {
                set_card(c);
                if (!big_.rows && sc_) use(sc_->dec);
            }
        }
        graphs_ = false;
        lossy_ = nullptr;
        if (split_) cs_[1].lossy = nullptr;
        set_card(0);
        if (cudaSetDevice(m_.card_device(0)) != cudaSuccess) return false;
        return synced == cudaSuccess;
    }

public:

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        const core::OnDevice on(m_.device());
        std::string err;
        struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
        if (!ensure_slot_active(err)) return {model::Status::Error, "hy4flash: " + err};
        lossy_ = nullptr;                       // prompts route as the model does: a decode window's lossy flags end with it
        if (split_) cs_[1].lossy = nullptr;     // ... on both cards, or card 1's layers would keep routing lossy
        dfly_.invalidate();   // DFLY HOOK
        if (!big_.rows) {   // a prompt starts
            turn_report();
            if (tier_) tier_->forget_use();
            if (split_ && cs_[1].tier) { set_card(1); tier_->forget_use(); set_card(0); }
        }
        if (!big_.rows) {   // a prompt starts: the caches take their positions before open_prompt sizes the chunk buffers
            const int64_t need = std::min<int64_t>(m_.context(), r.pos + std::max(r.total_tokens, r.n_tokens));
            if (need > backed_ && !ensure_positions(need, err))
                return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + err};
        }
        if (!open_prompt_both(std::max(r.total_tokens, r.n_tokens), err)) return {model::Status::Error, "hy4flash: " + err};
        if (tier_) { turn_h0_ = tier_->hits(); turn_l0_ = tier_->lookups(); }
        const int chunk = m_.diag_rows() > 0 ? std::min(rows_, m_.diag_rows()) : rows_;
        struct NextDrain {
            Session* s;
            ~NextDrain() {
                s->drain_next_engram();
                s->next_chunk_pos0_ = 0;
                s->next_chunk_R_ = 0;
                s->next_chunk_toks_ = nullptr;
            }
        } next_drain{this};
        struct LiveGuard {
            const std::function<void(int)>*& live;
            int& t0;
            int& n;
            ~LiveGuard() { live = nullptr; t0 = 0; n = 0; }
        } live_guard{prefill_live_, prefill_t0_, prefill_n_};
        prefill_live_ = r.live ? &r.live : nullptr;
        for (int t0 = 0; t0 < r.n_tokens; t0 += chunk) {
            if (r.stop && r.stop()) break;
            const int n = std::min(chunk, r.n_tokens - t0);
            prefill_t0_ = t0;
            prefill_n_ = n;
            if (t0 + chunk < r.n_tokens) {
                next_chunk_pos0_ = r.pos + t0 + chunk;
                next_chunk_R_ = std::min(chunk, r.n_tokens - (t0 + chunk));
                next_chunk_toks_ = r.tokens + t0 + chunk;
            } else {
                next_chunk_pos0_ = 0;
                next_chunk_R_ = 0;
                next_chunk_toks_ = nullptr;
            }
            if (!run_rows(r.tokens + t0, n, r.pos + t0, 0, err)) {
                if (split_) { cudaStreamSynchronize(cs_[0].stream); cudaStreamSynchronize(cs_[1].stream); }   // the prompt ends here: leave no part running
                return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + err};
            }
            core::progress_beat();
            if (r.progress) {
                // a split: hand_off already synced card 0's part, and card 1 runs one chunk behind by design - waiting
                // for it here would stop the pipeline, and this call only reports how far the read has got
                if (!split_) cudaStreamSynchronize(stream_);
                r.progress(t0 + n);
            }
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "hy4flash: the prompt failed"};
        if (!r.more) release_prompt();
        return {};
    }

    // ---- [vision] images (vision.hpp, vision_encoder.hpp) ------------------------------------------------------------------
    // The Engram of an image row: llama.cpp's hy-v4-flash treats an embedding position as a token that cannot be hashed, so its own
    // contribution is masked (valid 0) and, to the rows after it, it is a padded history entry. The history therefore holds -1 for
    // an image row, which engram_ids reads as "no n-gram" on both counts.
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override {
        const core::OnDevice on(m_.device());
        ImageEncoder& enc = m_.encoder();
        if (!enc.staged()) return {model::Status::NotImplemented, "hy4flash: started without --vision"};
        vision::Image img;
        ImagePlan plan;
        std::string err;
        if (!vision::decode_image(data, bytes, img, err) || !plan_image(img.w, img.h, plan, err)) return {model::Status::Error, "hy4flash: " + err};
        // the encoder's region goes where a short prompt's buffers go (open_prompt): in what the tier left free, then in the
        // slots beside the base arena, then in the fewest base slots that make room for it (a bounded lend), and only then in
        // the room of every slot the tier lends; images_done gives them back with their experts
        for (int step = 0; enc.needs_region(plan); ++step) {
            if (enc.reserve(plan, err)) break;
            if (!tier_ || step == 2) return {model::Status::Error, "hy4flash: " + err};
            cudaStreamSynchronize(stream_);
            if (step == 0) tier_->shrink();
            else {
                if (!tier_->partial_lend() || !tier_->lend(enc.region_bytes(plan))) tier_->lend_all();
                vis_lent_ = true;
            }
            vis_shrunk_ = true;
        }
        if (!enc.encode(img, plan, rows, n_rows, grid, err)) return {model::Status::Error, "hy4flash: " + err};
        if (n_rows <= 0 || rows.size() != (size_t) n_rows * (size_t) g_.n_embd)
            return {model::Status::Error, "hy4flash: the projector's rows are not the model's width"};
        return {};
    }
    void images_done() override {
        const core::OnDevice on(m_.device());
        m_.encoder().release();
        if (!vis_shrunk_) return;
        std::string e;
        if (vis_lent_ && !tier_->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt hy4flash", "the expert tier stays small: %s", e.c_str());
        tier_->grow();
        vis_lent_ = vis_shrunk_ = false;
    }
    // The rows of a picture block (newline rows included) at positions pos..: chunks of the row pass with the rows as the embeddings.
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override {
        const core::OnDevice on(m_.device());
        if (pos < 0 || n_rows <= 0 || rows == nullptr || grid.nx <= 0 || grid.ny <= 0 || (int64_t) grid.nx * grid.ny != n_rows)
            return {model::Status::Error, "hy4flash: an image block needs its grid"};
        struct EndCall { Session& s; ~EndCall() { s.set_card(0); } } end_call{*this};   // the engine is served from card 0
        lossy_ = nullptr;                       // a row pass routes as the model does, like a prompt
        if (split_) cs_[1].lossy = nullptr;
        dfly_.invalidate();   // DFLY HOOK
        sync_rope(pos);
        img_start_ = rope_.next();
        img_nx_ = grid.nx;
        std::string err;
        if (!ensure_slot_active(err)) return {model::Status::Error, "hy4flash: " + err};
        if (!open_prompt_both(n_rows, err)) return {model::Status::Error, "hy4flash: " + err};
        const std::vector<int32_t> dead((size_t) rows_, -1);
        for (int at = 0; at < n_rows; at += rows_) {
            const int n = std::min(rows_, n_rows - at);
            emb_rows_ = rows + (size_t) at * (size_t) g_.n_embd;
            img_j_ = at;
            const bool ok = run_rows(dead.data(), n, pos + at, 0, err);
            emb_rows_ = nullptr;
            core::progress_beat();
            if (!ok && grow_failed_) return {model::Status::Refused, "hy4flash: " + err};
            if (!ok) return {model::Status::Error, "hy4flash: " + err};
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "hy4flash: the image rows failed"};
        return {};
    }

    model::Result prepare() override {
        const core::OnDevice on(m_.device());
        std::string e;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            set_card(c);
            if (!ensure_tier(e)) { set_card(0); return {model::Status::Error, "hy4flash: " + e}; }
        }
        set_card(0);
        // what a slot's drafter takes, for the pool's count: one made and given back
        if (m_.dfly() && m_.drafter_bytes() == 0) {
            ToCard hc(*this, m_.head_card());
            size_t free0 = 0, free1 = 0, total = 0;
            cudaDeviceSynchronize();
            basalt::core::gpu_mem_info(&free0, &total);
            if (!drafter_init(e)) { set_card(0); return {model::Status::Error, "hy4flash: " + e}; }
            cudaDeviceSynchronize();
            basalt::core::gpu_mem_info(&free1, &total);
            m_.drafter_bytes() = free0 > free1 ? free0 - free1 : 0;
            dfly_.release();
            basalt::log::info("basalt hy4flash", "a slot's drafter takes %.0f MiB, its rings %.0f MiB", (double) m_.drafter_bytes() / 1048576.0,
                              (double) running_bytes() / 1048576.0);
        }
        set_card(0);
        return {};
    }
    bool drafter_init(std::string& e) {
        if (!dfly_.init(m_.dfly(), (int) (g_.idx_top_k + g_.idx_pool), m_.context(),
                        [this](int32_t t, float* o) { return m_.embedding_row(t, o); }, m_.diag_dump(), fp8(), e))
            return false;
        dfly_.on_row([this](int j, int32_t tok) { early_draft_row(j, tok); });
        return true;
    }

    // ---- the slot (continuous.md): its pooled memory backs with its first position and goes back with its last; the
    // drafter's own buffers are made as it starts and given back with it (counted in the head card's pool meanwhile)
    bool ensure_slot_active(std::string& err) {
        if (active_state_) return true;
        if (!ensure_positions(std::max<int64_t>(backed_, 1), err)) return false;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            ToCard tc(*this, c);
            if (!ensure_tier(err)) return false;
        }
        if (m_.dfly()) {
            ToCard hc(*this, m_.head_card());   // the drafter runs where the head and the logits do, on its card
            bool lent = false;
            for (int attempt = 0;; ++attempt) {
                std::string e;
                if (drafter_init(e)) break;
                dfly_.release();
                if (!tier_ || attempt == 2) {
                    if (lent && tier_) { std::string r; tier_->reclaim(r); }
                    err = e.empty() ? "out of device memory for the drafter" : e;
                    return false;
                }
                core::window_sync::host_sync(stream_);   // inside a decode window the wait is the window's gpu_wait; elsewhere (prefill, restore, init) it is side time
                if (attempt == 0) tier_->shrink();
                else { tier_->lend_all(); lent = true; }
            }
            if (lent && tier_) {
                std::string r;
                if (!tier_->reclaim(r)) basalt::log::warn("basalt hy4flash", "a slot's drafter took expert slots: %s", r.c_str());
            }
        }
        active_state_ = true;
        return true;
    }
    // The slot's conversation left the card: its drafter and the graphs of its own windows go (they read its caches).
    void release_slot_state() {
        drop_solo_graphs();
        if (m_.dfly()) {
            ToCard hc(*this, m_.head_card());
            if (stream_) cudaStreamSynchronize(stream_);
            dfly_.release();
        }
        active_state_ = false;
    }
    void drop_solo_graphs() {
        if (gx_.empty()) return;
        struct EndCall { Session& s; int was; ~EndCall() { s.set_card(was); } } end_call{*this, card_};
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            set_card(c);
            if (stream_) cudaStreamSynchronize(stream_);
            // a graph belongs to the context of the card whose layer it replays: destroy each on its own card
            for (size_t i = 0; i < gx_.size(); ++i)
                if (gx_[i] && (!split_ || m_.card_of((int) ((i % ((size_t) g_.n_layers * 3)) / 3)) == c)) {
                    cudaGraphExecDestroy(gx_[i]);
                    gx_[i] = nullptr;
                }
        }
        gx_.clear();
        std::vector<void*>& owners = m_.solo_graph_owners();
        owners.erase(std::remove(owners.begin(), owners.end(), (void*) this), owners.end());
    }
    // This session's own windows replay graphs: it joins the few sessions that keep theirs, and the oldest of a full set
    // gives its graphs back.
    static constexpr size_t kSoloGraphOwners = 2;
    void own_solo_graphs() {
        std::vector<void*>& owners = m_.solo_graph_owners();
        const auto it = std::find(owners.begin(), owners.end(), (void*) this);
        if (it != owners.end()) {
            owners.erase(it);
            owners.push_back(this);
            return;
        }
        while (owners.size() >= kSoloGraphOwners) static_cast<Session*>(owners.front())->drop_solo_graphs();
        owners.push_back(this);
    }

    // ---- the KV pool (model/adapter.hpp): each card's latent caches, pooled keys and slot state back from that card's pool
    model::Result kv_back(int64_t positions) override {
        const core::OnDevice on(m_.device());
        if (positions > m_.context()) return {model::Status::Refused, "hy4flash: positions past the context"};
        std::string e;
        if (!ensure_positions(positions, e)) return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + e};
        if (positions > 0 && !ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
        return {};
    }
    void kv_trim(int64_t positions) override {
        const core::OnDevice on(m_.device());
        if (positions >= backed_) return;
        if (positions <= 0) release_slot_state();
        cudaStreamSynchronize(stream_);
        if (split_) cudaStreamSynchronize(cs_[1].stream);   // both cards' caches hold rows up to backed_
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            ToCard tc(*this, c);
            pk_[(size_t) c].trim(std::max<int64_t>(positions, 0), m_.kv_pool(c));
        }
        backed_ = std::max<int64_t>(positions, 0);
    }
    std::string kv_pool_line() const override {
        char line[200];
        const core::KvPool& p = m_.kv_pool(0).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                      (double) p.budget() / 1048576.0, (double) kv_bytes() / 1048576.0);
        return line;
    }
    // Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
    uint64_t kv_room_wanted(int64_t) override {
        const core::OnDevice on(m_.device());
        uint64_t want = 0;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            core::ExpertTier* t = tier_of(c);
            if (!t) continue;
            int was = 0;
            cudaGetDevice(&was);
            cudaSetDevice(m_.card_device(c));
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
            cudaSetDevice(was);
        }
        return want;
    }
    // Caches gave room back (idle conversations left VRAM): the tiers' closed slots open again.
    void kv_room_take() override {
        const core::OnDevice on(m_.device());
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            core::ExpertTier* t = tier_of(c);
            if (!t || t->closed_wanted(0) == 0) continue;
            ToCard tc(*this, c);
            cudaDeviceSynchronize();
            std::string e;
            if (!t->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt hy4flash", "the expert tier stays small: %s", e.c_str());
            t->grow();
        }
    }
    // device bytes a sparse layer's pooled keys take a position (a key of idx_dim fp16 values per idx_pool positions)
    uint64_t pool_cell() const { return (uint64_t) g_.idx_dim * 2 / (uint64_t) g_.idx_pool; }
    // the bytes of a sparse layer's pooled keys that `positions` positions back (the last, partial group's key past them is
    // never read: a group's key is written once its last position is)
    size_t pool_backed_bytes(int64_t positions) const { return (size_t) positions * (size_t) pool_cell(); }
    // store_card/load_card swap the active tier into cs_[card_]: the tier of the active card lives in tier_, the other
    // card's in cs_[other].tier. Never read cs_[card_].tier - it is empty while that card is current.
    core::ExpertTier* tier_of(int c) const {
        return (!split_ || c == card_) ? tier_.get() : cs_[(size_t) c].tier.get();
    }

    ExpertCounts expert_counts() const override {
        ExpertCounts n;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            const core::ExpertTier* t = tier_of(c);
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
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            const core::ExpertTier* t = tier_of(c);
            if (!t) continue;
            for (const core::ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
        }
        return out;
    }
    // the conversation's memory as its pools back it now
    int64_t kv_bytes() const override {
        uint64_t n = 0;
        for (const core::PooledKv& p : pk_) n += p.backing();
        return (int64_t) n;
    }

    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        bool any = false;
        total = 0;
        homes.clear();
        routed.clear();
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            core::ExpertTier* t = tier_of(c);
            if (!t) continue;
            int64_t c_total = 0;
            std::vector<uint8_t> c_homes;
            std::vector<uint32_t> c_routed;
            t->expert_map(c_total, c_homes, c_routed);
            total += c_total;
            homes.insert(homes.end(), c_homes.begin(), c_homes.end());
            routed.insert(routed.end(), c_routed.begin(), c_routed.end());
            any = true;
        }
        return any;
    }

    std::string info_words() const override {
        const std::string kv = m_.cache_fp8() ? "kv=fp8" : "kv=fp16";   // what a community row records
        int64_t slots = 0, primary = 0, ram_mib = 0;
        program::ExpertSpill spill{};
        bool any = false;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            const core::ExpertTier* t = tier_of(c);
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
                   : kv + " " + program::spill_words({});   // no tier: every expert is on the card, none read from the file
    }

    // SLEEP / WAKE: the tiers' card slots go back to each card (every expert keeps its RAM copy and its slot is remembered), and
    // return at the wake. The latent caches, the rings and the drafter's rows are conversation state and stay.
    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        const core::OnDevice on(m_.device());
        std::string e;
        const int nc = split_ ? 2 : 1;
        for (int c = 0; c < nc; ++c)
            if (!tier_of(c)) return {model::Status::Error, "hy4flash: the expert tier is not open"};
        expert_slots = 0;
        for (int c = 0; c < nc; ++c) {
            ToCard tc(*this, c);
            cudaStreamSynchronize(stream_);
            if (low) {
                tier_->lend_all();
            } else {
                if (!tier_->reclaim(e, /*restore=*/true)) return {model::Status::Error, "hy4flash: " + e};
                tier_->grow();
            }
            expert_slots += tier_->gpu_slots();
        }
        return {};
    }

    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        const core::OnDevice on(m_.device());
        std::string e;
        const int nc = split_ ? 2 : 1;
        for (int c = 0; c < nc; ++c)
            if (!tier_of(c)) return {model::Status::Error, "hy4flash: the expert tier is not open"};
        expert_slots = 0;
        for (int c = 0; c < nc; ++c) {
            ToCard tc(*this, c);
            cudaStreamSynchronize(stream_);
            if (!tier_->replan(mib, e)) return {model::Status::Error, "hy4flash: " + e};
            expert_slots += tier_->gpu_slots();
        }
        return {};
    }

    // ---- conversations: the latent rows and pooled keys by position (save_cells / restore_cells), the rings by checkpoint
    // (running_state). A ring holds the last swa_ring() (window layers) or kRawRing (indexer rows) positions, so a checkpoint
    // at `pos` is intact while the session has not run more than kMaxRows rows past it.

    int cell_format() const { return fp8() ? 1 : f32() ? 2 : 3; }   // 3: fp16 rows
    size_t ring_bytes() const { return (size_t) swa_ring() * kRowWidth * elem(); }
    size_t raw_bytes() const { return (size_t) kRawRing * g_.idx_dim * 4; }

    size_t running_bytes() const override {
        size_t n = 0;
        for (int l = 0; l < g_.n_layers; ++l) n += g_.swa[(size_t) l] ? ring_bytes() : 2 * raw_bytes();
        return n;
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override {
        const core::OnDevice on(m_.device());
        if (pos < 0) return {model::Status::Error, "hy4flash: negative checkpoint position"};
        if (save && !active_state_) return {model::Status::Error, "hy4flash: dormant slot has no running state"};
        if (!save) {
            std::string e;
            if (!ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
        }
        if (save && (int64_t) hist_.size() - pos > kSwaStep)
            return {model::Status::Error, "hy4flash: the rings have moved on more than " + std::to_string(kSwaStep) + " positions past the checkpoint"};
        if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "hy4flash: a checkpoint past the session's position"};
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {   // card 0's pieces, card 1's as the peer's
            ToCard lc(*this, c);
            std::vector<core::DeviceRegion>& to = c == 0 ? st.regions : st.peer_regions;
            for (int l = 0; l < g_.n_layers; ++l) {
                if (m_.card_of(l) != c) continue;
                if (g_.swa[(size_t) l]) {
                    to.push_back({cache_[(size_t) l], ring_bytes()});
                } else {
                    to.push_back({ival_[(size_t) l], raw_bytes()});
                    to.push_back({igate_[(size_t) l], raw_bytes()});
                }
            }
        }
        set_card(0);
        st.stream = stream_;
        if (split_) { st.peer_stream = cs_[1].stream; st.peer_device = m_.card_device(1); }
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t*) override {
        if (pos < 0) return {model::Status::Error, "hy4flash: negative restored position"};
        if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
        rope_.rewind(pos);
        rope_on_ = rope_.has_image();
        rope_uploaded_ = rope_on_ ? std::min(rope_uploaded_, pos) : 0;
        dfly_.invalidate();   // DFLY HOOK
        return {};
    }

    size_t cells_bytes(int64_t positions) const override {
        int sparse = 0;
        for (int l = 0; l < g_.n_layers; ++l) sparse += !g_.swa[(size_t) l];
        return ctxp::cache_bytes(positions, sparse, fp8()) * (f32() ? 2 : 1);
    }

    int64_t disk_row_cells() const override { return g_.idx_pool; }

    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        const core::OnDevice on(m_.device());
        if (positions < 0 || positions > backed_) return {model::Status::Error, "hy4flash: positions that were never run"};
        cudaStreamSynchronize(stream_);
        if (split_) cudaStreamSynchronize(cs_[1].stream);
        kv.clear();
        const size_t rb = (size_t) sparse_row_bytes(), pools = (size_t) (positions / g_.idx_pool + 1), pb = (size_t) g_.idx_dim * 2;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.swa[(size_t) l]) continue;
            ToCard lc(*this, m_.card_of(l));   // a cache's bytes are read on the card they live on
            core::ConversationKv k;
            k.format = cell_format();
            k.page_size = 1;
            k.cells = positions;
            k.pooled_rows = (int64_t) pools;
            k.idx_dim = g_.idx_dim;
            k.k.resize_for_overwrite((size_t) positions * rb);
            k.pooled.resize_for_overwrite(pools * pb);
            // the pooled keys as far as the positions back them (the partial group's key past them is never read: zeros)
            const size_t pooled_backed = std::min(k.pooled.size(), pool_backed_bytes(backed_));
            const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to, size_t bytes) {
                return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                    if (at >= bytes) { std::memset(p, 0, n); return true; }
                    const size_t c = std::min(n, bytes - at);
                    if (c < n) std::memset(p + c, 0, n - c);
                    return basalt::core::device_copy(p, dev + at, c, cudaMemcpyDeviceToHost) == cudaSuccess;
                });
            };
            if (!down(cache_[(size_t) l], k.k, k.k.size()) || !down((const uint8_t*) ipool_[(size_t) l], k.pooled, pooled_backed))
                return {model::Status::Error, "hy4flash: reading a cache back failed"};
            kv.push_back(std::move(k));
        }
        return {};
    }

    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        const core::OnDevice on(m_.device());
        if (positions < 0 || positions > m_.context()) return {model::Status::Error, "hy4flash: positions past the context"};
        std::string e;
        if (!ensure_slot_active(e)) return {model::Status::Error, "hy4flash: " + e};
        if (!ensure_positions(positions, e)) return {grow_failed_ ? model::Status::Refused : model::Status::Error, "hy4flash: " + e};
        cudaStreamSynchronize(stream_);
        if (split_) cudaStreamSynchronize(cs_[1].stream);   // both cards' caches take the restored rows
        const int64_t pools = positions / g_.idx_pool + 1;
        const size_t k_bytes = (size_t) positions * (size_t) sparse_row_bytes();
        const size_t p_bytes = (size_t) pools * (size_t) g_.idx_dim * 2;
        size_t i = 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (g_.swa[(size_t) l]) continue;
            ToCard lc(*this, m_.card_of(l));   // a cache's bytes are written on the card they live on
            if (i >= kv.size() || kv[i].format != cell_format() || kv[i].page_size != 1 || kv[i].cells != positions ||
                kv[i].pooled_rows != pools || kv[i].idx_dim != g_.idx_dim ||
                kv[i].k.size() < k_bytes || kv[i].pooled.size() < p_bytes)
                return {model::Status::Error, "hy4flash: a parked conversation has other caches"};
            const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from, size_t bytes) {
                return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) { return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
            };
            if (!up(cache_[(size_t) l], kv[i].k, k_bytes) ||
                !up((uint8_t*) ipool_[(size_t) l], kv[i].pooled, std::min(p_bytes, pool_backed_bytes(backed_))))
                return {model::Status::Error, "hy4flash: writing a cache back failed"};
            ++i;
        }
        rope_.clear();
        rope_on_ = false;
        rope_uploaded_ = 0;
        dfly_.invalidate();   // DFLY HOOK
        return {};
    }

    // the tokens below `n` come back with a restored conversation: the Engram's history
    model::Result set_history(const int32_t* tokens, int64_t n) override {
        if (n < 0 || (n > 0 && tokens == nullptr)) return {model::Status::Error, "hy4flash: invalid history"};
        hist_.assign(tokens, tokens + n);
        return {};
    }

    model::Result set_logit_bias(const float* bias) override {
        const core::OnDevice on(m_.device());
        ToCard head(*this, m_.head_card());   // the bias stands in the sampler's logits, on the head card
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, "hy4flash: " + e};
        return {};
    }

    // a draw of one row again, with optional allow mask and/or bias override
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override {
        const core::OnDevice on(m_.device());
        std::string e;
        if (row < 0 || row >= last_rows_) return {model::Status::Error, "hy4flash: the row is not in the last window"};
        ToCard head(*this, m_.head_card());
        if (allow_mask && !device_mask(d_mask_, allow_mask, e)) return {model::Status::Error, "hy4flash: " + e};
        if (bias && !device_bias(d_resample_bias_, bias, e)) return {model::Status::Error, "hy4flash: " + e};
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
        sp.allow_mask = allow_mask ? d_mask_ : nullptr;
        sp.counter += (uint64_t) row;
        if (!sp.greedy && sp.temperature > 0.f &&
            bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
            !bk::sampler_wide_reserve(g_.n_vocab, stream_))
            return {model::Status::Error, "hy4flash: out of device memory for the sampler"};
        bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, (int) g_.n_vocab, history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr,
                          history_len_, sp, pick_ + 24, stream_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, pick_ + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "hy4flash: the masked draw failed"};
        token = t;
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        const core::OnDevice on(m_.device());
        if (row < 0 || row >= last_rows_) return {model::Status::Error, "hy4flash: the session keeps the last window's logits only"};
        ToCard head(*this, m_.head_card());
        basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost);
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        const core::OnDevice on(m_.device());
        if (row0 < 0 || n < 1 || row0 + n > last_rows_) return {model::Status::Error, "hy4flash: the session keeps the last window's logits only"};
        ToCard head(*this, m_.head_card());
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, (int) g_.n_vocab);
        int32_t* d_pick = pick_ + 16;
        cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, (int) g_.n_vocab, d_pick, top, d_out, lp_, stream_);
        cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
        return cudaStreamSynchronize(stream_) == cudaSuccess ? model::Result{} : model::Result{model::Status::Error, "hy4flash: logprobs failed"};
    }

private:
    void* alloc(size_t bytes, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        alloc_to_->push_back(p);
        return p;
    }

    // a window layer's ring: its window and the rows a prompt step writes before they attend (kSwaStep: a slot's ring is its
    // largest piece of memory, and a decode window's rows or a batch segment's are fewer)
    int swa_ring() const { return g_.window + kSwaStep; }
    int max_cells(int l) const { return g_.swa[(size_t) l] ? g_.window : cells_stride_; }   // a row's cells in layer l
    bool fp8() const { return m_.cache_fp8(); }
    bool f32() const { return m_.cache_f32(); }
    int elem() const { return f32() ? 4 : 2; }
    int sparse_row_bytes() const { return fp8() ? kFp8RowBytes : kRowWidth * elem(); }

    // A prompt chunk's small inputs from the host: staged in mapped memory and copied by a kernel, so they do not wait on a copy
    // engine behind the expert ring's copies (one piece queued there holds every later copy). A window copies as before.
    void put_i32(int32_t* dst, const int32_t* src, size_t n) {
        if (n == 0) return;
        if (rows_ <= kMaxWindow || !big_bufs_) {
            cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyHostToDevice, stream_);
            return;
        }
        size_t off = 0;
        while (off < n) {
            const size_t take = std::min(kStageInts, n - off);
            if (sc_->stage_at + take > kStageInts) {   // full: wait until the kernels queued so far have read their rows
                cudaStreamSynchronize(stream_);
                sc_->stage_at = 0;
            }
            std::memcpy(stage_h_ + sc_->stage_at, src + off, take * 4);
            bk::copy_i32x3_from_mapped(dst + off, stage_d_ + sc_->stage_at, (int64_t) take, nullptr, nullptr, 0, nullptr, nullptr, 0, stream_);
            sc_->stage_at += (take + 3) & ~(size_t) 3;
            off += take;
        }
    }
    // n floats from mapped pinned host memory the caller keeps until the stream has read it
    void put_f32(float* dst, const float* host_src, const float* dev_src, int64_t n) {
        if (n <= 0) return;
        if (rows_ <= kMaxWindow || !big_bufs_) {
            cudaMemcpyAsync(dst, host_src, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
            return;
        }
        if (n % 4 || (uintptr_t) dev_src % 16 || (uintptr_t) dst % 16)
            bk::copy_i32x3_from_mapped((int32_t*) dst, (const int32_t*) dev_src, n, nullptr, nullptr, 0, nullptr, nullptr, 0, stream_);
        else
            bk::copy_from_mapped(dst, dev_src, n, stream_);
    }

    void q8_sc_reset() {
        q8_sc_n_ = 0;
        q8_sc_at_ = 0;
    }
    bool q8_ok(const DevTensor* w, int n_in, int n_out, int R) const {
        return w && w->q8_planes && mmq_xq_ && q8_sc_t_ && R > kMaxWindow &&
               (n_in % 64) == 0 && (n_out % 2) == 0 &&
               basalt::prefill::q8::scale_plane_bytes(n_out, n_in) <= q8_sc_cap_;
    }
    int q8_max_rows(int n_in) const {
        const size_t per_row = (size_t) n_in + (size_t) (n_in >> 5) * sizeof(float);
        const size_t overhead = 16u + (size_t) (n_in >> 5) * 128u * sizeof(float);
        if (per_row == 0 || q8_act_bytes_ <= overhead) return arows_;
        int64_t r = ((int64_t) ((q8_act_bytes_ - overhead) / per_row) / 128) * 128;
        r = std::max<int64_t>(r, arows_);
        while (r > arows_ && basalt::prefill::q8::act_bytes(r, n_in) > q8_act_bytes_) r -= 128;
        return (int) std::min<int64_t>(r, rows_);
    }
    uint16_t* q8_sc_get(const DevTensor* w, int n_in, int n_out) {
        for (int i = 0; i < q8_sc_n_; ++i)
            if (q8_sc_cache_[i].w == w) return q8_sc_cache_[i].sc_t;
        const size_t need = (basalt::prefill::q8::scale_plane_bytes(n_out, n_in) + 255u) & ~size_t(255);
        if (q8_sc_n_ == kQ8ScCache || q8_sc_at_ + need > q8_sc_cap_) q8_sc_reset();
        uint16_t* dst = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(q8_sc_t_) + q8_sc_at_);
        const uint16_t* row_sc = w->q8_planes_scales
            ? w->q8_planes_scales
            : reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(w->ptr) + (size_t) n_out * (size_t) n_in);
        basalt::prefill::q8::transpose_scales(row_sc, n_out, n_in, dst, stream_);
        q8_sc_at_ += need;
        q8_sc_cache_[q8_sc_n_++] = {w, dst};
        return dst;
    }
    void q8p_mmvq(const DevTensor* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols) {
        if (w->q8_planes_total > 0) {
            bk::Q80Segments seg{};
            seg.n = 1;
            seg.row0[0] = w->q8_planes_row0;
            seg.n_out[0] = n_out;
            seg.x[0] = x_q8_1;
            seg.y[0] = y;
            bk::native_q8_planes_mmvq_segments(w->q8_planes_base, w->q8_planes_total, seg, n_in, ncols, stream_);
        } else {
            bk::native_q8_planes_mmvq(w->ptr, x_q8_1, y, n_in, n_out, ncols, stream_);
        }
    }
    static bool q8p_pair(const DevTensor* a, const DevTensor* b) {
        return a && b && a->q8_planes && b->q8_planes && a->q8_planes_base && a->q8_planes_base == b->q8_planes_base;
    }
    void q8p_mmvq_pair(const DevTensor* a, const DevTensor* b, const void* x_q8_1,
                       float* ya, int na, float* yb, int nb, int n_in, int ncols) {
        bk::Q80Segments seg{};
        seg.n = 2;
        seg.row0[0] = a->q8_planes_row0; seg.n_out[0] = na; seg.x[0] = x_q8_1; seg.y[0] = ya;
        seg.row0[1] = b->q8_planes_row0; seg.n_out[1] = nb; seg.x[1] = x_q8_1; seg.y[1] = yb;
        bk::native_q8_planes_mmvq_segments(a->q8_planes_base, a->q8_planes_total, seg, n_in, ncols, stream_);
    }

    // y[r] = W x[r] for R rows, 8 at a time: a row's product does not depend on the rows beside it
    void gemm(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int R) {
        namespace mmq = basalt::prefill::mmq;
        namespace q8 = basalt::prefill::q8;
        if (!win(R) && q8_ok(w, n_in, n_out, R)) {
            const int max_r = q8_max_rows(n_in);
            uint16_t* sc_t = q8_sc_get(w, n_in, n_out);
            for (int r0 = 0; r0 < R; r0 += max_r) {
                const int nb = std::min(max_r, R - r0);
                q8::quantize(x + (size_t) r0 * n_in, nb, n_in, n_in, mmq_xq_, stream_);
                q8::gemm(static_cast<const int8_t*>(w->ptr), sc_t, n_out, n_in, mmq_xq_, nb,
                         y + (size_t) r0 * n_out, n_out, q8::Epilogue::Store, stream_);
            }
            return;
        }
        if (!win(R) && !w->q8_planes && mmq::built() && mmq::fits(w->type, n_out)) {   // a chunk: the tensor-core MMQ product, arows_ rows a time
            if (loaded_.insert({(int) w->type + 100 * card_, n_out}).second) mmq::load(w->type, n_out);
            for (int r0 = 0; r0 < R; r0 += arows_) {
                const int nb = std::min(arows_, R - r0);
                mmq::quantize(x + (size_t) r0 * n_in, nullptr, mmq_xq_, w->type, n_in, n_in, nb, stream_);
                mmq::Product p;
                p.w = w->ptr;
                p.type = w->type;
                p.w_rows = n_out;
                p.w_cols = n_in;
                p.expert_bytes = mmq::matrix_bytes(w->type, n_out, n_in);
                p.n = 1;
                p.xq = mmq_xq_;
                p.bounds = bounds_tab_ + 2 * nb;
                p.ids = mmq_ident_;
                p.total_rows = nb;
                p.max_rows = nb;
                p.dst = y + (size_t) r0 * n_out;
                p.ld_dst = n_out;
                mmq_->run(p, stream_);
            }
            return;
        }
        for (int c0 = 0; c0 < R; c0 += kMaxWindow) {
            const int nc = std::min(kMaxWindow, R - c0);
            bk::native_quantize_q8_1(x + (size_t) c0 * n_in, q8_, n_in, nc, stream_);
            if (w->q8_planes) q8p_mmvq(w, q8_, y + (size_t) c0 * n_out, n_in, n_out, nc);
            else bk::native_mmvq(w->type, w->ptr, q8_, y + (size_t) c0 * n_out, n_in, n_out, nc, stream_);
        }
    }
    // The per-head products of the absorbed attention (k_b: 192 -> 512, v_b: 512 -> 256 per head): a chunk takes MMQ, a head at a time
    // over the rows of the step; a window keeps the kernel that rounds like the other single-row products.
    void heads_product(const DevTensor* w, const float* x, int x_head_stride, int x_tok_stride, int H, int rows, int k, int R, float* y) {
        namespace mmq = basalt::prefill::mmq;
        if (!win(R) && R <= arows_ && mmq::built() && mmq::fits(w->type, rows)) {
            if (loaded_.insert({(int) w->type + 100 * card_, rows}).second) mmq::load(w->type, rows);
            // every head is an "expert" of the product with the R rows of the step: one quantisation and one launch for all heads
            head_major_ids(heads_ids_, heads_bounds_, H, R, stream_);
            const size_t mat = mmq::matrix_bytes(w->type, rows, k);
            mmq::quantize(x, heads_ids_, mmq_xq_, w->type, k, x_head_stride, (int64_t) H * R, stream_);
            mmq::Product p;
            p.w = (const uint8_t*) w->ptr;
            p.type = w->type;
            p.w_rows = rows;
            p.w_cols = k;
            p.expert_bytes = mat;
            p.n = H;
            p.xq = mmq_xq_;
            p.bounds = heads_bounds_;
            p.ids = heads_ids_;
            p.total_rows = (int64_t) H * R;
            p.max_rows = R;
            p.dst = y;
            p.ld_dst = rows;
            mmq_->run(p, stream_);
            return;
        }
        q8_0_heads_gemv(w->ptr, x, x_head_stride, x_tok_stride, H, rows, k, R, y, stream_);
    }
    // Single pre-quantized MMQ product of `nb` rows (nb <= arows_) against weight `w`.
    void gemm_mmq_q8(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int nb) {
        namespace mmq = basalt::prefill::mmq;
        mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = n_out;
        p.w_cols = n_in;
        p.expert_bytes = mmq::matrix_bytes(w->type, n_out, n_in);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds_tab_ + 2 * nb;
        p.ids = mmq_ident_;
        p.total_rows = nb;
        p.max_rows = nb;
        p.dst = y;
        p.ld_dst = n_out;
        mmq_->run(p, stream_);
    }
    // A window's normed input xn_ quantized once for the products that read it (gemm quantizes per call): the same kernels and
    // bits, fewer launches. A chunk step (R <= arows_) caches the MMQ q8_1 activations in xq_xn_ across projections of the same
    // weight type (q_a, kv_a_mqa, indexer.attn_k, attn_gate; dense ffn_gate/up).
    void quant_n(int R) {
        xq_n_type_ = -1;
        xq_n_q8p_ = false;
        if (win(R)) bk::native_quantize_q8_1(xn_, xq_n_, g_.n_embd, R, stream_);
    }
    void gemm_n(const DevTensor* w, float* y, int n_out, int R) {
        namespace mmq = basalt::prefill::mmq;
        namespace q8 = basalt::prefill::q8;
        if (!win(R)) {
            if (R <= arows_ && xq_xn_ && q8_ok(w, g_.n_embd, n_out, R)) {
                if (!xq_n_q8p_) {
                    q8::quantize(xn_, R, g_.n_embd, g_.n_embd, xq_xn_, stream_);
                    xq_n_q8p_ = true;
                    xq_n_type_ = -1;
                }
                q8::gemm(static_cast<const int8_t*>(w->ptr), q8_sc_get(w, g_.n_embd, n_out),
                         n_out, g_.n_embd, xq_xn_, R, y, n_out, q8::Epilogue::Store, stream_);
                return;
            }
            if (R <= arows_ && xq_xn_ && !w->q8_planes && mmq::built() && mmq::fits(w->type, n_out)) {
                if (loaded_.insert({(int) w->type + 100 * card_, n_out}).second) mmq::load(w->type, n_out);
                if (xq_n_type_ != w->type) {
                    mmq::quantize(xn_, nullptr, xq_xn_, w->type, g_.n_embd, g_.n_embd, R, stream_);
                    xq_n_type_ = w->type;
                    xq_n_q8p_ = false;
                }
                gemm_mmq_q8(w, xq_xn_, y, g_.n_embd, n_out, R);
                return;
            }
            return gemm(w, xn_, y, g_.n_embd, n_out, R);
        }
        if (w->q8_planes) q8p_mmvq(w, xq_n_, y, g_.n_embd, n_out, R);
        else bk::native_mmvq(w->type, w->ptr, xq_n_, y, g_.n_embd, n_out, R, stream_);   // a batch window's in tiles of 8 columns
    }
    // A decode row's products (a session's window, or a batch window of any rows) take the single-row kernels' arithmetic; a
    // prompt chunk of more rows takes MMQ. The class, not the count, picks it: a row's bits are the same in any window.
    bool win(int R) const { return R <= kMaxWindow || !bsegs_.empty(); }
    // q8x_mmvq over R rows of the quantized xn_, 8 columns a launch (a column's dots are its own)
    void q8x_rows(const Q8xMat* mats, int n, int n_in, int R) {
        if (R <= kMaxWindow) {
            q8x_mmvq(mats, n, n_in, R, stream_);
            return;
        }
        const size_t xrow = bk::native_q8_1_bytes(n_in, 1);
        for (int c0 = 0; c0 < R; c0 += kMaxWindow) {
            Q8xMat m[kQ8xMats];
            for (int i = 0; i < n; ++i) {
                m[i] = mats[i];
                m[i].x = (const uint8_t*) mats[i].x + (size_t) c0 * xrow;
                m[i].y = mats[i].y + (size_t) c0 * mats[i].n_out;
            }
            q8x_mmvq(m, n, n_in, std::min(kMaxWindow, R - c0), stream_);
        }
    }
    const DevTensor* T(int l, const char* s) const { return m_.tensor(l, s); }
    const float* F(int l, const char* s) const { return (const float*) m_.tensor(l, s)->ptr; }

    MlaArgs mla_args(int heads, float base) const {
        MlaArgs a;
        a.heads = heads;
        a.nope = g_.qk_dim - g_.rope_dim;
        a.rope = g_.rope_dim;
        a.rank = g_.kv_lora;
        a.rope_base = base;
        a.scale = 1.0f / std::sqrt((float) g_.qk_dim);
        a.rms_eps = g_.rms_eps;
        a.cell_rope = rope_on_ ? rope_dev_ : nullptr;   // [vision]
        a.sec_h = kMropeH;
        a.sec_w = kMropeW;
        return a;
    }

    // A batch window's segments while batch_forward runs (empty: the rows are this session's, at pos0..). The attention, the
    // indexer and the Engram run each segment over its own session's state; a row's position and history are its segment's.
    struct Seg {
        Session* s;
        int row0, rows;
        int64_t pos0;
        int head;
    };
    std::vector<Seg> bsegs_;
    bool pipe_counted_ = false;
    bool wide_bufs_ = false;          // a batch window of more rows than a session's own runs on the cards' wide buffers
    float* bt_logits_ = nullptr;   // the logits the last head wrote (the head card's): a batch's sessions take their rows
    // A batch window of `rows` rows: past a session's own window, the cards' wide buffers (made at the first such window, out
    // of the expert tier's room when the card is full).
    bool use_wide(int rows, std::string& err) {
        if (rows <= kMaxWindow) return true;
        struct EndCall { Session& s; int was; ~EndCall() { s.set_card(was); } } end_call{*this, card_};
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            set_card(c);
            if (!sc_->wide.rows && !make_wide(c, err)) return false;
        }
        wide_bufs_ = true;
        for (int c = 0; c < (split_ ? 2 : 1); ++c) {
            set_card(c);
            use(sc_->wide);
        }
        return true;
    }
    bool make_wide(int card, std::string& err) {
        Scratch& sc = *sc_;
        const int64_t E = g_.n_embd;
        const int B = m_.batch_rows();
        bool lent = false;
        for (int attempt = 0;; ++attempt) {
            std::string e;
            bool ok = make_bufs(sc.wide, B, e);
            if (ok && card == m_.head_card()) {
                void *f = nullptr, *lg = nullptr;
                ok = cudaMalloc(&f, (size_t) B * E * 4) == cudaSuccess &&
                     cudaMalloc(&lg, (size_t) B * g_.n_vocab * 4) == cudaSuccess;
                if (f) sc.wide.dev.push_back(f);
                if (lg) sc.wide.dev.push_back(lg);
                sc.wide_fin = (float*) f;
                sc.wide_logits = (float*) lg;
                if (!ok) {
                    cudaGetLastError();
                    sc.wide.release();
                    e = "out of device memory for a batch window's logits";
                }
            }
            if (ok) {
                // the rows past a window's own run the graphs' row-wise kernels: they start as zeros, never as stray bits
                cudaMemset(sc.wide.X, 0, (size_t) B * 4 * E * 4);
                cudaMemset(sc.wide.Xn, 0, (size_t) B * 4 * E * 4);
                cudaMemset(sc.wide.lat_out, 0, (size_t) B * g_.n_latent * 4);
                cudaMemset(sc.wide.olat, 0, (size_t) B * max_heads_ * g_.kv_lora * 4);
                cudaDeviceSynchronize();
                if (lent && tier_) {
                    std::string r;
                    if (!tier_->reclaim(r)) basalt::log::warn("basalt hy4flash", "the batch window's buffers took expert slots: %s", r.c_str());
                }
                return true;
            }
            if (!tier_ || attempt == 2) {
                if (lent && tier_) { std::string r; tier_->reclaim(r); }
                err = e;
                return false;
            }
            cudaStreamSynchronize(stream_);
            if (attempt == 0) tier_->shrink();
            else { tier_->lend_all(); lent = true; }
        }
    }
    template <class Fn>
    void each_seg(int64_t pos0, int R, Fn&& fn) {
        if (bsegs_.empty()) fn(Seg{this, 0, R, pos0, 0});
        else
            for (const Seg& sg : bsegs_) fn(sg);
    }
    // Row t's session and position.
    const Seg& seg_of(int t) const {
        size_t i = 0;
        while (i + 1 < bsegs_.size() && bsegs_[i + 1].row0 <= t) ++i;
        return bsegs_[i];
    }
    int64_t row_pos(int64_t pos0, int t) const {
        if (bsegs_.empty()) return pos0 + t;
        const Seg& sg = seg_of(t);
        return sg.pos0 + (t - sg.row0);
    }
    const std::vector<int32_t>& row_hist(int t) const { return bsegs_.empty() ? hist_ : seg_of(t).s->hist_; }

    // Attention of layer `l` over R rows at pos0.. of the normed input xn_; the post-normed result goes to attn_. Steps of arows_ rows run
    // one after the other (each writes its rows' cache cells before it attends, so a row sees the rows before it), over the streams
    // offset to the step. With `fuse_hc`, each step fuses post_attention_norm + hc_post directly from attn_raw_ into Xn_.
    bool attention(int l, int64_t pos0, int R, std::string& err, bool fuse_hc = false) {
        q8_sc_reset();
        float *xn0 = xn_, *at0 = attn_;
        const int E = g_.n_embd;
        const int phases = fuse_hc ? (kAll | kRaw) : kAll;
        bool ok = true;
        for (int off = 0; ok && off < R; off += arows_) {
            const int nb = std::min(arows_, R - off);
            xn_ = xn0 + (size_t) off * E;
            attn_ = at0 + (size_t) off * E;
            ok = attention_step(l, pos0 + off, nb, off / arows_, err, phases);
            if (ok && fuse_hc)
                add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps,
                                 X_ + (size_t) off * 4 * E, coef_ + (size_t) off * bk::kHcCoef, bk::kHcCoef,
                                 nb, E, Xn_ + (size_t) off * 4 * E, stream_);
        }
        xn_ = xn0;
        attn_ = at0;
        return ok;
    }

    // The attention of R rows in three phases: the query and key products (kQuery: no position in them), the cache rows, the
    // cells each row attends and the indexer (kCells: the positions), the attention over them and the output (kOutput: no
    // position). A decode window replays the first and last from graphs.
    static constexpr int kQuery = 1, kCells = 2, kOutput = 4, kAll = 7;
    static constexpr int kRaw = 8;   // with kOutput: leave the output projection un-normed in attn_raw_ (add_norm_hc_post norms it)
    static constexpr int kDevMeta = 16;   // with kCells on a sliding-window layer: the row spans from pos_d_ on the card (capturable)
    static constexpr int kAttend = 32;    // the attention over the cells alone (a batch runs it per segment, between its graphs)
    static constexpr int kTail = 64;      // with kOutput: the output alone, the attention over the cells already run
    bool attention_step(int l, int64_t pos0, int R, int step, std::string& err, int phases = kAll) {
        const int H = g_.heads[(size_t) l];
        const bool swa = g_.swa[(size_t) l];
        const int E = g_.n_embd, rank = g_.kv_lora;
        const MlaArgs a = mla_args(H, swa ? g_.rope_base_swa : g_.rope_base);
        bool gate_done = false;
        if (phases & kQuery) {
            quant_n(R);
            const DevTensor* wqa = T(l, "attn_q_a.weight");
            const DevTensor* wkv = T(l, "attn_kv_a_mqa.weight");
            const DevTensor* wgate = (phases & kOutput) ? T(l, "attn_gate.weight") : nullptr;
            if (win(R) && q8p_pair(wqa, wkv)) {
                q8p_mmvq_pair(wqa, wkv, xq_n_, qa_, g_.q_lora, kvraw_, rank + g_.rope_dim, E, R);
                bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
                gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
            } else if (win(R) && E == 3072 && wqa->type == 8 && wkv->type == 8 && !wqa->q8_planes && !wkv->q8_planes) {
                const Q8xMat mats[2] = {
                    {wqa->ptr, xq_n_, qa_, g_.q_lora},
                    {wkv->ptr, xq_n_, kvraw_, rank + g_.rope_dim},
                };
                q8x_rows(mats, 2, E, R);
                bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
                gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
            } else if (!win(R) && R <= arows_ && xq_xn_ && q8_ok(wqa, E, g_.q_lora, R) && q8_ok(wkv, E, rank + g_.rope_dim, R)) {
                namespace q8 = basalt::prefill::q8;
                q8::quantize(xn_, R, E, E, xq_xn_, stream_);
                xq_n_q8p_ = true;
                xq_n_type_ = -1;
                if (wgate && q8_ok(wgate, E, H * g_.v_dim, R)) {
                    const q8::Segment segs[3] = {
                        {static_cast<const int8_t*>(wqa->ptr), g_.q_lora, q8_sc_get(wqa, E, g_.q_lora), qa_, g_.q_lora},
                        {static_cast<const int8_t*>(wkv->ptr), rank + g_.rope_dim, q8_sc_get(wkv, E, rank + g_.rope_dim), kvraw_, rank + g_.rope_dim},
                        {static_cast<const int8_t*>(wgate->ptr), H * g_.v_dim, q8_sc_get(wgate, E, H * g_.v_dim), gate_, H * g_.v_dim},
                    };
                    q8::gemm_segmented(segs, 3, E, xq_xn_, R, q8::Epilogue::Store, stream_);
                    gate_done = true;
                } else {
                    const q8::Segment segs[2] = {
                        {static_cast<const int8_t*>(wqa->ptr), g_.q_lora, q8_sc_get(wqa, E, g_.q_lora), qa_, g_.q_lora},
                        {static_cast<const int8_t*>(wkv->ptr), rank + g_.rope_dim, q8_sc_get(wkv, E, rank + g_.rope_dim), kvraw_, rank + g_.rope_dim},
                    };
                    q8::gemm_segmented(segs, 2, E, xq_xn_, R, q8::Epilogue::Store, stream_);
                }
                bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
                gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
            } else {
                gemm_n(wqa, qa_, g_.q_lora, R);
                bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
                gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
                gemm_n(wkv, kvraw_, rank + g_.rope_dim, R);
            }
        }
        if (!(phases & (kCells | kOutput | kAttend))) return true;
        // the cells each row attends
        int32_t* meta = meta_h_ + ((size_t) l * steps_ + step) * 4 * arows_;   // firsts, counts, fill, positions
        int32_t *firsts = meta, *counts = meta + arows_, *fill = meta + 2 * arows_, *posv = meta + 3 * arows_;
        bool selecting = false;
        std::vector<int> pools_of(R, 0);
        const int keep = g_.idx_top_k / g_.idx_pool - (g_.idx_select_tail ? 1 : 0);
        if ((phases & kCells) && (phases & kDevMeta) && swa) {
            swa_meta(pos_d_, R, g_.window, arows_, meta_d_, stream_);
        } else if (phases & kCells) {   // the cells and positions: a window replays only what comes before and after
            for (int t = 0; t < R; ++t) posv[t] = (int32_t) row_pos(pos0, t);
            if (swa) {
                for (int t = 0; t < R; ++t) {
                    const int64_t pos = posv[t], first = std::max<int64_t>(0, pos + 1 - g_.window);
                    firsts[t] = (int32_t) first;
                    counts[t] = (int32_t) (pos + 1 - first);
                    fill[t] = 0;
                }
            } else {
                for (int t = 0; t < R; ++t) {
                    const int64_t pos = posv[t];
                    pools_of[(size_t) t] = (int) (pos / g_.idx_pool);   // complete groups before the row's own
                    firsts[t] = 0;
                    if (pools_of[(size_t) t] > keep) {
                        selecting = true;
                        counts[t] = keep * g_.idx_pool + (int32_t) (pos - (int64_t) pools_of[(size_t) t] * g_.idx_pool + 1);
                        fill[t] = 0;
                    } else {
                        counts[t] = (int32_t) (pos + 1);
                        fill[t] = counts[t];
                    }
                }
            }
            put_i32(meta_d_, meta, (size_t) 4 * arows_);
        }
        const int ring = swa ? swa_ring() : 0;
        const bool f8 = !swa && fp8();
        // a prompt step of a window layer: more rows than its ring has room for beside the window, so each kSwaStep rows are
        // written and attended before the next (a row's cells and their order are the same: the bits are)
        const bool swa_steps = swa && !win(R) && R > kSwaStep && (phases & kCells) && (phases & kOutput) && !(phases & kTail);
        const float* kvn = F(l, "attn_kv_a_norm.weight");
        if (phases & kCells) {
        if (win(R)) {   // a window: the k_b product, the query rows and the cache rows in one launch (a segment's)
            const void* kb = T(l, "attn_k_b.weight")->ptr;
            each_seg(pos0, R, [&](const Seg& sg) {
                uint8_t* cache = sg.s->cache_[(size_t) l];
                const int32_t* pos_d = meta_d_ + 3 * arows_ + sg.row0;
                const float *q = q_ + (size_t) sg.row0 * H * g_.qk_dim, *kv = kvraw_ + (size_t) sg.row0 * kRowWidth;
                float* qc = qcur_ + (size_t) sg.row0 * H * kRowWidth;
                if (f8) mla_query(kb, q, kv, kvn, a, pos_d, sg.rows, ring, qc, cache, stream_);
                else if (f32()) mla_query(kb, q, kv, kvn, a, pos_d, sg.rows, ring, qc, (float*) cache, stream_);
                else mla_query(kb, q, kv, kvn, a, pos_d, sg.rows, ring, qc, (uint16_t*) cache, stream_);
            });
        } else {
            uint8_t* cache = cache_[(size_t) l];
            heads_product(T(l, "attn_k_b.weight"), q_, g_.qk_dim, H * g_.qk_dim, H, rank, a.nope, R, qabs_);
            if (swa_steps) {}   // the window layer's rows go into its ring a piece at a time, each attended at once (below)
            else if (f8) mla_prepare(q_, qabs_, kvraw_, kvn, a, (int) pos0, R, ring, qcur_, cache, stream_);
            else if (f32()) mla_prepare(q_, qabs_, kvraw_, kvn, a, (int) pos0, R, ring, qcur_, (float*) cache, stream_);
            else mla_prepare(q_, qabs_, kvraw_, kvn, a, (int) pos0, R, ring, qcur_, (uint16_t*) cache, stream_);
        }
        if (diag(l) && f32() && !swa) {   // the inputs of the attention, for the reference's tensors (fp32 caches only)
            const uint8_t* cache = cache_[(size_t) l];
            diag_sync();
            dump("q_resid-" + std::to_string(l), qan_, (int64_t) R * g_.q_lora);
            std::vector<float> rows((size_t) R * kRowWidth), lat((size_t) R * rank), pe((size_t) R * g_.rope_dim), qp((size_t) R * H * g_.rope_dim),
                               qc((size_t) R * H * kRowWidth);
            basalt::core::device_copy(rows.data(), (const float*) cache + (size_t) pos0 * kRowWidth, rows.size() * 4, cudaMemcpyDeviceToHost);
            basalt::core::device_copy(qc.data(), qcur_, qc.size() * 4, cudaMemcpyDeviceToHost);
            for (int t = 0; t < R; ++t) {
                for (int c = 0; c < rank; ++c) lat[(size_t) t * rank + c] = rows[(size_t) t * kRowWidth + c];
                for (int c = 0; c < g_.rope_dim; ++c) pe[(size_t) t * g_.rope_dim + c] = rows[(size_t) t * kRowWidth + rank + c];
                for (int h = 0; h < H; ++h)
                    for (int c = 0; c < g_.rope_dim; ++c) qp[((size_t) t * H + h) * g_.rope_dim + c] = qc[((size_t) t * H + h) * kRowWidth + rank + c];
            }
            auto put = [&](const std::string& n, const std::vector<float>& v) {
                std::FILE* f = std::fopen((m_.diag_dump() + "/" + n + ".f32").c_str(), "ab");
                if (f) { std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); }
            };
            put("kv_cmpr-" + std::to_string(l), lat);
            put("k_pe-" + std::to_string(l), pe);
            put("q_pe-" + std::to_string(l), qp);
        }
        if (!swa) {
            indexer(l, pos0, R, selecting, pools_of, err);
            each_seg(pos0, R, [&](const Seg& sg) {   // DFLY HOOK: each row's selection, for its conversation's drafter
                for (int t = sg.row0; t < sg.row0 + sg.rows; ++t) {
                    const bool sel = pools_of[(size_t) t] > keep;
                    sg.s->dfly_.selection(l, t - sg.row0, sel ? icells_ + (size_t) t * cells_stride_ : nullptr, sel ? counts[t] : -1, stream_);
                }
            });
        }
        }
        if (!(phases & (kOutput | kAttend))) return true;
        if (swa_steps) {
            const float* sinks = F(l, "attn_sinks.weight");
            uint8_t* cache = cache_[(size_t) l];
            for (int s0 = 0; s0 < R; s0 += kSwaStep) {
                const int n = std::min(kSwaStep, R - s0);
                const float *q = q_ + (size_t) s0 * H * g_.qk_dim, *qa = qabs_ + (size_t) s0 * H * rank, *kv = kvraw_ + (size_t) s0 * kRowWidth;
                float* qc = qcur_ + (size_t) s0 * H * kRowWidth;
                if (f32()) mla_prepare(q, qa, kv, kvn, a, (int) pos0 + s0, n, ring, qc, (float*) cache, stream_);
                else mla_prepare(q, qa, kv, kvn, a, (int) pos0 + s0, n, ring, qc, (uint16_t*) cache, stream_);
                RowSpans rs;
                rs.firsts = meta_d_ + s0;
                rs.counts = meta_d_ + arows_ + s0;
                float* ol = olat_ + (size_t) s0 * H * rank;
                if (f32()) mla_attend(qc, (const float*) cache, rs, n, sinks, a, ring, max_cells(l), attw_, ol, stream_);
                else mla_attend(qc, (const uint16_t*) cache, rs, n, sinks, a, ring, max_cells(l), attw_, ol, stream_);
            }
        } else if (!(phases & kTail)) {   // each segment over its own cache
            const float* sinks = F(l, "attn_sinks.weight");
            each_seg(pos0, R, [&](const Seg& sg) {
                const uint8_t* cache = sg.s->cache_[(size_t) l];
                RowSpans rs;
                rs.firsts = meta_d_ + sg.row0;
                rs.counts = meta_d_ + arows_ + sg.row0;
                if (!swa) {
                    rs.cells = icells_ + (size_t) sg.row0 * cells_stride_;
                    rs.cells_stride = cells_stride_;
                    rs.fill = meta_d_ + 2 * arows_ + sg.row0;
                }
                const float* qc = qcur_ + (size_t) sg.row0 * H * kRowWidth;
                float* ol = olat_ + (size_t) sg.row0 * H * rank;
                if (f8) mla_attend(qc, cache, rs, sg.rows, sinks, a, ring, max_cells(l), attw_, ol, stream_);
                else if (f32()) mla_attend(qc, (const float*) cache, rs, sg.rows, sinks, a, ring, max_cells(l), attw_, ol, stream_);
                else mla_attend(qc, (const uint16_t*) cache, rs, sg.rows, sinks, a, ring, max_cells(l), attw_, ol, stream_);
            });
        }
        if (!(phases & kOutput)) return true;
        heads_product(T(l, "attn_v_b.weight"), olat_, rank, H * rank, H, g_.v_dim, rank, R, vout_);
        if (diag(l)) dump("attn_kqv-" + std::to_string(l), vout_, (int64_t) R * H * g_.v_dim);
        if (!gate_done) gemm_n(T(l, "attn_gate.weight"), gate_, H * g_.v_dim, R);   // xn_ as the query phase quantized it
        const DevTensor* wout = T(l, "attn_output.weight");
        if (!win(R) && !diag(l) && R <= arows_ && q8_ok(wout, H * g_.v_dim, E, R)) {
            namespace q8 = basalt::prefill::q8;
            mul_sigmoid_q8_planes(gate_, vout_, R, H * g_.v_dim, mmq_xq_, stream_);
            q8::gemm(static_cast<const int8_t*>(wout->ptr), q8_sc_get(wout, H * g_.v_dim, E),
                     E, H * g_.v_dim, mmq_xq_, R, attn_raw_, E, q8::Epilogue::Store, stream_);
        } else {
            mul_sigmoid(gate_, vout_, R * H * g_.v_dim, stream_);
            if (diag(l)) dump("attn_gated-" + std::to_string(l), vout_, (int64_t) R * H * g_.v_dim);
            gemm(wout, vout_, attn_raw_, H * g_.v_dim, E, R);
        }
        if (phases & kRaw) return true;
        bk::rms_norm_rows(attn_raw_, F(l, "post_attention_norm.weight"), attn_, R, E, g_.rms_eps, stream_);
        if (diag(l)) dump("attn_out-" + std::to_string(l), attn_, (int64_t) R * E);
        return true;
    }

    // The indexer of sparse layer `l` for R rows at pos0..: the rows of the keys and the pooled keys of the groups they
    // complete; for the rows with more pools than it keeps, its selection into icells_.
    static constexpr int kIdxRows = 64;
    void indexer(int l, int64_t pos0, int R, bool selecting, const std::vector<int>& pools_of, std::string&) {
        const int D = g_.idx_dim, P = g_.idx_pool, E = g_.n_embd;
        IndexerArgs a;
        a.heads = g_.idx_heads;
        a.dim = D;
        a.pool = P;
        a.rope_base = g_.rope_base;
        a.eps = g_.rms_eps;
        a.cell_rope = rope_on_ ? rope_dev_ : nullptr;   // [vision]
        a.sec_h = kMropeH;
        a.sec_w = kMropeW;
        gemm_n(T(l, "indexer.attn_k.weight"), ik_, D, R);
        bk::rms_norm_rows(ik_, F(l, "indexer.k_norm.weight"), ikn_, R, D, g_.rms_eps, stream_);
        gemm(T(l, "indexer_compressor_value.weight"), ikn_, ivt_, D, D, R);
        gemm(T(l, "indexer_compressor_gate.weight"), ikn_, igt_, D, D, R);
        // each segment's rows into its ring of the last positions, at cell pos % kRawRing (one wrap at most), and the pooled keys
        // of the groups whose last position is among them; a prompt step's rows kSwaStep at a time (the ring's room)
        each_seg(pos0, R, [&](const Seg& sg) {
            Session& c = *sg.s;
            for (int k0 = 0; k0 < sg.rows; k0 += kSwaStep) {
                const int rows = std::min(kSwaStep, sg.rows - k0);
                const int64_t s0 = (sg.pos0 + k0) % kRawRing;
                const int n1 = (int) std::min<int64_t>(rows, kRawRing - s0);
                const size_t at = (size_t) (sg.row0 + k0) * D;
                for (auto [src, dst] : {std::pair<const float*, float*>{ivt_ + at, c.ival_[(size_t) l]}, {igt_ + at, c.igate_[(size_t) l]}}) {
                    cudaMemcpyAsync(dst + (size_t) s0 * D, src, (size_t) n1 * D * 4, cudaMemcpyDeviceToDevice, stream_);
                    if (n1 < rows) cudaMemcpyAsync(dst, src + (size_t) n1 * D, (size_t) (rows - n1) * D * 4, cudaMemcpyDeviceToDevice, stream_);
                }
                const int64_t p0 = sg.pos0 + k0, last = p0 + rows - 1;
                const int64_t g0 = p0 >= 3 ? (p0 - 3 + P - 1) / P : 0, g1 = last >= 3 ? (last - 3) / P : -1;
                if (g1 >= g0) idx_pool(c.ival_[(size_t) l], c.igate_[(size_t) l], F(l, "indexer_compressor_ape.weight"), F(l, "indexer_compressor_norm.weight"),
                                       a, kRawRing, (int) (g0 * P), (int) (g1 - g0 + 1), c.ipool_[(size_t) l], stream_);
            }
        });
        if (!selecting) return;
        const int keep = g_.idx_top_k / P - (g_.idx_select_tail ? 1 : 0);
        gemm(T(l, "indexer.attn_q_b.weight"), qan_, iq_, g_.q_lora, a.heads * D, R);
        each_seg(pos0, R, [&](const Seg& sg) { idx_rope_heads(iq_ + (size_t) sg.row0 * a.heads * D, a, (int) sg.pos0, sg.rows, stream_); });
        f32_gemm_rows(xn_, F(l, "indexer.proj.weight"), a.heads, E, 1.0f / std::sqrt((float) (D * a.heads)), R, iw_, stream_);
        // each segment's rows that select over its own pooled keys, kIdxRows at a time
        const int max_stride = (int) (m_.context() / P + 1);
        each_seg(pos0, R, [&](const Seg& sg) {
            for (int t0 = sg.row0; t0 < sg.row0 + sg.rows; t0 += kIdxRows) {
                const int n = std::min(kIdxRows, sg.row0 + sg.rows - t0);
                int32_t meta[kIdxRows * 3];
                int max_pool = 0;
                for (int i = 0; i < n; ++i) {
                    const int pools = pools_of[(size_t) (t0 + i)], tail0 = pools * P;
                    meta[i * 3] = pools;
                    meta[i * 3 + 1] = tail0;
                    meta[i * 3 + 2] = (int) (sg.pos0 + (t0 - sg.row0) + i - tail0 + 1);
                    max_pool = std::max(max_pool, pools);
                }
                if (max_pool <= keep) continue;
                const int row_stride = std::min(max_stride, (max_pool + 3) & ~3);   // rows packed to this step's pools
                put_i32(iidx_meta_, meta, (size_t) n * 3);
                idx_scores_rows(iq_ + (size_t) t0 * a.heads * D, iw_ + (size_t) t0 * a.heads, sg.s->ipool_[(size_t) l], iidx_meta_, max_pool, n, a, iscore_, row_stride, stream_);
                idx_select_rows(iscore_, row_stride, iidx_meta_, n, keep, P, icells_ + (size_t) t0 * cells_stride_, cells_stride_, stream_);
            }
        });
    }

    // The Engram step of layer `l` on the streams of R rows, arows_ rows a step.
    bool engram(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err) {
        float* x0 = X_;
        bool ok = true;
        for (int off = 0; ok && off < R; off += arows_) {
            X_ = x0 + (size_t) off * 4 * g_.n_embd;
            ok = engram_step(l, pos0 + off, std::min(arows_, R - off), tokens + off, err, off);
        }
        X_ = x0;
        if (ok && !win(R) && !pf_.empty()) {
            const EngramInfo& en = m_.pack().engram;
            for (size_t e = 0; e < en.layers.size(); ++e) {
                if (en.layers[e] != l) continue;
                if (e + 1 < en.layers.size() && !pf_[e + 1].issued) issue_engram_layer(e + 1);
                else if (e + 1 == en.layers.size() && next_chunk_R_ > 0 && next_chunk_toks_ && !next_pf_.issued)
                    prefetch_next_chunk_engram();
                break;
            }
        }
        return ok;
    }

    // What the Engram reads of a prompt need is known from the token ids alone: every Engram layer's rows for the whole chunk are
    // asked for before the first layer runs, so the SSD works while the GPU does the layers in between.
    struct Prefetch {
        std::vector<float> valid;
        std::vector<uint8_t> raw;    // the rows read here, in order
        std::vector<int> at;         // [row] its place in raw, or -1 for a row asked for early
        ngram::PleReader::Ticket tk;
        bool issued = false, collected = false;
    };
    std::vector<Prefetch> pf_;
    int64_t pf_pos0_ = 0;
    int pf_R_ = 0;
    std::vector<int> pf_own_;
    // Next prompt chunk's first Engram layer pre-issued while the current chunk finishes layers after its last Engram layer.
    Prefetch next_pf_;
    int64_t next_pf_pos0_ = 0;
    int next_pf_R_ = 0;
    int64_t next_chunk_pos0_ = 0;
    int next_chunk_R_ = 0;
    const int32_t* next_chunk_toks_ = nullptr;
    // A decode window's rows are known before it runs: the anchor's when the drafter starts, each draft's as the heads make it.
    // Their Engram rows are asked for then (every Engram layer's rows of a window row in one ticket), so they land during the
    // draft instead of during layer 0; the window takes a row whose position, token and two tokens before match.
    struct EarlyRow {
        int64_t pos = 0;
        int32_t tok = 0, p1 = 0, p2 = 0;
        float valid = 1.f;
        std::vector<uint8_t> raw;    // [Engram layer][column][row bytes]
        ngram::PleReader::Ticket tk;
        bool collected = false;
    };
    std::vector<EarlyRow> early_;
    std::vector<int> early_of_;      // [window row] its early row, or -1
    int64_t early_pos_ = -1;         // the window the drafter is making
    int32_t early_tok_[kMaxWindow] = {};

    // A prompt chunk of kRingRows rows or more routes to every expert of every layer, so the next layer's experts do not wait for
    // its router: all of a layer's experts are copied into one of two slots of the ring while the layer before it computes.
    static constexpr int kRingRows = 1024;
    static constexpr int kShortChunk = 1024;  // the largest chunk of a short prompt, which keeps the card's expert slots
    static constexpr int kRingMinExperts = 64;
    bool lent_ = false;                       // the open prompt lent the tier's slots
    uint8_t* ring_ = nullptr;
    int ring_cap_ = 0;                        // experts per ring slot (<= g_.n_expert)
    std::vector<int32_t> ring_pos_[2];        // [slot][expert] -> packed slot index in ring_, or -1
    cudaEvent_t ring_copied_[2] = {nullptr, nullptr}, ring_done_[2] = {nullptr, nullptr};
    int ring_layer_[2] = {-1, -1};
    bool ring_done_flag_[2] = {true, true};
    bool ring_ok_[2] = {false, false};
    std::thread ring_thr_;
    std::mutex ring_m_;
    std::condition_variable ring_cv_;
    std::deque<std::pair<int, int>> ring_q_;   // (tier layer, CUDA device)
    bool ring_stop_ = false, ring_busy_ = false;

    // The bytes the prompt products read past the last expert of a buffer of blobs: the last row of a matrix whose rows are not a
    // multiple of 256 values is read on to the next multiple (zeros there, as a stray scale could be a NaN)
    bool layer_zero_copy(const ExpertLayer& el) const {
        namespace mmq = basalt::prefill::mmq;
        return mmq::built() && mmq::supported(el.gu_type) && mmq::supported(el.d_type) &&
               mmq::read_past_bytes(el.gu_type, g_.n_latent) == 0 && mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
    }
    bool all_layers_zero_copy() const {
        if (tier_n_c_ <= 0) return false;
        for (int l = tier_lo_c_; l < tier_lo_c_ + tier_n_c_; ++l)
            if (!layer_zero_copy(m_.pack().experts[(size_t) l])) return false;
        return true;
    }
    size_t expert_past() const {
        namespace mmq = basalt::prefill::mmq;
        size_t past = 16;
        for (const ExpertLayer& el : m_.pack().experts) {
            if (mmq::supported(el.gu_type)) past = std::max(past, mmq::read_past_bytes(el.gu_type, g_.n_latent));
            if (mmq::supported(el.d_type)) past = std::max(past, mmq::read_past_bytes(el.d_type, g_.n_ff_exp));
        }
        return past;
    }
    size_t expert_ring_bytes(int cap) const { return 2 * (size_t) cap * stride_ + expert_past(); }
    size_t expert_ring_bytes() const { return expert_ring_bytes(g_.n_expert); }
    int ring_target_cap(int R) const {
        if (!tier_ || !tier_->share_for(0)) return g_.n_expert;
        const std::vector<uint8_t> away = away_of(0, std::vector<int64_t>((size_t) g_.n_expert, std::max<int64_t>(1, (int64_t) R * g_.n_used / g_.n_expert)), R);
        int local = 0;
        for (uint8_t a : away) local += !a;
        return std::clamp(local + kStageExperts, kRingMinExperts, g_.n_expert);
    }
    bool ring_open(int want_cap = 0, bool allow_shrink = false) {
        const size_t past = expert_past();
        int cap = std::clamp(want_cap > 0 ? want_cap : g_.n_expert, kRingMinExperts, g_.n_expert);
        if (cudaMalloc((void**) &ring_, expert_ring_bytes(cap)) != cudaSuccess) {
            cudaGetLastError();
            ring_ = nullptr;
            if (!allow_shrink) return false;
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return false;
            const uint64_t floor = (tier_ ? tier_->free_floor() : 0) + (64ull << 20);
            if (free_b <= floor + past || stride_ == 0) return false;
            int fit = (int) ((free_b - floor - past) / (2 * stride_));
            fit = std::min(fit, cap) / kStageExperts * kStageExperts;
            while (fit >= kRingMinExperts) {
                if (cudaMalloc((void**) &ring_, expert_ring_bytes(fit)) == cudaSuccess) {
                    cap = fit;
                    break;
                }
                cudaGetLastError();
                ring_ = nullptr;
                fit -= kStageExperts;
            }
            if (!ring_) return false;
        }
        if (cudaMemset((uint8_t*) ring_ + 2 * (size_t) cap * stride_, 0, past) != cudaSuccess) {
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
        ring_done_flag_[0] = ring_done_flag_[1] = true;
        ring_ok_[0] = ring_ok_[1] = false;
        away_.assign((size_t) (g_.n_layers - g_.n_dense), {});
        if (ring_cap_ < g_.n_expert)
            basalt::log::info("basalt hy4flash", "expert ring: %d of %d experts per layer (%.2f GiB)",
                              ring_cap_, g_.n_expert, (double) expert_ring_bytes(ring_cap_) / 1073741824.0);
        return true;
    }
    void ring_worker(int dev) {
        int cur_dev = dev;
        cudaSetDevice(cur_dev);
        for (;;) {
            int tl = -1, job_dev = cur_dev;
            {
                std::unique_lock<std::mutex> lk(ring_m_);
                ring_cv_.wait(lk, [this] { return !ring_q_.empty() || ring_stop_; });
                if (ring_q_.empty() && ring_stop_) return;
                tl = ring_q_.front().first;
                job_dev = ring_q_.front().second;
                ring_q_.pop_front();
                ring_busy_ = true;
            }
            if (job_dev != cur_dev) {
                cudaSetDevice(job_dev);
                cur_dev = job_dev;
            }
            const int slot = tl & 1;
            const double t0 = now_ms();
            const bool ok = ring_copy(tl);
            t_ring_ms_ += now_ms() - t0;
            {
                std::lock_guard<std::mutex> lk(ring_m_);
                ring_ok_[slot] = ok;
                ring_done_flag_[slot] = true;
                ring_busy_ = false;
            }
            ring_cv_.notify_all();
        }
    }
    void ring_wait_idle() {
        if (!ring_thr_.joinable()) return;
        std::unique_lock<std::mutex> lk(ring_m_);
        ring_cv_.wait(lk, [this] { return ring_q_.empty() && !ring_busy_; });
    }
    void ring_join() {
        if (!ring_thr_.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(ring_m_);
            ring_stop_ = true;
        }
        ring_cv_.notify_all();
        ring_thr_.join();
        ring_q_.clear();
        ring_stop_ = false;
        ring_busy_ = false;
        ring_done_flag_[0] = ring_done_flag_[1] = true;
    }
    void ring_close() {
        ring_join();
        if (!ring_) return;
        if (copy_) cudaStreamSynchronize(copy_);
        if (stream_) cudaStreamSynchronize(stream_);
        cudaFree(ring_);
        ring_ = nullptr;
        ring_cap_ = 0;
        ring_pos_[0].clear();
        ring_pos_[1].clear();
        for (int i = 0; i < 2; ++i) {
            if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
            if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
            ring_copied_[i] = ring_done_[i] = nullptr;
            ring_layer_[i] = -1;
        }
    }
    // The main card's experts of tier layer `tl` packed into its slot, on the copy stream once the layer that used the slot is done.
    bool ring_copy(int tl) {
        const int slot = tl & 1;
        const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
        uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        std::vector<int32_t>& pos = ring_pos_[slot];
        pos.assign((size_t) g_.n_expert, -1);
        cudaStreamWaitEvent(copy_, ring_done_[slot], 0);
        // runs of experts in RAM at an even spacing go in one strided copy
        const std::vector<uint8_t>* away = (size_t) tl < away_.size() && !away_[(size_t) tl].empty() ? &away_[(size_t) tl] : nullptr;
        auto gone = [&](int x) { return away && (*away)[(size_t) x]; };   // the second card computes it
        std::vector<std::pair<int, uint8_t*>> file;   // only the pack holds them
        const bool zc = prompt_pinned_ && layer_zero_copy(el);   // only the pinned staging reads the VRAM pointers
        int e = 0, p = 0;
        while (e < g_.n_expert && p < ring_cap_) {
            if (gone(e)) {
                ++e;
                continue;
            }
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (zc && src.dev) {   // VRAM-resident expert is read zero-copy via w_ptrs: never D2D-copy into the ring
                ++e;
                continue;
            }
            uint8_t* dst = base + stride_ * (size_t) p;
            if (src.pinned) {
                int n = 1;
                ptrdiff_t gap = 0;
                while (e + n < g_.n_expert && p + n < ring_cap_) {
                    if (gone(e + n)) break;
                    const core::ExpertTier::Source nx = tier_->locate(tl, e + n);
                    if (!nx.pinned) break;
                    const ptrdiff_t d = (const uint8_t*) nx.pinned - (const uint8_t*) src.pinned - (ptrdiff_t) (n - 1) * gap;
                    if (n == 1) gap = (const uint8_t*) nx.pinned - (const uint8_t*) src.pinned;
                    else if (d != gap) break;
                    if (gap < (ptrdiff_t) el.blob_bytes) break;
                    ++n;
                }
                if (n > 1) {
                    cudaMemcpy2DAsync(dst, stride_, src.pinned, (size_t) gap, el.blob_bytes, (size_t) n, cudaMemcpyHostToDevice, copy_);
                } else {
                    cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                }
                for (int j = 0; j < n; ++j) pos[(size_t) (e + j)] = p + j;
                e += n;
                p += n;
                continue;
            }
            if (src.dev) cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
            else if (src.peer) cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier_->peer_for(tl)->device(), el.blob_bytes, copy_);
            else file.emplace_back(e, dst);
            pos[(size_t) e] = p;
            ++e;
            ++p;
        }
        if (!file.empty()) {
            std::string err;
            if (!copy_from_file(tl, file, copy_, err)) {
                basalt::log::error("basalt hy4flash", "%s", err.c_str());
                return false;
            }
        }
        cudaEventRecord(ring_copied_[slot], copy_);
        return true;
    }

    // Experts only the pack holds (a pack larger than RAM): read through core::FileReads into two pinned buffers of kStageExperts
    // blobs and copied to the card on `s`. One buffer fills while the other's copies run; a buffer is refilled once its copies
    // landed. Ring threads and the main thread take the buffers one at a time.
    core::FileReads file_reads_;
    uint8_t* file_host_[2] = {};
    cudaEvent_t file_copied_[2][2] = {};   // [card][buffer]: an event may only be recorded on a stream of its own card
    int file_next_ = 0;
    std::mutex file_mu_;
    std::atomic<int64_t> n_stage_file_{0};
    std::atomic<double> t_file_ms_{0};
    bool file_open(std::string& err) {
        if (file_host_[0] && file_host_[1]) return true;
        for (int i = 0; i < 2; ++i) {
            if (file_host_[i]) continue;
            if (cudaMallocHost((void**) &file_host_[i], (size_t) kStageExperts * stride_) != cudaSuccess) {
                cudaGetLastError();
                file_close();
                err = "cannot allocate the pinned buffers for experts read from the pack";
                return false;
            }
        }
        if (!file_reads_.is_open() && !file_reads_.open(m_.path(), m_.fd(), err)) {
            file_close();
            return false;
        }
        return true;
    }
    void file_close() {
        for (int c = 0; c < 2; ++c) {
            if (!file_copied_[c][0] && !file_copied_[c][1]) continue;
            const core::OnDevice on_c(split_ ? m_.card_device(c) : m_.device());
            for (int i = 0; i < 2; ++i) {
                if (!file_copied_[c][i]) continue;
                cudaEventSynchronize(file_copied_[c][i]);
                cudaEventDestroy(file_copied_[c][i]);
                file_copied_[c][i] = nullptr;
            }
        }
        for (int i = 0; i < 2; ++i) {
            if (file_host_[i]) cudaFreeHost(file_host_[i]);
            file_host_[i] = nullptr;
        }
    }
    // `to` holds (expert, device destination) pairs of tier layer tl.
    bool copy_from_file(int tl, const std::vector<std::pair<int, uint8_t*>>& to, cudaStream_t s, std::string& err) {
        std::lock_guard<std::mutex> g(file_mu_);
        if (!file_open(err)) return false;
        const double t0 = now_ms();
        int dev = m_.device();
        cudaGetDevice(&dev);
        const int card = split_ && dev == m_.card_device(1) ? 1 : 0;
        const int l = tl + tier_lo_c_;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const uint64_t base = m_.pack().experts_range.offset + el.offset;
        std::vector<core::FileReads::Blob> blobs;
        for (size_t b0 = 0; b0 < to.size(); b0 += kStageExperts) {
            const size_t n = std::min<size_t>(kStageExperts, to.size() - b0);
            const int h = file_next_;
            file_next_ ^= 1;
            for (int c = 0; c < 2; ++c) {   // the buffer's prior copies have landed on either card
                if (!file_copied_[c][h]) continue;
                const cudaError_t se = cudaEventSynchronize(file_copied_[c][h]);
                if (se != cudaSuccess) {
                    cudaGetLastError();
                    err = std::string("waiting for pack-read copy event failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            if (!file_copied_[card][h] &&
                cudaEventCreateWithFlags(&file_copied_[card][h], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot create the event for experts read from the pack";
                return false;
            }
            blobs.clear();
            for (size_t i = 0; i < n; ++i)
                blobs.push_back({base + (uint64_t) to[b0 + i].first * el.blob_bytes, el.blob_bytes, file_host_[h] + stride_ * i});
            file_reads_.start(blobs);
            if (!file_reads_.wait(err)) {
                err = "reading experts of layer " + std::to_string(l) + " from the pack failed: " + err;
                return false;
            }
            for (size_t i = 0; i < n; ++i) {
                const cudaError_t ce = cudaMemcpyAsync(to[b0 + i].second, file_host_[h] + stride_ * i, el.blob_bytes, cudaMemcpyHostToDevice, s);
                if (ce != cudaSuccess) {
                    cudaGetLastError();
                    err = std::string("copying pack experts of layer ") + std::to_string(l) + " failed: " + cudaGetErrorString(ce);
                    return false;
                }
            }
            const cudaError_t re = cudaEventRecord(file_copied_[card][h], s);
            if (re != cudaSuccess) {
                cudaGetLastError();
                err = std::string("recording pack-read copy event failed: ") + cudaGetErrorString(re);
                return false;
            }
        }
        n_stage_file_ += (int64_t) to.size();
        t_file_ms_ = t_file_ms_ + (now_ms() - t0);
        return true;
    }
    // The copy is issued from one worker thread in layer order: hundreds of copy calls can hold the caller until the bus has taken most of them.
    void ring_start(int tl, int R) {
        const int slot = tl & 1;
        const int dev = m_.card_device(card_);   // bound to the card whose tier this ring copies onto
        if (!ring_thr_.joinable()) {
            ring_stop_ = false;
            ring_thr_ = std::thread([this, dev] { ring_worker(dev); });
        }
        {
            std::unique_lock<std::mutex> lk(ring_m_);
            ring_cv_.wait(lk, [this, slot] { return ring_done_flag_[slot]; });
        }
        ring_layer_[slot] = tl;
        prepare_away(tl, R);
        {
            std::lock_guard<std::mutex> lk(ring_m_);
            ring_ok_[slot] = false;
            ring_done_flag_[slot] = false;
            ring_q_.emplace_back(tl, dev);
        }
        ring_cv_.notify_all();
    }
    // Layer `tl`'s experts are in their slot (waits for the worker thread that issued the copy); false when they could not be.
    bool ring_ready(int tl, int R) {
        const int slot = tl & 1;
        if (ring_layer_[slot] != tl) ring_start(tl, R);
        std::unique_lock<std::mutex> lk(ring_m_);
        ring_cv_.wait(lk, [this, slot] { return ring_done_flag_[slot]; });
        return ring_ok_[slot];
    }
    // At the start of layer `l`: the next layer with routed experts starts its copy.
    void ring_ahead(int l, int R) {
        if (!ring_ || !tier_ || R < kRingRows) return;
        const int target = l < tier_lo_c_ ? 0 : l - tier_lo_c_ + 1;
        if (target >= tier_n_c_) return;
        if (ring_layer_[target & 1] != target) ring_start(target, R);
    }

    // A short chunk's experts the CPU computes: their jobs, (token, slot) pairs in row order, and the thread that runs them.
    static constexpr int kCpuRows = 8;          // a RAM expert with this few rows in a short chunk may go to the CPU
    static constexpr int kCpuMaxRows = 1024;    // the most rows the CPU takes of a layer
    // The split's prices (prefill::cpu_take): the CPU's expert-weight read rate per pool worker, and the share of its link's
    // rate at which the main card stages and runs RAM experts.
    static constexpr double kCpuWorkerBytesPerMs = 2.67e6, kCpuMsPerRow = 0.006, kCardLinkShare = 0.85;
    double link_bytes_ = -1;   // the main card's link (NVML), read once
    prefill::CpuBusRates cpu_rates() {
        if (link_bytes_ < 0) link_bytes_ = core::device_rates(m_.device()).link_bytes;
        prefill::CpuBusRates r;
        r.cpu_bytes_per_ms = kCpuWorkerBytesPerMs * tier_->pool()->workers();
        r.cpu_ms_per_row = kCpuMsPerRow;
        r.card_bytes_per_ms = link_bytes_ / 1000.0 * kCardLinkShare;
        return r;
    }
    struct CpuShare {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> pair, act_tokens;
        int64_t at = 0;
        double ms = 0;   // the thread's time
        std::thread th;
        void join() {
            if (th.joinable()) th.join();
        }
        ~CpuShare() { join(); }
    };
    float *cpu_rows_ = nullptr, *d_cpu_rows_ = nullptr, *cpu_x_ = nullptr;   // mapped/pinned: the CPU's output rows, a short chunk's latent rows
    uint8_t* cpu_act_ = nullptr;                                             // the latent rows quantised for the CPU's products
    // Takes out of `used` the RAM experts of tier layer tl the CPU computes, fewest rows first, while the bus would still carry as many
    // experts as the CPU has rows, and starts them.
    bool plan_cpu(int tl, int R, const std::vector<int32_t>& by_off, const std::vector<int32_t>& by_pairs, std::vector<int>& used, CpuShare& s, std::string& err) {
        const int K = g_.n_used, L = g_.n_latent;
        if (!tier_ || !tier_->pool() || R > kRingRows) return true;
        int bus = 0;
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            bus += src.pinned && !src.dev;
        }
        if (bus == 0) return true;
        if (!cpu_rows_) {
            constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
            float *rows = nullptr, *d_rows = nullptr, *x = nullptr;
            uint8_t* act = nullptr;
            if (cudaHostAlloc((void**) &rows, (size_t) kCpuMaxRows * L * 4, kMapped) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &d_rows, rows, 0) != cudaSuccess ||
                cudaMallocHost((void**) &x, (size_t) kRingRows * L * 4) != cudaSuccess ||
                !(act = (uint8_t*) platform::alloc_aligned((size_t) kRingRows * kernels::cpu::kNativeActBytes, 64))) {
                cudaGetLastError();
                if (rows) cudaFreeHost(rows);
                if (x) cudaFreeHost(x);
                if (act) platform::free_aligned(act);
                err = "cannot allocate the CPU share's rows";
                return false;
            }
            cpu_rows_ = rows;
            d_cpu_rows_ = d_rows;
            cpu_x_ = x;
            cpu_act_ = act;
            pinned_.push_back(cpu_rows_);
            pinned_.push_back(cpu_x_);
        }
        // the candidates, fewest rows first, and how many of them the priced times give the CPU
        std::vector<int> cand, cand_rows;
        int crow = 0;
        for (int c = 1; c <= kCpuRows; ++c)
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                const int cnt = by_off[(size_t) e + 1] - by_off[(size_t) e];
                if (!src.pinned || src.dev || cnt != c || crow + c > kCpuMaxRows) continue;
                cand.push_back(e);
                cand_rows.push_back(c);
                crow += c;
            }
        // one card: the priced split; with a second card reading its share from the same memory, DeepSeek's rule (the CPU's rows stay
        // below the experts the bus still carries), which the priced split did not beat there
        int take = 0;
        if (tier_->peer_share()) {
            int r = 0;
            while (take < (int) cand.size() && r + cand_rows[(size_t) take] <= bus - take - 1) r += cand_rows[(size_t) take++];
        } else {
            take = prefill::cpu_take(cpu_rates(), (double) m_.pack().experts[(size_t) (tl + tier_lo_c_)].blob_bytes, bus, cand_rows);
        }
        std::vector<uint8_t> takes((size_t) g_.n_expert, 0);
        std::vector<int32_t> tok_row((size_t) R, -1);
        int rows = 0;
        for (int ci = 0; ci < take; ++ci) {
            const int e = cand[(size_t) ci], c = cand_rows[(size_t) ci];
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            kernels::cpu::ExpertJobMulti j;
            j.blob = src.pinned;
            j.nt = c;
            const int32_t off0 = by_off[(size_t) e];
            for (int i = 0; i < c; ++i) {
                const int32_t p = by_pairs[(size_t) (off0 + i)], t = p / K;
                if (tok_row[(size_t) t] < 0) {
                    tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                    s.act_tokens.push_back(t);
                }
                j.nact[i] = cpu_act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
                j.out[i] = cpu_rows_ + (size_t) rows * L;
                s.pair.push_back(p);
                ++rows;
            }
            s.jobs.push_back(j);
            takes[(size_t) e] = 1;
        }
        if (s.jobs.empty()) return true;
        used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return takes[(size_t) e] != 0; }), used.end());
        cudaStreamSynchronize(stream_);
        if (basalt::core::device_copy(cpu_x_, xlat_, (size_t) R * L * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "reading the chunk's latent rows for the CPU failed";
            return false;
        }
        n_cpu_exp_ += (int64_t) s.jobs.size();
        s.th = std::thread([this, tl, &s, L, tc = now_ms()] {
            const kernels::cpu::NativeFmt& f = tier_->fmt(tl);
            for (size_t i = 0; i < s.act_tokens.size(); ++i)
                kernels::cpu::native_quant_act(f, cpu_x_ + (size_t) s.act_tokens[i] * L, cpu_act_ + i * kernels::cpu::kNativeActBytes);
            tier_->pool()->run_split_multi_native(f, s.jobs.data(), (int) s.jobs.size());
            s.ms = now_ms() - tc;
            t_cpu_run_ms_ += s.ms;
        });
        return true;
    }

    // The second card's share of tier layer `tl` (prefill::PeerShare): its formats and the clamped SwiGLU with an NVFP4 blob's scales.
    prefill::PeerShare::Layer share_layer(int tl) const {
        const int l = tl + tier_lo_c_;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
        prefill::PeerShare::Layer sl;
        sl.gu_type = el.gu_type;
        sl.d_type = el.d_type;
        sl.blob_bytes = el.blob_bytes;
        sl.stride = sl.gu_stride = sl.d_stride = stride_;
        sl.down_off = lay.down_off;
        const int F = g_.n_ff_exp;
        const float limit = g_.clamp_exp[(size_t) l];
        const bool fp4 = el.gu_type == kTypeNvfp4;
        const size_t stride = stride_, tail = (size_t) el.blob_bytes - 16;
        sl.act = [=](const float* gu, float* h, const prefill::PeerShare::Launch& x, void* stream) {
            const ExpertTails t{x.stage + stride * (size_t) x.q0, stride, tail, x.bounds, x.n};
            swiglu_split_clamped(gu, h, x.rows, F, limit, stream, fp4 ? &t : nullptr);
        };
        return sl;
    }
    // Of tier layer `tl`'s experts with rows[e] rows each, those the second card computes: its own, and the RAM ones (highest
    // ids first) its link and products price lower than the main card's (ExpertTier::peer_take).
    // In a ringed chunk of `tokens` rows the main card's link reads ahead while the layer's attention runs (kPreRouteCycles a token).
    static constexpr double kPreRouteCycles = 1.7e6;   // main card SM-cycles a row takes in a layer before its routing (measured)
    std::vector<uint8_t> away_of(int tl, const std::vector<int64_t>& rows, int tokens = 0) const {
        const int NE = g_.n_expert;
        std::vector<uint8_t> away((size_t) NE, 0);
        const ExpertLayer& el = m_.pack().experts[(size_t) (tl + tier_lo_c_)];
        std::vector<int> ram;
        std::vector<int64_t> ram_rows;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = NE - 1; e >= 0; --e) {
            if (rows[(size_t) e] == 0) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            if (src.peer) {
                away[(size_t) e] = 1;
                peer_rows += rows[(size_t) e];
            } else if (src.pinned) {
                ram.push_back(e);
                ram_rows.push_back(rows[(size_t) e]);
            } else {
                main_rows += rows[(size_t) e];
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        const int take = tier_->peer_take(tl, ram_rows, main_rows, main_bytes, peer_rows, tokens, kPreRouteCycles);
        for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
        return away;
    }
    // A short chunk: from its routing.
    std::vector<uint8_t> plan_away(int tl, const std::vector<int32_t>& by_off) const {
        std::vector<int64_t> rows((size_t) g_.n_expert);
        for (int e = 0; e < g_.n_expert; ++e) rows[(size_t) e] = (int64_t) (by_off[(size_t) e + 1] - by_off[(size_t) e]);
        return away_of(tl, rows);
    }
    // A ringed chunk of R rows routes to every expert: the plan takes an even share of the rows each, before the routing, so the ring
    // copy leaves the second card's experts out.
    void prepare_away(int tl, int R) {
        prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
        if (away_.size() != (size_t) tier_n_c_) away_.assign((size_t) tier_n_c_, {});
        away_[(size_t) tl].clear();
        if (!share) return;
        away_[(size_t) tl] = away_of(tl, std::vector<int64_t>((size_t) g_.n_expert, std::max<int64_t>(1, (int64_t) R * g_.n_used / g_.n_expert)), R);
    }
    // The second card starts staging tier layer tl's planned experts (after the layer before it has run its share).
    void stage_away(int tl) {
        prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
        if (!share || (size_t) tl >= away_.size() || away_[(size_t) tl].empty()) return;
        std::vector<prefill::PeerShare::Expert> ex;
        for (int e = 0; e < g_.n_expert; ++e) {
            if (!away_[(size_t) tl][(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            ex.push_back(x1);
        }
        if (!ex.empty()) share->prepare(share_layer(tl), ex);
    }
    std::vector<std::vector<uint8_t>> away_;
    int64_t n_stage_dev_ = 0, n_stage_bus_ = 0, n_stage_peer_ = 0, n_cpu_exp_ = 0;   // a prompt's staged experts by source, its CPU experts
    std::atomic<double> t_cpu_run_ms_{0};
    double t_cpu_wait_ms_ = 0, t_peer_wait_ms_ = 0, t_gpu_wait_ms_ = 0;
    int64_t n_peer_rows_ = 0, n_cpu_rows_ = 0;   // a prompt's expert rows the second card and the CPU computed   // [tier layer] the experts the second card computes in this chunk (ringed)

    void issue_engram_layer(size_t e) {
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.n_cols(), W = en.row_values;
        Prefetch& p = pf_[e];
        p.valid.assign((size_t) pf_R_, 1.f);
        p.at.assign((size_t) pf_R_, -1);
        for (int t = 0; t < pf_R_; ++t)
            if (early_of_[(size_t) t] >= 0) p.valid[(size_t) t] = early_[(size_t) early_of_[(size_t) t]].valid;
        std::vector<uint32_t> ids(pf_own_.size() * n_cols);
        for (size_t i = 0; i < pf_own_.size(); ++i) {
            const int t = pf_own_[i];
            const int64_t pos = pf_pos0_ + t;
            const int32_t p1 = pos >= 1 ? hist_[(size_t) pos - 1] : -1, p2 = pos >= 2 ? hist_[(size_t) pos - 2] : -1;
            engram_ids(en, (int) e, hist_[(size_t) pos], p1, p2, pos, false, ids.data() + i * n_cols, p.valid[(size_t) t]);
            p.at[(size_t) t] = (int) i;
        }
        if (pf_own_.empty()) return;
        p.raw.resize(pf_own_.size() * n_cols * W);
        p.tk = m_.engram_reader().issue(ids.data(), ids.size(), p.raw.data());
        p.issued = true;
    }

    void prefetch_next_chunk_engram() {
        const EngramInfo& en = m_.pack().engram;
        if (en.layers.empty() || next_chunk_R_ <= 0 || !next_chunk_toks_) return;
        const int n_cols = en.n_cols(), W = en.row_values, R = next_chunk_R_;
        const int64_t pos0 = next_chunk_pos0_;
        const int32_t* toks = next_chunk_toks_;
        Prefetch& p = next_pf_;
        p = Prefetch{};
        p.valid.assign((size_t) R, 1.f);
        p.at.resize((size_t) R);
        std::vector<uint32_t> ids((size_t) R * n_cols);
        for (int t = 0; t < R; ++t) {
            const int64_t pos = pos0 + t;
            const int32_t p1 = t >= 1 ? toks[t - 1] : (pos >= 1 && (size_t) (pos - 1) < hist_.size() ? hist_[(size_t) pos - 1] : -1);
            const int32_t p2 = t >= 2 ? toks[t - 2] : (pos >= 2 && (size_t) (pos - 2) < hist_.size() ? hist_[(size_t) pos - 2] : -1);
            engram_ids(en, 0, toks[t], p1, p2, pos, false, ids.data() + (size_t) t * n_cols, p.valid[(size_t) t]);
            p.at[(size_t) t] = t;
        }
        p.raw.resize((size_t) R * n_cols * W);
        p.tk = m_.engram_reader().issue(ids.data(), ids.size(), p.raw.data());
        p.issued = true;
        next_pf_pos0_ = pos0;
        next_pf_R_ = R;
    }

    void drain_next_engram() {
        std::string ignore;
        if (next_pf_.issued && !next_pf_.collected) m_.engram_reader().collect(next_pf_.tk, ignore);
        next_pf_ = Prefetch{};
        next_pf_pos0_ = 0;
        next_pf_R_ = 0;
    }

    void prefetch_engram(int64_t pos0, int R) {
        const EngramInfo& en = m_.pack().engram;
        early_of_.assign((size_t) R, -1);
        pf_own_.clear();
        pf_own_.reserve((size_t) R);
        for (int t = 0; t < R; ++t) {
            const int64_t pos = pos0 + t;
            const int32_t tok = hist_[(size_t) pos], p1 = pos >= 1 ? hist_[(size_t) pos - 1] : -1, p2 = pos >= 2 ? hist_[(size_t) pos - 2] : -1;
            for (size_t k = 0; k < early_.size() && early_of_[(size_t) t] < 0; ++k) {
                const EarlyRow& er = early_[k];
                if (er.pos == pos && er.tok == tok && er.p1 == p1 && er.p2 == p2) early_of_[(size_t) t] = (int) k;
            }
            if (early_of_[(size_t) t] < 0) pf_own_.push_back(t);
        }
        pf_pos0_ = pos0;
        pf_R_ = R;
        pf_.assign(en.layers.size(), Prefetch());
        if (en.layers.empty()) return;
        if (R > kMaxWindow) {
            // For prompt chunks, issue only the first Engram layer (layer 1) before layer 0 so layer 0 launches on the GPU
            // immediately; later Engram layers (11, 21, 31) are staggered after the preceding Engram layer completes.
            if (next_pf_.issued && next_pf_pos0_ == pos0 && next_pf_R_ == R && pf_own_.size() == (size_t) R) {
                pf_[0] = std::move(next_pf_);
                next_pf_ = Prefetch{};
                next_pf_pos0_ = 0;
                next_pf_R_ = 0;
            } else {
                if (next_pf_.issued) drain_next_engram();
                issue_engram_layer(0);
            }
            return;
        }
        for (size_t e = 0; e < en.layers.size(); ++e) issue_engram_layer(e);
    }
    // Waits for the reads still in flight (their buffers are ours).
    void drain_prefetch() {
        std::string ignore;
        for (Prefetch& p : pf_)
            if (p.issued && !p.collected) m_.engram_reader().collect(p.tk, ignore);
        pf_.clear();
        settle_early();
    }
    // Every Engram layer's rows of window row (pos, tok) after p1 and p2, in one ticket.
    void issue_early(int64_t pos, int32_t tok, int32_t p1, int32_t p2) {
        const EngramInfo& en = m_.pack().engram;
        if (en.layers.empty() || early_.size() >= (size_t) kMaxWindow) return;
        const int n_cols = en.n_cols(), W = en.row_values, ne = (int) en.layers.size();
        EarlyRow r;
        r.pos = pos;
        r.tok = tok;
        r.p1 = p1;
        r.p2 = p2;
        std::vector<uint32_t> ids((size_t) ne * n_cols);
        for (int e = 0; e < ne; ++e) engram_ids(en, e, tok, p1, p2, pos, false, ids.data() + (size_t) e * n_cols, r.valid);
        r.raw.resize((size_t) ne * n_cols * W);
        r.tk = m_.engram_reader().issue(ids.data(), ids.size(), r.raw.data());
        early_.push_back(std::move(r));
    }
    // The drafter starts the window at `pos`: its first row, the anchor, has all it needs.
    void early_window(int32_t anchor, int64_t pos) {
        settle_early();
        if (pos > (int64_t) hist_.size()) return;
        early_pos_ = pos;
        early_tok_[0] = anchor;
        issue_early(pos, anchor, pos >= 1 ? hist_[(size_t) pos - 1] : -1, pos >= 2 ? hist_[(size_t) pos - 2] : -1);
    }
    // The heads made draft j - 1, window row j's token (DflyRunner::finish's on_row: the card runs the next head meanwhile).
    void early_draft_row(int j, int32_t tok) {
        if (early_pos_ < 0 || j < 1 || j >= kMaxWindow) return;
        early_tok_[j] = tok;
        const int64_t pos = early_pos_ + j;
        const int32_t p2 = j >= 2 ? early_tok_[j - 2] : early_pos_ >= 1 ? hist_[(size_t) early_pos_ - 1] : -1;
        issue_early(pos, tok, early_tok_[j - 1], p2);
    }
    // The early rows' reads land (their buffers are ours) and are dropped.
    void settle_early() {
        std::string ignore;
        for (EarlyRow& r : early_)
            if (!r.collected) m_.engram_reader().collect(r.tk, ignore);
        early_.clear();
        early_pos_ = -1;
    }

    bool engram_step(int l, int64_t pos0, int R, const int32_t* tokens, std::string& err, int off = 0) {
        const EngramInfo& en = m_.pack().engram;
        int e = -1;
        for (size_t k = 0; k < en.layers.size(); ++k)
            if (en.layers[k] == l) e = (int) k;
        if (e < 0) return true;
        // The prompt line reports a prompt, so a decode that follows one adds nothing to it.
        const bool time_prompt = big_.rows != 0;
        struct Lap {
            double* acc;
            double start;
            ~Lap() { if (acc) *acc += now_ms() - start; }
        } lap{time_prompt ? &t_eng_ms_ : nullptr, time_prompt ? now_ms() : 0};
        const auto collect = [&](ngram::PleReader::Ticket ticket) {
            Lap wait{time_prompt ? &t_eng_read_ms_ : nullptr, time_prompt ? now_ms() : 0};
            return m_.engram_reader().collect(ticket, err);
        };
        const int n_cols = en.n_cols(), W = en.row_values;
        const size_t row_bytes = (size_t) n_cols * W;
        // Each step writes its own slice of h_eraw_ / h_evalid_, so only the first step of an Engram layer waits on the
        // previous Engram layer's upload (which ran several layers earlier and has already landed).
        if (off == 0 && eng_ev_) core::window_sync::host_sync(eng_ev_);
        Prefetch* pf = (size_t) e < pf_.size() ? &pf_[(size_t) e] : nullptr;
        std::vector<uint8_t> own_raw;
        const uint8_t* raw = nullptr;
        float* h_val = h_evalid_ + off;
        const float* d_val = d_evalid_ + off;
        uint8_t* h_dst = h_eraw_ + (size_t) off * row_bytes;
        const uint8_t* d_dst = d_eraw_ + (size_t) off * row_bytes;
        bool all_pf = pf != nullptr;
        if (pf) {
            if (pf->issued && !pf->collected) {
                if (!collect(pf->tk)) return false;
                pf->collected = true;
            }
            for (int t = 0; t < R; ++t) {
                const int k = early_of_[(size_t) (off + t)];
                if (k >= 0) {
                    all_pf = false;
                    if (!early_[(size_t) k].collected) {
                        if (!collect(early_[(size_t) k].tk)) return false;
                        early_[(size_t) k].collected = true;
                    }
                }
                h_val[t] = pf->valid[(size_t) (off + t)];
            }
        } else {
            std::vector<uint32_t> ids((size_t) R * n_cols);
            for (int t = 0; t < R; ++t) {
                const int64_t pos = row_pos(pos0 - off, off + t);
                const std::vector<int32_t>& hist = row_hist(off + t);
                const int32_t p1 = pos >= 1 ? hist[(size_t) pos - 1] : -1, p2 = pos >= 2 ? hist[(size_t) pos - 2] : -1;
                float valid = 1.f;
                engram_ids(en, e, tokens[t], p1, p2, pos, false, ids.data() + (size_t) t * n_cols, valid);
                h_val[t] = valid;
            }
            own_raw.resize((size_t) R * row_bytes);
            ngram::PleReader& rd = m_.engram_reader();
            const ngram::PleReader::Ticket tk = rd.issue(ids.data(), ids.size(), own_raw.data());
            if (!collect(tk)) return false;
            raw = own_raw.data();
        }
        // Pack the raw E4M3 rows into pinned staging (1/4 the bytes of fp32) and run E4M3 dequant + RMSNorm on the GPU.
        const double norm_start = time_prompt ? now_ms() : 0;
        if (!pf) {
            std::memcpy(h_dst, raw, (size_t) R * row_bytes);
        } else if (all_pf && R > 0) {
            std::memcpy(h_dst, pf->raw.data() + (size_t) pf->at[(size_t) off] * row_bytes, (size_t) R * row_bytes);
        } else {
            for (int t = 0; t < R; ++t) {
                const int k = early_of_[(size_t) (off + t)];
                const uint8_t* src = k >= 0 ? early_[(size_t) k].raw.data() + (size_t) e * row_bytes
                                            : pf->raw.data() + (size_t) pf->at[(size_t) (off + t)] * row_bytes;
                std::memcpy(h_dst + (size_t) t * row_bytes, src, row_bytes);
            }
        }
        if (time_prompt) t_eng_norm_ms_ += now_ms() - norm_start;
        const size_t copy_bytes = (size_t) R * row_bytes;
        if (copy_bytes % 4 == 0) put_f32((float*) eraw_, (const float*) h_dst, (const float*) d_dst, (int64_t) (copy_bytes / 4));
        else cudaMemcpyAsync(eraw_, h_dst, copy_bytes, cudaMemcpyHostToDevice, stream_);
        put_f32(evalid_, h_val, d_val, R);
        if (!eng_ev_) cudaEventCreateWithFlags(&eng_ev_, cudaEventDisableTiming);
        cudaEventRecord(eng_ev_, stream_);
        engram_norm_e4m3(eraw_, F(l, "engram_lookup_norm.weight"), evalid_, R, n_cols, W, erows_, stream_);
        if (off == 0) q8_sc_reset();
        gemm(T(l, "engram_kv.weight"), erows_, ekv_, n_cols * W, 5 * g_.n_embd, R);
        EngramArgs a;
        a.n_embd = g_.n_embd;
        engram_apply(ekv_, F(l, "engram_kv_b.weight"), F(l, "engram_gate.weight"), F(l, "engram_pre_gamma.weight"),
                     F(l, "engram_hc_scale.weight"), evalid_, R, a, X_, stream_);
        return true;
    }

    bool ffn(int l, int R, std::string& err, bool fuse_tail = false) {
        q8_sc_reset();
        const int E = g_.n_embd;
        if (l < g_.n_dense) {
            float *xn0 = xn_, *ml0 = mlp_;
            const DevTensor* wg = T(l, "ffn_gate.weight");
            const DevTensor* wu = T(l, "ffn_up.weight");
            const DevTensor* wdn = T(l, "ffn_down.weight");
            for (int off = 0; off < R; off += arows_) {
                const int n = std::min(arows_, R - off);
                xn_ = xn0 + (size_t) off * E;
                mlp_ = ml0 + (size_t) off * E;
                float *gate = gu_, *up = gu_ + (size_t) n * g_.n_ff;
                if (!win(n) && xq_xn_ && q8_ok(wg, E, g_.n_ff, n) && q8_ok(wu, E, g_.n_ff, n)) {
                    namespace q8 = basalt::prefill::q8;
                    q8::quantize(xn_, n, E, E, xq_xn_, stream_);
                    const q8::Segment segs[2] = {
                        {static_cast<const int8_t*>(wg->ptr), g_.n_ff, q8_sc_get(wg, E, g_.n_ff), gate, g_.n_ff},
                        {static_cast<const int8_t*>(wu->ptr), g_.n_ff, q8_sc_get(wu, E, g_.n_ff), up, g_.n_ff},
                    };
                    q8::gemm_segmented(segs, 2, E, xq_xn_, n, q8::Epilogue::Store, stream_);
                } else if (win(n) && q8p_pair(wg, wu)) {
                    quant_n(n);
                    q8p_mmvq_pair(wg, wu, xq_n_, gate, g_.n_ff, up, g_.n_ff, E, n);
                } else {
                    quant_n(n);
                    gemm_n(wg, gate, g_.n_ff, n);
                    gemm_n(wu, up, g_.n_ff, n);
                }
                namespace mmq = basalt::prefill::mmq;
                if (!win(n) && q8_ok(wdn, g_.n_ff, E, n)) {
                    namespace q8 = basalt::prefill::q8;
                    swiglu_q8_planes(gate, up, n, g_.n_ff, mmq_xq_, stream_);
                    q8::gemm(static_cast<const int8_t*>(wdn->ptr), q8_sc_get(wdn, g_.n_ff, E),
                             E, g_.n_ff, mmq_xq_, n, mlp_, E, q8::Epilogue::Store, stream_);
                } else if (n > kMaxWindow && !wdn->q8_planes && mmq::built() && mmq::fits(wdn->type, E) && g_.n_ff % 4 == 0 && g_.n_ff <= 16384) {
                    if (loaded_.insert({(int) wdn->type + 100 * card_, E}).second) mmq::load(wdn->type, E);
                    mmq::swiglu_clamped_quantize(gate, up, mmq_xq_, wdn->type, n, g_.n_ff, 0.0f, stream_, nullptr,
                                                 /*exact_exp=*/true);
                    gemm_mmq_q8(wdn, mmq_xq_, mlp_, g_.n_ff, E, n);
                } else {
                    bk::swiglu_scaled(gate, up, nullptr, nullptr, h_, n, g_.n_ff, g_.n_ff, stream_);
                    gemm(wdn, h_, mlp_, g_.n_ff, E, n);
                }
            }
            xn_ = xn0;
            mlp_ = ml0;
            return true;
        }
        return moe(l, R, err, fuse_tail);
    }

    // The expert tier, opened by the first session while the model starts and shared by the rest: the sessions run one at a
    // time over the same pinned rows. With a split, every card gets the tier of its own layers, opened on its own device.
    bool ensure_tier(std::string& err) {
        if (tier_) return true;
        const int card = card_;
        Hy4Model::SharedTier& shared = m_.shared_tier(card);
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        if (!shared.tier) {
            const int rows = m_.batch_rows();
            if ((!shared.h_x && cudaHostAlloc((void**) &shared.h_x, (size_t) rows * g_.n_latent * 4, kMapped) != cudaSuccess) ||
                (!shared.h_rows && cudaHostAlloc((void**) &shared.h_rows, (size_t) rows * kMaxUsed * g_.n_latent * 4, kMapped) != cudaSuccess)) {
                cudaGetLastError();
                err = "cannot allocate the pinned expert staging";
                return false;
            }
            core::PeerExperts::set_capacity((int64_t) rows * g_.n_used);   // a batch window's entries on a second card
            auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card));
            core::ExpertTier::Reserve r;
            r.copies = kModuleRoom;
            r.homes = kPromptRoom + kModuleRoom;
            r.beside_homes = 1ull << 30;
            r.modules = kModuleRoom;
            core::LoadPlan* reads = m_.planning();
            if (reads == nullptr) {
                err = "the expert tier opens only while the model starts";
                return false;
            }
            if (!t->open(r, shared.h_rows, *reads, err)) return false;
            if (t->pool() && t->pool()->groups() == 0) t->pool()->split_by_groups(platform::cpu_l3_groups());   // the split's
            // two tiers share one pool: the first tier to open pins it, the second joins it
            shared.tier = std::move(t);
        }
        tier_ = shared.tier;
        h_x_ = shared.h_x;
        h_rows_ = shared.h_rows;
        if (cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_x_, h_x_, 0) != cudaSuccess) {
            err = "cannot map the expert rows";
            return false;
        }
        return true;
    }

    // The latent MoE of a layer over its R normed rows: the router and routed_down and the shared expert for all rows, the
    // routed experts in groups of up to 8 rows (the tier places them: the card's slots and the second cards' on the GPUs, the rest
    // on the CPU), then routed_up.
    bool moe(int l, int R, std::string& err, bool fuse_tail = false) {
        const int E = g_.n_embd, K = g_.n_used, L = g_.n_latent;
        const int tl = l - tier_lo_c_;   // the tier's layer
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, L, g_.n_ff_exp);
        if (lay.bytes != el.blob_bytes) {
            err = "layer " + std::to_string(l) + "'s expert blob size does not match the layout";
            return false;
        }
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = K;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        const bool prompt = !win(R) && basalt::prefill::mmq::built();
        moe_head(l, R, prompt);
        if (prompt) {
            if (!moe_prompt(l, tl, R, lay, err)) return false;
        } else if (!bsegs_.empty()) {   // a batch window's rows in one group
            if (!moe_group(l, tl, lay, 0, R, err)) return false;
        } else {
            for (int g0 = 0; g0 < R; g0 += kMaxWindow)
                if (!moe_group(l, tl, lay, g0, std::min(kMaxWindow, R - g0), err)) return false;
        }
        if (diag(l)) dump("moe_lat-" + std::to_string(l), lat_out_, (int64_t) R * L);
        if (diag(l)) dump("xlat-" + std::to_string(l), xlat_, (int64_t) R * L);
        if (fuse_tail) gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, R);
        else moe_tail(l, R);
        return true;
    }

    // The router, routed_down and, for a window, its first group to the host; the shared expert behind them, which runs while
    // the host places the experts. No position in it: a decode window replays it from a graph.
    void moe_head(int l, int R, bool prompt) {
        namespace mmq = basalt::prefill::mmq;
        const int E = g_.n_embd, K = g_.n_used, L = g_.n_latent;
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = K;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        const bool lossy = lossy_ && !prompt;
        if (lossy) {   // a decode window with the lossy routing flags: the experts the GPUs hold
            ra.held = lossy_->held_tabs(l - tier_lo_c_);
            ra.prior = lossy_->route_prior();
        }
        const DevTensor* gate = T(l, "ffn_gate_inp.weight");
        if (gate->type == 30)
            bk::router_bf16(xn_, (const uint16_t*) gate->ptr, F(l, "exp_probs_b.bias"), R, ra, rlog_, ids_, rw_, stream_);
        else
            bk::router(xn_, (const float*) gate->ptr, F(l, "exp_probs_b.bias"), R, ra, rlog_, ids_, rw_, stream_);
        if (lossy && lossy_->route_tail_skip() > 0)   // each group of rows the tier places together
            for (int g0 = 0; g0 < R; g0 += kMaxWindow)
                bk::route_tail_skip(ids_ + (size_t) g0 * K, rw_ + (size_t) g0 * K, ra.held, std::min(kMaxWindow, R - g0) * K, K,
                                    lossy_->route_tail_skip(), g_.n_expert, lossy_->route_counts(), stream_);
        const bool fp4_head_skip = prompt && fp4_all_main(l, R);
        if (prompt && hid_pin_ && !fp4_head_skip) {   // overlap router ids D2H on high-priority ids_st_ with routed_down + quantize(xlat_) + shared expert
            cudaEventRecord(ids_ev_, stream_);
            cudaStreamWaitEvent(ids_st_, ids_ev_, 0);
            cudaMemcpyAsync(hid_pin_, ids_, (size_t) R * K * 4, cudaMemcpyDeviceToHost, ids_st_);
            cudaEventRecord(ids_done_, ids_st_);
        }
        float *sg = gu_, *su = gu_ + (size_t) R * g_.n_ff_exp;
        const DevTensor* wrd = T(l, "ffn_routed_down.weight");
        const DevTensor* wsg = T(l, "ffn_gate_shexp.weight");
        const DevTensor* wsu = T(l, "ffn_up_shexp.weight");
        if (prompt && q8_ok(wrd, E, L, R) && q8_ok(wsg, E, g_.n_ff_exp, R) && q8_ok(wsu, E, g_.n_ff_exp, R)) {
            namespace q8 = basalt::prefill::q8;
            uint16_t* sc_rd = q8_sc_get(wrd, E, L);
            uint16_t* sc_sg = q8_sc_get(wsg, E, g_.n_ff_exp);
            uint16_t* sc_su = q8_sc_get(wsu, E, g_.n_ff_exp);
            const int max_r = q8_max_rows(E);
            for (int r0 = 0; r0 < R; r0 += max_r) {
                const int nb = std::min(max_r, R - r0);
                q8::quantize(xn_ + (size_t) r0 * E, nb, E, E, mmq_xq_, stream_);
                const q8::Segment segs[3] = {
                    {static_cast<const int8_t*>(wrd->ptr), L, sc_rd, xlat_ + (size_t) r0 * L, L},
                    {static_cast<const int8_t*>(wsg->ptr), g_.n_ff_exp, sc_sg, sg + (size_t) r0 * g_.n_ff_exp, g_.n_ff_exp},
                    {static_cast<const int8_t*>(wsu->ptr), g_.n_ff_exp, sc_su, su + (size_t) r0 * g_.n_ff_exp, g_.n_ff_exp},
                };
                q8::gemm_segmented(segs, 3, E, mmq_xq_, nb, q8::Epilogue::Store, stream_);
            }
        } else if (prompt && xq_xn_ && !wrd->q8_planes && !wsg->q8_planes && !wsu->q8_planes &&
                   wrd->type == wsg->type && wrd->type == wsu->type &&
                   mmq::fits(wrd->type, L) && mmq::fits(wsg->type, g_.n_ff_exp)) {
            if (loaded_.insert({(int) wrd->type + 100 * card_, L}).second) mmq::load(wrd->type, L);
            if (loaded_.insert({(int) wsg->type + 100 * card_, g_.n_ff_exp}).second) mmq::load(wsg->type, g_.n_ff_exp);
            for (int r0 = 0; r0 < R; r0 += arows_) {
                const int nb = std::min(arows_, R - r0);
                mmq::quantize(xn_ + (size_t) r0 * E, nullptr, xq_xn_, wrd->type, E, E, nb, stream_);
                gemm_mmq_q8(wrd, xq_xn_, xlat_ + (size_t) r0 * L, E, L, nb);
                gemm_mmq_q8(wsg, xq_xn_, sg + (size_t) r0 * g_.n_ff_exp, E, g_.n_ff_exp, nb);
                gemm_mmq_q8(wsu, xq_xn_, su + (size_t) r0 * g_.n_ff_exp, E, g_.n_ff_exp, nb);
            }
        } else {
            quant_n(R);
            gemm_n(wrd, xlat_, L, R);
            if (!prompt) publish(0, bsegs_.empty() ? std::min(kMaxWindow, R) : R);   // a batch window's rows in one group
            if (win(R) && q8p_pair(wsg, wsu)) {
                q8p_mmvq_pair(wsg, wsu, xq_n_, sg, g_.n_ff_exp, su, g_.n_ff_exp, E, R);
            } else if (win(R) && E == 3072 && wsg->type == 8 && wsu->type == 8 && !wsg->q8_planes && !wsu->q8_planes) {
                const Q8xMat mats[2] = {
                    {wsg->ptr, xq_n_, sg, g_.n_ff_exp},
                    {wsu->ptr, xq_n_, su, g_.n_ff_exp},
                };
                q8x_rows(mats, 2, E, R);
            } else {
                gemm_n(wsg, sg, g_.n_ff_exp, R);
                gemm_n(wsu, su, g_.n_ff_exp, R);
            }
        }
        if (prompt && xq_lat_ && !fp4_head_skip) {
            const ExpertLayer& el = m_.pack().experts[(size_t) l];
            mmq::quantize(xlat_, nullptr, xq_lat_, el.gu_type, L, L, R, stream_);
        }
        const DevTensor* wsdn = T(l, "ffn_down_shexp.weight");
        if (prompt && q8_ok(wsdn, g_.n_ff_exp, E, R)) {
            namespace q8 = basalt::prefill::q8;
            uint16_t* sc_dn = q8_sc_get(wsdn, g_.n_ff_exp, E);
            const int max_r = q8_max_rows(g_.n_ff_exp);
            for (int r0 = 0; r0 < R; r0 += max_r) {
                const int nb = std::min(max_r, R - r0);
                swiglu_q8_planes(sg + (size_t) r0 * g_.n_ff_exp, su + (size_t) r0 * g_.n_ff_exp,
                                 nb, g_.n_ff_exp, mmq_xq_, stream_);
                q8::gemm(static_cast<const int8_t*>(wsdn->ptr), sc_dn, E, g_.n_ff_exp, mmq_xq_, nb,
                         sh_ + (size_t) r0 * E, E, q8::Epilogue::Store, stream_);
            }
        } else if (prompt && !wsdn->q8_planes && mmq::fits(wsdn->type, E) && g_.n_ff_exp % 4 == 0 && g_.n_ff_exp <= 16384) {
            if (loaded_.insert({(int) wsdn->type + 100 * card_, E}).second) mmq::load(wsdn->type, E);
            for (int r0 = 0; r0 < R; r0 += arows_) {
                const int nb = std::min(arows_, R - r0);
                mmq::swiglu_clamped_quantize(sg + (size_t) r0 * g_.n_ff_exp, su + (size_t) r0 * g_.n_ff_exp, mmq_xq_,
                                             wsdn->type, nb, g_.n_ff_exp, 0.0f, stream_, nullptr, /*exact_exp=*/true);
                gemm_mmq_q8(wsdn, mmq_xq_, sh_ + (size_t) r0 * E, g_.n_ff_exp, E, nb);
            }
        } else {
            bk::swiglu_scaled(sg, su, nullptr, nullptr, h_, R, g_.n_ff_exp, g_.n_ff_exp, stream_);
            gemm(wsdn, h_, sh_, g_.n_ff_exp, E, R);
        }
    }
    void moe_tail(int l, int R) {
        gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, R);
        add_vectors(moe_out_, sh_, mlp_, R * g_.n_embd, stream_);
    }

    // ---- CUDA graphs of a decode window's layers: the stretches with no position in them, captured once per layer and row
    // count and replayed (the launches of a token were ~2,200 one by one, and the host's launch rate set the pace).
    std::vector<cudaGraphExec_t> gx_;   // [(R - 1) * n_layers * 3 + l * 3 + part]: this session's own windows' (its caches)
    bool graphs_ = false;               // this run_rows replays them (a decode window, no dumps, no picture)
    template <class Fn>
    bool replay(int l, int R, int part, Fn&& body, std::string& err) {
        if (gx_.empty()) own_solo_graphs();
        return replay_in(gx_, kMaxWindow, l, R, part, body, err);
    }
    // a batch window's row count rounded up to its graphs' bucket: its own rows up to a session's window, then multiples of 8
    // (the rows past the window's run the graphs' row-wise kernels and are never read)
    static int bucket(int R) { return R <= kMaxWindow ? R : (R + kMaxWindow - 1) / kMaxWindow * kMaxWindow; }
    template <class Fn>
    bool replay_in(std::vector<cudaGraphExec_t>& set, int max_rows, int l, int R, int part, Fn&& body, std::string& err) {
        if (set.empty()) set.assign((size_t) max_rows * g_.n_layers * 3, nullptr);
        cudaGraphExec_t& ex = set[((size_t) (R - 1) * g_.n_layers + l) * 3 + part];
        if (!ex) {
            // instantiating can wait for the card, and any pending MoE group (CPU experts, peer, or file reads) leaves
            // the card spinning on its word: join it before capturing
            if (pend_.on && !join_moe(err)) return false;
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                err = "cannot begin a graph capture";
                return false;
            }
            {
                bk::PdlScope pdl(true, /*first_plain=*/true);
                body();
            }
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream_, &g);
            const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&ex, g, 0) : ce;
            if (g) cudaGraphDestroy(g);
            if (ci != cudaSuccess) {
                ex = nullptr;
                err = std::string("graph capture: ") + cudaGetErrorString(ci);
                return false;
            }
        }
        return core::window_sync::timed_graph_launch(ex, stream_) == cudaSuccess || (err = "a graph launch failed", false);
    }

    // A decode window's MoE layer: the attention's query part, the hyper-connection collapse and norm before it (graph 0);
    // the cells and the cache rows (by position); the attention's output, its expansion, the FFN's collapse, the router,
    // routed_down, the doorbell and the shared expert (graph 1); the experts (placed by the host); routed_up and the FFN's
    // expansion (graph 2). The same kernels in the same order as the direct path.
    bool layer_replayed(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err) {
        const int E = g_.n_embd;
        const int tl = l - tier_lo_c_;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
        if (lay.bytes != el.blob_bytes) {
            err = "layer " + std::to_string(l) + "'s expert blob size does not match the layout";
            return false;
        }
        float *xa = X_, *xb = Xn_;
        if (g_.swa[(size_t) l]) {   // a sliding-window layer's attention is one graph: its row spans come from pos_d_ on the card
            const uint32_t seq0 = sc_->seq_want;
            if (!replay(l, R, 0, [&] {
                    bk::hc_mixes_plain(xa, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
                    bk::hc_pre_rms_norm(xa, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
                    std::string e;
                    attention_step(l, pos0, R, 0, e, kQuery | kCells | kDevMeta | kOutput | kRaw);
                    add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, R, E, xb, stream_);
                    bk::hc_mixes_plain(xb, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
                    bk::hc_pre_rms_norm(xb, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
                    moe_head(l, R, false);
                }, err))
                return false;
            sc_->seq_want = seq0 + 1;
        } else {
        if (!replay(l, R, 0, [&] {
                bk::hc_mixes_plain(xa, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
                bk::hc_pre_rms_norm(xa, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
                std::string e;
                attention_step(l, pos0, R, 0, e, kQuery);
            }, err))
            return false;
        if (!attention_step(l, pos0, R, 0, err, kCells)) return false;
        const uint32_t seq0 = sc_->seq_want;
        if (!replay(l, R, 1, [&] {
                std::string e;
                attention_step(l, pos0, R, 0, e, kOutput | kRaw);
                add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, R, E, xb, stream_);
                bk::hc_mixes_plain(xb, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
                bk::hc_pre_rms_norm(xb, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
                moe_head(l, R, false);
            }, err))
            return false;
        sc_->seq_want = seq0 + 1;   // the doorbell in the graph rings once a replay
        }
        std::swap(X_, Xn_);
        if (!moe_group(l, tl, lay, 0, R, err)) return false;
        xa = X_;
        xb = Xn_;
        if (!replay(l, R, 2, [&] {
                gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, R);
                add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, R, E, xb, stream_);
            }, err))
            return false;
        std::swap(X_, Xn_);
        return true;
    }

    // A batch window's MoE layer: graph 0 (the attention's collapse, norm and query products: no position, no session), the
    // cells, the cache rows and the attention per segment over each session's caches, graph 1 (the attention's output, its
    // expansion, the FFN's collapse, the router, routed_down, the doorbell and the shared expert), the experts, graph 2. The
    // graphs hold no session's state, so they are keyed by the row count alone. The same kernels in the same order as a solo
    // window's layer, per row.
    bool layer_batched(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err) {
        const int E = g_.n_embd;
        const int tl = l - tier_lo_c_;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
        if (lay.bytes != el.blob_bytes) {
            err = "layer " + std::to_string(l) + "'s expert blob size does not match the layout";
            return false;
        }
        const int Rb = bucket(R);   // the graphs' rows; the cells, the attention and the experts take the window's own
        float *xa = X_, *xb = Xn_;
        if (!replay_in(sc_->gbx, m_.batch_rows(), l, Rb, 0, [&] {
                bk::hc_mixes_plain(xa, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), Rb, 8, hc, hcws_, coef_, stream_);
                bk::hc_pre_rms_norm(xa, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), Rb, E, g_.rms_eps, cur_, xn_, stream_);
                std::string e;
                attention_step(l, pos0, Rb, 0, e, kQuery);
            }, err))
            return false;
        if (!attention_step(l, pos0, R, 0, err, kCells | kAttend)) return false;
        const uint32_t seq0 = sc_->seq_want;
        if (!replay_in(sc_->gbx, m_.batch_rows(), l, Rb, 1, [&] {
                std::string e;
                attention_step(l, pos0, Rb, 0, e, kOutput | kTail | kRaw);
                add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, Rb, E, xb, stream_);
                bk::hc_mixes_plain(xb, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), Rb, 8, hc, hcws_, coef_, stream_);
                bk::hc_pre_rms_norm(xb, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), Rb, E, g_.rms_eps, cur_, xn_, stream_);
                moe_head(l, Rb, false);
            }, err))
            return false;
        sc_->seq_want = seq0 + 1;   // the doorbell in the graph rings once a replay
        std::swap(X_, Xn_);
        if (!moe_group(l, tl, lay, 0, R, err)) return false;
        xa = X_;
        xb = Xn_;
        if (!replay_in(sc_->gbx, m_.batch_rows(), l, Rb, 2, [&] {
                gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, Rb);
                add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, Rb, E, xb, stream_);
            }, err))
            return false;
        std::swap(X_, Xn_);
        return true;
    }

    // Whether layer `l` can run its prompt routed experts on the GPU-grouped 2-term W4A8 FP4 tensor-core kernels.
    bool fp4_bufs_fit(int R) const {
        namespace fp4 = basalt::prefill::fp4;
        const int64_t np = (int64_t) R * g_.n_used;
        const size_t out_b = ((size_t) np * std::max(g_.n_ff_exp, g_.n_latent) * 2 + 255) & ~(size_t) 255;
        const size_t a4h_b = (fp4::a4_bytes(np, 2 * g_.n_ff_exp, g_.n_expert) + 255) & ~(size_t) 255;
        const size_t a4x_b = (2 * fp4::token_bytes(R, g_.n_latent) + 255) & ~(size_t) 255;
        if (a4x_b > h_bytes_) return false;
        return out_b + a4h_b <= pair_rows_bytes_ || (out_b <= pair_rows_bytes_ && a4h_b <= gu_bytes_);
    }
    bool layer_fp4_prompt(int l, int R) const {
        if (R < kFp4MinRows || !fp4_bounds_ || !fp4_blobs_[0] || !h_fp4_blobs_[0] || !tier_ || g_.n_expert > 512) return false;
        const int tl = l - tier_lo_c_;
        if (tier_->share_for(tl)) return false;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        if (el.gu_type != kTypeNvfp4 || el.d_type != kTypeNvfp4) return false;
        return fp4_bufs_fit(R);
    }
    bool fp4_all_main(int l, int R) const {
        if (!layer_fp4_prompt(l, R) || !tier_->all_on_main()) return false;
        const int tl = l - tier_lo_c_;
        for (int e = 0; e < g_.n_expert; ++e)
            if (!tier_->locate(tl, e).dev) return false;
        return true;
    }

    // GPU-grouped 2-term W4A8 FP4 routed experts (all NE experts in one launch, zero host sync on router ids).
    void moe_prompt_fp4(int l, int tl, int R, const kernels::NativeExpertLayout& lay, const uint8_t* const* ptrs, bool ringed) {
        namespace fp4 = basalt::prefill::fp4;
        const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        cudaStream_t st = stream_;
        const int slot = tl & 1;
        const double t1 = now_ms();
        cudaEventSynchronize(h_done_[slot]);
        for (int e = 0; e < NE; ++e) h_fp4_blobs_[slot][e] = (unsigned long long) (uintptr_t) ptrs[e];
        if (ringed) cudaStreamWaitEvent(st, ring_copied_[slot], 0);
        cudaMemcpyAsync(fp4_blobs_[slot], h_fp4_blobs_[slot], (size_t) NE * sizeof(unsigned long long), cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[slot], st);

        const int64_t np = (int64_t) R * K;
        const size_t out_b = ((size_t) np * std::max(F, L) * 2 + 255) & ~(size_t) 255;
        const size_t a4h_b = (fp4::a4_bytes(np, 2 * F, NE) + 255) & ~(size_t) 255;
        uint16_t* h16 = reinterpret_cast<uint16_t*>(pair_rows_);
        void* a4h = (out_b + a4h_b <= pair_rows_bytes_)
                        ? (reinterpret_cast<uint8_t*>(pair_rows_) + out_b)
                        : reinterpret_cast<uint8_t*>(gu_);
        void* a4x = h_;

        fp4::quantize_tokens(xlat_, R, L, L, a4x, fp4_gsx_, st, /*two=*/true);
        bk::moe_sort(ids_, R, K, NE, fp4_sort_scr_, fp4_bounds_, fp4_tok_, fp4_dst_, fp4_exp_, st);
        fp4::plan_blocks(fp4_bounds_, NE, fp4_tile_off_, fp4_blk_off_, st);

        fp4::Product gu;
        gu.blobs = fp4_blobs_[slot];
        gu.blk_off = fp4_blk_off_;
        gu.blocks = fp4::max_blocks(np, NE);
        gu.n = NE;
        gu.w_rows = 2 * F;
        gu.w_cols = L;
        gu.a4 = a4x;
        gu.gs = fp4_gsx_;
        gu.bounds = fp4_bounds_;
        gu.ids = fp4_tok_;
        gu.tokens = R;
        gu.swiglu = true;
        gu.tail_off = (size_t) el.blob_bytes - 16;
        gu.swiglu_limit = g_.clamp_exp[(size_t) l];
        gu.dst_f16 = h16;
        gu.ld_dst = F;
        gu.two = true;
        fp4::run(gu, st);

        fp4::quantize_f16(h16, fp4_bounds_, fp4_tile_off_, NE, a4h, fp4_gsh_, F, F, np, st);

        fp4::Product dn = gu;
        dn.swiglu = false;
        dn.ids = nullptr;
        dn.w_off = lay.down_off;
        dn.w_rows = L;
        dn.w_cols = F;
        dn.a4 = a4h;
        dn.gs = fp4_gsh_;
        dn.tile_off = fp4_tile_off_;
        dn.dst_f16 = h16;
        dn.dst_ids = fp4_dst_;
        dn.ld_dst = L;
        fp4::run(dn, st);

        weighted_sum_tokens_f16(h16, rw_, R, K, L, lat_out_, st);
        if (ringed) cudaEventRecord(ring_done_[slot], st);
        const double t2 = now_ms();
        t_issue_ms_ += t2 - t1;
        t_moe_ms_ += t2 - t1;
    }

    // The routed experts of a prompt chunk, by expert: each used expert's blob is staged on the card (a copy from its slot, its
    // pinned RAM or the second card), its rows (the pairs routed to it, with their activations quantised for MMQ) go through the
    // gate/up product, the clamped SwiGLU and the down product, and a pair's output row is kept for the weighted sum.
    bool moe_prompt(int l, int tl, int R, const kernels::NativeExpertLayout& lay, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        if (layer_fp4_prompt(l, R)) {
            const bool ringed = ring_ && R >= kRingRows && tier_ && ring_ready(tl, R);
            const int slot = tl & 1;
            const uint8_t* ring_base = ringed ? ring_ + (size_t) slot * (size_t) ring_cap_ * stride_ : nullptr;
            const std::vector<int32_t>& rpos = ring_pos_[slot];
            const int NE = g_.n_expert;
            const uint8_t* ptrs[512];
            bool all_gpu = true;
            for (int e = 0; e < NE; ++e) {
                const uint8_t* p = tier_->locate(tl, e).dev;
                if (!p && ringed && (size_t) e < rpos.size() && rpos[(size_t) e] >= 0)
                    p = ring_base + (size_t) rpos[(size_t) e] * stride_;
                if (!p) {
                    all_gpu = false;
                    break;
                }
                ptrs[e] = p;
            }
            if (all_gpu) {
                moe_prompt_fp4(l, tl, R, lay, ptrs, ringed);
                return true;
            }
        }
        if (!mmq::fits(el.gu_type, 2 * F) || !mmq::fits(el.d_type, L)) {
            err = "the prompt MMQ path does not cover this layer's expert formats";
            return false;
        }
        if (loaded_.insert({el.gu_type + 100 * card_, 2 * F}).second) mmq::load(el.gu_type, 2 * F);
        if (loaded_.insert({el.d_type + 100 * card_, L}).second) mmq::load(el.d_type, L);
        cudaStream_t st = stream_;
        const size_t n_pairs = (size_t) R * K;
        const double t0 = now_ms();
        if (hid_pin_) {
            cudaEventSynchronize(ids_done_);
        } else {
            hid_.resize(n_pairs);
            cudaStreamSynchronize(st);
            sc_->stage_at = 0;   // the stream has drained: what was staged is read
            basalt::core::device_copy(hid_.data(), ids_, n_pairs * 4, cudaMemcpyDeviceToHost);
        }
        const int32_t* const hids = hid_pin_ ? hid_pin_ : hid_.data();
        const double t1 = now_ms();
        t_pre_ms_ += t1 - t0;
        const int NE = g_.n_expert;
        by_off_.assign((size_t) NE + 1, 0);
        for (size_t p = 0; p < n_pairs; ++p) {
            const int32_t e = hids[p];
            if (e < 0 || e >= NE) {
                err = "the router returned expert " + std::to_string(e);
                return false;
            }
            ++by_off_[(size_t) e + 1];
        }
        for (int e = 0; e < NE; ++e) by_off_[(size_t) e + 1] += by_off_[(size_t) e];
        by_cur_ = by_off_;
        by_pairs_.resize(n_pairs);
        for (size_t p = 0; p < n_pairs; ++p) by_pairs_[(size_t) by_cur_[(size_t) hids[p]]++] = (int32_t) p;
        auto by_count = [&](int e) -> int64_t { return (int64_t) (by_off_[(size_t) e + 1] - by_off_[(size_t) e]); };
        bool ringed = ring_ && R >= kRingRows && tier_ && ring_ready(tl, R);
        // the second card's experts: in a ringed chunk the ones planned with the ring copy (their staging may have started), else
        // the ones its link prices lower for this routing
        prefill::PeerShare* share = tier_ ? tier_->share_for(tl) : nullptr;
        std::vector<uint8_t> away;
        if (share && ringed && (size_t) tl < away_.size()) away = away_[(size_t) tl];
        else if (share) away = plan_away(tl, by_off_);
        std::vector<int> used, peer;
        used.reserve((size_t) NE);
        peer.reserve((size_t) NE);
        for (int e = 0; e < NE; ++e) {
            const bool any = by_count(e) > 0;
            if (!away.empty() && away[(size_t) e]) {
                if (ringed || any) peer.push_back(e);
            } else if (any) {
                used.push_back(e);
            }
        }
        const double t2 = now_ms();
        t_build_ms_ += t2 - t1;
        const int buf = tl & 1;
        const bool pinned_host = h_tok_[buf] && h_bnd_[buf] && h_map_[buf] && h_w_gu_[buf] && h_w_dn_[buf];
        if (pinned_host) cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = pinned_host ? h_map_[buf] : (map_h_.resize(n_pairs), map_h_.data());
        size_t bnd_off = 0, ptr_off = 0;
        int64_t pos = 0;
        // a short chunk: the CPU takes RAM experts with few rows (DeepSeek's prefill_ffn rule), their rows after the second card's
        CpuShare cpu;
        if (!ringed && !plan_cpu(tl, R, by_off_, by_pairs_, used, cpu, err)) return false;
        if (!cpu.jobs.empty()) {
            int64_t at = 0;
            for (int e : used) at += by_count(e);
            for (int e : peer) at += by_count(e);
            cpu.at = at;
            for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (at + (int64_t) i);
            n_cpu_rows_ += (int64_t) cpu.pair.size();
        }
        bool peer_running = false;
        struct PeerGuard {
            prefill::PeerShare* share;
            bool& running;
            cudaStream_t st;
            ~PeerGuard() {
                if (running && share) {
                    std::string ignore;
                    share->join(st, ignore);
                    running = false;
                }
            }
        } peer_guard{share, peer_running, st};
        if (!peer.empty()) {   // its rows after the main card's
            int64_t at = 0;
            for (int e : used) at += by_count(e);
            std::vector<std::vector<int32_t>> tok(peer.size());
            std::vector<prefill::PeerShare::Expert> ex;
            ex.reserve(peer.size());
            int64_t end = at;
            for (size_t i = 0; i < peer.size(); ++i) {
                const int e = peer[i];
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                tok[i].reserve((size_t) (i1 - i0));
                for (int32_t idx = i0; idx < i1; ++idx) {
                    const int32_t p = by_pairs_[(size_t) idx];
                    tok[i].push_back(p / K);
                    map_h[(size_t) p] = (int32_t) end++;
                }
                prefill::PeerShare::Expert x1;
                x1.blob = src.peer ? src.peer : src.pinned;
                x1.on_peer = src.peer != nullptr;
                x1.tok = tok[i].data();
                x1.n = (int) tok[i].size();
                ex.push_back(x1);
            }
            if (!share->run(share_layer(tl), xlat_, R, ex, pair_rows_ + (size_t) at * L, st, err)) return false;
            peer_running = true;
            n_peer_rows_ += end - at;
        }
        if (ringed && tl + 1 < tier_n_c_ && ring_layer_[(tl + 1) & 1] == tl + 1) stage_away(tl + 1);
        auto launch = [&](Stage& B, const uint8_t* blobs, const void* const* w_gu, const void* const* w_dn, int nb, int64_t rows,
                          int64_t max_rows, const int32_t* tok_h, const int32_t* bnd_h) {
            if (pinned_host) {
                cudaMemcpyAsync(B.tok, tok_h, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(B.bounds, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
            } else {
                put_i32(B.tok, tok_h, (size_t) rows);
                put_i32(B.bounds, bnd_h, (size_t) (nb + 1));
            }
            if (xq_lat_) mmq::gather_q8(xq_lat_, R, B.tok, xq1_, rows, L, st);
            else mmq::quantize(xlat_, B.tok, xq1_, el.gu_type, L, L, rows, st);
            mmq::Product p;
            p.w = w_gu ? nullptr : blobs;
            p.w_ptrs = w_gu;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) F;
            p.w_cols = L;
            p.expert_bytes = stride_;
            p.n = nb;
            p.xq = xq1_;
            p.bounds = B.bounds;
            p.ids = pair_ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            mmq_->run(p, st);
            // an NVFP4 blob's per-expert scales (its last 16 bytes), which the MMQ products leave out
            mmq::ClampedTails tails;
            if (el.gu_type == kTypeNvfp4) {
                tails.ptrs = (const uint8_t* const*) w_gu;
                tails.blobs = w_gu ? nullptr : blobs;
                tails.stride = stride_;
                tails.tail_off = (size_t) el.blob_bytes - 16;
                tails.bounds = B.bounds;
                tails.n = nb;
            }
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, g_.clamp_exp[(size_t) l], st,
                                         el.gu_type == kTypeNvfp4 ? &tails : nullptr, /*exact_exp=*/true);
            mmq::Product d;
            d.w = w_dn ? nullptr : (blobs + lay.down_off);
            d.w_ptrs = w_dn;
            d.type = el.d_type;
            d.w_rows = L;
            d.w_cols = F;
            d.expert_bytes = stride_;
            d.n = nb;
            d.xq = xq2_;
            d.bounds = B.bounds;
            d.ids = pair_ident_ + pos;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = pair_rows_;
            d.ld_dst = L;
            mmq_->run(d, st);
            cudaEventRecord(B.done, st);
            pos += rows;
        };
        if (ringed) {
            const int slot = tl & 1;
            cudaStreamWaitEvent(st, ring_copied_[slot], 0);
            const uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
            const std::vector<int32_t>& rpos = ring_pos_[slot];
            std::vector<int> in_ring, rest;
            in_ring.reserve(used.size());
            for (int e : used) {
                if ((size_t) e < rpos.size() && rpos[(size_t) e] >= 0) in_ring.push_back(e);
                else rest.push_back(e);
            }
            for (size_t b0 = 0; b0 < in_ring.size();) {
                const int p0 = rpos[(size_t) in_ring[b0]];
                size_t b1 = b0;
                int64_t rows = 0, max_rows = 0;
                while (b1 < in_ring.size() && rpos[(size_t) in_ring[b1]] < p0 + kStageExperts) {
                    const int64_t c = by_count(in_ring[b1]);
                    if (b1 > b0 && rows + c > kLaunchRows) break;
                    rows += c;
                    max_rows = std::max(max_rows, c);
                    ++b1;
                }
                const int nb = rpos[(size_t) in_ring[b1 - 1]] - p0 + 1;
                int32_t* tok_h = pinned_host ? (h_tok_[buf] + pos) : nullptr;
                int32_t* bnd_h = pinned_host ? (h_bnd_[buf] + bnd_off) : nullptr;
                int32_t tok_n = 0;
                if (pinned_host) {
                    bnd_h[0] = 0;
                } else {
                    tok_buf_.clear();
                    bounds_buf_.clear();
                    bounds_buf_.push_back(0);
                }
                size_t cur = b0;
                for (int q = 0; q < nb; ++q) {
                    if (cur < b1 && rpos[(size_t) in_ring[cur]] == p0 + q) {
                        const int e = in_ring[cur];
                        const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                        for (int32_t idx = i0; idx < i1; ++idx) {
                            const int32_t p = by_pairs_[(size_t) idx];
                            if (pinned_host) {
                                map_h[(size_t) p] = (int32_t) (pos + tok_n);
                                tok_h[tok_n++] = p / K;
                            } else {
                                map_h[(size_t) p] = (int32_t) (pos + (int64_t) tok_buf_.size());
                                tok_buf_.push_back(p / K);
                            }
                        }
                        ++cur;
                    }
                    if (pinned_host) bnd_h[q + 1] = tok_n;
                    else bounds_buf_.push_back((int32_t) tok_buf_.size());
                }
                launch(stage_[launch_++ & 1], base + (size_t) p0 * stride_, nullptr, nullptr, nb, rows, max_rows,
                       pinned_host ? tok_h : tok_buf_.data(), pinned_host ? bnd_h : bounds_buf_.data());
                if (pinned_host) bnd_off += (size_t) (nb + 1);
                b0 = b1;
            }
            cudaEventRecord(ring_done_[slot], st);
            used = std::move(rest);
        }
        // Zero-copy VRAM experts: launch directly via device pointer arrays (w_ptrs) with no D2D staging copies.
        if (!used.empty() && pinned_host && layer_zero_copy(el)) {
            std::vector<int> vram_used, stage_used;
            vram_used.reserve(used.size());
            for (int e : used) {
                if (tier_->locate(tl, e).dev) vram_used.push_back(e);
                else stage_used.push_back(e);
            }
            for (size_t b0 = 0; b0 < vram_used.size();) {
                int nb = 0;
                int64_t rows = 0, max_rows = 0;
                while (b0 + (size_t) nb < vram_used.size() && nb < kStageExperts) {
                    const int64_t c = by_count(vram_used[b0 + (size_t) nb]);
                    if (nb > 0 && rows + c > kZeroCopyRows) break;
                    rows += c;
                    max_rows = std::max(max_rows, c);
                    ++nb;
                }
                Stage& B = stage_[launch_++ & 1];
                const void** const wg_h = h_w_gu_[buf] + ptr_off;
                const void** const wd_h = h_w_dn_[buf] + ptr_off;
                int32_t* const tok_h = h_tok_[buf] + pos;
                int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
                int32_t tok_n = 0;
                bnd_h[0] = 0;
                for (int q = 0; q < nb; ++q) {
                    const int e = vram_used[b0 + (size_t) q];
                    const uint8_t* dev = tier_->locate(tl, e).dev;
                    wg_h[q] = dev;
                    wd_h[q] = dev + lay.down_off;
                    const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                    for (int32_t idx = i0; idx < i1; ++idx) {
                        const int32_t p = by_pairs_[(size_t) idx];
                        map_h[(size_t) p] = (int32_t) (pos + tok_n);
                        tok_h[tok_n++] = p / K;
                    }
                    bnd_h[q + 1] = tok_n;
                }
                cudaMemcpyAsync(B.w_gu, wg_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(B.w_dn, wd_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, st);
                launch(B, nullptr, B.w_gu, B.w_dn, nb, rows, max_rows, tok_h, bnd_h);
                ptr_off += (size_t) nb;
                bnd_off += (size_t) (nb + 1);
                b0 += (size_t) nb;
            }
            used = std::move(stage_used);
        }
        if (!used.empty() && ring_) ring_wait_idle();   // ensure the ring worker is not touching copy_ concurrently
        for (size_t b0 = 0; b0 < used.size();) {
            int nb = 0;
            int64_t rows = 0, max_rows = 0;
            while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
                const int64_t c = by_count(used[b0 + (size_t) nb]);
                if (nb > 0 && rows + c > kLaunchRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++nb;
            }
            Stage& B = stage_[launch_++ & 1];
            cudaStreamWaitEvent(copy_, B.done, 0);   // the device buffers of the launch before last are free
            std::vector<std::pair<int, uint8_t*>> file;   // only the pack holds them
            for (int q = 0; q < nb; ++q) {
                const int e = used[b0 + (size_t) q];
                uint8_t* dst = B.blobs + stride_ * (size_t) q;
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (src.dev) {
                    cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
                    ++n_stage_dev_;
                } else if (src.pinned) {
                    cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                    ++n_stage_bus_;
                } else if (src.peer) {
                    ++n_stage_peer_;
                    core::PeerExperts* pe = tier_->peer_for(tl);
                    cudaMemcpyPeerAsync(dst, m_.device(), src.peer, pe->device(), el.blob_bytes, copy_);
                } else {
                    file.emplace_back(e, dst);
                }
            }
            if (!file.empty() && !copy_from_file(tl, file, copy_, err)) return false;
            cudaEventRecord(B.copied, copy_);
            int32_t* tok_h = pinned_host ? (h_tok_[buf] + pos) : nullptr;
            int32_t* bnd_h = pinned_host ? (h_bnd_[buf] + bnd_off) : nullptr;
            int32_t tok_n = 0;
            if (pinned_host) {
                bnd_h[0] = 0;
            } else {
                tok_buf_.clear();
                bounds_buf_.clear();
                bounds_buf_.push_back(0);
            }
            for (int q = 0; q < nb; ++q) {
                const int e = used[b0 + (size_t) q];
                const int32_t i0 = by_off_[(size_t) e], i1 = by_off_[(size_t) e + 1];
                for (int32_t idx = i0; idx < i1; ++idx) {
                    const int32_t p = by_pairs_[(size_t) idx];
                    if (pinned_host) {
                        map_h[(size_t) p] = (int32_t) (pos + tok_n);
                        tok_h[tok_n++] = p / K;
                    } else {
                        map_h[(size_t) p] = (int32_t) (pos + (int64_t) tok_buf_.size());
                        tok_buf_.push_back(p / K);
                    }
                }
                if (pinned_host) bnd_h[q + 1] = tok_n;
                else bounds_buf_.push_back((int32_t) tok_buf_.size());
            }
            cudaStreamWaitEvent(st, B.copied, 0);
            launch(B, B.blobs, nullptr, nullptr, nb, rows, max_rows, pinned_host ? tok_h : tok_buf_.data(),
                   pinned_host ? bnd_h : bounds_buf_.data());
            if (pinned_host) bnd_off += (size_t) (nb + 1);
            b0 += (size_t) nb;
        }
        const double t3 = now_ms();
        t_issue_ms_ += t3 - t2;
        const double tw0 = now_ms();
        if (peer_running) {
            peer_running = false;
            if (!share->join(st, err)) return false;
        }
        const double tw1 = now_ms();
        t_peer_wait_ms_ += tw1 - tw0;
        if (!cpu.jobs.empty()) {
            cpu.join();
            t_cpu_wait_ms_ += now_ms() - tw1;
            put_f32(pair_rows_ + (size_t) cpu.at * L, cpu_rows_, d_cpu_rows_, (int64_t) cpu.pair.size() * L);
        }
        if (pinned_host) {
            cudaMemcpyAsync(pair_map_, map_h, n_pairs * 4, cudaMemcpyHostToDevice, st);
            cudaEventRecord(h_done_[buf], st);
        } else {
            // put_i32 copies map_h synchronously into mapped stage_h_ (and auto-drains only if stage_h_ wraps),
            // so no stream sync is needed here — moe_tail and layer l+1 can queue immediately onto st.
            put_i32(pair_map_, map_h, n_pairs);
        }
        weighted_sum_tokens(pair_rows_, pair_map_, rw_, R, K, L, lat_out_, st);
        t_moe_ms_ += now_ms() - t1;
        return true;
    }

    // Rows g0..g0+G of the latent, their ids, to the mapped staging, behind the sequence word the host waits on; and the rows
    // quantised for the card's experts.
    void publish(int g0, int G) {
        const int K = g_.n_used, L = g_.n_latent;
        bk::doorbell_publish(xlat_ + (size_t) g0 * L, ids_ + (size_t) g0 * K, nullptr, (int64_t) G * L, (int64_t) G * K, d_x_, d_ids_,
                             nullptr, d_words_, stream_);
        ++sc_->seq_want;
        bk::native_quantize_q8_1(xlat_ + (size_t) g0 * L, ex_xq_, L, G, stream_);
    }

    // The published ids have landed (the stream goes on meanwhile); a launch that failed never writes them.
    bool await_ids(std::string& err) {
        const volatile uint32_t* seq = h_words_;
        if (*seq == sc_->seq_want) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        }
        (void) cudaStreamQuery(stream_);   // flush the driver queue before spinning
        {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
            core::window_sync::HostSpin spin;
            for (int s = 0; s < (1 << 22); ++s) {
                if (*seq == sc_->seq_want) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    return true;
                }
                platform::cpu_relax();
            }
        }
        core::window_sync::host_sync(stream_);
        if (*seq == sc_->seq_want) return true;
        err = "the router's ids did not arrive";
        sc_->seq_want = *seq;
        return false;
    }

    // While a layer's weighted sum waits for the CPU's and the second card's rows, the card's memory idles once its own experts
    // are done: the next layer's two largest products, its attention gate and output (the head after the last layer), are read
    // into L2 meanwhile, up to kReadAheadBytes, so those products read L2 instead of memory. The requests start behind the
    // card's experts and stop once the wait is over; they change no result.
    static constexpr uint64_t kReadAheadBytes = 56ull << 20;
    void read_ahead(int l, uint32_t word, cudaStream_t st) {
        if (ra_.empty()) {   // every layer's ranges, once
            // Cap read-ahead to 7/12 of the card's L2 cache
            // so the tail of the prefetch does not evict its own head or active KV/expert lines.
            int l2 = 0;
            uint64_t cap = kReadAheadBytes;
            if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, m_.card_device(card_)) == cudaSuccess && l2 > 0)
                cap = std::min<uint64_t>(kReadAheadBytes, ((uint64_t) l2 * 7 / 12) & ~15ull);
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
                if (k + 1 < g_.n_layers) {
                    if (m_.card_of(k + 1) == m_.card_of(k)) {
                        add(T(k + 1, "attn_gate.weight"));
                        add(T(k + 1, "attn_output.weight"));
                    }
                } else if (m_.card_of(k) == m_.head_card()) {
                    add(m_.tensor("output.weight"));
                }
            }
        }
        if (ra_[(size_t) l].n[0] == 0) return;
        cudaEventRecord(ra_ev_, st);
        cudaStreamWaitEvent(ra_st_, ra_ev_, 0);
        l2_read_ahead(ra_[(size_t) l], ra_mark_, word, ra_st_);
    }

    // The routed experts of rows g0..g0+G of a layer, as DeepSeek's decode places them: the tier is asked once per distinct
    // expert of the group; the second card's share is raised first, then the CPU pool starts on the RAM experts, the card
    // runs its slot hits and then the bus fetches, and the weighted sum is queued behind a word the host writes once the
    // CPU's and the second card's rows landed. The host does not wait here: join_moe, called once the next layer's work is
    // queued, finishes the CPU share and writes the word.
    // A session's own window (up to 8 rows) plans its group as DeepSeek's decode does; a batch window's group of more rows
    // asks the tier once for all of them, so each expert's weights are read once for every row that routed to it.
    bool moe_group(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
        if (G > kMaxWindow) return moe_rows<WidePut>(l, tl, lay, g0, G, err);
        return moe_rows<WindowPut>(l, tl, lay, g0, G, err);
    }
    template <class Put>
    bool moe_rows(int l, int tl, const kernels::NativeExpertLayout& lay, int g0, int G, std::string& err) {
        using Plan = decltype(Put::plan);
        const int K = g_.n_used, L = g_.n_latent;
        if (G * K > Plan::kEntries) {
            err = "a window of " + std::to_string(G) + " rows exceeds the expert plan";
            return false;
        }
        cudaStream_t st = stream_;
        if (g0 > 0) publish(g0, G);
        if (!join_moe(err)) return false;
        Pending& pd = pend_;
        pd.reset();
        pd.on = true;
        pend_card_ = card_;   // its joiner binds to the device this layer ran on
        pd.tl = tl;
        pd.tier = tier_.get();   // the joiner reads these as they are here, not as a later set_card leaves them
        pd.stream = stream_;
        pd.words = h_words_;
        // Drain and land this layer's own pending promotions before arming the peer's wait kernel and looking up the
        // router's ids; background promotion pieces for other layers are pumped behind mark_gap() after the sum so
        // copy_stream_ uses the inter-layer attention/head gap instead of contending with this layer's fetch_stream_.
        tier_->pump(tl, 0);
        // the second card's share goes out while the head runs: its kernels wait on the card for the plan
        core::PeerExperts* peer = tier_->peer_for(tl);
        if (peer) {
            kernels::NativeExpertLayout limited = lay;
            limited.swiglu_limit = g_.clamp_exp[(size_t) l];
            if (!peer->arm(limited, h_x_, G, K, core::policy::peer_groups(G), err)) return false;
            pd.peer = peer;
        }
        if (!await_ids(err)) return false;
        // the window's distinct experts in the order they first appear, each with its entries in row order (start: their
        // ranges, CSR); -1 is an entry --route-tail-skip dropped (no rows)
        int32_t uniq[core::ExpertTier::kMaxK];
        int uidx[kLookupK], nu = 0;
        if (slot_of_.size() != (size_t) g_.n_expert + 1) slot_of_.assign((size_t) g_.n_expert + 1, -1);
        int* start = pd.start;
        for (int r = 0; r < G * K; ++r) {
            const int32_t e = h_ids_[r];
            if ((e < 0 && !(e == -1 && lossy_)) || e >= g_.n_expert) {
                for (int u = 0; u < nu; ++u) slot_of_[(size_t) uniq[u] + 1] = -1;
                err = "the router picked expert " + std::to_string(e);
                return false;
            }
            int16_t& u = slot_of_[(size_t) e + 1];
            if (u < 0) {
                u = (int16_t) nu;
                uniq[nu] = e;
                start[++nu] = 0;
            }
            uidx[r] = u;
            if (e != -1) ++start[u + 1];
        }
        start[0] = 0;
        for (int u = 0; u < nu; ++u) {
            slot_of_[(size_t) uniq[u] + 1] = -1;
            start[u + 1] += start[u];
        }
        {
            int fill[core::ExpertTier::kMaxK];
            std::copy(start, start + nu, fill);
            for (int r = 0; r < G * K; ++r) {
                if (h_ids_[r] == -1) continue;
                const int j = fill[uidx[r]]++;
                pd.tok[j] = r / K;
                pd.row[j] = r;
            }
        }
        core::ExpertTier::Lookup& lk = pd.lk;
        if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
        const int n_fetched = G > kMaxWindow ? tier_->fetch_rows(tl, lk, start) : tier_->fetch(tl, lk);
        // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land
        if (peer) {
            int32_t kind[kLookupK] = {};
            for (int r = 0; r < G * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
            if (!peer->raise(tl, h_ids_, kind, err)) return false;
            pd.peer_raised = true;
        }
        bool on_peer = false;
        for (int i = 0; i < nu; ++i) {
            pd.cpu = pd.cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            pd.reading = pd.reading || lk.reading[i];
            on_peer = on_peer || lk.peer[i];
        }
        if (pd.cpu || pd.reading || on_peer) pd.word = ++sc_->join_seq;   // the weighted sum waits for the host's rows
        // a promotion only queues its copies (they go out at a later pump), so it is decided now and the copies start behind
        // this layer's sum; experts still being read from the file are decided once they landed
        if (pd.cpu && !pd.reading) tier_->promote(tl, lk);
        // then the CPU's share: it takes longest, and the pool's workers run it while the card's share launches
        if (pd.cpu) tier_->start_cpu_rows(tl, h_x_, lk, start, pd.tok, pd.row, h_rows_);
        // the card's share: the experts its slots hold, then the fetched ones once their copies landed; the plans travel in
        // kernel parameters, in stream order
        const auto make_plan = [&](Plan& p, bool fetched, int& ne) {
            int ng = 0;
            ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                p.ptr[ng] = (unsigned long long) lk.dev[i];
                p.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    p.dst[ne] = pd.row[j];
                    p.tok[ne] = pd.tok[j];
                    ++ne;
                }
                ++ng;
            }
            p.start[ng] = ne;
            p.ng[0] = ng;
            return ng;
        };
        const auto launch = [&](void* dev, int ng, int ne) {
            Plan* dp = (Plan*) dev;
            kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) l], dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ng, ne,
                                                   ex_xq_, ex_scr_, ex_rows_, st);
        };
        Put& put = *(Put*) put_host(sizeof(Put));
        int ne = 0;
        const int nhits = make_plan(put.plan, false, ne);
        for (int r = 0; r < G * K; ++r)
            put.rows[r] = (unsigned long long) (lk.dev[uidx[r]]       ? ex_rows_ + (size_t) r * L
                                                : lk.dropped[uidx[r]] ? tier_->zero_row()
                                                                      : d_rows_ + (size_t) r * L);
        put_words(&put, ex_plan_, (int) ((offsetof(Put, rows) + (size_t) G * K * 8) / 4), st);
        if (nhits) launch(ex_plan_, nhits, ne);
        if (pd.word) read_ahead(l, pd.word, st);
        if (n_fetched) {
            Plan& p2 = put.plan;   // put_words copied the first plan into its launch's parameters
            const int ng = make_plan(p2, true, ne);
            tier_->await_fetch(st);
            put_words(&p2, ex_plan2_, (int) (sizeof(Plan) / 4), st);
            launch(ex_plan2_, ng, ne);
            tier_->release_fetch(st);
        }
        // the second card's fetched experts run once their copies land, long after these launches
        if (peer && !peer->run_fetched(err)) return false;
        if (pd.word) wait_word_mark(d_words_ + 1, pd.word, ra_mark_, st);
        const float* const* rows = (const float* const*) ((uint8_t*) ex_plan_ + offsetof(Put, rows));
        weighted_sum_window(rows, rw_ + (size_t) g0 * K, G, K, L, lat_out_ + (size_t) g0 * L, st);
        if (!pd.reading) {
            tier_->mark_gap(st);   // the promotions' copies start behind the sum, using the next layer's attention/head gap
            tier_->pump(-1, 2 + G);
        }
        // the rows land and the word is written on the joiner thread, while this thread queues the next layer's work: the
        // card goes on as soon as the CPU's and the second card's rows are in, not once the next launches are out
        if (use_joiner_ && pd.word && !pd.reading) {
            if (!joiner_.joinable()) joiner_ = std::thread([this] { joiner_loop(); });
            {
                std::lock_guard<std::mutex> g(jm_);
                jwork_ = true;
                jdone_.store(false, std::memory_order_relaxed);
            }
            pd.joiner = true;
            jcv_.notify_one();
        }
        return true;
    }
    // Host room for a plan put_words copies into its launch's parameters (reused by the next plan).
    std::vector<uint64_t> put_room_;
    void* put_host(size_t bytes) {
        if (put_room_.size() * 8 < bytes) put_room_.resize((bytes + 7) / 8);
        return put_room_.data();
    }
    std::vector<int16_t> slot_of_;   // [expert + 1] its place in the window's distinct experts while a group is planned, else -1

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

    // The CPU's and the second card's share of the last group placed: the pool's rows land, the experts read from the file
    // run, the second card's rows land, and the word its weighted sum waits for is written. On every way out, so the stream
    // never waits for good.
    bool join_moe(std::string& err) {
        if (!pend_.on) return true;
        if (pend_.joiner) {   // handed to the joiner: its result
            while (!jdone_.load(std::memory_order_acquire)) platform::cpu_relax();
            pend_.on = false;
            pend_.joiner = false;
            if (!jok_ && err.empty()) err = jerr_;
            return jok_;
        }
        const bool ok = join_body(err);
        pend_.on = false;
        return ok;
    }
    bool join_body(std::string& err) {
        Pending& pd = pend_;
        core::ExpertTier& tier = pd.tier ? *pd.tier : *tier_;   // the dispatch's tier and stream (see Pending)
        cudaStream_t st = pd.stream ? pd.stream : stream_;
        bool ok = true;
        if (pd.cpu) tier.finish_cpu();
        if (pd.reading) {
            if (tier.await_reads(err)) {
                tier.start_cpu_rows(pd.tl, h_x_, pd.lk, pd.start, pd.tok, pd.row, h_rows_, /*reading=*/true);
                tier.finish_cpu();
            } else {
                ok = false;
            }
            tier.promote(pd.tl, pd.lk);
        }
        std::string pe;
        if (pd.peer && pd.peer_raised && !pd.peer->finish(nullptr, pe)) ok = false;
        if (pd.peer && !pd.peer_raised) pd.peer->raise(0, nullptr, nullptr, pe);
        if (!pe.empty() && err.empty()) err = pe;
        if (pd.word) {
            std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
            *(volatile uint32_t*) ((pd.words ? pd.words : h_words_) + 1) = pd.word;
        }
        if (pd.reading) tier.mark_gap(st);
        return ok;
    }

    // R rows at pos0..: the whole forward; the logits of the last `head_rows` rows go to logits_. The chunk starts on
    // card 0 and, with a split, ends on the head card: its work is queued last and the caller samples there.
    bool run_rows(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
        set_card(0);
        bool ok = run_rows_impl(tokens, R, pos0, head_rows, err);
        if (!join_moe(err)) ok = false;
        if (!ok) {   // a failed call must leave no kernel running on either card
            core::window_sync::host_sync(stream_);
            if (split_) cudaStreamSynchronize(cs_[(size_t) (card_ == 0 ? 1 : 0)].stream);
        }
        return ok;
    }
    bool run_rows_impl(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
        if (!bsegs_.empty()) return run_body(tokens, R, pos0, head_rows, err);   // a batch: each session checked and placed its rows
        if (pos0 + R > m_.context()) {
            err = "position " + std::to_string(pos0 + R - 1) + " is past the context of " + std::to_string(m_.context());
            return false;
        }
        for (int t = 0; t < R; ++t)
            if ((tokens[t] < 0 && !emb_rows_) || tokens[t] >= g_.n_vocab) {   // [vision] -1: an embedding row
                err = "token " + std::to_string(tokens[t]) + " is out of the vocabulary";
                return false;
            }
        if (pos0 > (int64_t) hist_.size()) {
            err = "position " + std::to_string(pos0) + " does not follow the state's " + std::to_string(hist_.size());
            return false;
        }
        if (!ensure_positions(pos0 + R, err)) return false;   // before anything changes: a refusal leaves the state as it was
        hist_.resize((size_t) pos0);   // a position before the end drops the rows after it
        hist_.insert(hist_.end(), tokens, tokens + R);
        place_rope(pos0, R);   // [vision]
        return run_body(tokens, R, pos0, head_rows, err);
    }
    bool run_body(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
        if (tier_) tier_->begin_token(bsegs_.empty() ? std::min(R, kMaxWindow) : R);
        if (lossy_) lossy_->publish_held(stream_);   // ahead of the rows' first router
        struct Drain {
            Session* s;
            ~Drain() { s->drain_prefetch(); }
        } drain{this};
        if (bsegs_.empty()) prefetch_engram(pos0, R);   // every Engram layer's rows are asked for before the first layer runs
        const int E = g_.n_embd;
        bk::HcPlainArgs hc;
        hc.n_embd = E;
        hc.rms_eps = g_.rms_eps;
        hc.hc_eps = g_.hc_eps;
        hc.magnitude = g_.hc_magnitude;
        for (int t = 0; t < R; ++t)
            if (emb_rows_) {   // [vision] an image row stands in for the token's embedding
                std::memcpy(h_e_ + (size_t) t * E, emb_rows_ + (size_t) t * E, (size_t) E * 4);
            } else if (!m_.embedding_row(tokens[t], h_e_ + (size_t) t * E)) {
                err = "no embedding row";
                return false;
            }
        put_f32(e_, h_e_, d_e_, (int64_t) R * E);
        if (graphs_) {   // the window's first position, for the graphs' row spans (sliding-window layers)
            *pos_h_ = (int32_t) pos0;
            cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
        }
        fill_streams(e_, E, R, X_, stream_);
        if (!m_.diag_dump().empty()) dump("hc_init", X_, (int64_t) R * 4 * E);
        ring_wait_idle();
        ring_layer_[0] = ring_layer_[1] = -1;
        const bool prefill = big_.rows != 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (prefill) {
                core::progress_at("hy4flash prefill: layer", l, pos0);
                core::progress_beat();
            }
            if (split_ && l == cut_ && !hand_off(R, pos0, err)) return false;   // the layers from here run on card 1
            ring_ahead(l, R);
            if (!engram(l, pos0, R, tokens, err)) return false;
            if (diag(l) && !g_.swa.empty() && l >= 1) dump("engram_out-" + std::to_string(l), X_, (int64_t) R * 4 * E);
            if (graphs_ && l >= g_.n_dense) {
                if (!(bsegs_.empty() ? layer_replayed(l, pos0, R, hc, err) : layer_batched(l, pos0, R, hc, err))) return false;
                continue;
            }
            bk::hc_mixes_plain(X_, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
            if (diag(l)) dump("attn_norm-" + std::to_string(l), xn_, (int64_t) R * E);
            const bool fuse_hc = m_.diag_dump().empty() && E == 3072;
            const double ta = now_ms();
            if (!attention(l, pos0, R, err, fuse_hc)) return false;
            t_att_ms_ += now_ms() - ta;
            if (!fuse_hc) bk::hc_post(attn_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            std::swap(X_, Xn_);
            if (diag(l)) dump("hc_attn_out-" + std::to_string(l), X_, (int64_t) R * 4 * E);
            bk::hc_mixes_plain(X_, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
            if (diag(l)) dump("ffn_norm-" + std::to_string(l), xn_, (int64_t) R * E);
            const double tf = now_ms();
            if (!ffn(l, R, err, fuse_hc)) return false;
            t_ffn_ms_ += now_ms() - tf;
            if (fuse_hc) {
                if (l < g_.n_dense)
                    add_norm_hc_post(mlp_, nullptr, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
                else
                    add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            } else {
                bk::rms_norm_rows(mlp_, F(l, "post_ffw_norm.weight"), mlp2_, R, E, g_.rms_eps, stream_);
                if (diag(l)) dump("ffn_out-" + std::to_string(l), mlp2_, (int64_t) R * E);
                bk::hc_post(mlp2_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            }
            std::swap(X_, Xn_);
            if (!m_.diag_dump().empty()) dump("l_out-" + std::to_string(l), X_, (int64_t) R * 4 * E);
            if (prefill_live_ && *prefill_live_ && l + 1 < g_.n_layers)
                (*prefill_live_)(prefill_t0_ + (int) ((int64_t) prefill_n_ * (l + 1) / g_.n_layers));
        }
        if (!join_moe(err)) return false;
        if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
        if (head_rows > 0) {
            const float* x = X_ + (size_t) (R - head_rows) * 4 * E;
            bk::hc_mixes_plain(x, (const float*) m_.tensor("output_hc_fn.weight")->ptr, (const float*) m_.tensor("output_hc_scale.weight")->ptr,
                               (const float*) m_.tensor("output_hc_base.weight")->ptr, head_rows, 4, hc, hcws_, coef_, stream_);
            bk::hc_pre(x, coef_, bk::hc_plain_coef_stride(4), head_rows, E, cur_, stream_);
            float* fin = wide_bufs_ ? sc_->wide_fin : fin_;   // a wide batch's head rows: the card's wide buffers
            bt_logits_ = wide_bufs_ ? sc_->wide_logits : logits_;
            bk::rms_norm_rows(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, fin, head_rows, E, g_.rms_eps, stream_);
            if (bsegs_.empty()) dfly_.hidden(R - head_rows, head_rows, fin, stream_);   // DFLY HOOK
            else   // a batch's head runs every row: each conversation's drafter its segment's head rows
                for (const Seg& sg : bsegs_)
                    sg.s->dfly_.hidden(sg.rows - sg.head, sg.head, fin + (size_t) (sg.row0 + sg.rows - sg.head) * E, stream_);
            const DevTensor* head = m_.tensor("output.weight");
            gemm(head, fin, bt_logits_, E, g_.n_vocab, head_rows);
            if (!m_.diag_dump().empty()) {
                dump("result_norm", fin, (int64_t) head_rows * E);
                dump("result_output", bt_logits_, (int64_t) head_rows * g_.n_vocab);
            }
            last_rows_ = head_rows;
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Runs layers [l_lo, l_hi) of a batched decode window on the currently active card (used by both stage 0 and stage 1).
    bool run_layers_range(const int32_t* tokens, int R, int64_t pos0, int l_lo, int l_hi, std::string& err) {
        const int E = g_.n_embd;
        bk::HcPlainArgs hc;
        hc.n_embd = E;
        hc.rms_eps = g_.rms_eps;
        hc.hc_eps = g_.hc_eps;
        hc.magnitude = g_.hc_magnitude;
        for (int l = l_lo; l < l_hi; ++l) {
            ring_ahead(l, R);
            if (!engram(l, pos0, R, tokens, err)) return false;
            if (graphs_ && l >= g_.n_dense) {
                if (!layer_batched(l, pos0, R, hc, err)) return false;
                continue;
            }
            bk::hc_mixes_plain(X_, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
            const bool fuse_hc = E == 3072;
            const double ta = now_ms();
            if (!attention(l, pos0, R, err, fuse_hc)) return false;
            t_att_ms_ += now_ms() - ta;
            if (!fuse_hc) bk::hc_post(attn_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            std::swap(X_, Xn_);
            bk::hc_mixes_plain(X_, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(X_, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
            const double tf = now_ms();
            if (!ffn(l, R, err, fuse_hc)) return false;
            t_ffn_ms_ += now_ms() - tf;
            if (fuse_hc) {
                if (l < g_.n_dense)
                    add_norm_hc_post(mlp_, nullptr, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
                else
                    add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            } else {
                bk::rms_norm_rows(mlp_, F(l, "post_ffw_norm.weight"), mlp2_, R, E, g_.rms_eps, stream_);
                bk::hc_post(mlp2_, X_, coef_, bk::kHcCoef, R, E, Xn_, stream_);
            }
            std::swap(X_, Xn_);
        }
        return true;
    }

    // Split-pipeline stage 0 (card 0 only): embeddings, layers [0, cut_), hand_off_out, card-0 tier pump.
    bool run_body_stage0(const int32_t* tokens, int R, int64_t pos0, std::string& err) {
        if (tier_) tier_->begin_token(R);
        if (lossy_) lossy_->publish_held(stream_);
        const int E = g_.n_embd;
        for (int t = 0; t < R; ++t)
            if (!m_.embedding_row(tokens[t], h_e_ + (size_t) t * E)) {
                err = "no embedding row";
                return false;
            }
        put_f32(e_, h_e_, d_e_, (int64_t) R * E);
        if (graphs_) {
            *pos_h_ = (int32_t) pos0;
            cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
        }
        fill_streams(e_, E, R, X_, stream_);
        ring_wait_idle();
        ring_layer_[0] = ring_layer_[1] = -1;
        if (!run_layers_range(tokens, R, pos0, 0, cut_, err)) {
            (void) join_moe(err);
            return false;
        }
        if (!hand_off_out(R, err)) return false;
        if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Split-pipeline stage 1 (card 1 only): hand_off_in, layers [cut_, L), head, dfly_.hidden, card-1 tier pump.
    bool run_body_stage1(const int32_t* tokens, int R, int64_t pos0, int head_rows, std::string& err) {
        if (!hand_off_in(R, pos0, err)) return false;
        if (!run_layers_range(tokens, R, pos0, cut_, g_.n_layers, err)) {
            (void) join_moe(err);
            return false;
        }
        if (!join_moe(err)) return false;
        if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
        if (head_rows > 0) {
            const int E = g_.n_embd;
            bk::HcPlainArgs hc;
            hc.n_embd = E;
            hc.rms_eps = g_.rms_eps;
            hc.hc_eps = g_.hc_eps;
            hc.magnitude = g_.hc_magnitude;
            const float* x = X_ + (size_t) (R - head_rows) * 4 * E;
            bk::hc_mixes_plain(x, (const float*) m_.tensor("output_hc_fn.weight")->ptr, (const float*) m_.tensor("output_hc_scale.weight")->ptr,
                               (const float*) m_.tensor("output_hc_base.weight")->ptr, head_rows, 4, hc, hcws_, coef_, stream_);
            bk::hc_pre(x, coef_, bk::hc_plain_coef_stride(4), head_rows, E, cur_, stream_);
            float* fin = wide_bufs_ ? sc_->wide_fin : fin_;
            bt_logits_ = wide_bufs_ ? sc_->wide_logits : logits_;
            bk::rms_norm_rows(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, fin, head_rows, E, g_.rms_eps, stream_);
            for (const Seg& sg : bsegs_)
                sg.s->dfly_.hidden(sg.rows - sg.head, sg.head, fin + (size_t) (sg.row0 + sg.rows - sg.head) * E, stream_);
            const DevTensor* head = m_.tensor("output.weight");
            gemm(head, fin, bt_logits_, E, g_.n_vocab, head_rows);
            last_rows_ = head_rows;
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    }

    // Card-0 half of a split-pipeline hand-off (called with card 0 current): stages X_ into pinned hand_.h and drains card 0.
    bool hand_off_out(int R, std::string& err) {
        const int64_t floats = (int64_t) R * 4 * g_.n_embd;
        if (hand_.floats < floats) {
            if (hand_.h[0]) cudaFreeHost(hand_.h[0]);
            if (hand_.h[1]) cudaFreeHost(hand_.h[1]);
            hand_.h[0] = hand_.h[1] = nullptr;
            hand_.floats = 0;
            void* p = nullptr;
            if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) { err = "no pinned room for the hand-off"; return false; }
            hand_.h[0] = (float*) p;
            if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) { err = "no pinned room for the hand-off"; return false; }
            hand_.h[1] = (float*) p;
            hand_.floats = floats;
        }
        float* const slot = hand_.h[hand_.slot];
        hand_.last = slot;
        hand_.slot ^= 1;
        const bool copy_out = cudaMemcpyAsync(slot, X_, (size_t) floats * 4, cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
        if (!join_moe(err)) return false;
        ring_join();
        if (ra_st_) cudaStreamSynchronize(ra_st_);
        if (!copy_out || cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the hand-off out failed";
            return false;
        }
        return true;
    }

    // Card-1 half of a split-pipeline hand-off (called with card 1 current): pulls card 0's pinned hand_.last onto card 1.
    bool hand_off_in(int R, int64_t pos0, std::string& err) {
        const int64_t floats = (int64_t) R * 4 * g_.n_embd;
        if (tier_) tier_->begin_token(R);
        if (lossy_) lossy_->publish_held(stream_);
        if (graphs_) {
            *pos_h_ = (int32_t) pos0;
            cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
        }
        ring_join();
        ring_layer_[0] = ring_layer_[1] = -1;
        if (cudaMemcpyAsync(X_, hand_.last, (size_t) floats * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the hand-off in failed";
            return false;
        }
        return true;
    }

    // The cut between the cards: card 0's part of the chunk is done, and its X [R, 4E] travels to card 1 through pinned
    // staging (a GeForce pair has no peer access; the copy goes over the host either way). Two slots alternate, so the next
    // chunk's copy-out needs no wait for this one's copy-in, and card 0 stays free to run ahead of card 1's tail.
    bool hand_off(int R, int64_t pos0, std::string& err) {
        const int64_t floats = (int64_t) R * 4 * g_.n_embd;
        if (hand_.floats < floats) {
            if (hand_.h[0]) cudaFreeHost(hand_.h[0]);
            if (hand_.h[1]) cudaFreeHost(hand_.h[1]);
            hand_.h[0] = hand_.h[1] = nullptr;
            hand_.floats = 0;
            void* p = nullptr;
            if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) { err = "no pinned room for the hand-off"; return false; }
            hand_.h[0] = (float*) p;
            if (cudaMallocHost(&p, (size_t) floats * 4) != cudaSuccess) { err = "no pinned room for the hand-off"; return false; }
            hand_.h[1] = (float*) p;
            hand_.floats = floats;
        }
        // the copy-out goes on card 0's stream behind its last kernel: no sync before it, and the host's joins run while
        // it crosses the bus - the one wait after it covers kernel, copy and joins alike
        float* const slot = hand_.h[hand_.slot];
        hand_.slot ^= 1;
        const bool copy_out = cudaMemcpyAsync(slot, X_, (size_t) floats * 4, cudaMemcpyDeviceToHost, stream_) == cudaSuccess;
        if (!join_moe(err)) return false;                    // card 0's last layer's MoE closes on its own card
        ring_join();                                         // its ring threads read card 0's tier: in before the swap
        if (ra_st_) cudaStreamSynchronize(ra_st_);           // ... and its read-ahead with it
        if (!copy_out || cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the hand-off out failed";
            return false;
        }
        set_card(1);
        // The pipeline boundary: card 1 may still run the previous chunk's part while card 0 has already run this one's.
        // Nothing below may touch what that part still reads - its tier slots (the claims here evict), its mapped stage,
        // the pinned staging re-written per chunk - so drain it here. With balanced cards it waits nothing: card 1 had
        // all of card 0's stage to finish; with a slow card 1 it waits the imbalance, which no queueing can hide.
        if (cudaStreamSynchronize(stream_) != cudaSuccess) { err = "the hand-off in failed"; return false; }
        if (tier_) tier_->begin_token(bsegs_.empty() ? std::min(R, kMaxWindow) : R);   // card 1's tier sees the chunk like card 0's
        if (lossy_) lossy_->publish_held(stream_);
        if (graphs_) {   // the window's first position, for its graphs' row spans (sliding-window layers)
            *pos_h_ = (int32_t) pos0;
            cudaMemcpyAsync(pos_d_, pos_h_, 4, cudaMemcpyHostToDevice, stream_);
        }
        ring_join();
        ring_layer_[0] = ring_layer_[1] = -1;
        return cudaMemcpyAsync(X_, slot, (size_t) floats * 4, cudaMemcpyHostToDevice, stream_) == cudaSuccess;
    }

    // Backs the conversation's memory on every card for `positions` positions from the card's KV pool: refused, with nothing
    // changed, when a pool is short (grow_failed_). When a card is full (the expert tier holding the rest), the tier gives
    // back its spare slots and the mapping is tried again, then lends all its slots and takes back what is left once the
    // caches have grown (as DeepSeek's caches do). A frozen tier keeps its slots: the card's room is refused instead (the
    // scheduler preempts or waits), so the placement stays the start's.
    bool grow_failed_ = false;   // the last ensure_positions found no room in a pool (a refusal: nothing was run past `backed_`)
    bool ensure_positions(int64_t positions, std::string& err) {
        ToCard on_exit(*this, card_);
        grow_failed_ = false;
        if (positions <= backed_) return true;
        if (positions > m_.context()) {
            err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
            return false;
        }
        if (backed_ == 0 && m_.dfly()) pk_[(size_t) m_.head_card()].set_unmapped(m_.drafter_bytes());
        const int cards = split_ ? 2 : 1;
        {   // every card's pool backs it, or none is asked
            for (int c = 0; c < cards; ++c) {
                core::SharedKvPool& pool = m_.kv_pool(c);
                const uint64_t need = pk_[(size_t) c].growth(positions);
                const std::lock_guard<std::mutex> lk(pool.mu);
                if (need > pool.pool.free()) {
                    grow_failed_ = true;
                    err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (card " + std::to_string(c) +
                          ": " + std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
                    return false;
                }
            }
        }
        bool lent = false, lent_all = false;
        for (int attempt = 0; attempt < 4; ++attempt) {
            std::string e;
            bool ok = true;
            for (int c = 0; ok && c < cards; ++c) {
                ToCard lc(*this, c);   // a card's caches map on that card
                bool refused = false;
                ok = pk_[(size_t) c].back(positions, m_.kv_pool(c), stream_, refused, e, tier_ ? tier_->free_floor() : 256ull << 20);
                if (!ok && !pk_[(size_t) c].usable()) {   // a mapping that failed for another reason than the card's room
                    err = "the latent caches cannot be mapped: " + e;
                    return false;
                }
                if (!ok && pk_[(size_t) c].growth(positions) > m_.kv_pool(c).pool.free()) {   // the pool is short: refused
                    grow_failed_ = true;
                    err = e;
                    return false;
                }   // else the card is short of room: the tier makes it below
            }
            if (ok) {
                backed_ = positions;
                if (lent && !big_.rows) {   // lent here, outside a prompt (which takes its slots back at its end)
                    for (int c = 0; c < cards; ++c) {
                        ToCard tc(*this, c);
                        std::string r;
                        if (!tier_->reclaim(r)) basalt::log::warn("basalt hy4flash", "the latent caches took expert slots on card %d at %lld positions: %s", c, (long long) positions, r.c_str());
                    }
                }
                return true;
            }
            if (!tier_ || tier_->frozen() || attempt == 3 || lent_all) {
                if (lent && !big_.rows) {
                    for (int c = 0; c < cards; ++c) {
                        ToCard tc(*this, c);
                        std::string r;
                        tier_->reclaim(r);
                    }
                }
                err = "the latent caches cannot grow to " + std::to_string(positions) + " positions: " + e + "; a smaller --max-context leaves more for the expert tier";
                grow_failed_ = true;
                return false;
            }
            for (int c = 0; c < cards; ++c) {   // both cards make room, each out of its own tier
                set_card(c);
                core::window_sync::host_sync(stream_);   // inside a decode window the wait is the window's gpu_wait; elsewhere (prefill, restore, init) it is side time
                if (attempt == 0) {
                    if (ring_) ring_close();
                    tier_->shrink();
                } else if (attempt == 1 && tier_->partial_lend() && tier_->lend(pk_[(size_t) c].growth(positions))) {
                    lent = true;
                } else {
                    tier_->lend_all();
                    lent = lent_all = true;
                }
            }
        }
        return false;
    }

    // [vision] The rotary positions of the R cells about to be filled (text, or the rows of the picture block being fed), kept per
    // cell on the host and, once a picture is in the session, on the device where the kernels read them (MlaArgs::cell_rope).
    void sync_rope(int64_t pos) {
        rope_.rewind(pos);
        if (!rope_.has_image()) {
            rope_on_ = false;
            rope_uploaded_ = 0;
        } else if (rope_uploaded_ > pos) {
            rope_uploaded_ = pos;
        }
        while (rope_.size() < pos) rope_.push_text();   // cells the session never placed (a restored history) count as text
    }
    // The rotary position a text token at cell `pos` takes, the track left as it is (the drafter's block, before its window).
    int64_t text_rope(int64_t pos) const {
        const int64_t have = std::min<int64_t>(pos, rope_.size());
        return (have > 0 ? rope_.at(have - 1).last() + 1 : 0) + (pos - have);
    }
    void place_rope(int64_t pos0, int R) {
        sync_rope(pos0);
        for (int t = 0; t < R; ++t) {
            if (emb_rows_) { rope_.push_row(img_start_, img_nx_, img_j_ + t); rope_on_ = true; }
            else rope_.push_text();
        }
        if (!rope_on_) return;
        for (int card = 0; card < (split_ ? 2 : 1); ++card) {   // the table is made with the session's first picture
            ToCard tc(*this, card);
            if (rope_dev_) continue;
            void* p = nullptr;
            if (cudaMalloc(&p, (size_t) m_.context() * 12) != cudaSuccess) {
                cudaGetLastError();
                basalt::log::warn("basalt hy4flash", "no device memory for the picture's rotary table: its rows read text positions");
                return;
            }
            bufs_.push_back(p);
            rope_dev_ = (int32_t*) p;
        }
        const int64_t from = std::min(pos0, rope_uploaded_);
        const size_t n3 = (size_t) (pos0 + R - from) * 3;
        if (!split_) {   // one card: the host table's own lifetime bounds the copy, as it always did
            std::vector<int32_t> tab;
            tab.reserve(n3);
            for (int64_t c = from; c < pos0 + R; ++c) tab.insert(tab.end(), {rope_.at(c).t, rope_.at(c).h, rope_.at(c).w});
            cudaMemcpyAsync(rope_dev_ + from * 3, tab.data(), n3 * 4, cudaMemcpyHostToDevice, stream_);
            core::window_sync::host_sync(stream_);   // the host table is a temporary
            rope_uploaded_ = pos0 + R;
            return;
        }
        // a split: the copy must not wait for a card whose part of the last chunk still runs (a pageable copy would), so
        // it goes from pinned staging both cards read. hand_off drains both cards before the next chunk re-writes it.
        if (rope_pin_n_ < n3) {
            cudaFreeHost(rope_pin_);
            rope_pin_ = nullptr;
            rope_pin_n_ = 0;
            if (cudaMallocHost((void**) &rope_pin_, n3 * 4) != cudaSuccess) {   // (the table stays stale: positions then read old rows)
                basalt::log::warn("basalt hy4flash", "the rope staging's pinned memory failed: %lld rows keep the old table",
                                  (long long) (n3 / 3));
                return;
            }
            rope_pin_n_ = n3;
        }
        int32_t* p = rope_pin_;
        for (int64_t c = from; c < pos0 + R; ++c, p += 3) { *p = rope_.at(c).t; p[1] = rope_.at(c).h; p[2] = rope_.at(c).w; }
        for (int card = 0; card < 2; ++card) {   // both cards' kernels read their own table
            set_card(card);
            cudaMemcpyAsync(rope_dev_ + from * 3, rope_pin_, n3 * 4, cudaMemcpyHostToDevice, stream_);
        }
        set_card(0);
        rope_uploaded_ = pos0 + R;
    }

    // diagnostic: a layer whose inner tensors are dumped (the first three)
    bool diag(int l) const { return !m_.diag_dump().empty() && l < 3; }

    // diagnostic: the stream drained. A window's weighted sum waits on the device for the word join_moe writes, so the MoE is
    // joined first: a wait for the stream before it would never end.
    void diag_sync() {
        std::string e;
        if (!join_moe(e)) basalt::log::warn("basalt hy4flash", "--diag-dump: %s", e.c_str());
        cudaStreamSynchronize(stream_);
    }

    // diagnostic: a tensor of this call appended to <dir>/<name>.f32
    void dump(const std::string& name, const float* d, int64_t n) {
        std::vector<float> h((size_t) n);
        diag_sync();
        cudaMemcpyAsync(h.data(), d, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
        cudaStreamSynchronize(stream_);
        const std::string path = m_.diag_dump() + "/" + name + ".f32";
        std::FILE* f = std::fopen(path.c_str(), "ab");
        if (!f) {
            basalt::log::warn("basalt hy4flash", "--diag-dump: cannot write %s", path.c_str());
            return;
        }
        std::fwrite(h.data(), 4, h.size(), f);
        std::fclose(f);
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { cudaGetLastError(); err = "out of device memory for a logit bias"; return false; }
            bufs_.push_back(v);
            dev = (float*) v;
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the logit bias upload failed"; return false; }
        return true;
    }

    bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
        const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { cudaGetLastError(); err = "out of device memory for a grammar mask"; return false; }
            bufs_.push_back(v);
            dev = (uint32_t*) v;
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the grammar mask upload failed"; return false; }
        return true;
    }

    // The picks of the last `rows` rows of logits_ (row t of the window is draw counter + t0 + t).
    bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
        if (!draw(r, t0, rows, stream_, err)) return false;
        picks_.assign((size_t) rows, 0);
        if (cudaMemcpyAsync(picks_.data(), pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        return true;
    }
    // The draws of those rows into pick_, queued on `st`.
    bool draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err) {
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else sp.greedy = true;
        if (!r.sampling) sp.temperature = 0.f;
        sp.counter += (uint64_t) t0;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {   // the penalties' history of each row of the window
            const size_t n = (size_t) kMaxWindow * history_len_;
            if (d_hist_len_ < n) {
                if (d_hist_) {
                    core::window_sync::host_sync(st);   // inside the window: freeing the history ends its queued draws
                    cudaFree(d_hist_);
                    d_hist_ = nullptr;
                    d_hist_len_ = 0;
                }
                int* next = nullptr;
                if (cudaMalloc((void**) &next, n * 4) != cudaSuccess) {
                    cudaGetLastError();
                    err = "out of device memory for the sampling history";
                    return false;
                }
                d_hist_ = next;
                d_hist_len_ = n;
            }
            cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * (size_t) history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
        }
        if (!sp.greedy && sp.temperature > 0.f &&
            bk::sampler_list_len(sp.top_k, g_.n_vocab) > bk::kSamplerNarrowMax &&
            !bk::sampler_wide_reserve(g_.n_vocab, st)) {
            err = "out of device memory for the sampler";
            return false;
        }
        sampling_ = sp;
        bk::sample_tokens(logits_, rows, (int) g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
        return cudaGetLastError() == cudaSuccess || (err = "the draw failed", false);
    }

    Hy4Model& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ev_ = nullptr, eng_ev_ = nullptr;
    std::vector<void*> bufs_, pinned_;
    std::vector<void*>* alloc_to_ = &bufs_;   // where alloc keeps what it gives: the session's, or the shared scratch's while that is built
    std::vector<void*>* pin_to_ = &pinned_;
    std::shared_ptr<Scratch> sc_;
    float *X_ = nullptr, *Xn_ = nullptr, *coef_ = nullptr, *hcws_ = nullptr;
    float *e_ = nullptr, *cur_ = nullptr, *xn_ = nullptr, *attn_ = nullptr, *attn_raw_ = nullptr, *mlp_ = nullptr, *mlp2_ = nullptr, *fin_ = nullptr;
    float *qa_ = nullptr, *qan_ = nullptr, *q_ = nullptr, *kvraw_ = nullptr, *qabs_ = nullptr, *qcur_ = nullptr, *olat_ = nullptr, *vout_ = nullptr, *gate_ = nullptr;
    float *ik_ = nullptr, *ikn_ = nullptr, *ivt_ = nullptr, *igt_ = nullptr, *iq_ = nullptr, *iw_ = nullptr, *iscore_ = nullptr;
    int32_t *iidx_meta_ = nullptr, *icells_ = nullptr, *meta_d_ = nullptr, *meta_h_ = nullptr;
    int32_t* pos_d_ = nullptr;   // a decode window's first position on the card (swa_meta reads it)
    int32_t* pos_h_ = nullptr;   // its pinned host copy (a window ends synchronized, so the last copy has read it)
    void* attw_ = nullptr;   // the chunked attention's workspace
    int cells_stride_ = 0, rows_ = 0, arows_ = 0, steps_ = 0, max_heads_ = 0;
    static constexpr size_t kStageInts = (size_t) 4 << 20;   // the mapped staging of a prompt's small inputs
    int32_t *stage_h_ = nullptr, *stage_d_ = nullptr, *bounds_tab_ = nullptr;   // stage_*: the card's scratch's
    Bufs big_;   // a window's row buffers, and a prompt chunk's while one runs
    float *gu_ = nullptr, *h_ = nullptr, *rlog_ = nullptr, *rw_ = nullptr;
    int32_t* ids_ = nullptr;
    float *xlat_ = nullptr, *lat_out_ = nullptr, *moe_out_ = nullptr, *sh_ = nullptr, *logits_ = nullptr, *lp_ = nullptr, *erows_ = nullptr, *ekv_ = nullptr, *evalid_ = nullptr;
    int32_t* pick_ = nullptr;
    int32_t* pick_h_ = nullptr;   // pinned: a batch draw's picks, read after the batch's sync
    struct Stage {
        uint8_t* blobs = nullptr;
        int32_t *tok = nullptr, *bounds = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    } stage_[2];
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_ = nullptr, ids_done_ = nullptr, h_done_[2] = {nullptr, nullptr};
    size_t stride_ = 0;
    uint64_t launch_ = 0;
    float* pair_rows_ = nullptr;
    int32_t *pair_map_ = nullptr, *pair_ident_ = nullptr;
    void *xq1_ = nullptr, *xq2_ = nullptr;
    basalt::prefill::mmq::Context mmq0_;   // the MMQ context bound to card 0 (the current one at construction)
    std::unique_ptr<basalt::prefill::mmq::Context> mmq1_;   // card 1's (split): bound to it at init
    basalt::prefill::mmq::Context* mmq_ = &mmq0_;
    std::set<std::pair<int, int>> loaded_;   // (type + 100 x card, rows) the MMQ tiles are loaded for: a tile must be
                                             // loaded in every card's context at least once
    bool big_bufs_ = false;   // the row buffers in use are big_'s (a prompt chunk), not the decode ones
    int tier_lo_c_ = 0, tier_n_c_ = 0;   // the current card's tier span: tl = l - tier_lo_c_, count tier_n_c_
    void *mmq_xq_ = nullptr, *xq_lat_ = nullptr, *xq_xn_ = nullptr;
    uint16_t* q8_sc_t_ = nullptr;
    size_t q8_sc_cap_ = 0, q8_act_bytes_ = 0;
    static constexpr int kQ8ScCache = 8;
    struct Q8ScEntry { const DevTensor* w = nullptr; uint16_t* sc_t = nullptr; };
    Q8ScEntry q8_sc_cache_[kQ8ScCache] = {};
    int q8_sc_n_ = 0;
    size_t q8_sc_at_ = 0;
    int xq_n_type_ = -1;
    bool xq_n_q8p_ = false;
    int32_t *hid_pin_ = nullptr;
    bool prompt_pinned_ = false;   // the pinned prompt staging is in use (every expert on the main card)
    int32_t *h_tok_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr};
    const void **h_w_gu_[2] = {nullptr, nullptr}, **h_w_dn_[2] = {nullptr, nullptr};
    size_t gu_bytes_ = 0, h_bytes_ = 0, pair_rows_bytes_ = 0;
    int32_t *fp4_bounds_ = nullptr, *fp4_tile_off_ = nullptr, *fp4_blk_off_ = nullptr;
    int32_t *fp4_tok_ = nullptr, *fp4_dst_ = nullptr, *fp4_exp_ = nullptr;
    void* fp4_sort_scr_ = nullptr;
    float *fp4_gsx_ = nullptr, *fp4_gsh_ = nullptr;
    unsigned long long *fp4_blobs_[2] = {nullptr, nullptr}, *h_fp4_blobs_[2] = {nullptr, nullptr};
    int32_t *mmq_ident_ = nullptr, *heads_ids_ = nullptr, *heads_bounds_ = nullptr;
    void* xq_n_ = nullptr;   // quant_n
    void *q8_ = nullptr, *ex_xq_ = nullptr, *ex_scr_ = nullptr, *ex_plan_ = nullptr, *ex_plan2_ = nullptr;
    float* ex_rows_ = nullptr;
    float *h_x_ = nullptr, *d_x_ = nullptr, *h_rows_ = nullptr, *d_rows_ = nullptr, *h_e_ = nullptr, *h_evalid_ = nullptr;
    float *d_e_ = nullptr, *d_evalid_ = nullptr;
    uint8_t *eraw_ = nullptr, *h_eraw_ = nullptr, *d_eraw_ = nullptr;
    const std::function<void(int)>* prefill_live_ = nullptr;
    int prefill_t0_ = 0, prefill_n_ = 0;
    std::vector<int32_t> hid_, by_off_, by_cur_, by_pairs_, map_h_, tok_buf_, bounds_buf_;
    const float** rowptr_d_ = nullptr;
    const float** h_rowptr_ = nullptr;
    WindowPlan* h_plan_ = nullptr;
    float* h_rw_ = nullptr;
    int32_t *h_ids_ = nullptr, *d_ids_ = nullptr;
    uint32_t *h_words_ = nullptr, *d_words_ = nullptr;   // the card's scratch's doorbell (Scratch::h_words)
    // the L2 read-ahead during a MoE layer's wait (read_ahead): its stream, the event it starts behind, the mark it stops at
    // (device: the last word the weighted sum's wait saw) and each layer's ranges
    cudaStream_t ra_st_ = nullptr;
    cudaEvent_t ra_ev_ = nullptr;
    uint32_t* ra_mark_ = nullptr;
    std::vector<L2Ranges> ra_;
    // the joiner thread (moe_group hands it a group's CPU and second-card share; join_moe waits for its result)
    bool use_joiner_ = true;
    bool use_graphs_ = true;
    core::ExpertTier* lossy_ = nullptr;   ///< in a decode window with --route-tail-skip / --route-prior on: the tier
    std::thread joiner_;
    std::mutex jm_;
    std::condition_variable jcv_;
    bool jwork_ = false, jstop_ = false, jok_ = true;
    std::atomic<bool> jdone_{true};
    std::string jerr_;
    // the group whose CPU and second-card share is still running (join_moe ends it)
    struct Pending {
        bool on = false, cpu = false, reading = false, peer_raised = false, joiner = false;
        int tl = 0;
        uint32_t word = 0;
        core::PeerExperts* peer = nullptr;
        // the tier, the stream and the doorbell the layer ran on, as they were at the dispatch: the joiner runs the body while
        // this thread may already have swapped to the other card (set_card trades them), and `pend_card_` binds its device
        core::ExpertTier* tier = nullptr;
        cudaStream_t stream = nullptr;
        uint32_t* words = nullptr;
        core::ExpertTier::Lookup lk;
        int start[core::ExpertTier::kMaxK + 1];   // the group's distinct experts' entries (CSR): token tok[j], output row row[j]
        int tok[kLookupK], row[kLookupK];
        void reset() {
            on = cpu = reading = peer_raised = joiner = false;
            tl = 0;
            word = 0;
            peer = nullptr;
            tier = nullptr;
            stream = nullptr;
            words = nullptr;
            lk = core::ExpertTier::Lookup{};
        }
    } pend_;
    std::shared_ptr<core::ExpertTier> tier_;
    std::vector<uint8_t*> cache_;   // a sparse layer's rows in the --kv format, a window layer's fp16
    std::vector<float*> ival_, igate_;
    std::vector<uint16_t*> ipool_;   // fp16 pooled keys
    DflyHook dfly_;   // DFLY HOOK

    // ---- --gpu-mode split: two cards, the layers split at cut_ -----------------------------------------------
    // Card 0 runs the embedding, the vision and the layers [0, cut_), card 1 the layers [cut_, n_layers) with the output
    // head, the logits, the sampling and the drafter. One call's layers run in order, so a card is only ever the one the
    // host queues on: `card_` names it, and set_card trades every piece of card-bound state - the streams and events,
    // the forward scratch and the row buffers, the expert tier and its ring, the head products - and makes that card
    // current, so every launch runs on the device that owns the buffers it reads. Everything else is host state, or
    // per-layer state both cards index by the global layer.
    struct CardState {
        cudaStream_t stream = nullptr, copy = nullptr, ids_st = nullptr, ra_st = nullptr;
        cudaEvent_t ev = nullptr, eng_ev = nullptr, ra_ev = nullptr, ids_ev = nullptr, ids_done = nullptr, h_done[2] = {nullptr, nullptr};
        std::shared_ptr<Scratch> sc;
        std::shared_ptr<core::ExpertTier> tier;
        Stage stage[2];
        uint32_t* ra_mark = nullptr;
        int32_t* rope_dev = nullptr;   // [vision] the 3-D rotary table, per card
        float *fin = nullptr, *logits = nullptr, *lp = nullptr;   // the head card's window products
        int32_t *pick = nullptr, *pick_h = nullptr;
        float *h_x = nullptr, *h_rows = nullptr, *d_x = nullptr, *d_rows = nullptr;   // the tier's staging, per card
        int* d_hist = nullptr;                       // the sampler's history, on the head card
        float* d_bias = nullptr;
        float* d_resample_bias = nullptr;
        uint32_t* d_mask = nullptr;  // ... with its bias and mask
        size_t d_hist_len = 0;
        basalt::prefill::mmq::Context* mmq = nullptr;
        core::ExpertTier* lossy = nullptr;
        bool lent = false;
        int tier_lo = 0, tier_n = 0;   // the MoE layers this card's tier covers: its tl is the global l - tier_lo
        std::vector<std::vector<uint8_t>> away;   // the ring's away set, per tier layer
        Bufs big;   // this card's chunk buffers (both cards open the same row count, so the chunks run in lockstep)
        // the expert ring: its bytes, its two slots and what they are doing
        uint8_t* ring = nullptr;
        int ring_cap = 0;
        std::vector<int32_t> ring_pos[2];
        cudaEvent_t ring_copied[2] = {nullptr, nullptr}, ring_done[2] = {nullptr, nullptr};
        int ring_layer[2] = {-1, -1};
        bool ring_ok[2] = {false, false};
    };
    std::array<CardState, 2> cs_;
    int card_ = 0;        // the card the next launch is queued on (always 0 without a split)
    int cut_ = 0;         // the first layer card 1 runs (0 without a split)
    bool split_ = false;
    int pend_card_ = 0;   // the card the layer with a pending MoE ran on (its joiner binds to that device)

    // The X of the last layer card 0 ran, handed to card 1's first layer through pinned host memory (a GeForce pair has
    // no peer access): two slots, so the next chunk's copy-out needs no wait for this one's copy-in.
    struct Handoff {
        float* h[2] = {nullptr, nullptr};
        float* last = nullptr;
        int64_t floats = 0;
        int slot = 0;
    } hand_;

    void store_card(CardState& a) {
        a.stream = stream_; a.copy = copy_; a.ids_st = ids_st_; a.ra_st = ra_st_;
        a.ev = ev_; a.eng_ev = eng_ev_; a.ra_ev = ra_ev_; a.ids_ev = ids_ev_; a.ids_done = ids_done_;
        a.h_done[0] = h_done_[0]; a.h_done[1] = h_done_[1];
        a.ra_mark = ra_mark_; a.rope_dev = rope_dev_;
        a.fin = fin_; a.logits = logits_; a.lp = lp_; a.pick = pick_; a.pick_h = pick_h_;
        a.h_x = h_x_; a.h_rows = h_rows_; a.d_x = d_x_; a.d_rows = d_rows_;
        a.d_hist = d_hist_; a.d_bias = d_bias_; a.d_resample_bias = d_resample_bias_; a.d_mask = d_mask_; a.d_hist_len = d_hist_len_;
        a.mmq = mmq_; a.lossy = lossy_; a.lent = lent_; a.tier_lo = tier_lo_c_; a.tier_n = tier_n_c_;
        std::swap(a.sc, sc_); std::swap(a.tier, tier_); std::swap(a.away, away_); std::swap(a.big, big_);
        for (int i = 0; i < 2; ++i) {
            std::swap(a.stage[i], stage_[i]);
            std::swap(a.ring_pos[i], ring_pos_[i]);
            std::swap(a.ring_copied[i], ring_copied_[i]);
            std::swap(a.ring_done[i], ring_done_[i]);
            std::swap(a.ring_layer[i], ring_layer_[i]);
            std::swap(a.ring_ok[i], ring_ok_[i]);
        }
        std::swap(a.ring, ring_); std::swap(a.ring_cap, ring_cap_);
    }
    void load_card(CardState& b) {
        stream_ = b.stream; copy_ = b.copy; ids_st_ = b.ids_st; ra_st_ = b.ra_st;
        ev_ = b.ev; eng_ev_ = b.eng_ev; ra_ev_ = b.ra_ev; ids_ev_ = b.ids_ev; ids_done_ = b.ids_done;
        h_done_[0] = b.h_done[0]; h_done_[1] = b.h_done[1];
        ra_mark_ = b.ra_mark; rope_dev_ = b.rope_dev;
        fin_ = b.fin; logits_ = b.logits; lp_ = b.lp; pick_ = b.pick; pick_h_ = b.pick_h;
        h_x_ = b.h_x; h_rows_ = b.h_rows; d_x_ = b.d_x; d_rows_ = b.d_rows;
        d_hist_ = b.d_hist; d_bias_ = b.d_bias; d_resample_bias_ = b.d_resample_bias; d_mask_ = b.d_mask; d_hist_len_ = b.d_hist_len;
        mmq_ = b.mmq; lossy_ = b.lossy; lent_ = b.lent; tier_lo_c_ = b.tier_lo; tier_n_c_ = b.tier_n;
        std::swap(b.sc, sc_); std::swap(b.tier, tier_); std::swap(b.away, away_); std::swap(b.big, big_);
        for (int i = 0; i < 2; ++i) {
            std::swap(b.stage[i], stage_[i]);
            std::swap(b.ring_pos[i], ring_pos_[i]);
            std::swap(b.ring_copied[i], ring_copied_[i]);
            std::swap(b.ring_done[i], ring_done_[i]);
            std::swap(b.ring_layer[i], ring_layer_[i]);
            std::swap(b.ring_ok[i], ring_ok_[i]);
        }
        std::swap(b.ring, ring_); std::swap(b.ring_cap, ring_cap_);
        if (sc_) adopt(*sc_);
        if (big_bufs_ && big_.rows) use(big_);
        else if (sc_) use(wide_bufs_ && sc_->wide.rows ? sc_->wide : sc_->dec);
    }
    void set_card(int to) {
        if (!split_) return;
        if (to == card_) { cudaSetDevice(m_.card_device(to)); return; }
        store_card(cs_[(size_t) card_]);
        load_card(cs_[(size_t) to]);
        card_ = to;
        cudaSetDevice(m_.card_device(to));
    }
    // Runs one call on card `to` and restores the previous one when it ends (the entry points that touch the head card's
    // logits, sampler or drafter, and the per-layer loops over both cards' caches).
    struct ToCard {
        Session& s;
        int was;
        ToCard(Session& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };
    bool active_state_ = false;            // the slot's drafter is made (its pooled memory backs with its first position)
    std::array<core::PooledKv, 2> pk_;     // each card's caches and slot state, backed from the card's KV pool
    int64_t backed_ = 0;   // positions every card's memory is backed for
    std::vector<int32_t> hist_, picks_;
    bool bias_on_ = false;
    float* d_bias_ = nullptr;
    float* d_resample_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    int* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    // [vision]
    bool vis_shrunk_ = false;            // the image encoder took the slots beside the base arena
    bool vis_lent_ = false;              // ... and every slot the tier lends
    RopeTrack rope_;
    int32_t* rope_dev_ = nullptr;
    int64_t rope_uploaded_ = 0;
    int32_t* rope_pin_ = nullptr;   // the split: pinned staging of the rope table, so both cards' copies never wait on a busy stream
    size_t rope_pin_n_ = 0;         // ... its size in int32 entries (3 per position)
    bool rope_on_ = false;               // a picture has been fed: the kernels read the rotary table
    const float* emb_rows_ = nullptr;    // the embeddings of the rows being run, in place of the tokens'
    int32_t img_start_ = 0;              // the first position of the block being fed
    int img_nx_ = 1, img_j_ = 0;         // its columns (newline included) and the row of its first run row
    int last_rows_ = 0;
    // prompt timing (host wall time at the sync points): the work queued before a layer's MoE, the MoE itself, the Engram's reads
    double t_pre_ms_ = 0, t_moe_ms_ = 0, t_eng_ms_ = 0, t_build_ms_ = 0, t_issue_ms_ = 0, t_att_ms_ = 0, t_ffn_ms_ = 0;
    double t_eng_read_ms_ = 0, t_eng_norm_ms_ = 0;
    std::atomic<double> t_ring_ms_{0};
    static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(Hy4Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::hy4flash
