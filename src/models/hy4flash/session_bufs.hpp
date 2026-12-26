// src/models/hy4flash/session_bufs.hpp - the constants, the expert plan types and the row buffers and forward scratch of a Hy4-flash session.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/moe_stq.hpp"
#include "basalt/models/hy4flash/kernels.hpp"
#include "models/hy4flash/context_policy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace basalt::models::hy4flash {

namespace session_bufs_detail {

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
using ctxp::kStqChunkRows;                     // row sub-chunk for the STQ prompt's FP16 GEMMs (fits the FP16 activation buffers and stq_gu_)
constexpr int kStqFusedRows = 24;              // experts with at most this many rows run fused exl3_expert_grouped (no FP16 materialization)
using ctxp::kStqDqSlots;                       // FP16 dequant ring depth (per-slot events overlap dequant with GEMMs)
constexpr int kStqMaxBuckets = kernels::cpu::kExl3MaxRateBuckets; // rate buckets of one v8 grouped dispatch (covers all EXL3 + 36 W16/sub-24/W18 PAIR1 types)
static_assert(kLaunchRows >= kStqChunkRows, "STQ prompt sub-chunk fits stage.tok");
// The most words a v8 grouped dispatch packs: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
constexpr int kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;

// One layer's pinned plans: seven words per expert plus two header words and at most one pad word per batch.
inline int64_t stq_v8_host_words(int64_t experts) { return std::max<int64_t>(kMaxV8Words, 10 * experts + 64); }

// What a card's expert tier leaves free beside its slots: the kernel modules still to load, and beside the homes the
// prompt path's workspaces.
inline core::ExpertTier::Reserve expert_tier_reserve() {
    core::ExpertTier::Reserve r;
    r.copies = kModuleRoom;
    r.homes = kPromptRoom + kModuleRoom;
    r.beside_homes = 1ull << 30;
    r.modules = kModuleRoom;
    return r;
}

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

// One expert's GPU plan for the fused prompt path (a single group), uploaded beside its rows' bounds.
struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

// The buffers that scale with the rows of a call: a decode window's, or a prompt chunk's (opened while a prompt runs, with the tier's
// slots lent to them). `dev` and `host` own the memory; the named pointers only point into it, and some of a prompt chunk's share
// bytes (make_bufs, ctxp::prompt_scratch).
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
    // the STQ prompt (has_stq_layers() and R > kMaxWindow): the chunk's latent rows in FP16, the per-parity pinned
    // staging of the launches' token rows and v8 plans, and the prompt's two slots for staged small experts
    uint16_t* stq_x_f16 = nullptr;
    uint8_t* stq_batch_blobs[2] = {nullptr, nullptr};
    int32_t* stq_tok_h[2] = {nullptr, nullptr};
    uint32_t* stq_v8_h[2] = {nullptr, nullptr};
    int64_t stq_v8_max_rows = 0;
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
    // STQ / EXL3 layers (the pack has any): the prompt path's FP16 dequant ring (kStqDqSlots experts in flight: the
    // gate/up rows and the down rows, per slot), its fused-path scratch and plans, its gate/up intermediate, one expert
    // staged per slot, and the stream and events that overlap the dequant with the GEMMs (build_scratch)
    void *stq_dq_gu[kStqDqSlots] = {}, *stq_dq_dn[kStqDqSlots] = {};
    void *stq_gu = nullptr, *stq_fused_scr = nullptr;
    void* stq_pair1_scr = nullptr;
    int64_t stq_pair1_cap_rows = 0;
    int stq_pair1_max_group = 0;
    uint8_t* stq_stage_dev[2] = {nullptr, nullptr};
    StqFusedPlan *stq_fused_plan = nullptr;    // device: [layer parity][expert] plans of the fused prompt path
    StqFusedPlan *h_stq_fused_plan = nullptr;  // pinned host twin
    cudaStream_t stq_dq_stream = nullptr;
    cudaEvent_t stq_dq_done[kStqDqSlots] = {}, stq_dq_free[kStqDqSlots] = {};
    void* exl3 = nullptr;   ///< dense EXL3 projections' scratch (null on a pack without them)
    size_t exl3_bytes = 0;
    void* exl3_q8 = nullptr;   ///< dense EXL3 prompt path: the dequantized Q8 planes of one matrix
    size_t exl3_q8_bytes = 0;
    // EXL3 routed-expert prompt path (MXFP8 weights and activation planes, one chunk batch at a time)
    void *stq_mx_w = nullptr, *stq_mx_z = nullptr;
    void *stq_mx_gact = nullptr, *stq_mx_uact = nullptr, *stq_mx_hact = nullptr;
    void *stq_mx_blobs = nullptr, *stq_mx_bounds = nullptr, *stq_mx_blkoff = nullptr;   // kStqMxSlots slots each
    void *h_stq_mx_blobs = nullptr, *h_stq_mx_bounds = nullptr, *h_stq_mx_blkoff = nullptr;   // pinned, kStqMxSlots each
    cudaEvent_t stq_mx_done[kernels::kStqMxSlots] = {};   // per slot: recorded after the slot's last kernel
    struct Staged {
        uint8_t* blobs = nullptr;
        int32_t *tok = nullptr, *bounds = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
    } stage[2];
    const float** rowptr_d = nullptr;
    const float** h_rowptr = nullptr;
    void* h_plan = nullptr;
    int32_t* ad_rows = nullptr;
    float* ad_z = nullptr;
    ~Scratch() {
        const core::OnDevice on(device);
        for (cudaGraphExec_t& g : gbx)
            if (g) cudaGraphExecDestroy(g);
        for (int i = 0; i < kStqDqSlots; ++i) {
            if (stq_dq_done[i]) cudaEventDestroy(stq_dq_done[i]);
            if (stq_dq_free[i]) cudaEventDestroy(stq_dq_free[i]);
        }
        for (int i = 0; i < kernels::kStqMxSlots; ++i)
            if (stq_mx_done[i]) cudaEventDestroy(stq_mx_done[i]);
        if (stq_dq_stream) cudaStreamDestroy(stq_dq_stream);
        dec.release();
        wide.release();
        for (void* p : dev) cudaFree(p);
        for (void* p : pinned) cudaFreeHost(p);
    }
};

}  // namespace session_bufs_detail
using namespace session_bufs_detail;

}  // namespace basalt::models::hy4flash
