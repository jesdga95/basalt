#pragma once

#include "common.hpp"
#include "staging.hpp"
#include "peer.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/model/loop/kernels.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/cpu_rows.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include <algorithm>
#include <atomic>
#include <vector>
#include <memory>
#include <future>

namespace basalt::prefill {
using namespace detail;

/// TP=2: the amax exchange of the full-row activation scales, a sum all-reduce over the pair (`user`) of the n floats
/// each rank filled its half of (the buffer has room past n for the round up to 4).  The ranks' hosts meet before the
/// launch: one of them may still be in a layer's first-use work, which the other card's waiting kernel would hold up.
inline void tp_amax_exchange(void* user, float* buf, int64_t n, void* stream) {
    basalt::kernels::tp_allreduce_f32_met(buf, buf, (int) ((n + 3) & ~3LL),
                                          *static_cast<const basalt::kernels::TpSync*>(user), stream);
}

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false;
    uint32_t* hist = nullptr;                // routed-entry counts per (layer, expert); see route_hist_reset
    int64_t hist_n = 0, hist_tokens = 0;
    bool hist_on = false;
    cudaStream_t cs = nullptr, copy = nullptr, history_copy = nullptr;
    cudaEvent_t stage_available = nullptr, stage_append_done = nullptr, history_done = nullptr;
    bool history_busy = false;
    double link_gbps = 0.0;                           // host-to-device rate (GB/s) from startup plan or device_rates
    double card_bw_gbps = 0.0;                        // device memory bandwidth (GB/s) from device_rates
    bool sync_history_copy(std::string& err) {
        if (history_copy == nullptr) return true;
        const cudaError_t st = cudaStreamSynchronize(history_copy);
        history_busy = false;
        if (st != cudaSuccess) {
            err = std::string("prefill: history copy stream: ") + cudaGetErrorString(st);
            return false;
        }
        return true;
    }
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // the hyper-connection read's row scales (T x 4)
    // R's rows in BF16 inside a chunk (the first half of R's FP32 allocation; FP32 between chunks: r_widen/r_narrow)
    uint16_t* Rb = nullptr;
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    // mixed holds the FFN half's rows: the int8 hc path writes only their 16-bit images there (the FP4 experts quantize
    // mixed_h), and a reader of the FP32 rows widens mixed_h first (mixed32())
    bool mixed32_ok = true;
    // the MoE half's combine, left to the next hc read (hc_read's cb) instead of written to bo; comb.Dm null: none
    HcCombine comb;
    float* mixed32(int64_t T, void* stream);
    // the BF16 hyper-connection matrices' rows (a pack without int8 or FP8 ones): the normed rows' BF16 image, the
    // bottleneck's, the gated rows
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    float* gated = nullptr;
    float* nat = nullptr;   // a native GGUF projection's FP32 products (Gemm::native_bf16)
    uint16_t* yn = nullptr;   // the GDN norm's FP16 rows for a native out projection, an adapter's step beside one, or a dense STQ ssm_out's input
    // dense STQ-Trellis (meta.dense_stq): the pack's dense projections in that form.  `init` scans this card's
    // weight table before `carve`, so `yn` (in the shared GDN region), `stq_out`, `stq_x` and `stq_scr` come from
    // the same Alloc as every other prefill buffer (borrowed loan or owned) and are counted in `bytes_needed`.
    bool has_dense_stq = false;
    StqBounds stq_bounds;                      // this card's tensors: any, and the widest in / out / gate-up rows
    basalt::kernels::StqPromptScratch stq_scr; // the prompt kernels' scratch, carved for kStqPromptChunk rows
    float* stq_out = nullptr;                  // one chunk's FP32 product rows (kStqPromptChunk x max_out)
    float* stq_x = nullptr;                    // one chunk's FP16 rows widened to FP32 (kStqPromptChunk x max_in)
    int64_t stq_chunk = 0;                     // the rows per stq_prompt call (kStqPromptChunk when active)
    float* ad_z = nullptr;    // the adapter kernels' scratch; null without adapters
    float* yf = nullptr;   // the GDN norm's FP32 rows (the LoRA route only): the out LoRA's input, as in the verify window
    uint16_t* bo = nullptr;   // BF16 rows: the attention half's and the MoE half's output, read by the hyper-connection write
    // the looped adapter (loop_hooks.hpp): the kept residuals, the entry/mixer scratch of loop_rows rows, the LoRA scratch
    float *R_anchor = nullptr, *R_mprev = nullptr, *lora_tmp = nullptr;
    uint8_t* sh_q8 = nullptr;   // the shared-expert LoRA route's q8_1 activation plane
                                // (native_q8_1_bytes(N, min(T, kernels::kSharedMultiRows)); shared_expert_multi
                                // reuses this plane across its 320-row calls, so 320 rows is the whole need)
    basalt::kernels::LoopScratch loop_sc;
    int64_t loop_rows = 0;
    // GDN
    uint16_t *qkv = nullptr, *z = nullptr, *y = nullptr;   // BF16: the recurrence's input rows and its output before the norm
    float *ab = nullptr, *gate = nullptr, *beta = nullptr;
    void* gdn_work = nullptr;   // the recurrence's packets (gdn_work_bytes)
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    /// The QSA layer's BF16 rows (the default int8/FP16 KV without rotation, qsa_bf16): K, V, q_full and q, in place of
    /// the FP32 ones above, which stay null then.  `attn` is then only the union and selection scratch (attn_bytes).
    uint16_t *Kb = nullptr, *Vb = nullptr, *Qfb = nullptr, *qb = nullptr;
    bool qsa_bf16 = false;
    bool qsa_staging = false;   // the BF16 layout holds the q/k/v products in FP32 and narrows them
    float* bo_f32 = nullptr;        // the out projection's FP32 rows, narrowed once into bo
    float* attn_h_f32 = nullptr;    // the attention's FP16 rows widened to FP32 for the out delta
    bool qsa_o_staging = false;     // an out-projection LoRA is staged in FP32
    uint64_t attn_bytes = 0;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // [sel_batch, max_blocks]
    float* tp_ref_sc = nullptr;           // --exp qsa_two_pass_check=1: the 3xTF32 row and ids, on this stage's card
    int32_t* tp_ref_ids = nullptr;
    int64_t sel_batch = 256, max_blocks = 0;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr,
          *sg = nullptr;
    uint16_t *shared = nullptr, *sgate = nullptr, *sup = nullptr;   // BF16 rows
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr;
    // MMQ: the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    void* act_i8 = nullptr;                  // the int8 image of a product's activations
    float* H = nullptr;
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::vector<int32_t> bounds_host;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // The pinned inputs are free for CPU results once every selected row has been quantized.
    float* cpu_rows = nullptr;
    size_t cpu_rows_n = 0;
    CpuInputRows cpu_inputs;
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    cudaStream_t cpu_s = nullptr;
    // The share of the streamed experts the CPU computes. Fixed, not timing-driven: the CPU and the GPU round
    // differently, so a share that moved with timing would change the output from run to run.
    double cpu_share_now = 0.6;
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them), and the GPU idles meanwhile.
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    int dq_of[DQ] = {};   // the expert each ring buffer holds, -1 when it holds none
    // The dequantizer runs on its own stream: `dq_done[s]` is recorded when slot s's fp16 weights are made, and the
    // compute stream waits on it before the slot's first GEMM; `dq_free[s]` is recorded after the slot's last GEMM, and
    // the dequantizer waits on it before writing s again.
    cudaStream_t dq_s = nullptr;
    cudaEvent_t dq_done[DQ] = {}, dq_free[DQ] = {};
    bool dq_live = false;
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    std::unique_ptr<Stager> stager;          // the unpinned experts' host copies
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // A chunk below stream_all_min(): the next layer's routing guessed from this layer's FFN rows (the next layer's router
    // on them; on the device and in mapped host memory), the rows it gives each expert, and per layer parity the
    // layer whose experts were copied ahead and each one's ring slot (-1: not copied ahead).
    int32_t *guess_ids = nullptr, *guess_host = nullptr, *guess_host_dev = nullptr;
    float* guess_w = nullptr;
    int64_t guess_cap = 0, guess_layer = -1;
    std::vector<int32_t> guess_rows;
    std::vector<int32_t> ahead_slot[2];
    int64_t ahead_layer[2] = {-1, -1};
    cudaEvent_t ahead_ev = nullptr;          // where on the compute stream the copies ahead may start
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_go = nullptr;            // the compute stream's point the side upload of the rows starts after
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    basalt::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    // layer split: the device, and the hand-off to the next stage (two chunk buffers, pinned when possible)
    int device = -1;
    float* hand[2] = {};
    bool hand_pinned[2] = {};
    int64_t hand_rows = 0;                   // the rows each hand-off buffer holds
    size_t hand_row_bytes = 0;               // ... and a row's bytes: BF16 from `init`, FP32 from `reserve_hand_off`
    // the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    bool peer_share = true;                  // set_peer_share
    core::PeerExperts* ring_peer = nullptr;  // --peer-exclusive: experts held only there are copied from its memory
    // set_ring_remote: another card's cache, read for the experts without a pinned host copy
    const int32_t* remote_res = nullptr;
    const core::ExpertCache* remote_cache = nullptr;
    int remote_dev = -1;
    PeerStage peer_stage;                    // the asynchronous host-staged copy of those experts
    // 2-GPU Tensor Parallelism (FP32 all-reduce).  Each rank's half of a half-layer's output
    // in FP32 (tp_bo32; shared_expert stages its FP32 rows there and tp_moe_combine32 folds routed experts in place),
    // summed across the ranks and rounded to BF16 once into bo; the
    // int8 and FP4 activation scales of a product whose input rows are split come from the full row's amax, exchanged
    // through tp_amax (3 T K + 4 floats); tp_comb: the MoE half's combine, left to the all-reduce's per-slice producer
    const kernels::TpSync* tp_sync = nullptr;
    float* tp_bo32 = nullptr;
    float* tp_amax = nullptr;
    struct TpComb {
        const float* Dm = nullptr;        ///< FP32 slot rows, or
        const uint16_t* Dm16 = nullptr;   ///< BF16 slot rows (the fused FP4 path)
        int k = 0;                        ///< 0: none pending
    } tp_comb;
    TpPleShare* tp_ple = nullptr;
    // row-cache warm-up of the prompt's later parts (set_ple_warm)
    struct PleWarm {
        std::vector<int64_t> tok;            // tokens[from - 2, to)
        int64_t run_pos0 = 0, to = 0;
        bool pending = false;
        std::atomic<bool> stop{false};
        std::future<void> fut;
    } warm;
};

}  // namespace basalt::prefill
