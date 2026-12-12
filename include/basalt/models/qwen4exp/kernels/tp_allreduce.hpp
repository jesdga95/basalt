#pragma once
// include/basalt/models/qwen4exp/kernels/tp_allreduce.hpp - 2-GPU direct-P2P All-Reduce and logit gather.
//
// Uses UVA + cudaDeviceEnablePeerAccess with posted PCIe writes (PUSH) into a 4-slot ring buffer and system-scope
// release/acquire monotonic epoch flags stored in device memory, so captured CUDA graphs replay without host updates.
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

struct TpSync {
    static constexpr int kSlots = 4;
    static constexpr int kHeadMaxT = 16;
    static constexpr int kHeadSub = 8;
    static constexpr int kHeadMaxK = 64;

    int dev = -1;
    int peer_dev = -1;
    int rank = 0;                   ///< 0 or 1
    int max_f32_elems = 0;          ///< per-slot FP32 capacity
    int max_bf16_elems = 0;         ///< per-slot BF16 capacity
    mutable uint64_t host_epoch = 0;///< host-tracked monotonic epoch for uncaptured prefill DMA path

    uint64_t* my_epoch = nullptr;   ///< local VRAM [1], monotonic counter
    uint64_t* my_sig = nullptr;     ///< local VRAM [1], written by peer via P2P
    uint64_t* peer_sig = nullptr;   ///< peer VRAM [1]

    uint32_t* arrive_cnt = nullptr; ///< local VRAM [1], multi-block arrival counter
    uint64_t* local_ready = nullptr;///< local VRAM [1], multi-block broadcast flag

    float* my_recv_f32 = nullptr;   ///< local VRAM [kSlots * max_f32_elems]
    float* peer_recv_f32 = nullptr; ///< peer VRAM [kSlots * max_f32_elems]

    uint16_t* my_recv_bf16 = nullptr;   ///< local VRAM [kSlots * max_bf16_elems]
    uint16_t* peer_recv_bf16 = nullptr; ///< peer VRAM [kSlots * max_bf16_elems]

    // Separate epoch/signal pair for rank-1 -> rank-0 LM head logit / top-k push
    uint64_t* head_epoch = nullptr;
    uint64_t* head_sig = nullptr;
    uint64_t* peer_head_sig = nullptr;
    uint32_t* head_arrive = nullptr;
    uint64_t* my_head_topk = nullptr;   ///< Rank 0 VRAM [kSlots * kHeadMaxT * kHeadSub * kHeadMaxK]
    uint64_t* peer_head_topk = nullptr; ///< Rank 1 view of Rank 0's my_head_topk
    uint64_t* head_r0_arg = nullptr;    ///< Rank 0 local scratch [kHeadMaxT * kHeadSub]
    uint32_t* head_row_arr = nullptr;   ///< Rank 0 per-row arrival counters [kHeadMaxT]

    uint32_t* h_abort = nullptr;    ///< mapped host [1], shared across both ranks
    uint32_t* h_timeout = nullptr;  ///< mapped host [1], shared across both ranks
    uint32_t* d_abort = nullptr;    ///< device pointer to h_abort
    uint32_t* d_timeout = nullptr;  ///< device pointer to h_timeout

    void* dma_ev[kSlots] = {};      ///< local cudaEvent_t (cudaEventDisableTiming) for DMA prefill all-reduce
    void* peer_dma_ev[kSlots] = {}; ///< peer's dma_ev[kSlots]
    void* dma_bar = nullptr;        ///< shared 2-rank CPU rendezvous for cudaEventRecord -> cudaStreamWaitEvent

    bool valid() const { return dev >= 0 && my_epoch != nullptr && my_sig != nullptr && peer_sig != nullptr; }
};

/// Allocates paired TP=2 P2P sync buffers on dev0 (rank 0) and dev1 (rank 1).
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int max_bf16_elems, std::string& err);

/// Frees paired TP=2 P2P sync buffers.
void tp_sync_free(TpSync pair[2]);

/// Signals the host-mapped abort flag so any spinning GPU wait exits cleanly.
void tp_sync_abort(const TpSync& sync);

/// True if either rank's watchdog tripped.
bool tp_sync_timed_out(const TpSync& sync);

/// Deterministic 2-GPU FP32 All-Reduce (`out = rank0_in + rank1_in`, in-place safe). n_elems must be divisible by 4.
void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream);

/// Deterministic 2-GPU BF16 All-Reduce (`out = rank0_in + rank1_in`, in-place safe). n_elems must be divisible by 8.
void tp_allreduce_bf16(const uint16_t* in_local, uint16_t* out, int n_elems, const TpSync& sync, void* stream);

/// Rank 1 pushes [T x r1] FP32 logits into Rank 0's peer_logits_dst[t * ld_dst + 0..r1-1] and signals peer_head_sig.
/// r1 and ld_dst must be divisible by 4.
void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream);

/// Rank 0 waits for Rank 1's tp_push_logits_f32 completion signal.
void tp_wait_logits(const TpSync& sync, void* stream);

/// Rank 1 distributed LM head push: *keep_d == 1 pushes 64-byte/row greedy argmax, 2..64 pushes per-slice top-k,
/// 0 pushes full [T x r1] logits. Requires T <= TpSync::kHeadMaxT and r0, r1, ld_dst divisible by 4.
void tp_head_push(const float* local_y, float* peer_logits_dst, const int32_t* keep_d,
                  int T, int r0, int r1, int ld_dst, const TpSync& sync, void* stream);

/// Rank 0 distributed LM head merge/finish matching tp_head_push: computes m_out (greedy / full) or populates
/// head_logits[r0..n_vocab) with -inf + Rank 1's top-k candidates (2..64). Requires T <= TpSync::kHeadMaxT.
void tp_head_finish(float* head_logits, int32_t* m_out, const int32_t* keep_d,
                    int T, int r0, int n_vocab, const TpSync& sync, void* stream);

/// One-time P2P gather of `n_rows` listed int8 bit-plane head rows (`row_ids[0..n_rows)`) into contiguous `dst_planes`/`dst_scales`.
void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids,
                       int n_rows, int hidden, uint8_t* dst_planes, float* dst_scales, void* stream);

/// Rank 1 DFlash 2 head_topk push: remaps local row indices through `row_ids` and pushes top-k pairs via P2P.
void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp,
                        int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream);

/// Rank 0 DFlash 2 head_topk merge: waits for Rank 1's push and merges both sorted top-k lists in-place into `lp`.
void tp_dflash2_merge_lp(float* lp, const float* r1_lp,
                         int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream);

/// Replaces non-resident routed expert IDs (where res_layer[id] < 0) with -1 in-place (for prefill EP=2).
void tp_mask_nonresident_ids(int32_t* ids, const int32_t* res_layer, int64_t n, int n_expert, void* stream);

}  // namespace basalt::kernels
