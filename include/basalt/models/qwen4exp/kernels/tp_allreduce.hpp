#pragma once
// include/basalt/models/qwen4exp/kernels/tp_allreduce.hpp - 2-GPU All-Reduce and logit gather.
//
// Posted PCIe writes (PUSH) into a 4-slot ring buffer and system-scope release/acquire monotonic epoch flags, so
// captured CUDA graphs replay without host updates.  The mailboxes and flags sit in the peer's VRAM (TpLink::P2P,
// UVA + cudaDeviceEnablePeerAccess) or in one mapped pinned host region both cards address (TpLink::Host, for a pair
// without P2P); the kernels are the same, only the addresses differ.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace basalt::kernels {

enum class TpLink { P2P, Host };

/// The link two cards use: P2P when CUDA reports peer access both ways, else host memory.  `force` "p2p" or "host"
/// (--diag-tensor-link) picks one; a forced P2P the pair does not have fails with `err`.
bool tp_link_choose(int dev0, int dev1, const std::string& force, TpLink& link, std::string& err);
const char* tp_link_name(TpLink link);

struct TpSync {
    static constexpr int kSlots = 4;
    static constexpr int kHeadMaxT = 16;
    static constexpr int kHeadSub = 8;
    static constexpr int kHeadMaxK = 64;

    int dev = -1;
    int peer_dev = -1;
    int rank = 0;                   ///< 0 or 1
    int max_f32_elems = 0;          ///< per-slot FP32 capacity
    TpLink link = TpLink::P2P;
    uint8_t* h_region = nullptr;    ///< TpLink::Host: the pair's mapped pinned region (mailboxes, flags, top-k inbox)

    uint64_t* my_epoch = nullptr;   ///< local VRAM [1], monotonic counter
    uint64_t* my_sig = nullptr;     ///< [1] written by the peer (local VRAM, or the host region)
    uint64_t* peer_sig = nullptr;   ///< [1] the peer's my_sig

    uint32_t* arrive_cnt = nullptr; ///< local VRAM [1], multi-block arrival counter
    uint64_t* local_ready = nullptr;///< local VRAM [1], multi-block broadcast flag

    float* my_recv_f32 = nullptr;   ///< [kSlots * max_f32_elems] (local VRAM, or the host region)
    float* peer_recv_f32 = nullptr; ///< the peer's my_recv_f32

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

    void* dma_bar = nullptr;        ///< the prompt pair's shared 2-rank host rendezvous (the sliced all-reduce's events)

    // the sliced prompt all-reduce (tp_sliced_*): a reduce-scatter of FP32 halves, then an all-gather of the BF16
    // sums.  This rank's FP32 sends run on their own copy stream, so the caller's per-slice work overlaps the copies
    // still in flight; the receive areas are flat [rows][row_elems], apart from the all-reduce inboxes so a peer
    // ahead by an all-reduce never writes into a slice still being read
    float* my_recv_sl = nullptr;            ///< [sl_elems / 2] FP32: the peer's partial of this rank's columns (packed [rows][h])
    float* peer_recv_sl = nullptr;          ///< the peer's my_recv_sl
    float* sl_stage = nullptr;              ///< host memory only: [sl_elems / 2] FP32 in VRAM, this rank's columns of
                                            ///< my_recv_sl brought over by the copy engine before the sum reads them
    uint16_t* my_recv_ag = nullptr;         ///< [sl_elems / 2] BF16: the peer's sums of its columns (packed [rows][h])
    uint16_t* peer_recv_ag = nullptr;       ///< the peer's my_recv_ag
    int64_t sl_elems = 0;
    static constexpr int kMaxSlices = 8;
    mutable uint64_t sl_epoch = 0;          ///< host epoch of the sliced all-reduces
    void* sl_copy = nullptr;                ///< local cudaStream_t of this rank's sends
    void* sl_sum = nullptr;                 ///< local cudaStream_t of this rank's sums
    void* sl_ag = nullptr;                  ///< local cudaStream_t of the copies of the peer's sums into `out16`
    void* sl_push = nullptr;                ///< local cudaStream_t of the copies of this rank's sums to the peer
    void* sl_in_ev[kMaxSlices] = {};        ///< local: slice s of the partial is written (recorded on the caller's stream)
    void* sl_sent_ev[kMaxSlices] = {};      ///< local: slice s of this rank's partial has landed in the peer's area
    void* peer_sl_sent_ev[kMaxSlices] = {}; ///< the peer's sl_sent_ev
    void* sl_sum_ev[kMaxSlices] = {};       ///< local: slice s's sums of this rank's columns are in `out16`
    void* sl_push_ev[kMaxSlices] = {};      ///< local: those sums have landed in the peer's area
    void* peer_sl_push_ev[kMaxSlices] = {}; ///< the peer's sl_push_ev
    void* sl_ag_ev[kMaxSlices] = {};        ///< local: slice s of `out16` holds both ranks' sums
    void* sl_used_ev = nullptr;             ///< local: this rank no longer reads its receive areas
    void* peer_sl_used_ev = nullptr;        ///< the peer's sl_used_ev

    bool valid() const { return dev >= 0 && my_epoch != nullptr && my_sig != nullptr && peer_sig != nullptr; }
};

/// Allocates paired TP=2 sync buffers for dev0 (rank 0) and dev1 (rank 1) over `link`: all-reduce inboxes of
/// `max_f32_elems` a slot and, with `sliced_elems` > 0 (the prompt path's pair), the sliced all-reduce's receive area,
/// streams and events; a decode pair of 65536 or more a slot also has rank 0's head top-k inbox.
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err);

/// Frees paired TP=2 sync buffers.
void tp_sync_free(TpSync pair[2]);

/// Signals the host-mapped abort flag so any spinning GPU wait exits cleanly.
void tp_sync_abort(const TpSync& sync);

/// True if a wait of the pair timed out or the abort word is up: the window that ran it failed.
bool tp_sync_timed_out(const TpSync& sync);

/// After a failed window: raises the abort word (so no wait of the pair still spins), waits up to `wait_ms` for both
/// cards to finish their work, then zeroes the pair's counters, flags and host epochs and clears the abort and timeout
/// words, so the next all-reduce starts as the first did.  Nothing to do (true) when the pair did not fail.  False with
/// `err` when a card did not finish in time or reports an error: the cards no longer agree, and the engine ends.
bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err);

/// Deterministic 2-GPU FP32 All-Reduce (`out = rank0_in + rank1_in`, in-place safe). n_elems must be divisible by 4;
/// more than the inbox holds goes in inbox-sized pieces.
void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream);


/// The prompt path's all-reduce in row slices, so the caller's per-row work on the slices already summed runs while
/// the later slices are still on the link (both ranks call the same sequence, from their own host threads).  The
/// partials are FP32 and their sum is rounded to BF16 once, the one card's rounding of the whole product.  Rank r
/// sums columns [r h, (r + 1) h) of every row (h = row_elems / 2): it sends the peer the FP32 half of its partial the
/// peer sums, then the BF16 sums of its own half (3 bytes an element each way instead of 4):
///   tp_sliced_begin   the FP32 partial `in_local` [rows][row_elems] is complete on `stream`: its slices' halves go
///                     to the peer on this rank's copy stream.  With `produce`, the partial is written here instead:
///                     produce(r0, nr) queues slice [r0, r0 + nr)'s rows on `stream`, slice by slice, and each slice's
///                     send starts as its rows are written
///                     (`out16`, a [rows][row_elems] BF16 area, takes the sums); on this rank's sum stream, as the
///                     peer's half of each slice lands, this rank's columns are summed, rounded to BF16 and written
///                     into `out16`, and this rank's push stream copies them into the peer's receive area; on this
///                     rank's all-gather stream the peer's sums of each slice are copied into `out16` as they land
///   tp_sliced_slice   `stream` waits until slice s of `out16` holds both ranks' sums; returns the slice's rows
///   tp_sliced_end     after the caller's last read: the receive area is free for the peer's next send, and the next
///                     write of `in_local` or `out16` on `stream` waits for this rank's sends
/// The sum is rank 0's partial plus rank 1's on both ranks.  `in_local` is not written.  tp_sliced_fits says whether
/// the receive area holds `rows` rows; tp_sliced_count is the slice count the begin call uses for them.
struct TpSliced {
    const float* in = nullptr;
    uint16_t* out16 = nullptr;
    int rows = 0, row_elems = 0, slices = 0;
    bool live = false;   ///< false when the sync was aborted: the slices return the partial rows unsummed
};
bool tp_sliced_fits(const TpSync& sync, int rows, int row_elems);
int tp_sliced_count(int rows);
void tp_sliced_rows(const TpSliced& p, int s, int& r0, int& nr);
TpSliced tp_sliced_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync,
                         void* stream, const std::function<void(int r0, int nr)>& produce = nullptr);
const uint16_t* tp_sliced_slice(const TpSliced& p, int s, const TpSync& sync, void* stream);
void tp_sliced_end(const TpSliced& p, const TpSync& sync, void* stream);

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
/// head_logits[r0..n_vocab) with -inf + Rank 1's top-k candidates (2..64). Requires T <= TpSync::kHeadMaxT.  `r1_rows`:
/// with the host link, the mapped rows [T][r1] rank 1 pushed full logits into (null over P2P).
void tp_head_finish(float* head_logits, int32_t* m_out, const float* r1_rows, const int32_t* keep_d,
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


}  // namespace basalt::kernels
