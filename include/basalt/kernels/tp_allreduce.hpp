#pragma once
// include/basalt/kernels/tp_allreduce.hpp - model-agnostic 2-GPU All-Reduce and logit gather.
//
// Direct peer writes (PUSH) into a 4-slot ring buffer and system-scope release/acquire monotonic epoch flags, so
// captured CUDA graphs replay without host updates.  The mailboxes and flags sit in the peer's VRAM (TpLink::P2P,
// UVA + cudaDeviceEnablePeerAccess) or in one mapped pinned host region both cards address (TpLink::Host, for a pair
// without P2P).  In a host-memory pair opened with `lines`, the decode sums of a few rows have a kernel of their own,
// without flags (TpSync::my_lines); the other kernels are the same on both links, only the addresses differ.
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
    static constexpr int kHeadMaxT = 32;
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
    uint64_t* my_words = nullptr;   ///< P2P with `words`: local VRAM [kSlots * max_f32_elems / 4], four BF16 a word that
                                    ///< is its own arrival flag (tp_sync.cuh, kWordEmpty until the peer writes it)
    uint64_t* peer_words = nullptr; ///< the peer's my_words

    // Host memory with `lines`: the decode all-reduce of 1..kLineRows rows of kLineWidth values as words that carry
    // their own arrival tag, so a card reads the peer's partial while its own is still on the link.  Each row count has
    // a ring of kSlots slots of its own: every word of a slot is written again each turn, so the tag of the turn before
    // never passes for this one's.  Unless a sum failed, a slot is never written while this rank reads it: the peer
    // writes a slot's next turn only after three more sums of this row count, and each of those waits for words this
    // rank sends once it is done with the slot.
    static constexpr int kLineRows = 8;
    static constexpr int kLineWidth = 2048;
    static constexpr int kLineWords = kLineWidth / 2 + kLineWidth / 64;   ///< a row: two FP32 a word, then the lent bits
    static constexpr size_t line_ring(int rows) { return (size_t) kSlots * kLineWords * (rows * (rows - 1) / 2); }
    uint64_t* my_lines = nullptr;   ///< host region [line_ring(kLineRows + 1)], written by the peer
    uint64_t* peer_lines = nullptr; ///< the peer's my_lines
    static constexpr int kLineBlocks = 4;
    uint64_t* line_epoch = nullptr; ///< local VRAM [kLineRows][kLineBlocks]: each ring's turn, a counter per block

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
    // (or, with the FP32 all-gather area, FP32) sums.  This rank's FP32 sends run on their own copy stream, so the
    // caller's per-slice work overlaps the copies still in flight; the receive areas are packed [rows][h], apart from
    // the all-reduce inboxes so a peer ahead by an all-reduce never writes into a slice still being read
    float* my_recv_sl = nullptr;            ///< [sl_elems / 2] FP32: the peer's partial of this rank's columns (packed [rows][h])
    float* peer_recv_sl = nullptr;          ///< the peer's my_recv_sl
    float* sl_stage = nullptr;              ///< host memory only: [sl_elems / 2] FP32 in VRAM, this rank's columns of
                                            ///< my_recv_sl brought over by the copy engine before the sum reads them
    uint16_t* my_recv_ag = nullptr;         ///< [sl_elems / 2] BF16: the peer's sums of its columns (packed [rows][h])
    uint16_t* peer_recv_ag = nullptr;       ///< the peer's my_recv_ag
    float* my_recv_ag_f32 = nullptr;        ///< [sl_elems / 2] FP32 all-gather inbox (allocated iff sliced_f32; then
                                            ///< my_recv_ag aliases it)
    float* peer_recv_ag_f32 = nullptr;      ///< the peer's my_recv_ag_f32
    uint8_t* sl_send = nullptr;             ///< a packed pair (tp_packed_*): local VRAM, this rank's packed partial; the
                                            ///< peer's lands in my_recv_sl (and sl_stage), and there is no all-gather area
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
/// `max_f32_elems` per slot (zero or a multiple of four) and, with `sliced_elems` > 0 (the prompt path's pair), the sliced all-reduce's receive area,
/// streams and events (with `sliced_f32`, an FP32 all-gather receive area instead of the BF16 one); a decode pair of
/// 65536 or more a slot also has rank 0's head top-k inbox. `packed`: the prompt pair of the packed all-reduce
/// (tp_packed_*), with a send area in place of the all-gather one.  With `words`, a P2P pair also has the inbox of
/// self-flagging words.  With `lines`, a host-memory pair also has the rings of tagged words (my_lines).
bool tp_sync_alloc(TpSync pair[2], int dev0, int dev1, int max_f32_elems, int64_t sliced_elems, TpLink link,
                   std::string& err, bool sliced_f32 = false, bool packed = false, bool words = false, bool lines = false);

/// Frees paired TP=2 sync buffers.
void tp_sync_free(TpSync pair[2]);

/// Signals the host-mapped abort flag so any spinning GPU wait exits cleanly.
void tp_sync_abort(const TpSync& sync);

/// True if a wait of the pair timed out or the abort word is up: the window that ran it failed.
bool tp_sync_timed_out(const TpSync& sync);

/// After a failed window: raises the abort word (so no wait of the pair still spins), waits up to `wait_ms` for both
/// cards to finish their work, then zeroes the pair's counters, flags, tagged words and host epochs, empties its word
/// inbox and clears the abort and timeout words, so the next all-reduce starts as the first did.  Nothing to do (true)
/// when the pair did not fail.  False with `err` when a card did not finish in time or reports an error: the cards no
/// longer agree, and the engine ends.
bool tp_sync_recover(TpSync pair[2], int wait_ms, std::string& err);

/// Deterministic 2-GPU FP32 All-Reduce (`out = rank0_in + rank1_in`, in-place safe). n_elems must be divisible by 4;
/// more than the inbox holds goes in inbox-sized pieces.
void tp_allreduce_f32(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream);

/// tp_allreduce_f32 for a prompt pair outside a graph: both ranks' host threads meet first, then rank 0 launches and
/// rank 1 after it.  The kernel's wait on the card then spans the peer's launch alone, never host work the peer still
/// has before it: a first-use load or a host allocation there can last as long as the other card runs a kernel, and
/// that kernel would be the one waiting for this launch.  A pair without the prompt's host rendezvous launches at once.
void tp_allreduce_f32_met(const float* in_local, float* out, int n_elems, const TpSync& sync, void* stream);

/// Widest tp_allmax_f32.
inline constexpr int kTpAllmaxMax = 64;

/// Deterministic 2-GPU FP32 all-max in place: buf[i] = fmaxf(rank 0's buf[i], rank 1's buf[i]), the same bits on both
/// ranks, for 1..kTpAllmaxMax floats (one warp, one epoch of the all-reduce ring; capture-safe like tp_allreduce_f32).
void tp_allmax_f32(float* buf, int n_elems, const TpSync& sync, void* stream);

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

/// The sliced all-reduce with packed partials, on a pair allocated `packed`, over either link. Each rank packs its FP32
/// partial's rows into 12-bit codes with a BF16 scale per 32 values (tp_rows.hpp) and sends them to the peer, 25/16 bytes an
/// element each way in place of three; each sums the two packed partials, rank 0's first, in FP32 and rounds to BF16 once, so
/// both hold the same bits and nothing is gathered. `produce`, `out16`, the slices (tp_sliced_count, tp_sliced_rows) and the
/// order of the calls are tp_sliced_*'s; row_elems is a multiple of 32.
bool tp_packed_fits(const TpSync& sync, int rows, int row_elems);
TpSliced tp_packed_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& produce = nullptr);
const uint16_t* tp_packed_slice(const TpSliced& p, int s, const TpSync& sync, void* stream);
void tp_packed_end(const TpSliced& p, const TpSync& sync, void* stream);

/// Sliced prompt all-reduce (FP32 reduce-scatter + FP32 all-gather, exact FP32 sum into `out32`).
struct TpSlicedF32 {
    const float* in = nullptr;
    float* out32 = nullptr;
    int rows = 0, row_elems = 0, slices = 0;
    bool live = false;
};
bool tp_sliced_f32_fits(const TpSync& sync, int rows, int row_elems);
void tp_sliced_f32_rows(const TpSlicedF32& p, int s, int& r0, int& nr);
TpSlicedF32 tp_sliced_begin_f32(const float* in_local, float* out32, int rows, int row_elems, const TpSync& sync,
                                void* stream, const std::function<void(int r0, int nr)>& produce = nullptr);
const float* tp_sliced_slice_f32(const TpSlicedF32& p, int s, const TpSync& sync, void* stream);
void tp_sliced_end_f32(const TpSlicedF32& p, const TpSync& sync, void* stream);

/// Sliced prompt all-reduce (contiguous 1D BF16 reduce-scatter + BF16 all-gather, zero D2D unpack copy).
/// Requires P2P link and sliced_f32=true allocation (reuses my_recv_sl / my_recv_ag_f32 halves with zero extra VRAM).
/// When `in_local2` is non-null, packs and sums `in_local[i] + in_local2[i]` without an extra add launch.
struct TpSlicedBf16 {
    const float* in = nullptr;
    const float* in2 = nullptr;
    uint16_t* my_ag = nullptr;
    uint16_t* peer_ag = nullptr;
    int rows = 0, row_elems = 0, slices = 0, rank = 0;
    bool live = false;
};
bool tp_sliced_bf16_fits(const TpSync& sync, int rows, int row_elems);
void tp_sliced_bf16_rows(const TpSlicedBf16& p, int s, int& r0, int& nr);
TpSlicedBf16 tp_sliced_begin_bf16(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                                  const std::function<void(int r0, int nr)>& produce = nullptr,
                                  const float* in_local2 = nullptr);
void tp_sliced_slice_bf16(const TpSlicedBf16& p, int s, const TpSync& sync, void* stream,
                          const uint16_t*& lo_bf16, const uint16_t*& hi_bf16);
void tp_sliced_end_bf16(const TpSlicedBf16& p, const TpSync& sync, void* stream);

/// Sliced prompt all-reduce (contiguous 1D block-scaled INT8 reduce-scatter + all-gather).
/// 32 floats -> 32B signed INT8 codes + 2B BF16 scale (1.0625 B/elem), reusing the existing P2P sliced buffers with
/// zero extra VRAM. Per half-slice: codes[half_elems] (16B aligned) followed at scale_off = (half_elems + 15) & ~15
/// by uint16_t BF16 scales[half_elems / 32]. Requires P2P link, sliced_f32=true allocation, and row_elems % 64 == 0.
struct TpSlicedFp8 {
    const float* in = nullptr;
    const float* in2 = nullptr;
    uint8_t* my_ag = nullptr;
    uint8_t* peer_ag = nullptr;
    int rows = 0, row_elems = 0, slices = 0, rank = 0;
    bool live = false;
};
bool tp_sliced_fp8_fits(const TpSync& sync, int rows, int row_elems) noexcept;
void tp_sliced_fp8_rows(const TpSlicedFp8& p, int s, int& r0, int& nr) noexcept;
TpSlicedFp8 tp_sliced_begin_fp8(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                                const std::function<void(int r0, int nr)>& produce = nullptr,
                                const float* in_local2 = nullptr);
void tp_sliced_slice_fp8(const TpSlicedFp8& p, int s, const TpSync& sync, void* stream,
                         const uint8_t*& lo_codes, const uint8_t*& lo_scales,
                         const uint8_t*& hi_codes, const uint8_t*& hi_scales);
void tp_sliced_end_fp8(const TpSlicedFp8& p, const TpSync& sync, void* stream);

/// Sequence-parallel prompt exchange (TpLink::P2P, sliced_f32 allocation): rows [0, n0) belong to rank 0 and
/// [n0, rows) to rank 1, each half cut into 1..4 slices (slices [0, first1) are rank 0's). Both ranks derive the same
/// plan from `rows` alone.
struct TpSpPlan {
    int rows = 0, row_elems = 0, n0 = 0, slices = 0, first1 = 0;
    int r0[TpSync::kMaxSlices] = {}, nr[TpSync::kMaxSlices] = {};
    int owner(int s) const noexcept { return s < first1 ? 0 : 1; }
    int own_lo(int rank) const noexcept { return rank == 0 ? 0 : first1; }
    int own_hi(int rank) const noexcept { return rank == 0 ? first1 : slices; }
    int row0(int rank) const noexcept { return rank == 0 ? 0 : n0; }
    int own_rows(int rank) const noexcept { return rank == 0 ? n0 : rows - n0; }
};
/// Rank 0's rows of a `rows`-row chunk: half rounded up to 128 rows (>= 256 rows), else half rounded up.
int tp_sp_split(int rows) noexcept;
/// Builds the plan; false when the exchange does not fit (needs P2P, row_elems % 64 == 0, rows >= 2, every slice at
/// most `max_slice_rows` rows, and each half's Q8_0 payload within the receive area).
bool tp_sp_plan(const TpSync& sync, int rows, int row_elems, int max_slice_rows, TpSpPlan& plan) noexcept;

/// One device-to-device copy of a rank's slice outputs into the same place in the peer's buffers.
struct TpSpCopy {
    void* peer_dst = nullptr;
    const void* src = nullptr;
    size_t bytes = 0;
};
struct TpSp {
    TpSpPlan plan;
    uint64_t ep = 0;
    int rank = 0;
    bool reduce = false;
    bool live = false;   ///< false when the sync was aborted
};
/// Opens an exchange: runs `produce` for the peer's slices first, packing each into Q8_0 (32 INT8 codes + 1 BF16 scale
/// a 32-value block of `in_local` (+ `in_local2`)) and sending it to the peer, then for this rank's own slices, which
/// stay exact FP32 and are never sent. With `in_local` null nothing is reduced (a gather only).
TpSp tp_sp_begin(const TpSpPlan& plan, const float* in_local, const float* in_local2, const TpSync& sync,
                 void* stream, const std::function<void(int r0, int nr)>& produce = nullptr);
/// Own slice `s`: makes `stream` wait for the peer's Q8_0 partial of its rows (codes [nr][row_elems] then BF16 scales
/// [nr][row_elems / 32]; null for a gather-only exchange).
void tp_sp_peer_partial(const TpSp& p, int s, const TpSync& sync, void* stream, const uint8_t*& codes,
                        const uint8_t*& scales);
/// Own slice `s`: once `stream` reaches this point, sends `copies` to the peer. Call it for every own slice (n may be 0).
void tp_sp_push(const TpSp& p, int s, const TpSpCopy* copies, int n, const TpSync& sync, void* stream);
/// Closes the host rendezvous for `p` without stalling `stream` yet; caller waits per peer slice with
/// `tp_sp_wait_slice` (before reading its gathered outputs or reusing `my_send`) and finishes with `tp_sp_finish_own`.
/// Returns false when `p` is not live or the sync aborted.
bool tp_sp_defer_end(const TpSp& p, const TpSync& sync) noexcept;
/// Makes `stream` wait for peer slice `s`'s gathered outputs (`peer_sl_push_ev[s]`) and this rank's send of that
/// slice (`sl_sent_ev[s]`, when `p.reduce`). Must be called before the next `tp_sp_begin`'s rendezvous 0.
void tp_sp_wait_slice(const TpSp& p, int s, const TpSync& sync, void* stream);
/// Makes `stream` wait for this rank's own pushes (`sl_push_ev[own]`) and optionally records `sl_used_ev`.
void tp_sp_finish_own(const TpSp& p, const TpSync& sync, void* stream, bool record_used = true);
/// Closes the exchange: `stream` waits for the peer's pushes and this rank's own sends.
void tp_sp_end(const TpSp& p, const TpSync& sync, void* stream);

namespace detail {
/// Internal 2-rank host rendezvous helper shared by sliced all-reduce implementations (0=sent, 1=posted, 2=summed).
/// `posted` counts in slice steps: epoch `ep`'s slice s posts ep * TpSync::kMaxSlices + s + 1.
bool tp_dma_rendezvous(const TpSync& sync, int which, uint64_t ep) noexcept;
/// The slice count of the FP32 all-gather, BF16 and INT8 sliced variants: up to TpSync::kMaxSlices slices of at least
/// 1024 rows (tp_sliced_count, the BF16-output variant's, stops at four).
int tp_sliced_count_wide(int rows) noexcept;
}  // namespace detail

/// Striped 128-row head shards: each 256 vocabulary ids split 128 / 128, ids [256 b, 256 b + 128) on rank 0 and
/// [256 b + 128, 256 b + 256) on rank 1, so both cards hold the same mix of a tokenizer's frequent and rare ids. Rank r's
/// local row l is id ((l >> 7) << 8) | (r << 7) | (l & 127). Used when n_vocab % 256 == 0 (else contiguous halves).
inline constexpr bool tp_head_striped(int64_t n_vocab) { return n_vocab > 0 && n_vocab % 256 == 0; }
inline constexpr int64_t tp_head_stripe_id(int rank, int64_t local) { return ((local >> 7) << 8) | ((int64_t) rank << 7) | (local & 127); }
inline constexpr int tp_head_stripe_rank(int64_t id) { return (int) ((id >> 7) & 1); }
inline constexpr int64_t tp_head_stripe_local(int64_t id) { return ((id >> 8) << 7) | (id & 127); }

/// Rank 1 pushes [T x r1] FP32 logits into Rank 0's peer_logits_dst[t * ld_dst + 0..r1-1] and signals peer_head_sig.
/// r1 and ld_dst must be divisible by 4. `striped_128`: peer_logits_dst is the global rows' base and each local column
/// lands at its striped id (tp_head_stripe_id(1, c)).
void tp_push_logits_f32(const float* local_y, float* peer_logits_dst, int T, int r1, int ld_dst,
                        const TpSync& sync, void* stream, bool striped_128 = false);

/// Rank 0 waits for rank 1. With host staging, copy the peer rows only on success.
void tp_wait_logits(const TpSync& sync, void* stream, const float* staged = nullptr, float* logits = nullptr,
                    int T = 0, int r0 = 0, int r1 = 0, bool striped = false);

/// Rank 1 distributed LM head push: *keep_d == 1 pushes 64-byte/row greedy argmax, 2..64 pushes per-slice top-k,
/// 0 pushes full [T x r1] logits. Requires T <= TpSync::kHeadMaxT and r0, r1, ld_dst divisible by 4. `striped_128`
/// (r0 == r1): candidates carry striped ids, and full logits go to their ids when peer_logits_dst is the global rows'
/// base (ld_dst != r1, P2P) or stay in rank 1's order in a host staging of rows of r1 (ld_dst == r1).
void tp_head_push(const float* local_y, float* peer_logits_dst, const int32_t* keep_d,
                  int T, int r0, int r1, int ld_dst, const TpSync& sync, void* stream, bool striped_128 = false);

/// Rank 0 distributed LM head merge/finish matching tp_head_push: computes m_out (greedy / full) or populates
/// head_logits[r0..n_vocab) with -inf + Rank 1's top-k candidates (2..64). Requires T <= TpSync::kHeadMaxT. `r1_rows`:
/// with the host link, the mapped rows [T][r1] rank 1 pushed full logits into (null over P2P). `striped_128` with
/// `r0_rows`: rank 0's logits are the contiguous [T][r0] r0_rows (not head_logits' first r0 columns); greedy and
/// top-k pick by striped ids, and full / top-k writes put r0_rows' stripes at their ids in head_logits.
void tp_head_finish(float* head_logits, int32_t* m_out, const float* r1_rows, const int32_t* keep_d,
                    int T, int r0, int n_vocab, const TpSync& sync, void* stream, bool striped_128 = false,
                    const float* r0_rows = nullptr);

}  // namespace basalt::kernels
