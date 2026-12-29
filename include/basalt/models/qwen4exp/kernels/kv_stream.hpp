// include/basalt/models/qwen4exp/kernels/kv_stream.hpp - KV streaming for the QSA layers.
//
// A streamed QSA layer keeps its AUTHORITATIVE K/V in pinned, device-mapped host memory, laid out exactly as a
// fully resident pool with the identity page table would be. VRAM holds a pool of `n_slots` pages (one page =
// `page_size` = 4 cells = one indexer block, all KV heads, K and V: 4,224 B in int8), and the page table becomes a
// RESIDENCY MAP: `page_table[block]` is the slot holding that block, or -1.
//
// Every reader (`qsa_decode_attn_*`, `kv_gather_*`) is unchanged: it goes through the page table as before. What
// changes is that after the selection and before the attention, `kv_stream_resolve` makes every block the
// selection names resident - on device, inside the captured graphs:
//   1. blocks of 1,024 threads walk the selected ids side by side (one block per query and 1,024-id chunk): a
//      resident block gets this call's epoch and its clock reference bit, a missing block is claimed once
//      (page_table -1 -> -2) into a miss list;
//   2. the last of those blocks to finish picks one victim slot per miss with a CLOCK sweep (second chance) that
//      never takes a slot this call uses, re-points the page table (old block -> -1, new block -> slot);
//   3. a copy kernel reads the missed blocks from the host copy (zero-copy, over PCIe) into their slots.
// Writers (`kv_append_*`) mirror into the host copy directly on the token path and on unaligned prompt appends,
// updating the slot as well when the block is resident so resident slots never go stale. Page-aligned prompt appends
// under `kv_mode == 1` write the staging pool and resident slots, then publish the new pages to the host copy via
// `kv_save_to_host` on the history copy stream (complete before `Prefill::run` returns or invokes chunk callbacks).
// Any path that overwrites `host` (or the disk blocks of kv_disk.hpp) without updating mapped resident slots (snapshot
// restore, slot copy, prompt-split state copy) must reset the residency map before the next prompt read so the D2D
// reads of `kv_stage_selected` and `kv_disk_select_blocks` stay coherent.
//
// A RING (the MTP drafter, which only ever reads its last `window` cells) uses the same host copy with a static
// table `block -> block % n_slots` and no resolve: the ring is refilled from the host copy on a resume.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cstdint>
#include <string>

namespace basalt::kernels {

/// The host copy of one layer's K/V: device-mapped pointers (UVA) into pinned memory, identity layout
/// `[block][kv_head][page_size][head_dim]`. All null when the layer is fully resident.
struct KvHostPools {
    uint16_t* k_pool = nullptr;   ///< fp16 mode
    uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr;        ///< int8 mode: codes
    int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr;  ///< int8 mode: fp16 scale per 64 values
    uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr;      ///< packed 4-bit pool for NVFP4 or K8V4 V, 144 B per cell and head
    uint8_t* v_q4 = nullptr;
    uint8_t* k_q80 = nullptr;     ///< k8v5 mode (kv_k8v5.hpp): block_q8_0_kv K + block_q5_1_kv V
    uint8_t* v_q51 = nullptr;
    int64_t ring_blocks = 0;      ///< > 0 when host K/V arrays wrap as a circular ring (disk-backed INT8 or FP16)
    bool present() const { return k_pool != nullptr || k_q != nullptr || k_q4 != nullptr || k_q80 != nullptr; }
};

/// The KV storage format, for the functions below that move whole blocks (`fmt`): fp16, int8 (+ scales), packed 4-bit, k8v5, k8v4 (hybrid).
/// (A bool `int8` argument still reads as kKvF16 / kKvInt8.)
enum KvFormat : int { kKvF16 = 0, kKvInt8 = 1, kKvQ4 = 2, kKvK8V5 = 3, kKvHybrid = 4 };

/// Fold a hybrid K8V4 host copy (`k_q`, `k_scale`, `v_q4`) onto the matching K-only and V-only append pointers.
inline KvHostPools kv_hybrid_k_host(const KvHostPools& h) {
    KvHostPools o{};
    o.k_q = h.k_q;
    o.v_q = h.k_q;
    o.k_scale = h.k_scale;
    o.v_scale = h.k_scale;
    return o;
}
inline KvHostPools kv_hybrid_v_host(const KvHostPools& h) {
    KvHostPools o{};
    o.k_q4 = h.v_q4;
    o.v_q4 = h.v_q4;
    return o;
}

/// The residency map of a streamed layer, all device memory at fixed addresses (the graphs bake them in).
struct KvStreamMap {
    int32_t* page_table = nullptr;  ///< (n_blocks,) block -> slot, or -1
    int32_t* slot_block = nullptr;  ///< (n_slots,) slot -> block, or -1
    int32_t* slot_stamp = nullptr;  ///< (n_slots,) the resolve epoch that last used the slot
    int32_t* slot_ref = nullptr;    ///< (n_slots,) clock reference bit
    int32_t* ctl = nullptr;         ///< kKvCtlInts: epoch, hand, misses of the last call, overflow, u64 counters
    int32_t* miss_block = nullptr;  ///< (n_slots,)
    int32_t* miss_slot = nullptr;   ///< (n_slots,)
    int64_t n_blocks = 0;
    int64_t n_slots = 0;
};

inline constexpr int kKvCtlInts = 16;   ///< [0] epoch [1] hand [2] misses [3] overflow; u64 at [4] misses, [6] lookups, [8] calls; [10] misses found so far, [12] blocks arrived (both 0 between calls)
/// The fewest slots a streamed map may have: one step of the resolve's clock sweep (one thread per slot).
inline constexpr int64_t kKvStreamMinSlots = 1024;
/// Bytes of the map's arrays besides the page table (which the state already has): 5 per-slot ints + ctl.
inline uint64_t kv_stream_map_bytes(int64_t n_slots) { return (uint64_t) n_slots * 4 * 5 + kKvCtlInts * 4; }
/// The blocks a window of `rows` queries can select at once: a query walks the whole selection budget -
/// `idx_top_k + idx_block - 1` cells (qsa.hpp's qsa_selection_width) - which spans that budget's whole blocks plus
/// the partial ones at its ends, `width / page_size + 2` = 514 blocks. One resolve must make all of
/// `rows x this` resident: a block it cannot keeps page_table -1 and that query reads its attention without its
/// KV (and --kv-disk's staging carries the same bound). This is `n_q x (cap / page_size + 2)` above, per shape.
inline int64_t kv_stream_window_blocks(const QsaShapes& s, int64_t rows) {
    const int64_t per_query = (s.idx_top_k + s.idx_block - 1) / s.page_size + 2;   // 514 for 2,048 cells in 4-cell blocks
    return (rows > 1 ? rows : 1) * per_query;
}

/// Every block evicted: page table all -1, slots free, counters zero.
/// Pass err to return a launch failure to the caller. Other callers treat a launch error as fatal.
bool kv_stream_reset(const KvStreamMap& m, void* stream, std::string* err = nullptr);

/// Make every block named by the selections of `n_q` queries resident (ids [n_q][cap], width from
/// steps[q * kStepCount + kStepWidth]). Capturable. `n_slots` must hold the distinct blocks of one call
/// (n_q x (cap / page_size + 2)); a call that cannot sets ctl[3] (see `kv_stream_counters`).
void kv_stream_resolve(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& host, int fmt,
                       const int32_t* ids, const int32_t* steps, int64_t n_q, int64_t cap, const QsaShapes& s,
                       void* stream);

/// The static ring table `block -> block % n_slots`.
void kv_ring_table(int32_t* page_table, int64_t n_blocks, int64_t n_slots, void* stream);

/// Copy blocks [b0, b1) of the host copy into the pool pages `page_table` names (host-side table `phys(b)`
/// computed as `b % n_slots`: the ring restore). Not capturable.
void kv_ring_restore(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     int64_t n_slots, const QsaShapes& s, void* stream);

/// The reverse of kv_ring_restore: the ring pages of blocks [b0, b1) (`b % n_slots`, at most n_slots blocks) into
/// the host copy. Not capturable.
void kv_ring_save(const QsaAttnPools& slots, const KvHostPools& host, int fmt, int64_t b0, int64_t b1, int64_t n_slots,
                  const QsaShapes& s, void* stream);

/// Copy the first `n_blocks` blocks of a linear host copy (`host.ring_blocks == 0`) into a fully resident
/// (identity-layout) pool: the prompt path's staging of one layer. Returns false on ring-backed host pools or a CUDA
/// submission error (without calling `std::exit`). Not capturable (DMA).
bool kv_stage_from_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t n_blocks,
                        const QsaShapes& s, void* stream);

/// Copy blocks `[b0, b1)` from an identity-layout staging pool back to a linear host copy (`host.ring_blocks == 0`)
/// via async bulk DMA D2H. Returns false on ring-backed host pools or a CUDA submission error (without calling
/// `std::exit`). Not capturable.
bool kv_save_to_host(const QsaAttnPools& stage, const KvHostPools& host, int fmt, int64_t b0, int64_t b1,
                     const QsaShapes& s, void* stream);

/// Whether `kv_stage_selected` supports `fmt` and `s` (every plane's page size is a multiple of 16 B and cell size is a
/// multiple of 4 B).
bool kv_stage_selected_ready(int fmt, const QsaShapes& s);

/// Copy only the selected historical pages in `[0, past)` from a linear host copy (`host.ring_blocks == 0`) into an
/// identity-layout staging pool (after top-k selection), preserving cells `>= past` already appended into a partial
/// final page. When `resident` is non-null with valid pool pointers and `page_table`, pages already resident in VRAM
/// (`page_table[page] >= 0`) are copied device-to-device instead of over PCIe from `host` (requires resident slots to
/// match `host`, per the invariant at the top of this file). `page_mask` must hold at least
/// `((past + page_size - 1) / page_size + 31) / 32` uint32_t entries. Supports all streamed KV formats (`kKvF16`,
/// `kKvInt8`, `kKvQ4`, `kKvK8V5`). Returns false on invalid input, ring-backed host pools, or CUDA submission error
/// (without calling `std::exit`). Not capturable.
bool kv_stage_selected(const QsaAttnPools& stage, const KvHostPools& host, int fmt, const QsaShapes& s,
                       int64_t past, int64_t rows, int64_t cap, const int32_t* ids, const int32_t* steps,
                       uint32_t* page_mask, void* stream, const QsaAttnPools* resident = nullptr);

struct KvStreamCounters {
    uint64_t misses = 0, lookups = 0, calls = 0;
    bool overflow = false;
};
/// Synchronous read of the counters (debug and the end-of-request summary).
KvStreamCounters kv_stream_counters(const KvStreamMap& m);

/// Warm-seeds a streamed layer's resident VRAM pool (`slots` + `m`) directly from the prompt path's identity-layout
/// VRAM staging pool (`stage`) at the end of prefill, before decode starts. Ranks blocks selected by the trailing rows
/// of `ids[n_rows][cap]` (width from `steps[q * kStepCount + kStepWidth]`) by recency-weighted frequency, guarantees
/// the final prompt token's selections and recent appended blocks `[b_append_lo, total_blocks)`, skips `skip_block`
/// when `>= 0` (used for a partially staged boundary block under sparse staging), refreshes already-resident hits
/// without copying, and (when `stage_full` is true) backfills any remaining empty slots with sinks and recent blocks
/// marked unreferenced (`slot_ref = 0`). Leaves decode counters untouched. `scratch` is device memory of at least
/// `scratch_bytes >= total_blocks * sizeof(uint32_t)` bytes. Returns false on CUDA error.
bool kv_stream_warm_seed(const KvStreamMap& m, const QsaAttnPools& slots, const KvHostPools& stage, int fmt,
                         const int32_t* ids, const int32_t* steps, int64_t n_rows, int64_t cap, int64_t b_append_lo,
                         int64_t total_blocks, int64_t skip_block, bool stage_full, const QsaShapes& s,
                         uint32_t* scratch, uint64_t scratch_bytes, void* stream);

/// Bytes of one block (page) of K and V together.
uint64_t kv_block_bytes(const QsaShapes& s, int fmt);

}  // namespace basalt::kernels
