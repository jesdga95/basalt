// include/basalt/kernels/kv_select.hpp - sparse reads of a streamed K/V cache (block selection, after OasisKV/BasinKV).
//
// A cache streamed from page-locked host memory (KvFar) keeps its first `at` cells on the card.  Without selection a decode
// window reads every far cell over the bus.  With it, each far block of `block` cells has a box on the card (per KV head
// and dimension the min and max of K), a window scores the blocks against its queries (q . mid + alpha |q| . rad, the
// best over the group's heads, per row), each row keeps the `blocks` best per KV head, and the attention reads, in place
// of the far cells, the VRAM rows of a block cache: the blocks the window keeps, the blocks of the newest `local` cells,
// and the blocks earlier windows kept that nothing has replaced yet.  Only the blocks the cache lacks cross the bus (a
// window's picks are mostly its predecessor's), the least recently kept leave, and the cells of the block being written
// are copied every window.  The cache holds kKvSelectCache times a window's picks, so the attention also reads what the
// last windows kept.  The cells on the card (below `at`) are read in full as before.  Prompt chunks still read every
// cell, and drop the cache: it refills from the first window.
#pragma once

#include "basalt/kernels/gqa_attn.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Kept blocks the window may hold, per KV head and kept block budget: each row of a window picks its own best blocks
/// (rows read the far cells as their own single-row windows would), and their union fills this many at most, the first
/// row's picks first.
constexpr int kKvSelectUnion = 2;
/// Blocks the cache holds, in windows' picks: the slots a window does not require keep earlier windows' blocks.
constexpr int kKvSelectCache = 2;
/// Cells per scored block, the newest cells every window reads in full, and the box radius weight of the score.
constexpr int kKvSelectBlock = 64;
constexpr int kKvSelectLocal = 1024;
constexpr float kKvSelectAlpha = 0.25f;

struct KvSelect {
    int block = kKvSelectBlock;   ///< cells per scored block
    int blocks = 0;               ///< blocks each row keeps per KV head (0: off)
    int local = kKvSelectLocal;   ///< the newest cells, always read
    float alpha = kKvSelectAlpha; ///< the box radius weight (1: the exact Quest bound, 0: the box middle)
    int prefetch = 0;             ///< blocks no row picked, fetched per window into the slots that would leave next (the best
                                  ///< scored first, while they score above the block they replace)
    int max_rows = 0;             ///< window rows the score scratch holds
    int64_t max_blocks = 0;       ///< far blocks the index holds
    int list_cap = 0;             ///< picked blocks a window may require (kv_select_list_cap)
    int slots = 0;                ///< blocks the cache holds (kv_select_slots)
    int64_t compact_rows = 0;     ///< rows of `compact` (kv_select_compact_rows)
    // per layer
    uint16_t* kmin = nullptr;     ///< fp16 [max_blocks][n_kv][256]
    uint16_t* kmax = nullptr;
    int32_t* slot_of = nullptr;   ///< [max_blocks]: the cache slot that holds the block, or -1
    int32_t* slot_block = nullptr;///< [slots]: the block a used slot holds
    uint32_t* slot_stamp = nullptr;///< [slots]: the last window that required the slot's block
    int32_t* state = nullptr;     ///< [8]: used slots, the last window's first cell, its stamp, required blocks found, blocks
                                  ///< fetched, of them prefetched (sums)
    KvFar compact;                ///< the VRAM rows the attention reads from `at` on: the used slots' blocks, then the
                                  ///< cells from the start of the block being written through the window's last
    // per session scratch, shared by the layers
    float* score = nullptr;       ///< [max_rows][n_kv][max_blocks]
    uint32_t* flag = nullptr;     ///< [max_blocks]: the first row that keeps the block (~0: none)
    int32_t* list = nullptr;      ///< [slots]: the blocks the window requires
    int32_t* work = nullptr;      ///< [5 * slots]: which of them the cache lacks, the slots they take, the slots' eviction
                                  ///< keys and ranks
    uint32_t* agg = nullptr;      ///< [max_blocks]: each block's best score over the window's rows and KV heads (ordered key)
    int32_t* pos_eff = nullptr;   ///< [4]: the window's first cell in the attention's view, 0, blocks to fetch, used slots
    bool on() const { return blocks > 0 && kmin != nullptr; }
};

inline int kv_select_list_cap(int n_kv, int blocks) { return n_kv * blocks * kKvSelectUnion; }
/// Blocks the cache holds: kKvSelectCache windows' picks, and the blocks of the local cells.
inline int kv_select_slots(int n_kv, int blocks, int block, int local) {
    return kKvSelectCache * kv_select_list_cap(n_kv, blocks) + local / block + 1;
}
/// Rows the compact buffer needs.
inline int64_t kv_select_compact_rows(int n_kv, int blocks, int block, int local, int max_window) {
    return (int64_t) kv_select_slots(n_kv, blocks, block, local) * block + block + max_window;
}
/// Far blocks for a cache of `max_context` cells with `at` of them on the card.
inline int64_t kv_select_max_blocks(int64_t max_context, int64_t at, int block) {
    return max_context > at ? (max_context - at + block - 1) / block : 0;
}

/// Empties the block cache (its cells were rewritten: a prompt chunk, a restored conversation, a new session).
void kv_select_reset(const KvSelect& s, void* stream);
/// The boxes of the blocks cells [pos, pos + T) touch, from the far cells below pos + T (only the cells from `far.at` on
/// count).  `pos_dev` set (a window, after its kv_select_gather): pos is read from the device and the cells from the copy
/// the gather made, on the card.  `max_touch`: the blocks one call may touch (at least T / block + 2).
void kv_index_update(const KvFar& far, const KvSelect& s, int n_kv, int64_t pos, int T, const int32_t* pos_dev, int max_touch,
                     void* stream);
/// Scores the far blocks below the window's newest `local` cells against each row of q ([T][n_head][256], the attention's
/// rows; the best over the row's heads of a KV group), keeps each row's best per KV head (the rows' picks merged, the first
/// row's first, s.list_cap at most), fetches the required blocks the cache lacks into the unused slots, then into those
/// whose block scores lowest in this window, then up to s.prefetch of the best scored blocks no row picked while they score
/// above the block they replace, and copies the cells of the block being written.  s.pos_eff then holds the window's first cell in the
/// view s.compact gives.  A window that starts below its predecessor empties the cache first.  Runs from device
/// positions only (a captured window).
void kv_select_gather(const float* q, int T, int n_head, int n_kv, const KvFar& far, const KvSelect& s, const int32_t* pos_dev,
                      void* stream);

}  // namespace basalt::kernels
