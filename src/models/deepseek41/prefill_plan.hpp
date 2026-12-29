// src/models/deepseek41/prefill_plan.hpp - how big a prompt chunk the free device memory can carry, and when the
// compressed caches give memory back. Free of CUDA so a CPU test can drive it.
#pragma once

#include "models/deepseek41/context_policy.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

// Engram emits five vectors per token before attention needs its one-vector scratch.
// Preserve whole dense sub-chunks so slicing does not change the matrix products.
constexpr int kSharedRows = 1024;
constexpr int engram_stripe(int cap) {
    return std::min(cap, std::max(1, cap / (5 * kSharedRows)) * kSharedRows);
}

constexpr int engram_scratch_rows(int cap) { return std::max(cap, 5 * engram_stripe(cap)); }

constexpr int kMaxChunk = 16384;
constexpr int kHomeChunk = 8192;                   // the chunk a prompt keeps at the full context beside a tier's homes
constexpr int kMinChunk = 256;
constexpr int kGridChunk = 4096;                   // the canonical grid of a slot's prompt reads: its chunks end at multiples of it
constexpr uint64_t kMargin = 1ull << 30;           // left free after a long prompt's workspaces
constexpr uint64_t kShortMargin = 1ull << 28;      // ... and after a short one's, whose memory the tier plans for
constexpr int64_t kKeepPositions = 32768;          // a new sequence keeps the caches of this many positions
constexpr uint64_t kTrimBytes = 256ull << 20;      // ... and gives back the rest only when it is at least this much
constexpr int64_t kStageRows = 16384;              // (token, slot) rows one expert launch handles
constexpr int kStageExperts = 32;                  // experts staged per launch, two launches in flight
constexpr int kStqAhead = 128;                     // experts of the next layer an STQ read on one card copies ahead of it, at most
constexpr int kStqAheadFrom = 1536;                // ... in chunks of at least this many tokens: shorter ones leave the link too little idle time
constexpr double kStqAheadFit = 0.8;               // ... and the part of the time before a layer reads them that the copies may take
constexpr int kRing = 5;                           // layers of file experts read ahead
constexpr int kRingPieces = kRing * 48;            // most experts the pinned ring of those reads holds
constexpr size_t kFileBatch = 8;                   // active STQ experts per read submission
constexpr size_t kFileBanks = 4;                   // two for read-ahead, two for the router's remaining misses
constexpr int kEmbedRows = 512;                    // token embeddings a chunk stages in host RAM at a time
constexpr int kEngramRows = 2048;                  // tokens of Engram rows a chunk dequantizes in host RAM at a time
constexpr int kAheadSlots = 6;                     // staged groups of experts in flight in a long chunk
constexpr int kShareRows = 2048;                   // rows a layer of a short read may compute on the CPU
constexpr int kCpuShareRows = 12288;               // pre-allocated pinned CPU output rows for heterogeneous prefill
constexpr int kStepPrompt = 12;                    // a prompt this short reads one decode step at a time, faster than a chunk's bus copies
constexpr int kShortPrompt = 2048;                 // a prompt this short takes no staged groups and reads beside a tier's copies
constexpr int kShortChunk = 1024;                  // ... in chunks of this many tokens

/// Whether a cached short-prompt workspace of capacity `cached_cap` satisfies a new short prompt of `tokens`
/// without reallocating (short prompts cap their reusable chunk at `kShortChunk` even for prompts up to `kShortPrompt`).
inline bool short_prefill_reusable(bool short_prompt, int cached_cap, int tokens) {
    return short_prompt && cached_cap > 0 && tokens > 0 && cached_cap >= std::min(tokens, kShortChunk);
}

/// Whether an AttnBatch sized for `max_tokens` belongs in the model's reusable short-prompt cache.
inline bool attn_batch_cacheable(int max_tokens) { return max_tokens > 0 && max_tokens <= kShortChunk; }
constexpr double kPreRouteCycles = 4.3e6;           // main card SM-cycles a token takes in a layer before its routing (MMQ dense)
constexpr double kPreRouteCyclesMxfp8 = 1.5e6;      // main card SM-cycles a token takes before routing (MXFP8 dense, measured)
constexpr int64_t kAheadPairs = 50000;              // (token, slot) pairs from which a chunk stages its groups ahead: past a short chunk

/// The first position that stops a read's rows short of the last layers. Each layer past `skip_layer` looks one window further
/// back through its own window rows, and every row reaches the compressed rows of `skip_layer` anyway.
inline int64_t far_below(int64_t stop, int n_layers, int skip_layer, int window) {
    return stop - (int64_t) (n_layers - skip_layer) * (window - 1) - window;
}
/// Rows from here on hold what a full read would at every layer's window, for any token from here on: the state is saved or
/// resumed only at a read's stop, and one window back from it at most.
inline int64_t whole_from(int64_t stop, int window) { return stop > window ? stop - window : 0; }
inline bool may_save(int64_t pos, int64_t whole) { return pos >= whole; }
inline bool may_decode(int64_t pos, int64_t whole) { return pos == 0 || pos >= whole; }
/// `held`: the positions read. A read given up before its stop goes on from there only as far as that stop or past it:
/// before `whole`, a forward read keeps the first read's window margin.
inline bool may_resume(int64_t pos, int64_t held, int64_t stop, int64_t whole, int window) {
    return may_decode(pos, whole) || (pos >= held && whole_from(stop, window) >= whole);
}

// A direct read can land in a pinned slot if both ends round out inside the expert
// section. Otherwise FileReads handles the unaligned ends in its own scratch.
struct FileSpan { uint64_t offset, bytes, skip; };

inline FileSpan file_span(uint64_t section, uint64_t length, uint64_t offset, uint64_t bytes, uint64_t align) {
    const uint64_t skip = offset % align, start = offset - skip;
    const uint64_t whole = (skip + bytes + align - 1) / align * align;
    if (start >= section && whole <= length && start - section <= length - whole) return {start, whole, skip};
    return {offset, bytes, 0};
}

inline uint64_t file_stride(uint64_t largest, uint64_t align) {
    return ((largest + align - 1) / align + 1) * align;
}

// Both pinned buffers are allocated in unpadded slots. Each file read needs room for its aligned ends.
struct FileStage {
    size_t stride, places;
};

inline FileStage file_stage(size_t pieces, size_t slot, size_t align) {
    const size_t stride = file_stride(slot, align);
    return {stride, pieces * slot / stride};
}

// Host pieces use the unpadded stride. Leave enough whole pieces for every aligned read in each bank.
inline int file_pieces(uint64_t slot, uint64_t align) {
    if (!slot || !align || slot < align || slot > UINT64_MAX / (4 * kFileBanks * kFileBatch)) return kRingPieces;
    const uint64_t need = file_stride(slot, align) * kFileBanks * kFileBatch;
    return (int) ((need + slot - 1) / slot);
}

// All-STQ packs read file-backed experts in aligned banks when the tier has no peer card. The cards of a layer split
// share the banks: each one's copies out of them end with its last layer of a chunk, before the other card's reads start.
inline bool stq_file_reader_allowed(int cards, bool peer, bool all_stq) {
    return cards >= 1 && !peer && all_stq;
}

// Split mode (cards > 1) retains MMQ on every stage card; single-card and peer-tier main cards
// may dispatch uniform non-STQ layers to moe_iq when the kernel supports their format and geometry.
inline bool iq_prefill_allowed(int cards, bool is_exl3, bool per_expert) {
    return cards == 1 && !is_exl3 && !per_expert;
}

// Allow one launch's worth of reads for a full chunk, scaled down with the attention work available to hide them.
// The previous chunk's first launches are in expert ID order. Fill unused places from the startup ranking.
template<class Rank, class Issue>
void prime_iq_experts(int rows, size_t places, const std::vector<int>& recent, int experts, Rank rank, Issue issue) {
    if (rows < kShortPrompt) return;
    const size_t limit = std::min(places, (size_t) rows * kStageExperts / kHomeChunk);
    size_t count = 0;
    for (int e : recent) {
        if (count == limit) return;
        if (issue(e)) ++count;
    }
    for (int r = 0; r < experts && count < limit; ++r) {
        const int e = rank(r);
        if (!std::binary_search(recent.begin(), recent.end(), e) && issue(e)) ++count;
    }
}

// Two launches share these slots. A short layer leaves less time to copy before its first product.
struct EarlyExperts {
    static constexpr int kSlots = 2 * kStageExperts;
    // An early copy uses the layer's blob size. A per-expert layout can pack a smaller blob at the end of RAM.
    static int limit(int rows, bool per_expert) { return per_expert ? 0 : std::clamp(rows / 32, 0, kSlots); }

    struct Slot {
        int expert = -1;
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;

        bool ready(uint64_t group, int e, const uint8_t* pinned) const {
            return group < 2 && expert == e && src == pinned;
        }
    };
    Slot slots[kSlots];

    static size_t window(size_t used, int first) {
        return std::min<size_t>(used, (size_t) std::max(0, first) + (size_t) kStageExperts);
    }

    // Match both groups before assigning misses. A hit in the second group may occupy the first buffer.
    void match(const std::vector<int>& used, int first) {
        const auto end = used.begin() + (ptrdiff_t) window(used.size(), first);
        Slot ordered[kSlots];
        uint8_t* spare[kSlots];
        int n = 0;
        for (const Slot& s : slots) {
            // An empty slot has expert -1, which no routed ID equals.
            const auto it = std::lower_bound(used.begin(), end, s.expert);
            if (it != end && *it == s.expert) {
                const int i = (int) (it - used.begin());
                Slot& dest = ordered[i < first ? i : kStageExperts + i - first];
                if (!dest.src) {
                    dest = s;
                    continue;
                }
            }
            spare[n++] = s.dst;
        }
        for (int i = kSlots - 1; i >= 0; --i) {
            slots[i] = ordered[i];
            if (!slots[i].src) slots[i].dst = spare[--n];
        }
    }
    bool staged(int e, const uint8_t* pinned) const {
        if (!pinned) return false;
        for (const Slot& s : slots)
            if (s.expert == e && s.src == pinned) return true;
        return false;
    }
};

/// The model sizes the prompt workspaces depend on.
struct Dims {
    int64_t n_embd = 0, n_used = 0, n_expert = 0, n_ff_exp = 0;
    int64_t hc_coef = 24, hc_splits = 8, engram_cols = 0;
    uint64_t expert_blob_bytes = 0;   // the largest expert
    uint64_t engram_row_bytes = 0;    // one token's raw Engram rows, staged for the card to expand
    uint64_t attn_fixed_bytes = 0, attn_token_bytes = 0;   // the batched attention's workspaces
    uint64_t stq_dq_bytes = 0;        // double-buffered FP16 dequant weights + cuBLAS room for STQ/EXL3 packs (0 otherwise)
    bool native_experts = true;       // some layer's experts run the MMQ products; false: every layer's are STQ/EXL3
    bool peer_group = false;
    uint64_t attn_scratch = 0;
};

inline bool peer_windows(const Dims& d, int cap) {
    return d.peer_group && cap == kMaxChunk &&
           d.n_used == 6 && d.n_expert == 384 && d.n_embd == 5120 && d.n_ff_exp == 2304 && !d.stq_dq_bytes;
}

inline constexpr bool kStqCpuShare = true;   // the STQ/EXL3 routed path computes small pinned-RAM experts on the CPU
                                              // pool beside its Phase 2 copies (ledger 3692 #1, 3709); ON since the owner ruling (ledgers 3730/3797/3798)

/// Device bytes that grow with the chunk: streams and scratch rows, router outputs, the expert inputs, the experts' rows
/// with their row map, the chunk's q8 input buffer, and the attention's positions and selected rows.
inline uint64_t per_token_bytes(const Dims& d) {
    const uint64_t n = (uint64_t) d.n_embd;
    // 7*n = x (4n) + attn/moe (1n) + cur/sh (1n) + normed/sum (1n), matching prefill.cpp's aliased scratch.
    // STQ/EXL3 layers take x as FP16 (2*n), MMQ ones as q8_1 (n*36/32); a pack with both kinds holds both buffers.
    const uint64_t tok_act = (d.stq_dq_bytes > 0 ? 2 * n : 0) + (d.native_experts ? n * 36 / 32 : 0);
    return 4 * (7 * n + (uint64_t) d.hc_coef * 3 + (uint64_t) d.n_expert + 16 + (uint64_t) d.engram_cols +
                (uint64_t) d.n_used * (n + 2) + (uint64_t) d.hc_splits * (uint64_t) (d.hc_coef + 1)) +
           tok_act + d.attn_token_bytes + d.engram_row_bytes;
}

/// (token, slot) rows one expert launch of a chunk handles.
inline int64_t stage_rows(int64_t n_used, int chunk, int64_t experts = 0) {
    // Flash 1214: 32 experts average 4096 routed rows at 8K. Allow 3x skew,
    // including a single expert receiving every token. Split larger groups
    // at expert boundaries rather than halving the entire prompt chunk.
    if (experts == 384 && n_used == 6 && chunk == kHomeChunk) return 3 * kHomeChunk / 2;
    const int64_t rows = (int64_t) chunk * n_used, least = (int64_t) kShortChunk * n_used;
    return rows < least ? least : rows > kStageRows ? kStageRows : rows;
}

/// Device bytes that do not: the expert launch buffers and the staged blobs, the attention's sub-chunk buffers.
inline uint64_t fixed_bytes(const Dims& d, int chunk) {
    const uint64_t R = (uint64_t) stage_rows(d.n_used, chunk, d.n_expert);
    const uint64_t q8 = (uint64_t) d.n_embd * R * 36 / 32 + (uint64_t) d.n_ff_exp * R * 36 / 32;
    // An all-STQ/EXL3 pack stages one expert per ring slot, MMQ products kStageExperts.
    const uint64_t stage_exp = d.native_experts ? (uint64_t) kStageExperts : 1ull;
    const int extra = engram_scratch_rows(chunk) - chunk;
    return (uint64_t) extra * d.n_embd * sizeof(float) + q8 + R * (uint64_t) d.n_ff_exp * 8 + 2 * (d.expert_blob_bytes * stage_exp + R * 4) + d.attn_fixed_bytes +
           d.stq_dq_bytes;
}

inline uint64_t workspace_bytes(const Dims& d, int chunk) { return fixed_bytes(d, chunk) + per_token_bytes(d) * (uint64_t) chunk; }

/// Extra device bytes for dual-chunk layer-major prefill on layers 0..skip_layer()-1 (exact FP32 parity):
/// second chunk's residual stream x1 (4n), shared-expert output sh1 (1n), HC/router scratch (3*hc_coef + 16 floats),
/// AttnBatch second slot (positions + top-k ids/counts; cand_ is only used on compressed-index layers), and PrefillFfn
/// second chunk's quantized inputs (xq_tok1), routed outputs (rows1), and map/tok/bnd arrays.
inline uint64_t dual_extra_bytes(const Dims& d, int chunk) {
    if (!d.native_experts || d.stq_dq_bytes > 0 || chunk <= 0) return 0;
    const uint64_t c = (uint64_t) chunk;
    const uint64_t n = (uint64_t) d.n_embd;
    const uint64_t K = (uint64_t) d.n_used;
    const uint64_t xq_tok = std::max<uint64_t>(n * 36 / 32, (n / 64) * 80);
    const uint64_t attn_slot = 4ull * (5 + 512 + 1);  // d_pos_buf (5) + ids (kTopK) + idn (1)
    const uint64_t per_tok = 4ull * (5 * n + (uint64_t) d.hc_coef * 3 + 16 + K * (n + 2)) + xq_tok + attn_slot;
    const uint64_t fixed = 4ull * (2 * (uint64_t) d.n_expert + 16);  // bnd_all1
    return per_tok * c + fixed;
}

/// Device bytes of the buffer an all-STQ/EXL3 read on one card copies the next layer's experts ahead into. It is no part
/// of workspace_bytes: no plan counts on it, a long prompt asks the tier to lend it too, and a workspace takes it only
/// when it fits beside the margin (prefill_ffn.cpp), so it never costs a chunk its size.
inline uint64_t stq_ahead_bytes(const Dims& d, int chunk) {
    return d.native_experts || d.stq_dq_bytes == 0 || chunk < kStqAheadFrom ? 0 : (uint64_t) kStqAhead * d.expert_blob_bytes;
}

/// The most experts of a layer of `rows` tokens to copy ahead; stq_ahead_fit says how many of them there is time for. The
/// layer waits for all of them, so this is what the pick is worth: kStqAhead where the prompt's last chunk ran the layer
/// (`history`: the pick goes by its rows), half of that on a prompt's first chunk, where the pick is the tier's order of use
/// alone and fewer of the copies are used; never more than an expert for every 32 rows, which a short chunk's time holds.
inline int stq_ahead_count(int rows, bool history) {
    return std::min(history ? kStqAhead : kStqAhead / 2, rows / 32);
}

/// How many of those the link brings before the next layer reads them: what fits kStqAheadFit of the time it had for the last
/// ones, `window_row_ms` a row of the layer, at `copy_ms` an expert. Before both are measured (0) a small first guess; never
/// none, as a layer without copies measures nothing.
inline int stq_ahead_fit(int cap, int rows, double window_row_ms, double copy_ms) {
    if (cap <= 0) return 0;
    const double fit = copy_ms > 0 ? kStqAheadFit * window_row_ms * rows / copy_ms : rows / 256.0;
    return fit < cap ? std::max(1, (int) fit) : cap;
}

/// The experts of a layer to copy ahead, at most `cap`, in the order they are copied: those the last chunk had rows for
/// there (`rows_seen[e]`), most rows first and a tie to the lower id, then the rest in the tier's order of use
/// (`ranked(r)`, r < n_expert). Only experts `ram_only(e)` holds are taken: one a card holds needs no copy and one on
/// the file is read by the layer itself.
template <class RamOnly, class Ranked>
inline std::vector<int> stq_ahead_pick(const std::vector<uint32_t>& rows_seen, int cap, RamOnly&& ram_only, Ranked&& ranked) {
    const int n_expert = (int) rows_seen.size();
    std::vector<int> want;
    std::vector<uint8_t> taken((size_t) n_expert, 0);
    auto take = [&](int e) {
        if ((int) want.size() >= cap || e < 0 || e >= n_expert || taken[(size_t) e]) return;
        taken[(size_t) e] = 1;
        if (ram_only(e)) want.push_back(e);
    };
    std::vector<std::pair<uint32_t, int>> seen;
    for (int e = 0; e < n_expert; ++e)
        if (rows_seen[(size_t) e]) seen.emplace_back(rows_seen[(size_t) e], e);
    std::stable_sort(seen.begin(), seen.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& s : seen) take(s.second);
    for (int r = 0; r < n_expert; ++r) take(ranked(r));
    return want;
}

/// Device bytes of the long chunks' staged groups of experts, ahead of their products. A pack with STQ/EXL3 layers does
/// not run the MMQ read-ahead ring, so it takes none.
inline uint64_t ahead_bytes(const Dims& d) {
    return d.stq_dq_bytes > 0 ? 0 : kAheadSlots * d.expert_blob_bytes * kStageExperts;
}

/// Free device bytes required before allocating dual-chunk buffers (dual buffers plus read-ahead pool and margin).
inline uint64_t dual_enable_free_bytes(const Dims& d, int cap, uint64_t after_bytes, uint64_t min_free_bytes) {
    const uint64_t need = dual_extra_bytes(d, cap);
    if (need == 0) return 0;
    const uint64_t reserve = std::max<uint64_t>(after_bytes, ahead_bytes(d) + min_free_bytes);
    return need + reserve;
}

/// Prompt-skip layer: the first ratio-1 layer when prompt-skip is on, every layer from it on is ratio 1, and no Engram
/// layer sits at or past it; otherwise -1.
inline int prompt_skip_layer(bool prompt_skip, int n_layers, const std::vector<int>& ratios,
                             const std::vector<int>& engram_layers) {
    if (!prompt_skip) return -1;
    int yl = -1;
    for (int il = 0; il < n_layers && yl < 0; ++il)
        if (ratios[(size_t) il] == 1) yl = il;
    if (yl <= 0) return -1;
    for (int il = yl; il < n_layers; ++il)
        if (ratios[(size_t) il] != 1) return -1;
    for (int l : engram_layers)
        if (l >= yl) return -1;
    return yl;
}

/// Minimum second-chunk tokens to pair: must cover kDsparkWindow so chunk 1 holds the whole post-pair draft window.
constexpr int kDualMinChunkTokens = 128;

/// Whether two chunks (T0 == cap, T1 following) may run dual-chunk layer-major on layers 0..skip_layer-1, given cut
/// relative to T0's start (cut_ - off_pos; cut_rel < T0 means T0 does not stop whole at skip_layer's compressor).
/// Shared by PrefillImpl::run_rows and Session's lending/fit gates so lending never borrows for pairs that cannot run.
inline bool dual_pair_shape_ok(const Dims& d, int cap, int T0, int T1, int64_t cut_rel, int skip_layer) {
    return skip_layer > 0 && cap > 0 && T0 == cap && T1 >= kDualMinChunkTokens && cut_rel >= T0 &&
           dual_extra_bytes(d, cap) > 0 && (int64_t) T0 * d.n_used >= kAheadPairs;
}

struct Fit {
    int chunk = 0;       ///< tokens per chunk; 0 when even the least does not fit
    std::string error;
};

/// What a chunk of `chunk` tokens takes on the device for a prompt of `tokens`: its workspaces and, in a long one, the staged groups.
inline uint64_t chunk_bytes(const Dims& d, int chunk, int tokens) {
    const int64_t pairs = (int64_t) (chunk < tokens ? chunk : tokens) * d.n_used;
    return workspace_bytes(d, chunk) + (pairs >= kAheadPairs ? ahead_bytes(d) : 0);
}

// CPU and peer dispatch keep the original boundary even when prompt skip drops the first rows.
inline int peer_split(int chunk, int rows) {
    static_assert(kMaxChunk == 2 * kHomeChunk);
    const int skipped = chunk - rows;
    return chunk > kHomeChunk && skipped < kHomeChunk ? kHomeChunk - skipped : 0;
}

inline uint64_t runtime_chunk_bytes(const Dims& d, int cap, int tokens) {
    if (!peer_windows(d, cap)) return chunk_bytes(d, cap, tokens);
    // No read-ahead ring in this layout. Only scratch that dies before routing may be borrowed.
    return workspace_bytes(d, cap) - d.attn_scratch;
}

/// The largest chunk a prompt of `tokens` can use (halving from `max_chunk`, never below `min_chunk`) that leaves `margin` free.
inline Fit plan_chunk(const Dims& d, uint64_t free_bytes, uint64_t margin, int tokens, int max_chunk = kMaxChunk, int min_chunk = kMinChunk) {
    Fit f;
    for (int c = max_chunk; c >= min_chunk; c /= 2) {
        if (c / 2 >= tokens && c / 2 >= min_chunk) continue;   // half of it holds the prompt
        if (chunk_bytes(d, c, tokens) + margin <= free_bytes) {
            f.chunk = c;
            return f;
        }
    }
    f.error = "not enough free device memory to read this prompt: " + std::to_string(free_bytes >> 20) +
              " MiB free, the prompt workspaces need " + std::to_string((chunk_bytes(d, min_chunk, tokens) + margin) >> 20) +
              " MiB at the smallest chunk (a smaller --max-context or a smaller expert tier leaves more)";
    return f;
}

/// Positions the caches keep when a new sequence starts with `backed` positions mapped: all of them when giving the
/// rest back would free little, else `kKeepPositions`.
inline int64_t keep_positions(int64_t backed, const std::vector<int>& ratios, CacheFormat f) {
    if (backed <= kKeepPositions) return backed;
    return ctxp::cache_bytes(backed, ratios, f) - ctxp::cache_bytes(kKeepPositions, ratios, f) >= kTrimBytes ? kKeepPositions : backed;
}

/// Indices into `layers` of the Engram layers a chunk running layers 0..n_run-1 applies, in layer order.
/// Picture rows (`picture_rows == true`) skip Engram completely, so none are staged or timed.
inline std::vector<size_t> engram_layer_order(const std::vector<int>& layers, int n_run, bool picture_rows) {
    std::vector<size_t> order;
    if (picture_rows) return order;
    for (size_t k = 0; k < layers.size(); ++k)
        if (layers[k] >= 0 && layers[k] < n_run) order.push_back(k);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layers[a] < layers[b]; });
    return order;
}

/// Tokens to plan a chunk's workspaces and tier-loan policy for. When the caller supplies remaining `total_tokens`,
/// plan for `max(total_tokens, n_tokens)` so trailing remainders stay on the short-prompt path instead of lending
/// and reclaiming the VRAM tier again; fall back to `reopen_plan` only on intermediate chunks with no `total_tokens`.
inline int plan_chunk_tokens(int reopen_plan, int total_tokens, int n_tokens, bool more) {
    if (total_tokens > 0) return std::max(total_tokens, n_tokens);
    return (more && reopen_plan > 0) ? std::max(reopen_plan, n_tokens) : n_tokens;
}

/// Active STQ/EXL3 expert descriptor for peer-prefill load balancing (free of CUDA so unit tests drive it directly).
struct StqPeerItem {
    int64_t rows = 0;
    uint64_t bytes = 0;
    bool from_ram = true;  ///< false when offloading a main-VRAM expert to an idle split partner
};

struct StqPeerSplit {
    bool peer_f16_ok = false;      ///< true when peer receives zero fused (<= fused_rows) experts and can copy FP16 x
    size_t pull_from_peer = 0;     ///< largest-row peer experts pulled to main (after descending-row sort)
    size_t give_from_ram = 0;      ///< eligible RAM/offload experts handed to peer (prefix of `ram_items`)
};

/// Prices the main-vs-peer split of one STQ/EXL3 prefill layer from measured link/compute rates (`link0`, `link1`,
/// `rows0`, `rows1`). `peer_items` must be sorted descending by `rows` (only large experts when `peer_f16_ok` pulled
/// fused ones out); `ram_items` is sorted ascending by `rows` when `!peer_reduce` (or descending by `rows` with
/// `from_ram` items first when `peer_reduce`, maximizing compute per transferred blob). `main_work` and `main_bytes`
/// cover experts already committed to main (VRAM-resident, file-backed, or fused experts kept on main).
inline StqPeerSplit plan_stq_peer_split(double link0, double link1, double rows0, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItem>& peer_items,
                                        const std::vector<StqPeerItem>& ram_items, bool peer_reduce = false) {
    StqPeerSplit out;
    out.peer_f16_ok = peer_f16_ok;
    if (link0 <= 0.0 || link1 <= 0.0 || rows0 <= 0.0 || rows1 <= 0.0) return out;

    // Large STQ experts pay a fixed FP16 dequant + weight-read cost (~320 MMQ-equiv rows) plus Tensor-Core
    // FP16 GEMM per row (~0.70 MMQ-equiv rows); small fused experts read only their compressed blob.
    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const double out_row = 4.0 * (double) n_embd;
    const double inv_r0 = 1.0 / rows0, inv_r1 = 1.0 / rows1;
    const double p2p_raw = std::min(link0, link1);
    const double inv_l0 = 1.0 / (0.70 * link0);
    const double inv_l1_rx = 1.0 / (0.55 * link1);
    const double inv_p2p_out = 1.0 / (0.35 * p2p_raw);
    const double inv_l0_red = 1.0 / (0.80 * link0);
    const double inv_l1_red = 1.0 / (0.80 * link1);
    const double inv_p2p_red = 1.0 / (0.80 * p2p_raw);
    const double x_bytes = (double) n_tokens * (double) n_embd * (peer_f16_ok ? 2.0 : 4.0);
    const double t_x_base = x_bytes / (0.70 * p2p_raw);
    const double t_x_red = x_bytes * inv_p2p_red;
    const double t_out_red = (double) n_tokens * out_row * inv_p2p_red;

    double m_work0 = main_work, m_ram_b0 = main_bytes;
    for (const StqPeerItem& it : ram_items) {
        m_work0 += exp_work(it.rows);
        if (it.from_ram) m_ram_b0 += (double) it.bytes;
    }
    double p_work0 = 0.0;
    int64_t p_rows0 = 0;
    for (const StqPeerItem& it : peer_items) {
        p_work0 += exp_work(it.rows);
        p_rows0 += it.rows;
    }
    auto eval_times = [&](double mw, double mb, double pw, double prb, int64_t pr, bool has_peer,
                          double& tm, double& tp) {
        if (!has_peer) {
            tm = std::max(mw * inv_r0, mb * (peer_reduce ? inv_l0_red : inv_l0));
            tp = 0.0;
            return;
        }
        if (peer_reduce && pr > n_tokens) {
            // Peer accumulates weighted outputs locally while H2D blobs stream uncontended, then copies [n_tokens] once.
            tm = std::max(mw * inv_r0, mb * inv_l0_red);
            tp = t_x_red + std::max(pw * inv_r1, prb * inv_l1_red) + t_out_red;
            return;
        }
        const double p_out = (double) pr * out_row;
        tm = std::max(mw * inv_r0, (mb + p_out) * inv_l0);
        tp = std::max({t_x_base + pw * inv_r1, t_x_base + p_out * inv_p2p_out, (x_bytes + prb) * inv_l1_rx});
    };

    double tm0 = 0.0, tp0 = 0.0;
    eval_times(m_work0, m_ram_b0, p_work0, 0.0, p_rows0, !peer_items.empty(), tm0, tp0);
    double best_t = std::max(tm0, tp0);

    if (tp0 > tm0 && !peer_items.empty()) {
        // Peer is heavier (compute or P2P return rows): pull largest-row peer experts to main.
        double mw = m_work0, mb = m_ram_b0, pw = p_work0;
        int64_t pr = p_rows0;
        for (size_t s = 1; s <= peer_items.size(); ++s) {
            const StqPeerItem& it = peer_items[s - 1];
            const double w = exp_work(it.rows);
            mw += w;
            mb += (double) it.bytes;
            pw -= w;
            pr -= it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, 0.0, pr, s < peer_items.size(), tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.pull_from_peer = s;
            }
            if (tm >= tp) break;
        }
    } else if (tm0 > tp0 && !ram_items.empty()) {
        // Main is heavier: hand RAM / offload experts to peer.
        double mw = m_work0, mb = m_ram_b0, pw = p_work0, prb = 0.0;
        int64_t pr = p_rows0;
        for (size_t k = 1; k <= ram_items.size(); ++k) {
            const StqPeerItem& it = ram_items[k - 1];
            const double w = exp_work(it.rows);
            mw -= w;
            if (it.from_ram) mb -= (double) it.bytes;
            pw += w;
            prb += (double) it.bytes;
            pr += it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, prb, pr, true, tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.give_from_ram = k;
            }
            if (tp >= tm) break;
        }
    }
    return out;
}

constexpr int kStqPeerFusedRows = 24;
constexpr int64_t kStqPeerMinChunkRows = 512;
constexpr int64_t kStqPeerChunkCandidates[3] = {2048, 1024, kStqPeerMinChunkRows};
constexpr uint64_t kStqPeerSlackBytes = 64ull << 20;       // streams, events and driver headroom checked in open()
constexpr uint64_t kStqPeerTierSlackBytes = 64ull << 20;   // peer slot/scratch allocation granularity between plan and open()

struct StqPeerDims {
    int64_t n_embd = 0, n_ff = 0;
    int64_t max_tokens = 0, max_rows = 0;
    uint64_t max_blob_bytes = 0;
    uint64_t fused_scratch_bytes = 0;
    uint64_t fused_plan_bytes = 0;
};

struct StqPeerConfig {
    int64_t chunk_rows = 0;
    bool with_acc = false;
    bool fp16_x = false;
};

/// Exact peer-device buffer footprint of StqPeerPrefill for one `chunk_rows` candidate (clamped to `max_rows`).
/// When `with_acc` is true, adds the optional peer-side weighted-sum reduction buffers (`d_acc_`, `d_w_`, `d_pair_`).
/// When `fp16_x` is true, allocates `d_x_` in FP16 (half size) and omits the FP32-only fused-kernel scratch/plan.
inline uint64_t stq_peer_footprint(const StqPeerDims& d, int64_t chunk_rows, bool with_acc = false,
                                   bool fp16_x = false) {
    if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) return 0;
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, d.max_rows));
    const uint64_t n = (uint64_t) d.n_embd, ff = (uint64_t) d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * n * (fp16_x ? 2 : 4);   // d_x_
    b += (uint64_t) d.max_rows * 4;                         // d_tok_
    b += (uint64_t) cr * 4;                                 // d_ident_
    b += (uint64_t) cr * n * 2;                             // d_xq1_
    b += (uint64_t) cr * ff * 2;                            // d_xq2_
    b += (uint64_t) cr * 2 * ff * 4;                        // d_gu_
    b += 2 * d.max_blob_bytes;                              // d_blob_[2]
    b += 2 * 2 * ff * n * 2;                                // dq_gu_[2]
    b += 2 * n * ff * 2;                                    // dq_dn_[2]
    b += 2 * (uint64_t) cr * n * 4;                         // d_out_[2]
    if (!fp16_x) {
        b += d.fused_scratch_bytes;                         // d_fused_scr_
        b += d.fused_plan_bytes;                            // d_fused_plan_[2]
    }
    if (with_acc) {
        b += (uint64_t) d.max_tokens * n * 4;               // d_acc_
        b += (uint64_t) d.max_rows * 4;                     // d_w_
        b += (uint64_t) d.max_rows * 4;                     // d_pair_
    }
    return b;
}

/// Picks the best StqPeerPrefill buffer configuration whose footprint + `kStqPeerSlackBytes` fits in `avail`.
/// Prefers peer-side reduction (when enabled) and full FP32 `d_x_`, falling back to half-size FP16 `d_x_` when
/// `allow_fp16_x` is true and tight peer VRAM leaves less than the FP32 footprint (e.g. post-plan driver overhead).
inline StqPeerConfig stq_peer_pick_config(const StqPeerDims& d, uint64_t avail, bool enable_reduce,
                                          bool allow_fp16_x) {
    StqPeerConfig cfg;
    for (const bool try_acc : {true, false}) {
        if (try_acc && (!enable_reduce || (d.n_embd & 3) != 0)) continue;
        for (const bool try_fp16 : {false, true}) {
            if (try_fp16 && !allow_fp16_x) continue;
            for (const int64_t c : kStqPeerChunkCandidates) {
                const uint64_t need = stq_peer_footprint(d, c, try_acc, try_fp16);
                if (need > 0 && need + kStqPeerSlackBytes <= avail) {
                    cfg.chunk_rows = std::min<int64_t>(c, d.max_rows);
                    cfg.with_acc = try_acc;
                    cfg.fp16_x = try_fp16;
                    return cfg;
                }
            }
        }
    }
    return cfg;
}

/// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so StqPeerPrefill::open() fits at least its smallest
/// chunk candidate (`kStqPeerMinChunkRows`) plus runtime slack after peer slot and scratch allocations.
inline uint64_t stq_peer_reserve_bytes(const StqPeerDims& d) {
    const uint64_t fp = stq_peer_footprint(d, kStqPeerMinChunkRows);
    return fp > 0 ? fp + kStqPeerSlackBytes + kStqPeerTierSlackBytes : 0;
}

// The layer split count alone cannot rule out a peer, even when this layer has no peer share.
// Zero configured workers selects the startup default. Calibration also checks the live pool size.
inline bool adaptive_cpu_allowed(int cards, bool peer, bool has_stq, bool reproducible, int workers) {
    return cards == 1 && !peer && !has_stq && !reproducible && workers != 1;
}

/// The experts the CPU takes from a chunk by the fixed rule: RAM experts (`ram(e)` is the blob, or null), the fewest rows
/// first, up to `most` rows each and `row_cap` in all, with at least as many of the `pinned` RAM experts left for the bus as
/// the CPU has rows. One whose copy to the card is under way in `early` (null: none are) stays with the card.
template <class Ram>
inline std::vector<int> cpu_small_experts(const std::vector<int>& used, const std::vector<std::vector<int32_t>>& by, int pinned,
                                          int row_cap, int most, const EarlyExperts* early, Ram ram) {
    std::vector<int> take;
    int rows = 0;
    for (int c = 1; c <= most; ++c)
        for (int e : used) {
            if ((int) by[(size_t) e].size() != c) continue;
            const uint8_t* const src = ram(e);
            if (!src || (early && early->staged(e, src))) continue;
            if (rows + c > pinned - (int) take.size() - 1 || rows + c > row_cap) break;
            take.push_back(e);
            rows += c;
        }
    return take;
}

/// Whether the STQ/EXL3 routed path may compute a share of its experts on the CPU pool: the kStqCpuShare knob on,
/// one card, no second card, not reproducible, a real pool. The MMQ path keeps adaptive_cpu_allowed's !has_stq gate.
inline bool stq_cpu_share_allowed(int cards, bool peer, bool reproducible, int workers, bool stq_share = kStqCpuShare) {
    return stq_share && cards == 1 && !peer && !reproducible && workers != 1;
}

struct CpuExpertRows {
    int64_t pairs;
    int new_inputs;   // distinct tokens not already needed by smaller experts
};

/// Hardware rates for heterogeneous CPU+GPU prefill of pinned RAM experts.
struct CpuPrefillRates {
    double link0 = 0.0;        ///< main GPU effective pinned H2D/D2H bytes/s
    double rows0 = 0.0;        ///< main GPU MMQ rows/s
    double batch_base_s = 0.0; ///< CPU fixed seconds per ExpertJobMulti batch (<= max_t rows)
    double batch_row_s = 0.0;  ///< CPU incremental seconds per row within a batch
    double quant_tok_s = 0.0;  ///< CPU activation quantize seconds per token (parallelized)
    int max_t = 8;             ///< rows per CPU multi-token batch (kernels::cpu::MAXT)
};

/// Prices how many pinned RAM experts from the front of `ram_rows` the CPU should compute beside the main GPU in a
/// non-read-ahead chunk (`routed()`) so `max(t_gpu(k), t_cpu(k)) + t_ret(k)` is minimized without exceeding
/// `max_cpu_rows`. Mirrors `prefill::peer_plan`: each expert moved to CPU sheds `blob` H2D bytes and `c` GPU rows
/// while adding `ceil(c/max_t)*batch_base_s + c*batch_row_s` CPU compute and `c*out_row_bytes` serialized H2D return
/// bytes queued in `finish_share()` after `cpu_thread.join()`. When `small_rows > 0`, cold experts with at most
/// `small_rows` pairs are still offloaded after whole-layer PCIe bytes fall behind total GPU compute (because
/// `routed()` streams in 2-buffer launch groups that can stall locally on cold RAM experts), bounded so CPU work and
/// return H2D stay within half of `t_gpu`. Pure and deterministic for fixed rates and routing.
inline int cpu_prefill_take(const CpuPrefillRates& r, const std::vector<CpuExpertRows>& ram_rows, int64_t main_rows,
                            double main_bytes, double blob, double x_row_bytes, double out_row_bytes,
                            int max_cpu_rows, bool keep_one_gpu = false, int small_rows = 0) {
    if (r.link0 <= 0.0 || r.rows0 <= 0.0 || (r.batch_base_s <= 0.0 && r.batch_row_s <= 0.0) || r.max_t <= 0 ||
        max_cpu_rows <= 0 || ram_rows.empty())
        return 0;
    const size_t N = ram_rows.size();
    const size_t max_k = keep_one_gpu ? N - 1 : N;
    if (max_k == 0) return 0;
    int64_t all = 0;
    for (const auto& expert : ram_rows) all += expert.pairs;
    const double input_s = x_row_bytes / r.link0 + r.quant_tok_s;
    int best = 0;
    double best_t = std::max((main_bytes + (double) N * blob) / r.link0, (double) (main_rows + all) / r.rows0);
    int64_t taken = 0;
    double cpu_compute = 0.0;
    for (size_t k = 1; k <= max_k; ++k) {
        const auto& expert = ram_rows[k - 1];
        const int64_t c = expert.pairs;
        if (taken + c > max_cpu_rows) break;
        const double prev_bytes = main_bytes + (double) (N - (k - 1)) * blob;
        const int64_t prev_rows = main_rows + (all - taken);
        const bool pcie_bound = prev_bytes / r.link0 > (double) prev_rows / r.rows0;
        if (!pcie_bound && (c > small_rows || (double) c * out_row_bytes >= blob)) break;
        taken += c;
        const int64_t batches = (c + r.max_t - 1) / r.max_t;
        cpu_compute += expert.new_inputs * input_s;
        cpu_compute += (double) batches * r.batch_base_s + (double) c * r.batch_row_s;
        const int64_t m_rows = main_rows + (all - taken);
        const double m_bytes = main_bytes + (double) (N - k) * blob;
        const double t_gpu = std::max(m_bytes / r.link0, (double) m_rows / r.rows0);
        const double t_ret = (double) taken * out_row_bytes / r.link0;
        if (!pcie_bound) {
            if (best != (int) (k - 1) || cpu_compute + t_ret > 0.5 * t_gpu) break;
            best = (int) k;
            continue;
        }
        const double t = std::max(t_gpu, cpu_compute) + t_ret;
        if (t < best_t) {
            best_t = t;
            best = (int) k;
        }
    }
    return best;
}

/// STQ CPU-share budget constants: the CPU pool of a layer runs beside the layer's routed GPU span (Phase 1/1b/2,
/// measured between an event recorded at routed_stq entry and one recorded right after the Phase 2 loop, so the
/// host join is excluded). The take is priced against a fraction of that span: 0.75 keeps the CPU thread well
/// inside the attention+ffn window the host join has before weighted_sum must be queued (W2 steady chunk: routed
/// span ~50 ms/layer, attention ~26 ms/layer). Default 0.020 s before any span exists; clamped [0.012, 0.050] s.
inline constexpr double kStqShareBudgetFactor = 0.75;
inline constexpr double kStqShareBudgetMinS = 0.012;
inline constexpr double kStqShareBudgetMaxS = 0.050;
inline constexpr double kStqShareBudgetDefaultS = 0.020;
inline double stq_cpu_share_budget(double gpu_span_s) {
    if (!(gpu_span_s > 0.0)) return kStqShareBudgetDefaultS;
    return std::clamp(kStqShareBudgetFactor * gpu_span_s, kStqShareBudgetMinS, kStqShareBudgetMaxS);
}

/// Prices `take` candidates of `work` (in plan_stq_cpu_share's ascending-rows order): the serial pool makespan of
/// their CPU jobs, sum over experts of ceil(pairs/max_t)*batch_base_s + pairs*batch_row_s, plus one read+quant per
/// distinct input token (work[i].new_inputs counts tokens not needed by an earlier candidate). `x_row_bytes` is one
/// token's input row (n_embd * 4). Returns seconds (0 for take 0 or unusable rates).
inline double stq_cpu_share_cost_s(const CpuPrefillRates& r, const std::vector<CpuExpertRows>& work, int take,
                                   double x_row_bytes) {
    if (r.link0 <= 0.0 || r.max_t <= 0 || take <= 0) return 0.0;
    const int n = (int) std::min<size_t>(work.size(), (size_t) take);
    const double input_s = x_row_bytes / r.link0 + r.quant_tok_s;
    double serial = 0.0;
    for (int i = 0; i < n; ++i) {
        const auto& expert = work[(size_t) i];
        const int64_t c = expert.pairs;
        const int64_t batches = (c + r.max_t - 1) / r.max_t;
        serial += (double) batches * r.batch_base_s + (double) c * r.batch_row_s +
                  (double) expert.new_inputs * input_s;
    }
    return serial;
}

/// STQ CPU-share take: the longest prefix of `work` (ascending rows order) whose priced pool makespan
/// (stq_cpu_share_cost_s) fits `budget_s` and whose pair rows fit `max_cpu_rows`; at most `max_k` candidates
/// (keep-one-GPU guard: max_k = N-1 when every active expert is a candidate). The loop breaks at the first
/// candidate that does not fit (ascending-rows order means later candidates cost at least as much by row count).
inline int stq_cpu_share_take(const CpuPrefillRates& r, const std::vector<CpuExpertRows>& work, double x_row_bytes,
                              int max_cpu_rows, double budget_s, size_t max_k) {
    if (r.link0 <= 0.0 || r.max_t <= 0 || (r.batch_base_s <= 0.0 && r.batch_row_s <= 0.0) || max_cpu_rows <= 0 ||
        budget_s <= 0.0 || work.empty() || max_k == 0)
        return 0;
    const size_t N = std::min(work.size(), max_k);
    const double input_s = x_row_bytes / r.link0 + r.quant_tok_s;
    int take = 0;
    int64_t taken_rows = 0;
    double serial = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const auto& expert = work[i];
        const int64_t c = expert.pairs;
        if (c < 0) continue;
        if (taken_rows + c > max_cpu_rows) break;
        const int64_t batches = (c + r.max_t - 1) / r.max_t;
        const double cost = (double) batches * r.batch_base_s + (double) c * r.batch_row_s +
                            (double) expert.new_inputs * input_s;
        if (serial + cost > budget_s) break;
        serial += cost;
        taken_rows += c;
        take = (int) (i + 1);
    }
    return take;
}

/// One active expert of an STQ/EXL3 layer as the CPU-share planner sees it.
struct StqShareExpert {
    int id = 0;
    int64_t rows = 0;      ///< pair rows routed to it this layer
    uint64_t bytes = 0;    ///< its blob bytes
    bool dev = false, pinned = false, peer = false;   ///< tier residency (locate(): mutually exclusive)
};

/// The STQ/EXL3 routed path's CPU-share plan over a layer's active experts. Candidates are the pinned-RAM experts only
/// (`pinned && !dev && !peer`: the ones routed_stq H2D-copies today), ordered ascending by pair rows (ties by id).
/// `work[i]` prices candidate `order[i]`: its pair rows and the distinct tokens not already needed by an earlier
/// candidate. `main_rows` counts every active non-candidate's rows; `main_bytes` the blob bytes of the active
/// non-candidate experts the main card still copies (not dev, not peer); `blob` is the candidates' mean blob bytes.
/// Pure and deterministic (CUDA-free; prefill_plan_test drives it).
struct StqSharePlan {
    std::vector<int> order;
    std::vector<CpuExpertRows> work;
    int64_t main_rows = 0;
    double main_bytes = 0.0;
    double blob = 0.0;
};

inline StqSharePlan plan_stq_cpu_share(const std::vector<StqShareExpert>& active,
                                       const std::vector<std::vector<int32_t>>& by, int n_used, int T) {
    StqSharePlan p;
    std::vector<const StqShareExpert*> cand;
    for (const StqShareExpert& a : active) {
        if (a.pinned && !a.dev && !a.peer) {
            cand.push_back(&a);
        } else {
            p.main_rows += a.rows;
            if (!a.dev && !a.peer) p.main_bytes += (double) a.bytes;
        }
    }
    std::sort(cand.begin(), cand.end(), [](const StqShareExpert* a, const StqShareExpert* b) {
        return a->rows != b->rows ? a->rows < b->rows : a->id < b->id;
    });
    std::vector<uint8_t> seen((size_t) std::max(T, 0), 0);
    uint64_t bytes = 0;
    for (const StqShareExpert* a : cand) {
        const auto& pairs = by[(size_t) a->id];
        int inputs = 0;
        for (int32_t q : pairs) {
            auto& hit = seen[(size_t) (q / n_used)];
            if (!hit) ++inputs;
            hit = 1;
        }
        p.order.push_back(a->id);
        p.work.push_back({(int64_t) pairs.size(), inputs});
        bytes += a->bytes;
    }
    p.blob = cand.empty() ? 0.0 : (double) bytes / (double) cand.size();
    return p;
}

}  // namespace basalt::models::deepseek41::prefillp
