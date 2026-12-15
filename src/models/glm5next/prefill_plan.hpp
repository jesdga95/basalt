// src/models/glm5next/prefill_plan.hpp - what a prompt chunk costs the forward pass, and how long a chunk the free
// device memory can carry.
//
// Free of CUDA, so a test can drive it without a device (the convention the other models' policy headers follow: the
// arithmetic next to the model, its test beside it).
//
// One piece of the window's scratch grows with the *context* rather than the chunk: the DSA indexer scores every pool
// the sequence has filled, so its score row is context/kpool wide. That is the term a dense model does not have, and
// the one that ends a long prompt's chunk on a long context.
//
// The byte count is an upper bound, and the forward test checks it against what GlmForward::grow actually allocates,
// so the two cannot drift apart silently: a scratch that outgrew its plan shows up as a failing test rather than as an
// out-of-memory in the middle of somebody's request.
#pragma once

#include "models/glm5next/pack.hpp"

#include <cstdint>

namespace basalt::models::glm5next::prefillp {

constexpr int kMaxChunk = 16896;            // upper bound on a single prefill chunk width
constexpr int kMlaRows = 64;               // the rows one sparse-attention read covers: its workspace is a few MB a
                                           // row, so a window reads its attention this many rows at a time
constexpr int kKdaRows = 256;              // the tokens one KDA run gathers and scans in a launch
constexpr int kPromptTile = 128;           // the identity row map's slack past the last row, the widest MMQ tile
constexpr uint64_t kMargin = 1ull << 26;   // slack beside a chunk for what the plan still does not count (a few MB of
                                           // mmq activation rows and cudaMalloc rounding; the sparse attention's
                                           // workspace is no longer among them - check_fits carries it per token)

/// The 4-byte units of device scratch the forward pass allocates for a window of `tokens` over a `context`-token
/// sequence: the per-token rows, the per-token hyper-connection coefficients and mix workspace, and the per-window
/// pieces - of which the score row and the pool member table grow with the context.
///
/// Every term here has a cudaMalloc of its own in GlmForward::grow(). What is NOT here is the sparse attention's
/// workspace, whose size belongs to that kernel (`mla_sparse_workspace_floats`); a caller adding this to a free-memory
/// budget adds that alongside, and the forward test checks the sum against what the pass really allocated.
/// cudaMalloc's own rounding to 256 bytes is counted as slack below.
inline uint64_t window_units(const Geometry& g, uint64_t context, int tokens) {
    const uint64_t T = (uint64_t) (tokens > 0 ? tokens : 0);
    const uint64_t E = (uint64_t) g.n_embd, D = (uint64_t) g.n_head * g.kda_head_dim;
    const uint64_t idw = (uint64_t) g.idx_dim;
    const uint64_t n_pool = g.kpool > 0 ? context / (uint64_t) g.kpool : 0;
    const uint64_t n_top = g.kpool > 0 ? (uint64_t) g.idx_top_k / (uint64_t) g.kpool : 0;
    const uint64_t sh = (uint64_t) g.n_ff_exp * g.n_shared;
    const uint64_t wide = (uint64_t) (g.n_ff > g.n_ff_exp ? g.n_ff : g.n_ff_exp);
    const uint64_t wider = (uint64_t) (g.kv_lora > g.n_head * g.v_dim ? g.kv_lora : g.n_head * g.v_dim);
    const uint64_t pend = g.kpool > 1 ? (uint64_t) (g.kpool - 1) : 1;
    // a prompt chunk's routed experts (prompt_moe.hpp): q8_1 rows for MMQ are 144 bytes a 128 values of a row padded to
    // 512 values, plus 128 rows' worth of blocks
    auto pad512 = [](uint64_t c) { return (c + 511) / 512 * 512; };
    const uint64_t K = (uint64_t) g.n_used, F = (uint64_t) g.n_ff_exp;

    // Dedicated buffers live across sublayers (streams, mHC, shared expert, router, attention cell lists, MTP)
    const uint64_t per_token_ded = 2ull * 4 * E                        // the streams, both buffers
                                 + 3ull * E                            // collapsed, normed, head-collapsed
                                 + 2ull * E                            // the attention's and the FFN's output
                                 + (g.nextn > 0 ? 3ull * E : 0ull)     // drafter block
                                 + 3ull * sh                           // shared experts gate, up, activation
                                 + (uint64_t) g.n_expert               // router logits
                                 + 2ull * g.n_used                     // router ids and weights
                                 + n_top + (2 * n_top + 1) + 3         // chosen pools, cells, counts, positions, lengths
                                 + pend                                // tail cells
                                 + 24 * 2 + 8 * 25 + 8                 // mHC mixes, workspace, collapse rows
                                 + 3 * K;                              // prompt row map, identity, tokens
    // Mutually-exclusive sublayer slabs aliased onto one shared sublayer arena in GlmForward::grow():
    auto align64 = [](uint64_t n) { return (n + 63ull) & ~63ull; };
    const uint64_t arena_kda = align64(T * 3ull * D) + align64(T * 2ull * g.kda_head_dim)
                             + 4ull * align64(T * D) + align64(T * (uint64_t) g.n_head);
    const uint64_t head_w = g.kv_lora > g.v_dim ? g.kv_lora : g.v_dim;
    const uint64_t ht_w = g.qk_dim > g.kv_lora ? g.qk_dim : g.kv_lora;
    const uint64_t stage_n = ((T / (uint64_t) (g.kpool > 0 ? g.kpool : 1)) + 2ull) * (uint64_t) g.kpool * idw;
    const uint64_t mla_slot_a = (align64(T * (uint64_t) g.n_head * g.qk_dim) + align64(T * n_pool)) >
                                 align64(T * (uint64_t) g.n_head * g.kv_lora)
                              ? (align64(T * (uint64_t) g.n_head * g.qk_dim) + align64(T * n_pool))
                              : align64(T * (uint64_t) g.n_head * g.kv_lora);
    const uint64_t mla_slot_b = align64(T * (uint64_t) g.n_head * g.kv_lora) > align64(T * wider)
                              ? align64(T * (uint64_t) g.n_head * g.kv_lora)
                              : align64(T * wider);
    const uint64_t arena_mla = 2ull * align64(T * (uint64_t) g.q_lora) + 2ull * align64(T * (uint64_t) g.kv_lora)
                             + align64(T * 3ull * idw)
                             + align64(T * (uint64_t) g.idx_heads * idw) + align64(T * (uint64_t) g.idx_heads)
                             + mla_slot_a + mla_slot_b
                             + align64(T * (uint64_t) g.n_head * ht_w) + align64(T * head_w)
                             + 2ull * align64(stage_n);
    const uint64_t arena_dmlp = 3ull * align64(T * wide);
    const uint64_t arena_moe = align64(T * E)                          // preserves s->g_d[0..T*E) for shared_rows!
                             + align64(T * K * E) + align64(T * 2ull * F) + align64(T * F)
                             + align64(T * pad512(E) * 9 / 32 + 4608 + 64)
                             + align64(T * pad512(E) * 9 / 32 + 4608 + 64)
                             + align64(T * pad512(F) * 9 / 32 + 4608 + 64);
    uint64_t arena_max = arena_kda;
    if (arena_mla > arena_max) arena_max = arena_mla;
    if (arena_dmlp > arena_max) arena_max = arena_dmlp;
    if (arena_moe > arena_max) arena_max = arena_moe;
    const uint64_t per_window = 4 * D + g.n_head                        // recurrence inputs for one token
                              + kPromptTile + 16 * 64;                  // tile slack + alignment slack
    const uint64_t pool_table = n_pool * (uint64_t) g.kpool;
    const uint64_t rounding = (T + 32 + (g.nextn > 0 ? 2 : 0)) * 64;
    return T * per_token_ded + arena_max + pool_table + per_window + rounding;
}

/// The 4-byte units a window of `tokens` takes for its KDA runs: kKdaRows tokens' conv rows and fronts at most, and
/// none for one token, which steps through the cache's window. The session books them beside window_units, as it books
/// the sparse attention's workspace, since they stop growing with the window.
inline uint64_t kda_units(const Geometry& g, int tokens) {
    if (tokens <= 1) return 0;
    const uint64_t R = (uint64_t) (tokens < kKdaRows ? tokens : kKdaRows), D = (uint64_t) g.n_head * g.kda_head_dim;
    return ((uint64_t) g.conv - 1 + R) * 3 * D + R * (4 * D + 2 * (uint64_t) g.n_head) + 2 * 64;
}

/// The device bytes a window of `tokens` costs.
inline uint64_t window_bytes(const Geometry& g, uint64_t context, int tokens) {
    return window_units(g, context, tokens) * 4ull;
}

/// The longest window the free device memory can carry, `kMargin` of it left behind. The three caches are allocated
/// with the session, so `free_bytes` is what is left after them; the answer is 0 when nothing fits.
///
/// `extra_units_per_token` prices scratch the plan itself cannot see because it belongs to a kernel - the sparse
/// attention's workspace, sized by mla_sparse_workspace_floats. It is linear in the token count like the rest, so it
/// joins the slope; a caller that leaves it out under-books the window by however much that kernel costs per token.
///
/// window_units is linear in the token count, so a window's worth divides by one token's slope instead of searching.
inline int max_chunk(const Geometry& g, uint64_t context, uint64_t free_bytes, uint64_t extra_units_per_token = 0) {
    if (free_bytes <= kMargin || g.n_embd <= 0 || g.n_head <= 0) return 0;
    const uint64_t room = (free_bytes - kMargin) / 4ull;   // in the units window_units counts
    const uint64_t one = window_units(g, context, 1) + extra_units_per_token;
    const uint64_t zero = window_units(g, context, 0);
    const uint64_t slope = one > zero ? one - zero : one;
    if (slope == 0 || room < one) return 0;
    uint64_t fit = (room - zero) / slope;
    if (fit > (uint64_t) kMaxChunk) fit = kMaxChunk;
    if (fit > context) fit = context;
    return (int) fit;
}

}  // namespace basalt::models::glm5next::prefillp
