// src/models/hy4flash/context_policy.hpp - how long a context the latent caches can hold, free of CUDA so a CPU test can drive
// it. The sparse layers keep a latent row of every position and a pooled key per 4 positions; the window layers a ring. This sizes
// the address range they may grow into and refuses a context whose first positions the card cannot back. Also which prompt
// chunks the card's free memory holds.
#pragma once

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/models/hy4flash/kv_row.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::hy4flash::ctxp {

constexpr int64_t kMinContext = 1024;
constexpr int64_t kLegacyContext = 8192;   ///< the maximum of a pack that names no context length
constexpr int kRowWidth = 576;             ///< a latent row: 512 latent values and 64 rotated
constexpr int kRowBytes = kRowWidth * 2;   ///< fp16
constexpr int kPoolDim = 128, kPoolSize = 4;
constexpr int kPoolRowBytes = kPoolDim * 2;   ///< a pooled key, fp16
constexpr int kStqChunkRows = 2048;           ///< row sub-chunk for the STQ prompt's FP16 GEMMs (fits stq_gu_)
constexpr int kStqDqSlots = 4;                ///< FP16 dequant ring depth (per-slot events overlap dequant with GEMMs)

/// What the shared scratch of a prompt chunk is sized from.
struct PromptScratchDims {
    int64_t rows = 0;        ///< the chunk's rows
    int64_t step_rows = 0;   ///< the rows of one attention or Engram step, at most `rows`
    int64_t heads = 0;       ///< the most heads of a layer
    int64_t qk_dim = 0, v_dim = 0, rank = 0;
    int64_t n_embd = 0, n_used = 0, n_latent = 0;
};
/// One buffer's bytes inside the scratch.
struct PromptSlice {
    uint64_t at = 0, bytes = 0;
    constexpr uint64_t end() const { return at + bytes; }
};
constexpr uint64_t kPromptSliceAlign = 256;
/// Where a prompt chunk's buffers lie in one allocation. A layer's Engram, attention and routed experts run one after the
/// other on the card's stream and hand nothing on through these buffers, so each of the three starts at 0. Inside the
/// attention two more pairs take turns: `olat` goes over `qabs` (a row's latent is written once its query row was made, in
/// the same place) and `vout` over `q` (written once every query row was). `gate` has its own bytes: the query products may
/// write it. A second card's rows land in `pair_rows` from its own streams, so a tier with one keeps the buffers apart.
struct PromptScratch {
    PromptSlice erows, ekv;                          ///< the Engram step
    PromptSlice q, vout, qabs, olat, qcur, gate;     ///< the attention step
    PromptSlice pair_rows;                           ///< the routed experts' output rows
    uint64_t bytes = 0;                              ///< the whole allocation
};
inline PromptScratch prompt_scratch(const PromptScratchDims& d) {
    const auto size = [](int64_t rows, int64_t width) { return (uint64_t) rows * (uint64_t) width * sizeof(float); };
    const auto place = [](uint64_t& end, uint64_t bytes) {
        const uint64_t at = end;
        end = (at + bytes + kPromptSliceAlign - 1) / kPromptSliceAlign * kPromptSliceAlign;
        return at;
    };
    const int64_t head_rows = d.step_rows * d.heads;
    PromptScratch s;
    s.erows.bytes = size(d.step_rows, d.n_embd);
    s.ekv.bytes = size(d.step_rows, 5 * d.n_embd);   // a key for each of the four streams and the value
    s.q.bytes = size(head_rows, d.qk_dim);
    s.vout.bytes = size(head_rows, d.v_dim);
    s.qabs.bytes = s.olat.bytes = size(head_rows, d.rank);
    s.qcur.bytes = size(head_rows, kRowWidth);
    s.gate.bytes = size(head_rows, d.v_dim);
    s.pair_rows.bytes = size(d.rows, d.n_used * d.n_latent);
    uint64_t engram = 0, attention = 0, experts = 0;
    s.erows.at = place(engram, s.erows.bytes);
    s.ekv.at = place(engram, s.ekv.bytes);
    s.q.at = s.vout.at = place(attention, std::max(s.q.bytes, s.vout.bytes));
    s.qabs.at = s.olat.at = place(attention, s.qabs.bytes);
    s.qcur.at = place(attention, s.qcur.bytes);
    s.gate.at = place(attention, s.gate.bytes);
    s.pair_rows.at = place(experts, s.pair_rows.bytes);
    s.bytes = std::max({engram, attention, experts});
    return s;
}

/// Device bytes the STQ prompt FP16 dequant ring maps on one card: each slot allocates gate/up (2*F*L*2) and down
/// (L*F*2) separately, rounded to CUDA's allocation granule (core::cuda_malloc_bytes).
constexpr uint64_t stq_dequant_ring_bytes(int64_t n_latent, int64_t n_ff_exp, int slots = kStqDqSlots) {
    if (n_latent <= 0 || n_ff_exp <= 0 || slots <= 0) return 0;
    const uint64_t gu = core::cuda_malloc_bytes(2ull * (uint64_t) n_latent * (uint64_t) n_ff_exp * 2ull);
    const uint64_t dn = core::cuda_malloc_bytes((uint64_t) n_latent * (uint64_t) n_ff_exp * 2ull);
    return (uint64_t) slots * (gu + dn);
}

/// Per-card STQ prompt scratch included in Hy4Model::split_spec: the FP16 dequant ring, the gate/up FP32
/// intermediate, and the fused-path + staging allowance.
constexpr uint64_t stq_split_room_bytes(int64_t n_latent, int64_t n_ff_exp) {
    if (n_latent <= 0 || n_ff_exp <= 0) return 0;
    return stq_dequant_ring_bytes(n_latent, n_ff_exp) +
           core::cuda_malloc_bytes(2ull * (uint64_t) kStqChunkRows * (uint64_t) n_ff_exp * 4ull) +
           (64ull << 20);
}

/// Host-VMM bytes of the sparse layers' latent KV rows for `positions` positions when `--kv-resident host` is active.
inline uint64_t host_cache_bytes(int64_t positions, int sparse_layers, KvRow row = KvRow::Fp16) {
    return (uint64_t) sparse_layers * (uint64_t) positions * kv_row_bytes(row);
}
/// Device bytes of the sparse layers' caches for `positions` positions (only pooled indexer keys stay in VRAM under `kv_host_vmm`).
inline uint64_t cache_bytes(int64_t positions, int sparse_layers, KvRow row = KvRow::Fp16, bool kv_host_vmm = false) {
    const uint64_t latent = kv_host_vmm ? 0 : (uint64_t) positions * kv_row_bytes(row);
    return (uint64_t) sparse_layers * (latent + ((uint64_t) positions / kPoolSize + 1) * kPoolRowBytes);
}
/// What does not grow: the window layers' rings.
inline uint64_t ring_bytes(int window, int swa_layers) { return (uint64_t) swa_layers * (uint64_t) window * kRowBytes; }
/// The decode indexer's score row.
inline uint64_t workspace_bytes(int64_t positions) { return ((uint64_t) positions / kPoolSize + 1) * 4; }
inline uint64_t context_bytes(int64_t positions, int sparse_layers, KvRow row = KvRow::Fp16, bool kv_host_vmm = false) {
    return cache_bytes(positions, sparse_layers, row, kv_host_vmm) + workspace_bytes(positions);
}

struct Plan {
    int64_t context = 0;   ///< the context the engine runs with; 0 when refused
    std::string error;     ///< set when refused
};

/// The context from --max-context (`requested`), the model's native maximum and the free device memory once the dense weights
/// are resident: below kMinContext or past the native maximum is refused. The caches are elastic (core/elastic_kv.hpp): a session
/// backs its first kElasticKvBase positions at start, refused when they need more than half the free memory; the rest comes from
/// the expert tier when a prompt needs it.
inline Plan plan_context(int64_t requested, int64_t native, uint64_t free_bytes, int sparse_layers, KvRow row = KvRow::Fp16,
                         bool kv_host_vmm = false) {
    Plan p;
    if (native <= 0) native = kLegacyContext;
    if (requested < kMinContext) {
        p.error = "--max-context " + std::to_string(requested) + " is below the least Hy4-flash context, " + std::to_string(kMinContext);
        return p;
    }
    if (requested > native) {
        p.error = "--max-context " + std::to_string(requested) + " is past the model's maximum context of " + std::to_string(native) + " tokens";
        return p;
    }
    const int64_t base = std::min<int64_t>(requested, core::kElasticKvBase);
    const uint64_t need = context_bytes(base, sparse_layers, row, kv_host_vmm);
    if (need > free_bytes / 2) {
        p.error = "--max-context " + std::to_string(requested) + ": the first " + std::to_string(base) + " positions need " +
                  std::to_string(need >> 20) + " MiB of latent caches, more than half of the " + std::to_string(free_bytes >> 20) +
                  " MiB free after the weights";
        return p;
    }
    p.context = requested;
    return p;
}

/// Whether a prompt may ask the driver for a chunk of `need` device bytes. A driver that fails an allocation past the end of
/// the card answers that itself. One that pages device memory (`paging`: WDDM) grants it and runs the chunk from system RAM
/// over the bus, so there the chunk must fit `avail`, unless no narrower one is left to try (`last_resort`).
inline bool chunk_fits(bool paging, uint64_t need, uint64_t avail, bool last_resort) {
    return !paging || last_resort || need <= avail;
}
/// Whether no chunk narrower than `rows` is left: a prompt halves down to `min_rows`. A split's second card takes the first's
/// rows (`forced`) or refuses them, and the pair opens again at half, so there only `min_rows` itself is the last.
inline bool last_chunk(int rows, int min_rows, bool forced) { return forced ? rows <= min_rows : rows / 2 < min_rows; }

/// Remaining rows to size a prompt workspace for (`total_tokens` from the caller, floored by the current span).
inline int prompt_total_rows(int total_tokens, int span_rows) { return std::max(total_tokens, span_rows); }

/// KV positions a prompt read needs reserved upfront before sizing its chunk buffers.
inline int64_t prompt_kv_need(int64_t pos, int total_rows, int64_t context) {
    return std::min<int64_t>(context, pos + total_rows);
}

/// Whether already-open prompt buffers were sized for a smaller request (e.g. a direct prefill_embeddings call with no
/// remaining-length hint) and should be reopened for a larger following span. Never reopens when VRAM already capped an
/// open workspace sized for `opened_for >= want_total`.
inline bool prompt_needs_reopen(int open_rows, int opened_for, int want_total, int max_chunk) {
    return open_rows > 0 && opened_for > 0 && want_total > opened_for && open_rows < want_total && open_rows < max_chunk;
}

}  // namespace basalt::models::hy4flash::ctxp
