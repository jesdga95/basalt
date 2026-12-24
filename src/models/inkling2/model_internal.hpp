// src/models/inkling2/model_internal.hpp - constants and helpers the Inkling 2 model translation units share.
#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/plan_charge.hpp"
#include "models/inkling2/spill.hpp"

#include <cstdint>

namespace basalt::models::inkling2 {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeBF16 = 30;
constexpr uint64_t kQ8Row = (uint64_t) kWidth / 32 * 34;   // bytes of a Q8_0 row of the hidden width
constexpr uint64_t kCardSpare = (uint64_t) models::kInkling2Reserve.mib * kMiB;   // the default reserve
// a batch window's graph on the main card (its kernel nodes): a batch of slots keeps up to BatchShared::graph_cap(slots) of
// them, instantiated as compositions come, so the plan holds them beside the KV pool
constexpr uint64_t kBatchGraphBytes = kBatchGraphMiB * kMiB;
inline uint64_t batch_graphs_bytes(int n_sess) { return n_sess > 1 ? kBatchGraphBytes * model::BatchShared::graph_cap(n_sess) : 0; }
// The second card's slots start on this many bytes.
constexpr uint64_t kPeerSlotAlign = 256;
// A blob's stride on the card: whole blocks of its gate/up type and of its down type, and `align` bytes, so a kernel can read
// each expert's blocks in place (a layer's two types may differ: IQ gate/up over Q2_0 or IQ4_NL down).
inline uint64_t expert_stride(int gu_type, int d_type, uint64_t blob, uint64_t align = 16) {
    return blob_stride(blob, align, {(uint64_t) ggml_type_size((ggml_type) gu_type), (uint64_t) ggml_type_size((ggml_type) d_type)});
}
// The cached keys and values of one visit of layer `layer` for `context` positions (a sliding-window layer: its ring).
// Under --kv nvfp4, the fixed-size sliding-window rings stay in FP8 while the context-scaling full visits use NVFP4.
inline uint64_t visit_cache_bytes(const Geometry& g, int layer, int64_t context, bool fp8, bool int8, bool nvfp4 = false) {
    const bool swa = g.swa[(size_t) layer];
    const bool use_fp8 = fp8 || (nvfp4 && swa);
    const bool use_nvfp4 = nvfp4 && !swa;
    const uint64_t per_pos = 2ull * kKvHeads * kv_cache_row_bytes(use_fp8, int8, use_nvfp4);
    return per_pos * (uint64_t) visit_cells(swa, (int64_t) g.window, context);
}

}  // namespace basalt::models::inkling2
