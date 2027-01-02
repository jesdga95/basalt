// src/models/qwen4exp/load/late_bytes.cpp - the late allocations of a serve start (late_bytes.hpp).
#include "late_bytes.hpp"
#include "split_budget.hpp"
#include "tensor_budget.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "models/qwen4exp/serve/runtime_figures.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp::generate {

namespace {
/// The most a count of batch-window rows may take of the budget the start sets aside for their graphs.
constexpr int64_t kGraphBytesPerCount = 22ll << 20;
}  // namespace

void size_dflash_window(Options& o, const core::ModelGeometry& g, int block, uint64_t experts, uint64_t vram) {
    if (!o.elastic_series_rows) return;
    if (o.expert_cache > 0 || !solo_verify(o) || o.vram_elastic || o.suffix_draft <= 0 || o.reproducible || g.dense_stq ||
        block != kernels::kGlueMaxT || !core::Verifier::device_window(g, g.n_expert_used, o.elastic_series_rows)) {
        o.elastic_series_rows = 0;
        return;
    }
    // Taps load before the cache is sized. Narrow them only when the experts alone exceed the card.
    // Otherwise let auto_window_rows keep the widest static window that leaves every expert resident.
    if (vram && experts > vram) o.spec = o.mtp_max_t = block;
}

bool dflash_series(const Options& o, const core::ModelGeometry& g, int spec) {
    return solo_verify(o) && o.expert_cache <= 0 && !o.spec_given && spec == kernels::kGlueMaxT &&
           o.suffix_draft > 0 && !o.reproducible && core::Verifier::device_window(g, g.n_expert_used, kDflashSeriesRows);
}

uint64_t window_bytes(const LateAsk& a, int rows) {
    if (!a.serve) return 0;
    return basalt::core::Verifier::arena_bytes(*a.g, a.head, a.n_vocab, a.k, a.max_cells, rows, a.solo) +
           basalt::core::Verifier::slots_arena_bytes(*a.g, a.k, a.window_slots, rows, a.gdn_fold);
}

uint64_t series_bytes(const LateAsk& a, int block) {
    if (!a.slot0_is_solo || a.window_slots != 1 || block != kernels::kGlueMaxT) return 0;
    // Transfer only the arena growth. The drafter's taps are already reflected in free
    // memory; crediting their logical size can change the ranked prefix after rounding.
    const uint64_t extra = window_bytes(a, kDflashSeriesRows) - window_bytes(a, block);
    return extra <= serve::kSoloGraphBytes - core::Verifier::kBatchGraphBytes ? extra : 0;
}

uint64_t batch_graph_budget(int rows, int64_t left, bool batch_windows) {
    if (!batch_windows) return 0;
    const int64_t counts = basalt::core::Verifier::batch_graph_count(rows);
    return (uint64_t) std::max<int64_t>(0, std::min<int64_t>(left, counts * kGraphBytesPerCount));
}

LateBytes late_bytes(const LateAsk& a, int rows, uint64_t graph_budget, bool taken) {
    LateBytes b;
    b.pin_map = basalt::core::pin_mapping_bytes(a.pinned);
    if (!a.serve) return b;
    b.windows = rows > 0 ? window_bytes(a, rows) : 0;
    b.draft_bind = a.draft_bind;
    b.runtime = serve::kStartRuntimeBytes + a.peer_prompt;
    if (a.prompt_reads) b.first += serve::kPromptLateBytes;
    if (a.one_card) {
        b.hist = serve::kHistSlots * sizeof(int32_t);
        b.solo_graphs = serve::kSoloGraphBytes * (a.slot0_is_solo ? 2 : 1);
        if (rows == kDflashSeriesRows) b.solo_graphs -= a.series_bytes;
        b.first += basalt::kernels::sampler_wide_bytes((int) a.n_vocab);
    }
    if (a.mtp) b.draft_graphs = serve::kDraftGraphBytes;
    if (a.checkpoint_layers > 0)
        b.checkpoint = basalt::core::conversation_checkpoint_bytes(*a.g, 0, a.checkpoint_layers) + basalt::core::kRunningHeadBytes;
    b.batch_graphs = taken ? std::min<uint64_t>(graph_budget, (uint64_t) basalt::core::Verifier::batch_graph_count(rows) *
                                                                  serve::kBatchGraphBytes)
                           : graph_budget;
    return b;
}

uint64_t batch_first_bytes(bool slot_windows, int rows, uint64_t graph_budget, int batch, uint64_t ring_set, uint64_t gran) {
    if (batch < 2) return 0;
    uint64_t b = 0;
    const uint64_t graphs = (uint64_t) basalt::core::Verifier::batch_graph_count(rows) * (uint64_t) kBatchGraphReservePerCount;
    if (slot_windows && graphs > graph_budget) b += graphs - graph_budget;
    if (ring_set > 0) {
        gran = std::max<uint64_t>(gran, 1);
        b += (ring_set + gran - 1) / gran * gran * (uint64_t) (batch - 1);
    }
    return b;
}

uint64_t tensor_runtime_bytes(const LateAsk& a, int rows, uint64_t graphs, int batch, uint64_t ring_set,
                              uint64_t gran, int64_t room) {
    const auto late = late_bytes(a, rows, graphs, false);
    const bool windows = a.window_slots > 0;
    const uint64_t first = batch_first_bytes(windows, rows, graphs, batch, ring_set, gran);
    const uint64_t runtime = late.held() + late.first + first;
    const int64_t floor = (int64_t) batch_first_bytes(windows, rows, 0, batch, 0, 1);
    return runtime - tensor_graph_refund((int64_t) graphs, floor, (int64_t) runtime - room);
}

}  // namespace basalt::models::qwen4exp::generate
