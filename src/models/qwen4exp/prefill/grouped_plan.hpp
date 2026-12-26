#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::prefill::detail {

/// One layer group spanning one or more consecutive QSA layers (or trailing GDN layers after the last QSA layer).
struct LayerGroup {
    int64_t lb = 0;         ///< inclusive start layer
    int64_t le = 0;         ///< exclusive end layer
    int64_t qsa_begin = 0;  ///< inclusive first QSA ordinal in this group (equals qsa_end when none)
    int64_t qsa_end = 0;    ///< exclusive last QSA ordinal in this group
};

/// Partitions [lb, le) into contiguous groups each containing up to `qsa_per_group` QSA layers
/// (`l % qsa_interval == qsa_interval - 1`). Trailing GDN layers after the last QSA layer form a final group.
inline std::vector<LayerGroup> build_layer_groups(int64_t lb, int64_t le, int64_t qsa_interval,
                                                  int64_t qsa_per_group = 1) {
    std::vector<LayerGroup> groups;
    if (lb < 0 || le <= lb) return groups;
    const int64_t interval = qsa_interval > 0 ? qsa_interval : 1;
    const int64_t per_grp = qsa_per_group > 0 ? qsa_per_group : 1;
    int64_t cur = lb;
    int64_t q_begin = -1;
    int64_t q_count = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (l % interval == interval - 1) {
            const int64_t ord = l / interval;
            if (q_count == 0) q_begin = ord;
            ++q_count;
            if (q_count == per_grp) {
                groups.push_back(LayerGroup{cur, l + 1, q_begin, ord + 1});
                cur = l + 1;
                q_begin = -1;
                q_count = 0;
            }
        }
    }
    if (cur < le) {
        const int64_t q_end = q_count > 0 ? (q_begin + q_count) : 0;
        groups.push_back(LayerGroup{cur, le, q_count > 0 ? q_begin : 0, q_end});
    }
    return groups;
}

/// Global layer index at which drafter tap slot targeting `target_layer` writes into `df_taps_`.
inline int64_t tap_write_layer(int target_layer, int64_t n_layers, bool hc_mean) {
    if ((int64_t) target_layer + 1 == n_layers) return n_layers - 1;
    return hc_mean ? (int64_t) target_layer : (int64_t) target_layer + 1;
}

/// Safe pageable host RAM budget (in bytes) for inter-group BF16 residual and drafter tap storage.
/// Leaves at least 4 GiB system headroom and uses at most 25% of the remaining available RAM, capped at 8 GiB.
inline uint64_t grouped_host_budget_bytes(uint64_t avail_mib) {
    constexpr uint64_t kHeadroomMib = 4096;
    constexpr uint64_t kMinMib = 256;
    constexpr uint64_t kMaxMib = 8192;
    constexpr uint64_t kUnknownFallbackMib = 1024;
    if (avail_mib == 0) return kUnknownFallbackMib << 20;
    if (avail_mib <= kHeadroomMib) return 0;
    const uint64_t share = (avail_mib - kHeadroomMib) / 4;
    return std::clamp<uint64_t>(share, kMinMib, kMaxMib) << 20;
}

/// One super-chunk window [chunk_begin, chunk_end) over the prompt's chunk sequence.
struct SuperWindow {
    size_t chunk_begin = 0;
    size_t chunk_end = 0;
    int64_t tok_begin = 0;
    int64_t tok_count = 0;
};

struct GroupedPlanInput {
    std::vector<int64_t> chunk_lens;
    int64_t pos0 = 0;
    int64_t n_groups = 0;
    int64_t n_qsa_groups = 0;
    uint64_t rb_row_bytes = 0;            ///< D * sizeof(uint16_t)
    uint64_t tap_bytes_per_chunk = 0;     ///< earlier-group drafter tap bytes per chunk (0 when unused)
    uint64_t kv_block_bytes = 0;          ///< bytes of one K+V page (e.g. 4224 for int8, 8192 for fp16)
    int64_t page_size = 4;
    bool disk_kv = false;
    double link_gbps = 0.0;
    double card_bw_gbps = 0.0;
    int64_t qsa_interval = 4;
    uint64_t host_budget_bytes = 0;
};

struct GroupedPlan {
    bool use_grouped = false;
    std::vector<SuperWindow> windows;
    int64_t max_win_tokens = 0;
    size_t max_win_chunks = 0;
    double est_kv_saved_ms = 0.0;
    double est_rb_ms = 0.0;
};

/// Partition `chunk_lens` into super-chunk windows whose host `Rb` + tap footprint fits `budget_bytes`.
inline std::vector<SuperWindow> partition_super_windows(const std::vector<int64_t>& chunk_lens,
                                                        uint64_t rb_row_bytes, uint64_t tap_bytes_per_chunk,
                                                        uint64_t budget_bytes) {
    std::vector<SuperWindow> out;
    if (chunk_lens.empty() || rb_row_bytes == 0 || budget_bytes == 0) return out;
    size_t i = 0;
    int64_t tok_off = 0;
    while (i < chunk_lens.size()) {
        size_t j = i;
        int64_t w_tok = 0;
        uint64_t w_bytes = 0;
        while (j < chunk_lens.size()) {
            const uint64_t add = (uint64_t) chunk_lens[j] * rb_row_bytes + tap_bytes_per_chunk;
            if (j > i && w_bytes + add > budget_bytes) break;
            if (j == i && add > budget_bytes) return {};
            w_bytes += add;
            w_tok += chunk_lens[j];
            ++j;
        }
        out.push_back(SuperWindow{i, j, tok_off, w_tok});
        tok_off += w_tok;
        i = j;
    }
    return out;
}

/// Decides whether layer-grouped prefill beats chunk-major prefill under the hardware bandwidth and host RAM budget.
inline GroupedPlan plan_layer_grouped(const GroupedPlanInput& in) {
    GroupedPlan plan;
    if (in.chunk_lens.size() < 2 || in.n_groups < 1 || in.n_qsa_groups <= 0 || in.kv_block_bytes == 0 ||
        in.page_size <= 0)
        return plan;

    if (in.n_groups == 1) {
        // Single-group persistent staging: all QSA layers stay live in VRAM across the prompt (zero host Rb traffic).
        int64_t total_tok = 0;
        for (int64_t cl : in.chunk_lens) total_tok += cl;
        plan.windows.push_back(SuperWindow{0, in.chunk_lens.size(), 0, total_tok});
        plan.max_win_tokens = total_tok;
        plan.max_win_chunks = in.chunk_lens.size();
    } else {
        if (in.rb_row_bytes == 0 || in.host_budget_bytes == 0) return plan;
        plan.windows = partition_super_windows(in.chunk_lens, in.rb_row_bytes, in.tap_bytes_per_chunk,
                                               in.host_budget_bytes);
        if (plan.windows.empty()) return plan;

        bool any_multi = false;
        for (const SuperWindow& w : plan.windows) {
            if (w.chunk_end - w.chunk_begin >= 2) any_multi = true;
            plan.max_win_tokens = std::max(plan.max_win_tokens, w.tok_count);
            plan.max_win_chunks = std::max(plan.max_win_chunks, w.chunk_end - w.chunk_begin);
        }
        if (!any_multi) {
            plan.windows.clear();
            return plan;
        }
    }

    const double kv_bytes_per_tok = (double) in.kv_block_bytes / (double) in.page_size;
    double total_kv_saved_bytes = 0.0;
    double total_kv_written_bytes = 0.0;
    double total_rb_bytes = 0.0;

    for (const SuperWindow& w : plan.windows) {
        const size_t m = w.chunk_end - w.chunk_begin;
        if (m < 2) continue;
        int64_t c_off = w.tok_begin;
        for (size_t idx = w.chunk_begin; idx < w.chunk_end; ++idx) {
            if (idx > w.chunk_begin)
                total_kv_saved_bytes += (double) in.n_qsa_groups * (double) (in.pos0 + c_off) * kv_bytes_per_tok;
            total_kv_written_bytes += (double) in.n_qsa_groups * (double) in.chunk_lens[idx] * kv_bytes_per_tok;
            c_off += in.chunk_lens[idx];
        }
        if (in.n_groups > 1) {
            // D2H + H2D across (n_groups - 1) inter-group boundaries plus any saved drafter taps.
            total_rb_bytes += 2.0 * (double) (in.n_groups - 1) * (double) w.tok_count * (double) in.rb_row_bytes;
            total_rb_bytes += 2.0 * (double) m * (double) in.tap_bytes_per_chunk;
        }
    }

    const double link_gbps = in.link_gbps > 0.0 ? in.link_gbps : 28.0;
    const double bw_gbps = in.card_bw_gbps > 0.0 ? std::clamp(in.card_bw_gbps, 200.0, 4000.0) : 1800.0;
    const int64_t gdn_ahead = std::max<int64_t>(0, (in.qsa_interval > 0 ? in.qsa_interval : 4) - 1);
    plan.est_rb_ms = total_rb_bytes / (link_gbps * 1e6);
    if (in.disk_kv) {
        // Disk staging reads run synchronously on the compute stream (NVMe + scale memcpy + unpack sync),
        // and async stage flush hides synchronous NVMe write stalls behind intervening GDN layers.
        constexpr double kDiskReadGbps = 3.5;
        constexpr double kDiskWriteGbps = 3.0;
        plan.est_kv_saved_ms = (total_kv_saved_bytes / kDiskReadGbps + total_kv_written_bytes / kDiskWriteGbps) / 1e6;
        plan.use_grouped = plan.est_kv_saved_ms > plan.est_rb_ms;
    } else {
        // RAM-streamed KV overlaps history staging on `history_copy` behind the intervening GDN layers
        // (same hardware-bandwidth hide window as `Chunk::use_sparse_history`). Only count the exposed
        // staging time that exceeds that overlap window.
        constexpr double kGdnLayerWeightGb = 1.55;
        double exposed_kv_ms = 0.0;
        for (const SuperWindow& w : plan.windows) {
            const size_t m = w.chunk_end - w.chunk_begin;
            if (m < 2) continue;
            int64_t c_off = w.tok_begin;
            for (size_t idx = w.chunk_begin; idx < w.chunk_end; ++idx) {
                const int64_t cl = in.chunk_lens[idx];
                if (idx > w.chunk_begin) {
                    const double gdn_layer_ms =
                        (kGdnLayerWeightGb / bw_gbps) * 1e3 + 0.0004 * (double) cl * (1800.0 / bw_gbps);
                    const double hide_ms = (double) gdn_ahead * gdn_layer_ms;
                    const double layer_dma_ms = ((double) (in.pos0 + c_off) * kv_bytes_per_tok) / (link_gbps * 1e6);
                    exposed_kv_ms += (double) in.n_qsa_groups * std::max(0.0, layer_dma_ms - hide_ms);
                }
                c_off += cl;
            }
        }
        plan.est_kv_saved_ms = exposed_kv_ms;
        plan.use_grouped = plan.est_kv_saved_ms > plan.est_rb_ms;
    }
    return plan;
}

}  // namespace basalt::prefill::detail
