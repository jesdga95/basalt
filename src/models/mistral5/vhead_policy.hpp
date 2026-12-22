// src/models/mistral5/vhead_policy.hpp - MXFP8 two-stage verify-head dispatch guards, proxy budget rule, and lazy
// exact-recompute state.  Free of CUDA so a CPU unit test drives every predicate and fallback transition directly.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

struct VheadEligibility {
    bool want_logits = false;
    bool has_proxy = false;
    bool has_ws = false;
    bool shape_supported = false;
    bool bias_on = false;
    bool has_mask = false;
    bool has_penalties = false;
    bool greedy = false;
    bool narrow_top_k = false;
};

/// True when a session's head pass may run through the two-stage MXFP8 verify head (2-bit proxy screening + exact
/// MXFP8 rescoring of top candidates) rather than full-vocab exact native_mxfp8_mmvq.
inline bool vhead_eligible(const VheadEligibility& e) {
    if (e.want_logits || !e.has_proxy || !e.has_ws || !e.shape_supported) return false;
    if (e.bias_on || e.has_mask || e.has_penalties) return false;
    return e.greedy || e.narrow_top_k;
}

struct VheadBatchSlot {
    int head_rows = 0;
    bool eligible = false;
};

/// True when a batched head launch over `R` total rows may use `mx_vhead`: requires shared proxy, workspace, supported
/// batch geometry, and every slot with `head_rows > 0` individually eligible.
inline bool vhead_batch_eligible(bool has_proxy, bool has_ws, bool shape_supported, const VheadBatchSlot* slots,
                                 int n_slots) {
    if (!has_proxy || !has_ws || !shape_supported) return false;
    for (int i = 0; i < n_slots; ++i)
        if (slots[i].head_rows > 0 && !slots[i].eligible) return false;
    return true;
}

/// Tracks whether a session's current logits buffer holds approximate non-candidate entries from `mx_vhead` and lazily
/// promotes it to full-vocab exact `native_mxfp8_mmvq` logits once before `resample_row`, `row_logprobs`, or
/// `copy_logits`.
struct VheadLazyState {
    bool approx = false;
    int rows = 0;

    void record(bool used_vhead, int n_rows) {
        approx = used_vhead;
        rows = n_rows;
    }

    template <class RecomputeFn>
    bool ensure_exact(RecomputeFn&& recompute, std::string& err) {
        if (!approx) return true;
        if (rows <= 0) {
            err = "cannot recompute exact head logits";
            return false;
        }
        if (!recompute(rows, err)) return false;
        approx = false;
        return true;
    }
};

struct VheadProxyBudget {
    bool head_supported = false;        ///< kernels::mx_vhead_supported(n_embd, n_vocab, 1)
    uint64_t free_bytes = 0;            ///< free device memory after dense weights, before open_tier()
    uint64_t need_bytes = 0;            ///< KV pool + slot state + shared scratch + module room
    uint64_t reserve_bytes = 0;         ///< VRAM reserve floor (--vram-reserve-mib)
    uint64_t tier_headroom_bytes = 0;   ///< minimum VRAM kept free for expert tier / runtime headroom
    uint64_t proxy_bytes = 0;           ///< mx_vproxy_bytes(n_embd, n_vocab)
    uint64_t ws_bytes = 0;              ///< mx_vhead_scratch_bytes()
};

/// True when allocating the 2-bit MXFP8 verify-head proxy and scratch before `open_tier()` keeps `need_bytes +
/// reserve_bytes + tier_headroom_bytes` untouched so `--max-context` is never refused and tight cards are not starved.
inline bool vhead_proxy_fits(const VheadProxyBudget& b) {
    if (!b.head_supported || b.proxy_bytes == 0 || b.ws_bytes == 0) return false;
    const uint64_t total_proxy = b.proxy_bytes + b.ws_bytes;
    if (total_proxy < b.proxy_bytes) return false;
    if (b.free_bytes < b.reserve_bytes) return false;
    uint64_t avail = b.free_bytes - b.reserve_bytes;
    if (avail < b.need_bytes) return false;
    avail -= b.need_bytes;
    if (avail < b.tier_headroom_bytes) return false;
    avail -= b.tier_headroom_bytes;
    return avail >= total_proxy;
}

}  // namespace basalt::models::mistral5
