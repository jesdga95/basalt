// src/core/expert_tier_promo_stage.cpp - fetch scratch banks, pinned host ring for pageable RAM promotion staging,
// and promotion eligibility checks.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/profile_learning.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace basalt::core {

// Double-buffered (2 banks + 2 events) when each bank holds at least 4 max-size blobs; else 1 bank or off.
// prompt loads prefill/cuBLAS modules keeps free_floor_ + 192 MiB untouched; after reclaim() keeps + 64 MiB.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr ||
        direct_vram_ssd_ || s_.diag_tier_frozen || cover_ <= 0 || (reads_.is_open() && !s_.fetch_spill_hits))
        return;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    const uint64_t keep = free_floor_ + headroom;
    if (free_b <= keep) return;
    const uint64_t avail = free_b - keep;
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    if (want_bank < max_blob) return;
    const uint64_t min_bank = std::min<uint64_t>(want_bank, uint64_t{4} * max_blob);
    int banks = 0;
    uint64_t bank_bytes = 0;
    if (avail >= 2 * want_bank) {
        banks = 2;
        bank_bytes = want_bank;
    } else if (s_.admit_uses == 0 && avail >= 2 * min_bank) {
        banks = 2;
        bank_bytes = (avail / 2) & ~uint64_t(255u);
    } else if (avail >= want_bank) {
        banks = 1;
        bank_bytes = want_bank;
    } else if (avail >= min_bank) {
        banks = 1;
        bank_bytes = avail & ~uint64_t(255u);
    } else {
        return;
    }
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < banks; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    if (ev_ok && cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

void ExpertTier::close_fetch_scratch() {
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

static constexpr uint64_t kPromoCap = 64ull << 20;
static constexpr uint64_t promo_stride(uint64_t bytes) {
    return bytes > kPromoCap ? 0 : (bytes + 255ull) & ~uint64_t(255u);
}
static_assert(promo_stride(0) == 0 && promo_stride(1) == 256);
static_assert(promo_stride(kPromoCap - 1) == kPromoCap && promo_stride(kPromoCap) == kPromoCap);
static_assert(promo_stride(kPromoCap + 1) == 0 && promo_stride(UINT64_MAX) == 0);

// Small pinned host ring for staging async VRAM promotions from pageable RAM layers (when host registration hits a pin
// cap such as WDDM or RLIMIT_MEMLOCK). Allocated only when at least one RAM layer is not CUDA-pinned and dynamic copy
// slots exist, keeping host memory overhead bounded and falling back cleanly if allocation fails.
void ExpertTier::open_promo_stage() {
    if (cover_ <= 0 || promo_stage_ != nullptr) return;
    if (homes_.main > 0 && ext_n_ == 0 && ext_per_layer_ == 0) return;
    int unpinned = 0;
    uint64_t max_blob = 0;
    for (int l = 0; l < n_layers_; ++l) {
        if (cuda_pinned(l)) continue;
        ++unpinned;
        max_blob = std::max<uint64_t>(max_blob, s_.layers[(size_t) l].blob_bytes);
    }
    const uint64_t stride = promo_stride(max_blob);
    if (stride == 0) return;
    constexpr int kMaxSlots = 32;
    int n = (int) std::min<uint64_t>(kPromoCap / stride, kMaxSlots);
    while (n >= 1) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, (size_t) n * (size_t) stride, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
            promo_stage_ = static_cast<uint8_t*>(p);
            promo_stage_stride_ = stride;
            free_stage_.clear();
            free_stage_.reserve((size_t) n);
            for (int i = n - 1; i >= 0; --i) free_stage_.push_back(i);
            basalt::log::info(s_.area.c_str(),
                              "RAM expert tier: %d pinned promotion staging slot%s (%.1f MiB) for %d pageable layer%s",
                              n, n == 1 ? "" : "s", (double) ((uint64_t) n * stride) / 1048576.0,
                              unpinned, unpinned == 1 ? "" : "s");
            return;
        }
        (void) cudaGetLastError();
        n /= 2;
    }
    basalt::log::warn(s_.area.c_str(),
                      "RAM expert tier: cannot allocate pinned promotion staging for %d pageable layer%s",
                      unpinned, unpinned == 1 ? "" : "s");
}

void ExpertTier::close_promo_stage() {
    if (promo_stage_) {
        cudaFreeHost(promo_stage_);
        promo_stage_ = nullptr;
    }
    promo_stage_stride_ = 0;
    free_stage_.clear();
}

void ExpertTier::promote_adaptive(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen || promo_eval_step_[(size_t) layer]) return;
    const bool pin_ok = cuda_pinned(layer);
    if (!pin_ok && promo_stage_ == nullptr) {
        promo_eval_step_[(size_t) layer] = 1;
        return;
    }
    const size_t base = (size_t) layer * n_expert_;
    int cands[kMaxK];
    int nc = 0;
    bool skipped_reading = false;
    for (int i = 0; i < lk.k; ++i) {
        const int e = lk.experts[i];
        if (lk.dropped[i] || e < 0 || res_[base + e] >= 0 || !pinned(layer, e)) continue;
        if (file_read_in_flight(layer, e)) {
            skipped_reading = true;
            continue;
        }
        cands[nc++] = e;
    }
    if (nc == 0) {
        if (!skipped_reading) promo_eval_step_[(size_t) layer] = 1;
        return;
    }
    if (nc > 1)
        std::stable_sort(cands, cands + nc, [&](int a, int b) { return freq_[base + a] > freq_[base + b]; });
    const float adapt  = 0.5f + hit_ema_;
    const float t_gate = 2.8f * avg_inc_ * adapt;
    const float m_gate = 1.4f * avg_inc_ * adapt;
    bool claimed = false;
    for (int idx = 0; idx < nc; ++idx) {
        const int e = cands[idx];
        const uint64_t bytes = blob_bytes_at(layer, e);
        uint64_t best = ~0ull;
        const int32_t vs = oldest_slot(layer, /*homes_too=*/pin_ok, best, bytes);
        if (vs < 0 || best == tick_) continue;
        const int32_t vo = owner_[(size_t) vs];
        if (vo >= 0) {
            const float fc = freq_[base + e], fv = freq_[base + vo];
            if (!(fc >= t_gate && fc > fv + m_gate)) continue;
        }
        if (claim(layer, e, blob_of(layer, e), copy_stream_, /*homes_too=*/pin_ok, /*whole=*/false, /*later=*/true) >= 0) {
            claimed = true;
            break;
        }
    }
    if (claimed || !skipped_reading) promo_eval_step_[(size_t) layer] = 1;
}

void ExpertTier::promote(int layer, const Lookup& lk) {
    if (s_.diag_tier_frozen) return;
    if (adaptive_tier_) { promote_adaptive(layer, lk); return; }
    const bool pin_ok = cuda_pinned(layer);
    if (!pin_ok && promo_stage_ == nullptr) return;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.fetched[i] || lk.dropped[i] || !pinned(layer, lk.experts[i])) continue;
        promote_pinned(layer, lk, i);
    }
}

void ExpertTier::promote_pinned(int layer, const Lookup& lk, int i) {
    const bool pin_ok = cuda_pinned(layer);
    // with the RAM tier caching the file, the experts the CPU keeps computing; else a repeat miss
    if (reads_.is_open() && s_.admit_uses == 0 ? !core::policy::count_use(uses_[(size_t) layer * n_expert_ + lk.experts[i]]) : !lk.again[i]) return;
    if (pin_ok && move_to_peer(layer, lk.experts[i], lk.host[i])) return;
    if (s_.admit_margin > 0 && vram_by_use()) {   // only an expert looked up enough more than its main-card victim
        uint64_t best = 0;
        const uint64_t need = blob_bytes_at(layer, lk.experts[i]);
        const int32_t vs = oldest_slot(layer, /*homes_too=*/pin_ok, best, need);
        if (vs < 0 || best == tick_) return;
        const int32_t vo = owner_[(size_t) vs];
        const int lv = vo >= 0 ? looks_[(size_t) layer * n_expert_ + vo] : 0;
        if ((int) looks_[(size_t) layer * n_expert_ + lk.experts[i]] < lv + s_.admit_margin) return;
    }
    claim(layer, lk.experts[i], lk.host[i], copy_stream_, /*homes_too=*/pin_ok, /*whole=*/false, /*later=*/true);
}

}  // namespace basalt::core
