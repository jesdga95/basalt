// src/models/mistral5/tp_experts_async.hpp - Deferred-publication async promotion state for TpExpertStore.
#pragma once

#include "models/mistral5/tp_experts_homes.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5::tp_ex_async {

struct InflightPromo {
    int layer = 0;
    int incoming = 0;
    int victim = -1;                  // -1 when filling an empty slot in lslots[r][layer]
    int32_t old_slot = -1;            // live victim slot kept valid during DMA; retired after commit + place()
    int32_t new_slot = -1;            // unused staging slot (or empty slot when victim < 0)
    int32_t src_rs = -1;              // homes_mode: RAM slot of incoming expert
    int32_t dst_rs = -1;              // homes_mode: spare RAM slot receiving victim D2H
    const uint8_t* src_host = nullptr;
    uint8_t* dst_spare = nullptr;
    uint64_t bytes = 0;
    bool uses_stage = false;          // true iff new_slot came from free_slots
};

struct AsyncState {
    int64_t stage_n = 0;
    std::vector<int32_t> free_slots;       // live unassigned staging slots ready for immediate H2D
    std::vector<int32_t> retiring_slots;   // old victim slots awaiting window completion in place() / settle()
    std::vector<int32_t> dormant_stage;    // staging slots temporarily unmapped by shrink() during lend()
    std::vector<InflightPromo> queued;     // selected by learn_one(), awaiting issue()
    std::vector<InflightPromo> inflight;   // transferring on copy_st[r] until done_ev signals
    std::vector<uint8_t> slot_busy;        // [total_slots] 1 while reserved as old_slot or new_slot
    bool busy = false;
    cudaEvent_t done_ev = nullptr;         // recorded on copy_st[r] strictly for async promotion batches

    void init(int64_t n_stage, int64_t total_slots) {
        stage_n = n_stage;
        free_slots.clear();
        free_slots.reserve((size_t) n_stage);
        for (int64_t s = 0; s < n_stage; ++s) free_slots.push_back((int32_t) s);
        retiring_slots.clear();
        dormant_stage.clear();
        queued.clear();
        inflight.clear();
        slot_busy.assign((size_t) total_slots, 0);
        busy = false;
    }

    bool uses_async() const { return !free_slots.empty() || !retiring_slots.empty() || !queued.empty() || busy; }

    void recycle_retired() {
        if (retiring_slots.empty()) return;
        free_slots.insert(free_slots.end(), retiring_slots.begin(), retiring_slots.end());
        retiring_slots.clear();
    }

    template <class LiveFn>
    void park_unmapped(LiveFn&& is_live) {
        std::vector<int32_t> keep;
        keep.reserve(free_slots.size());
        for (const int32_t s : free_slots) {
            if (is_live(s)) keep.push_back(s);
            else dormant_stage.push_back(s);
        }
        free_slots.swap(keep);
    }

    template <class LiveFn>
    void restore_live(LiveFn&& is_live) {
        std::vector<int32_t> still_dormant;
        still_dormant.reserve(dormant_stage.size());
        for (const int32_t s : dormant_stage) {
            if (is_live(s)) free_slots.push_back(s);
            else still_dormant.push_back(s);
        }
        dormant_stage.swap(still_dormant);
    }
};

// Enqueues one deferred-publication promotion (no host-side ownership mutation until commit_batch()).
inline void queue_promo(AsyncState& a, int l, int e, int n_expert, bool empty, int32_t vs, int victim,
                        bool homes_mode, uint64_t bytes, const uint8_t* src_host, int32_t src_rs,
                        int32_t dst_rs, uint8_t* dst_spare, std::vector<uint8_t>& swap_used_r,
                        std::vector<uint8_t>& promo_busy) {
    InflightPromo p;
    p.layer = l;
    p.incoming = e;
    p.bytes = bytes;
    p.src_host = src_host;
    p.src_rs = src_rs;
    if (!empty) {
        p.victim = victim;
        p.old_slot = vs;
        p.new_slot = a.free_slots.back();
        a.free_slots.pop_back();
        p.uses_stage = true;
        if (homes_mode) {
            p.dst_rs = dst_rs;
            p.dst_spare = dst_spare;
            swap_used_r[(size_t) l] = 1;
        }
        a.slot_busy[(size_t) p.old_slot] = 1;
    } else {
        p.new_slot = vs;
    }
    a.slot_busy[(size_t) p.new_slot] = 1;
    promo_busy[(size_t) l * n_expert + e] = 1;
    a.queued.push_back(p);
}

// Issues all queued async promotions on copy_st with no event wait on compute streams:
// new_slot is unused staging/empty VRAM, and old_slot is read-only immutable weights.
template <class SlotPtrFn>
inline bool issue_batch(AsyncState& a, bool homes_mode, cudaStream_t copy_st, SlotPtrFn&& slot_ptr, std::string& err) {
    if (a.queued.empty() || a.busy) return true;
    cudaError_t ce = cudaSuccess;
    for (const InflightPromo& p : a.queued) {
        if (ce == cudaSuccess && homes_mode && p.victim >= 0 && p.dst_spare)
            ce = cudaMemcpyAsync(p.dst_spare, slot_ptr(p.old_slot), p.bytes, cudaMemcpyDeviceToHost, copy_st);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(slot_ptr(p.new_slot), p.src_host, p.bytes, cudaMemcpyHostToDevice, copy_st);
        if (ce != cudaSuccess) {
            err = std::string("async promotion copy: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    if (const cudaError_t ev_e = cudaEventRecord(a.done_ev, copy_st); ev_e != cudaSuccess) {
        err = std::string("async promotion event: ") + cudaGetErrorString(ev_e);
        return false;
    }
    a.inflight.swap(a.queued);
    a.queued.clear();
    a.busy = true;
    return true;
}

// Publishes a completed async promotion batch into host ownership/RAM tables and defers old_slot reuse via retiring_slots.
template <class LiveFn, class EvictFn, class AssignFn, class FailFn>
inline void commit_batch(int r, int dev_r, int n_expert, bool homes_mode, AsyncState& a,
                         std::vector<uint8_t>& promo_busy, std::vector<std::vector<int32_t>>& lslots_r,
                         std::vector<int32_t>& slot_layer_r, std::vector<int32_t>& slot_exp_r,
                         std::vector<int32_t>& ram_idx, std::vector<int32_t>& spare_r,
                         std::vector<uint8_t>& swap_used_r, LiveFn&& is_live, EvictFn&& evict_fn,
                         AssignFn&& assign_fn, FailFn&& fail_fn) {
    for (const InflightPromo& p : a.inflight) {
        const size_t idx_in = (size_t) p.layer * n_expert + p.incoming;
        promo_busy[idx_in] = 0;
        if (p.new_slot >= 0 && (size_t) p.new_slot < a.slot_busy.size()) a.slot_busy[(size_t) p.new_slot] = 0;
        if (p.old_slot >= 0 && (size_t) p.old_slot < a.slot_busy.size()) a.slot_busy[(size_t) p.old_slot] = 0;
        if (!is_live(p.new_slot)) {
            fail_fn("async promotion target slot is not live on GPU " + std::to_string(dev_r));
            if (p.uses_stage) a.dormant_stage.push_back(p.new_slot);
            continue;
        }
        if (p.victim >= 0) {
            auto& ls = lslots_r[(size_t) p.layer];
            if (auto it = std::find(ls.begin(), ls.end(), p.old_slot); it != ls.end()) *it = p.new_slot;
            else fail_fn("async promotion missing victim slot on GPU " + std::to_string(dev_r));
            slot_layer_r[(size_t) p.old_slot] = -1;
            slot_exp_r[(size_t) p.old_slot] = -1;
            slot_layer_r[(size_t) p.new_slot] = p.layer;
            evict_fn(p.layer, p.victim);
            if (homes_mode) {
                ram_idx[(size_t) p.layer * n_expert + p.victim] = p.dst_rs;
                spare_r[(size_t) p.layer] = p.src_rs;
            }
            a.retiring_slots.push_back(p.old_slot);
        }
        if (homes_mode) ram_idx[idx_in] = -1;
        assign_fn(p.layer, p.incoming, p.new_slot);
    }
    a.inflight.clear();
    a.busy = false;
    (void) r;
    if (homes_mode) std::fill(swap_used_r.begin(), swap_used_r.end(), (uint8_t) 0);
}

// Plans balanced main-layer compaction for cache[r] below `keep_main` across all `n_moe` layers. Because async
// staging swaps can redistribute low/high physical slot indices across layers, pooling vacant slots `< keep_main`
// prevents any single layer from losing more slots than others (keeping prefill `most_cold` flat across prompts).
template <class LiveFn, class BlobBytesFn>
inline void plan_main_compact(int n_moe, int n_expert, int64_t keep_main,
                              const std::vector<std::vector<int32_t>>& lslots_r, const std::vector<int32_t>& slot_exp_r,
                              const std::vector<int32_t>& slot_of, const std::vector<uint16_t>& looks,
                              const std::vector<uint64_t>& stamp, LiveFn&& is_live, BlobBytesFn&& blob_bytes,
                              std::vector<std::pair<int32_t, int32_t>>& moves,
                              std::vector<tp_ex_homes::EvictSrc>& ev_out) {
    if (n_moe <= 0 || keep_main < 0) return;
    std::vector<std::vector<int32_t>> low_s((size_t) n_moe);
    std::vector<std::vector<int>> res((size_t) n_moe);
    size_t avail_low = 0, total_ls = 0;
    for (int l = 0; l < n_moe; ++l) {
        total_ls += lslots_r[(size_t) l].size();
        for (const int32_t s : lslots_r[(size_t) l]) {
            if (s < keep_main) low_s[(size_t) l].push_back(s);
            if (is_live(s) && slot_exp_r[(size_t) s] >= 0) res[(size_t) l].push_back(slot_exp_r[(size_t) s]);
        }
        avail_low += low_s[(size_t) l].size();
        std::stable_sort(res[(size_t) l].begin(), res[(size_t) l].end(), [&](int a, int b) {
            const size_t ia = (size_t) l * n_expert + a, ib = (size_t) l * n_expert + b;
            return looks[ia] != looks[ib] ? looks[ia] > looks[ib] : stamp[ia] > stamp[ib];
        });
    }
    // Water-fill evenly from depth 0 upward (matching open_caches()'s depth-first interleaving) so trimming the tail
    // preserves the lightest layers' full slot count and minimizes max_l cold experts/layer during prefill.
    std::vector<size_t> target((size_t) n_moe, 0);
    size_t sum_t = 0;
    for (size_t d = 0; sum_t < avail_low && sum_t < total_ls; ++d) {
        for (int l = 0; l < n_moe && sum_t < avail_low; ++l) {
            if (d < lslots_r[(size_t) l].size()) { ++target[(size_t) l]; ++sum_t; }
        }
    }
    std::vector<uint8_t> kept_flag((size_t) n_moe * n_expert, 0);
    std::vector<size_t> n_keep((size_t) n_moe, 0);
    for (int l = 0; l < n_moe; ++l) {
        n_keep[(size_t) l] = std::min(res[(size_t) l].size(), target[(size_t) l]);
        const size_t base = (size_t) l * n_expert;
        for (size_t i = 0; i < n_keep[(size_t) l]; ++i) kept_flag[base + res[(size_t) l][i]] = 1;
        for (size_t i = n_keep[(size_t) l]; i < res[(size_t) l].size(); ++i) {
            const int e = res[(size_t) l][i];
            ev_out.push_back(tp_ex_homes::EvictSrc{slot_of[base + e], l, e, blob_bytes(l)});
        }
    }
    std::vector<int32_t> free_s;
    free_s.reserve(avail_low);
    for (int l = 0; l < n_moe; ++l) {
        const size_t base = (size_t) l * n_expert;
        for (const int32_t s : low_s[(size_t) l]) {
            const int32_t x = slot_exp_r[(size_t) s];
            if (x < 0 || !kept_flag[base + x]) free_s.push_back(s);
        }
    }
    size_t fi = 0;
    for (int l = 0; l < n_moe; ++l) {
        const size_t base = (size_t) l * n_expert;
        for (size_t i = 0; i < n_keep[(size_t) l]; ++i) {
            const int32_t from = slot_of[base + res[(size_t) l][i]];
            if (from < keep_main) continue;
            moves.emplace_back(from, free_s[fi++]);
        }
    }
}

}  // namespace basalt::models::mistral5::tp_ex_async
