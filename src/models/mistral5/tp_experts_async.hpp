// src/models/mistral5/tp_experts_async.hpp - Pipelined deferred-publication async promotion state for TpExpertStore.
#pragma once

#include "models/mistral5/tp_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5::tp_ex_async {

constexpr int kAsyncMaxBatches = 16;  // concurrent in-flight sub-batches tracked in FIFO ring per card (matches kAsyncStageSlots)
constexpr size_t kAsyncChunkItems = 4; // progressive sub-batch granularity so early copies publish without waiting for tail

struct InflightPromo {
    int layer = 0;
    int incoming = 0;
    int victim = -1;                  // -1 when filling an empty slot in lslots[r][layer]
    int32_t old_slot = -1;            // live victim slot kept valid during DMA; retired after commit + place()
    int32_t new_slot = -1;            // unused staging slot (or empty slot when victim < 0)
    const uint8_t* src_host = nullptr;
    uint64_t bytes = 0;
    bool uses_stage = false;          // true iff new_slot came from free_slots
};

struct InflightBatch {
    std::vector<InflightPromo> items;
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t done_ev = nullptr;
    bool start_armed = false;
};

struct AsyncState {
    int64_t stage_n = 0;
    std::vector<int32_t> free_slots;       // live unassigned staging slots ready for immediate H2D
    std::vector<int32_t> retiring_slots;   // old victim slots awaiting window completion in place() / settle()
    std::vector<int32_t> dormant_stage;    // staging slots temporarily unmapped by shrink() during lend()
    std::vector<InflightPromo> queued;     // selected by learn_one(), awaiting issue()
    InflightBatch batches[kAsyncMaxBatches];
    int ring_head = 0;
    int ring_count = 0;
    std::vector<uint8_t> slot_busy;        // [total_slots] 1 while reserved as old_slot or new_slot
    double dma_ms_per_item = 0.0;          // EMA of copy_st elapsed ms per promotion item

    void init(int64_t n_stage, int64_t total_slots) {
        stage_n = n_stage;
        free_slots.clear();
        free_slots.reserve((size_t) n_stage);
        for (int64_t s = 0; s < n_stage; ++s) free_slots.push_back((int32_t) s);
        retiring_slots.clear();
        dormant_stage.clear();
        queued.clear();
        for (InflightBatch& b : batches) { b.items.clear(); b.start_armed = false; }
        ring_head = 0;
        ring_count = 0;
        slot_busy.assign((size_t) total_slots, 0);
        dma_ms_per_item = 0.0;
    }

    bool busy() const { return ring_count > 0; }
    bool ring_full() const { return ring_count >= kAsyncMaxBatches; }
    InflightBatch& front() { return batches[ring_head]; }
    const InflightBatch& front() const { return batches[ring_head]; }
    bool can_queue(bool empty) const { return !ring_full() && (empty || !free_slots.empty()); }

    size_t inflight_items() const {
        size_t n = 0;
        for (int i = 0; i < ring_count; ++i) n += batches[(ring_head + i) % kAsyncMaxBatches].items.size();
        return n;
    }
    size_t total_pending() const { return inflight_items() + queued.size(); }

    void pop_front() {
        if (ring_count <= 0) return;
        InflightBatch& b = batches[ring_head];
        b.items.clear();
        b.start_armed = false;
        ring_head = (ring_head + 1) % kAsyncMaxBatches;
        --ring_count;
    }

    void record_batch_ms(InflightBatch& b) {
        if (!b.start_armed || !b.start_ev || !b.done_ev) return;
        b.start_armed = false;
        float ems = 0.0f;
        if (cudaEventElapsedTime(&ems, b.start_ev, b.done_ev) == cudaSuccess)
            dma_ms_per_item = tp_ema_dma_ms(dma_ms_per_item, (double) ems, b.items.size());
        else (void) cudaGetLastError();
    }

    bool init_events(std::string& err) {
        for (InflightBatch& b : batches) {
            if (cudaEventCreateWithFlags(&b.done_ev, cudaEventDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&b.start_ev, cudaEventDefault) != cudaSuccess) {
                err = std::string("mistral5 tensor-mode experts: promo event: ") + cudaGetErrorString(cudaGetLastError());
                destroy_events();
                return false;
            }
        }
        return true;
    }

    // Caller must synchronize copy_st before destroying these events.
    void destroy_events() {
        for (InflightBatch& b : batches) {
            if (b.start_ev) (void) cudaEventDestroy(b.start_ev);
            if (b.done_ev) (void) cudaEventDestroy(b.done_ev);
            b.start_ev = b.done_ev = nullptr;
            b.start_armed = false;
        }
    }

    bool uses_async() const { return !free_slots.empty() || !retiring_slots.empty() || !queued.empty() || busy(); }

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

// Enqueues one deferred-publication promotion (no host-side ownership mutation until commit_front()).
inline void queue_promo(AsyncState& a, int l, int e, int n_expert, bool empty, int32_t vs, int victim,
                        uint64_t bytes, const uint8_t* src_host, std::vector<uint8_t>& promo_busy) {
    InflightPromo p;
    p.layer = l;
    p.incoming = e;
    p.bytes = bytes;
    p.src_host = src_host;
    if (!empty) {
        p.victim = victim;
        p.old_slot = vs;
        p.new_slot = a.free_slots.back();
        a.free_slots.pop_back();
        p.uses_stage = true;
        a.slot_busy[(size_t) p.old_slot] = 1;
    } else {
        p.new_slot = vs;
    }
    a.slot_busy[(size_t) p.new_slot] = 1;
    promo_busy[(size_t) l * n_expert + e] = 1;
    a.queued.push_back(p);
}

// Issues queued async promotions on copy_st in progressive sub-batches with no event wait on compute streams:
// new_slot is unused staging/empty VRAM, and old_slot remains immutable live weights until commit + place().
template <class SlotPtrFn>
inline bool issue_batch(AsyncState& a, cudaStream_t copy_st, SlotPtrFn&& slot_ptr, std::string& err) {
    if (a.queued.empty() || a.ring_full()) return true;
    const int avail = kAsyncMaxBatches - a.ring_count;
    const size_t total = a.queued.size();
    size_t off = 0;
    for (int bi = 0; bi < avail && off < total; ++bi) {
        const size_t take = (bi + 1 == avail) ? (total - off) : std::min<size_t>(kAsyncChunkItems, total - off);
        InflightBatch& b = a.batches[(a.ring_head + a.ring_count) % kAsyncMaxBatches];
        b.items.assign(a.queued.begin() + (ptrdiff_t) off, a.queued.begin() + (ptrdiff_t) (off + take));
        b.start_armed = b.start_ev && (cudaEventRecord(b.start_ev, copy_st) == cudaSuccess);
        if (b.start_ev && !b.start_armed) (void) cudaGetLastError();
        for (const InflightPromo& p : b.items) {
            const cudaError_t ce = cudaMemcpyAsync(slot_ptr(p.new_slot), p.src_host, p.bytes, cudaMemcpyHostToDevice, copy_st);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                b.items.clear();
                b.start_armed = false;
                err = std::string("async promotion copy: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (const cudaError_t ev_e = cudaEventRecord(b.done_ev, copy_st); ev_e != cudaSuccess) {
            (void) cudaGetLastError();
            b.items.clear();
            b.start_armed = false;
            err = std::string("async promotion event: ") + cudaGetErrorString(ev_e);
            return false;
        }
        ++a.ring_count;
        off += take;
    }
    a.queued.clear();
    return true;
}

// Publishes the oldest completed async promotion sub-batch into host ownership tables and defers old_slot reuse.
template <class LiveFn, class EvictFn, class AssignFn, class FailFn>
inline bool commit_front(int dev_r, int n_expert, AsyncState& a, std::vector<uint8_t>& promo_busy,
                         std::vector<std::vector<int32_t>>& lslots_r, std::vector<int32_t>& slot_layer_r,
                         std::vector<int32_t>& slot_exp_r, LiveFn&& is_live, EvictFn&& evict_fn,
                         AssignFn&& assign_fn, FailFn&& fail_fn) {
    if (!a.busy()) return true;
    const InflightBatch& b = a.front();
    for (const InflightPromo& p : b.items) {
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
            const auto it = std::find(ls.begin(), ls.end(), p.old_slot);
            if (it == ls.end() || slot_exp_r[(size_t) p.old_slot] != p.victim ||
                slot_layer_r[(size_t) p.old_slot] != p.layer) {
                fail_fn("async promotion missing or changed victim on GPU " + std::to_string(dev_r));
                return false;
            }
            *it = p.new_slot;
            slot_layer_r[(size_t) p.old_slot] = -1;
            slot_exp_r[(size_t) p.old_slot] = -1;
            slot_layer_r[(size_t) p.new_slot] = p.layer;
            evict_fn(p.layer, p.victim);
            a.retiring_slots.push_back(p.old_slot);
        }
        assign_fn(p.layer, p.incoming, p.new_slot);
    }
    a.pop_front();
    return true;
}

// Plans balanced main-layer compaction for cache[r] below `keep_main` across all `n_moe` layers. Because async
// staging swaps can redistribute low/high physical slot indices across layers, pooling vacant slots `< keep_main`
// prevents any single layer from losing more slots than others during prefill lend().
template <class LiveFn>
inline void plan_main_compact(int n_moe, int n_expert, int64_t keep_main,
                              const std::vector<std::vector<int32_t>>& lslots_r, const std::vector<int32_t>& slot_exp_r,
                              const std::vector<int32_t>& slot_of, const std::vector<uint16_t>& looks,
                              const std::vector<uint64_t>& stamp, LiveFn&& is_live,
                              std::vector<std::pair<int32_t, int32_t>>& moves,
                              std::vector<std::pair<int, int>>& ev_out) {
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
    // Water-fill evenly from depth 0 upward (matching size_caches()'s depth-first interleaving) so trimming the tail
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
        for (size_t i = n_keep[(size_t) l]; i < res[(size_t) l].size(); ++i)
            ev_out.emplace_back(l, res[(size_t) l][i]);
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

template <class AssignFn>
inline void apply_main_moves(const std::vector<std::pair<int32_t, int32_t>>& moves,
                             std::vector<std::vector<int32_t>>& lslots_r, std::vector<int32_t>& slot_layer_r,
                             std::vector<int32_t>& slot_exp_r, AssignFn&& assign_fn) {
    for (const auto& [from, to] : moves) {
        const int l_from = slot_layer_r[(size_t) from];
        const int l_to = slot_layer_r[(size_t) to];
        const int e = slot_exp_r[(size_t) from];
        slot_exp_r[(size_t) from] = -1;
        if (l_to != l_from) {
            auto& lf = lslots_r[(size_t) l_from];
            auto& lt = lslots_r[(size_t) l_to];
            const auto it_f = std::find(lf.begin(), lf.end(), from);
            const auto it_t = std::find(lt.begin(), lt.end(), to);
            if (it_f != lf.end() && it_t != lt.end()) std::iter_swap(it_f, it_t);
            slot_layer_r[(size_t) to] = l_from;
            slot_layer_r[(size_t) from] = l_to;
        }
        assign_fn(l_from, e, to);
    }
}

template <class LiveFn, class EvictFn, class AssignFn>
inline void plan_mtp_compact(int l, int n_expert, int64_t keep_lim, const std::vector<int32_t>& ls,
                             std::vector<int32_t>& slot_exp_r, const std::vector<int32_t>& slot_of,
                             const std::vector<uint16_t>& looks, const std::vector<uint64_t>& stamp,
                             LiveFn&& is_live, EvictFn&& evict_fn, AssignFn&& assign_fn,
                             std::vector<std::pair<int32_t, int32_t>>& moves) {
    std::vector<int32_t> keep_s, free_s;
    std::vector<int> res;
    for (const int32_t s : ls) {
        if (s < keep_lim) keep_s.push_back(s);
        if (is_live(s) && slot_exp_r[(size_t) s] >= 0) res.push_back(slot_exp_r[(size_t) s]);
    }
    std::stable_sort(res.begin(), res.end(), [&](int a, int b) {
        const size_t ia = (size_t) l * n_expert + a, ib = (size_t) l * n_expert + b;
        return looks[ia] != looks[ib] ? looks[ia] > looks[ib] : stamp[ia] > stamp[ib];
    });
    const size_t n_keep = std::min(res.size(), keep_s.size());
    for (size_t i = n_keep; i < res.size(); ++i) evict_fn(l, res[i]);
    for (const int32_t s : keep_s)
        if (slot_exp_r[(size_t) s] < 0) free_s.push_back(s);
    size_t fi = 0;
    for (size_t i = 0; i < n_keep; ++i) {
        const int32_t from = slot_of[(size_t) l * n_expert + res[i]];
        if (from < keep_lim) continue;
        moves.emplace_back(from, free_s[fi]);
        slot_exp_r[(size_t) from] = -1;
        assign_fn(l, res[i], free_s[fi++]);
    }
}

}  // namespace basalt::models::mistral5::tp_ex_async
