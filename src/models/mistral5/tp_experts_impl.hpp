// src/models/mistral5/tp_experts_impl.hpp - Internal TpExpertStore::Impl definition (included only by tp_experts.cpp).
#pragma once
// One authoritative placement owner[l*NE+e] in {0(R0), 1(R1), 2(CPU)} generates all tables (moe_plan, ring, masks,
// doorbell snapshot). Dev1 CUDA calls run on TpWorker; dev0's on caller.
#include "models/mistral5/tp_experts.hpp"

#include "models/mistral5/tp_experts_async.hpp"
#include "models/mistral5/tp_experts_sparse.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace tp_ex_detail {
// Admission constants (kAdmitUses, kVictimHalfLife, kAdmitMargin, kClaimsPerRow) are shared with ExpertTier in pack.hpp.
constexpr int kPromoteCap = 1024;   // a window's promotion claims at most
constexpr int64_t kSegBytes = 128ll << 20;   // the caches' segments: what a prompt borrows at a time
constexpr uint8_t kCpu = 2;
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};

struct Copy { int32_t slot; int layer; const uint8_t* blob; uint64_t bytes; };   // a promotion's H2D copy

inline bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    if (err.empty()) err = std::string("mistral5 tensor-mode experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}
inline bool refuse(std::string& err, const std::string& why) { err = "mistral5 tensor-mode experts: " + why; return false; }
inline cudaError_t record(cudaEvent_t ev, cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cs);
    return cudaEventRecordWithFlags(ev, st, cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
}
// Asymmetric 9/16 hotness skew toward GPU 1: GPU 0 also serves the CPU doorbell, the logits gather, sampling and the
// host sync.
inline int snake(int rr) {
    static constexpr uint16_t kMask = 0x55ADu;   // 9 bits set -> GPU 1 at {0,2,3,5,7,8,10,12,14}, GPU 0 at {1,4,6,9,11,13,15}
    return (kMask >> (rr & 15)) & 1;
}
}  // namespace tp_ex_detail

using namespace tp_ex_detail;

struct TpExpertStore::Impl {
    Config cfg;
    int NL = 0, NM = 0, NE = 0, k = 0, width = 0, rows_cap = 0, pairs = 0;
    bool mtp = false;
    bool all_main_on_card = false;
    int dev[2] = {0, 1};
    std::vector<int32_t> rank;          // [l * NE + r] -> the expert of hotness rank r (empty: natural order)
    std::vector<cpu::NativeFmt> fmt;    // [l]
    // the RAM tier: every expert, one span a layer
    std::vector<core::RamAllocation> ram;
    std::vector<core::RamPin> pins;
    std::vector<uint8_t> pinned;        // [l] the span is page-locked (async copies from it)
    uint64_t ram_total = 0;
    // the cards' caches: main MoE layers in cache[r] (0..main_slots-1) and MTP layer in mtp_cache[r] (main_slots..total-1)
    core::ExpertCache cache[2], mtp_cache[2];
    int64_t total_slots[2] = {0, 0}, main_slots[2] = {0, 0}, mtp_slots[2] = {0, 0};
    std::vector<std::vector<int32_t>> lslots[2];
    std::vector<int32_t> slot_layer[2], slot_exp[2];
    // the placement and the policy's counts
    std::vector<uint8_t> owner, on_gpu;   // on_gpu: the tables' snapshot (the doorbell's view), written by place() only
    std::vector<int32_t> slot;
    std::vector<uint16_t> looks, uses;
    std::vector<uint64_t> stamp;
    uint64_t tick = 0, token = 0, floor_bytes = 0, gen = 0, dirty_mask = ~0ull;
    bool shrunk[2] = {false, false}, inflight[2] = {false, false}, wait_copy[2] = {false, false}, wait_table[2] = {false, false};
    std::vector<std::pair<int, int>> evicted[2];   // (layer, expert) a lend took off each card
    std::vector<Copy> pending[2];
    tp_ex_async::AsyncState async[2];
    std::vector<uint8_t> promo_busy;    // [NL * NE] 1 while (l, e) is in async[0/1].queued or in-flight batches
    std::vector<std::vector<int>> layer_cand;
    std::vector<int> learn_uniq;
    int promo_cursor = 0;
    // device tables (each rank's on its card; the ring table on dev0) and their pinned staging
    unsigned long long *d_tab[2] = {}, *h_tab[2] = {}, *d_ring = nullptr, *h_ring = nullptr;
    uint8_t *d_mask[2] = {}, *h_mask[2] = {};
    cudaEvent_t up_ev[2] = {};          // the last upload has read the staging
    cudaEvent_t copy_done_ev[2] = {};   // recorded on copy_st[r] after sync promotion H2D copies
    cudaEvent_t table_done_ev[2] = {};  // recorded on table_st[r] after async background table uploads
    cudaEvent_t win_ev = nullptr;       // end of the last window on dev0 (doorbell rings done before mutating on_gpu)
    bool win_armed = false, win_armed_r1 = false;
    // the windows' choices: device [NL][pairs] on dev0, two pinned host buffers (one being written, one to learn)
    int32_t* d_log = nullptr;
    int32_t* h_log[2] = {};
    int log_rows[2] = {0, 0}, log_last = -1;
    bool log_closed[2] = {false, false};
    uint64_t log_seq[2] = {0, 0}, log_next = 0;
    std::vector<uint8_t> kept[2], log_on[2];   // log_on: the snapshot the logged window ran with (its hits and misses)
    cudaEvent_t log_ev[2] = {};
    std::vector<cudaEvent_t> done_ev[2];
    cudaStream_t copy_st[2] = {}, table_st[2] = {};
    // the doorbell (rank 0): mapped bell, inputs [rows_cap][width], choices [pairs], the host's rows [pairs][width]
    MoeBell *bell = nullptr, *bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float *x_m = nullptr, *x_dev = nullptr, *out_m = nullptr, *out_dev = nullptr;
    int32_t *ids_m = nullptr, *ids_dev = nullptr;
    uint8_t* acts = nullptr;
    size_t act_stride = 0;
    std::vector<uint8_t> quant;
    std::vector<int32_t> ids_snap;
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    bool sparse_down_on = false;
    size_t down_off = 0, down_bytes = 0;
    std::unique_ptr<cpu::ExpertPool> pool;
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;
    std::atomic<int64_t> hits{0}, lookups{0}, offloaded{0};

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            { std::lock_guard<std::mutex> lk(nap_mu); nap_cv.notify_all(); }
            server.join();
        }
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(dev[r]);
            if (copy_st[r]) cudaStreamSynchronize(copy_st[r]);
            if (table_st[r]) cudaStreamSynchronize(table_st[r]);
            async[r].destroy_events();
            for (cudaEvent_t e : done_ev[r]) if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : {up_ev[r], copy_done_ev[r], table_done_ev[r], log_ev[r], r == 0 ? win_ev : nullptr})
                if (e) cudaEventDestroy(e);
            if (copy_st[r]) cudaStreamDestroy(copy_st[r]);
            if (table_st[r]) cudaStreamDestroy(table_st[r]);
            for (void* d : {(void*) d_tab[r], (void*) d_mask[r],
                            r == 0 ? (void*) d_ring : nullptr, r == 0 ? (void*) d_log : nullptr,
                            r == 0 ? (void*) seq : nullptr})
                if (d) cudaFree(d);
            cache[r].close();
            mtp_cache[r].close();
        }
        for (void* h : {(void*) h_tab[0], (void*) h_tab[1], (void*) h_ring, (void*) h_mask[0], (void*) h_mask[1],
                        (void*) h_log[0], (void*) h_log[1], (void*) bell, (void*) x_m, (void*) ids_m, (void*) out_m})
            if (h) cudaFreeHost(h);
        if (acts) platform::free_aligned(acts);
        if (pins.size() == ram.size())
            for (size_t l = 0; l < ram.size(); ++l) core::unpin_ram(ram[l].data(), pins[l]);
    }

    size_t tab_n() const { return (size_t) NL * NE; }
    int ranked(int l, int r) const { return rank.empty() ? r : rank[(size_t) l * NE + r]; }
    uint64_t blob_bytes(int l) const { return cfg.layers[(size_t) l].blob_bytes; }
    const uint8_t* host_blob(int l, int e) const { return ram[(size_t) l].data() + (size_t) e * blob_bytes(l); }
    bool is_mtp_slot(int r, int32_t s) const { return mtp && s >= main_slots[r]; }
    bool live(int r, int32_t s) const {
        if (s < 0) return false;
        if (is_mtp_slot(r, s)) return mtp_cache[r].valid() && (s - main_slots[r]) < mtp_cache[r].slots();
        return cache[r].valid() && s < cache[r].slots();
    }
    uint8_t* slot_ptr(int r, int32_t s) {
        return is_mtp_slot(r, s) ? mtp_cache[r].device_slot(s - main_slots[r]) : cache[r].device_slot(s);
    }
    const uint8_t* slot_ptr(int r, int32_t s) const {
        return is_mtp_slot(r, s) ? mtp_cache[r].device_slot(s - main_slots[r]) : cache[r].device_slot(s);
    }

    template <class F>
    void on_rank(int r, TpWorker& worker, F&& f) {
        if (r == 0) { const core::OnDevice on(dev[0]); f(); }
        else worker.run(std::function<void()>(f));
    }

    void fail(const std::string& why) {
        { std::lock_guard<std::mutex> lk(err_mu); if (error.empty()) error = why; }
        basalt::log::error("basalt mistral5", "tensor-mode experts: %s", why.c_str());
        if (bell) std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }
    uint64_t all_layers_mask() const { return NL < 64 ? ((1ull << NL) - 1ull) : ~0ull; }
    void assign(int l, int e, int r, int32_t s) { const size_t idx = (size_t) l * NE + e; owner[idx] = (uint8_t) r; slot[idx] = s; slot_exp[r][(size_t) s] = e; dirty_mask |= (1ull << l); ++gen; }
    void evict(int l, int e) { const size_t idx = (size_t) l * NE + e; if (owner[idx] == kCpu) return; slot_exp[owner[idx]][(size_t) slot[idx]] = -1; owner[idx] = kCpu; slot[idx] = -1; uses[idx] = 0; dirty_mask |= (1ull << l); ++gen; }

    // A failed wait is not permission to reuse a slot or rewrite an upload source.
    bool retire(TpWorker& worker, bool placing) {
        cudaError_t status[2] = {cudaSuccess, cudaSuccess};
        auto wait = [&](int r, bool& armed, cudaEvent_t end) {
            if (armed && ((placing && r == 0) || !async[r].retiring_slots.empty())) {
                status[r] = end ? cudaEventSynchronize(end) : cudaErrorInvalidResourceHandle;
                if (status[r] != cudaSuccess) return;
                armed = false;
            }
            if (placing && up_ev[r]) status[r] = cudaEventSynchronize(up_ev[r]);
        };
        worker.run_pair(
            [&] { const core::OnDevice on(dev[0]); wait(0, win_armed, win_ev); },
            [&] { wait(1, win_armed_r1, done_ev[1].empty() ? nullptr : done_ev[1].back()); });
        for (int r = 0; r < 2; ++r) {
            if (status[r] == cudaSuccess) continue;
            fail("GPU " + std::to_string(dev[r]) + " expert slot wait: " + cudaGetErrorString(status[r]));
            return false;
        }
        for (int r = 0; r < 2; ++r) async[r].recycle_retired();
        return true;
    }

    // Incremental per-layer table rebuild (only layers in `mask`).
    bool place(TpWorker& worker, uint64_t mask, std::string& err) {
        if (!retire(worker, true)) {
            std::lock_guard<std::mutex> lk(err_mu);
            err = error;
            return false;
        }
        const size_t mtp_base = mtp ? (size_t) NM * NE : tab_n();
        int mtp_off = 0;
        for (int l = 0; l < NL; ++l) {
            if (((mask >> l) & 1ull) == 0) continue;
            const size_t base = (size_t) l * NE;
            for (int e = 0; e < NE; ++e) {
                const size_t idx = base + e;
                int o = owner[idx];
                if (o != kCpu && !live(o, slot[idx])) evict(l, e), o = kCpu;
                for (int r = 0; r < 2; ++r) h_tab[r][idx] = o == r ? (unsigned long long) slot_ptr(r, slot[idx]) : 0ull;
                h_ring[idx] = o != kCpu ? 1ull : 0ull;
                // draft_chain_tp2 never rings CPU for MTP experts, so Rank 0 claims only GPU 0 residents on MTP layer.
                h_mask[0][idx] = idx >= mtp_base ? (o == 0 ? 1 : 0) : (o != 1 ? 1 : 0);
                h_mask[1][idx] = o == 1 ? 1 : 0;
                on_gpu[idx] = o != kCpu ? 1 : 0;
                if (idx >= mtp_base && o == kCpu) ++mtp_off;
            }
        }
        if (mtp_off > 0 && !shrunk[0] && !shrunk[1])
            basalt::log::warn("basalt mistral5", "tensor-mode experts: %d/%d MTP experts off-card (skipped during drafting)", mtp_off, NE);
        return true;
    }

    bool upload(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err, uint64_t mask, bool bg_copy = false) {
        const int lim = bg_copy ? NM : NL;
        const size_t full_n = (size_t) lim * NE;
        const uint64_t all = bg_copy ? (NM < 64 ? ((1ull << NM) - 1ull) : ~0ull) : all_layers_mask();
        const bool full = (mask & all) == all || std::popcount(mask & all) >= 3;
        bool ok[2] = {true, true};
        std::string e[2];
        const bool use_t[2] = {bg_copy && async[0].uses_async(), bg_copy && async[1].uses_async()};
        auto copy_rank = [&](int r, cudaStream_t st) {
            if (!bg_copy && wait_copy[r] && copy_done_ev[r])
                ok[r] = cuda_ok(cudaStreamWaitEvent(st, copy_done_ev[r], 0), "copy wait", e[r]);
            else if (bg_copy && !done_ev[r].empty() && done_ev[r].back())
                ok[r] = cuda_ok(cudaStreamWaitEvent(st, done_ev[r].back(), 0), "bg layer wait", e[r]);
            if (!ok[r]) return;
            if (full) {
                const size_t tb = full_n * sizeof(unsigned long long);
                ok[r] = cuda_ok(cudaMemcpyAsync(d_tab[r], h_tab[r], tb, cudaMemcpyHostToDevice, st), "table", e[r]) &&
                        (r != 0 || cuda_ok(cudaMemcpyAsync(d_ring, h_ring, tb, cudaMemcpyHostToDevice, st), "ring", e[r])) &&
                        cuda_ok(cudaMemcpyAsync(d_mask[r], h_mask[r], full_n, cudaMemcpyHostToDevice, st), "mask", e[r]);
            } else {
                const size_t row_tb = (size_t) NE * sizeof(unsigned long long);
                for (int l = 0; l < lim && ok[r]; ++l) {
                    if (((mask >> l) & 1ull) == 0) continue;
                    const size_t off = (size_t) l * NE;
                    ok[r] = cuda_ok(cudaMemcpyAsync(d_tab[r] + off, h_tab[r] + off, row_tb, cudaMemcpyHostToDevice, st), "table", e[r]) &&
                            (r != 0 || cuda_ok(cudaMemcpyAsync(d_ring + off, h_ring + off, row_tb, cudaMemcpyHostToDevice, st), "ring", e[r])) &&
                            cuda_ok(cudaMemcpyAsync(d_mask[r] + off, h_mask[r] + off, (size_t) NE, cudaMemcpyHostToDevice, st), "mask", e[r]);
                }
            }
            if (ok[r]) ok[r] = cuda_ok(cudaEventRecord(up_ev[r], st), "upload event", e[r]);
            if (ok[r] && bg_copy)
                ok[r] = cuda_ok(cudaEventRecord(use_t[r] ? table_done_ev[r] : copy_done_ev[r], st), "bg upload done", e[r]);
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); copy_rank(0, bg_copy ? (use_t[0] ? table_st[0] : copy_st[0]) : st0); },
                        [&] { copy_rank(1, bg_copy ? (use_t[1] ? table_st[1] : copy_st[1]) : st1); });
        if (ok[0] && ok[1]) {
            dirty_mask &= ~mask;
            if (bg_copy) {
                for (int r = 0; r < 2; ++r)
                    if (use_t[r]) wait_table[r] = true;
                    else inflight[r] = wait_copy[r] = true;
            } else {
                wait_copy[0] = wait_copy[1] = wait_table[0] = wait_table[1] = false;
            }
            return true;
        }
        err = ok[0] ? e[1] : e[0];
        return false;
    }

    bool ready(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err, bool force) {
        const uint64_t mask = force ? all_layers_mask() : (dirty_mask & all_layers_mask());
        if (mask == 0 && !wait_copy[0] && !wait_copy[1] && !wait_table[0] && !wait_table[1]) return true;
        if (mask != 0) return place(worker, mask, err) && upload(st0, st1, worker, err, mask);
        bool ok[2] = {true, true};
        std::string e[2];
        auto wait_r = [&](int r, cudaStream_t st) {
            if (wait_copy[r] && copy_done_ev[r]) ok[r] = cuda_ok(cudaStreamWaitEvent(st, copy_done_ev[r], 0), "copy wait", e[r]);
            if (ok[r] && wait_table[r] && table_done_ev[r]) ok[r] = cuda_ok(cudaStreamWaitEvent(st, table_done_ev[r], 0), "table wait", e[r]);
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); wait_r(0, st0); }, [&] { wait_r(1, st1); });
        if (ok[0] && ok[1]) wait_copy[0] = wait_copy[1] = wait_table[0] = wait_table[1] = false;
        else err = ok[0] ? e[1] : e[0];
        return ok[0] && ok[1];
    }

    bool commit_promo_front(int r) {
        return tp_ex_async::commit_front(
            dev[r], NE, async[r], promo_busy, lslots[r], slot_layer[r], slot_exp[r],
            [&](int32_t s) { return live(r, s); },
            [&](int l, int v) { evict(l, v); },
            [&](int l, int e, int32_t s) { assign(l, e, r, s); },
            [&](const std::string& msg) { fail(msg); });
    }

    void poll_promotions(TpWorker& worker) {
        const bool b0 = async[0].busy(), b1 = async[1].busy();
        if (!b0 && !b1) return;
        int ready_n[2] = {0, 0};
        cudaError_t qerr[2] = {cudaSuccess, cudaSuccess};
        auto probe = [&](int r) {
            auto& a = async[r];
            for (int i = 0; i < a.ring_count; ++i) {
                auto& b = a.batches[(a.ring_head + i) % tp_ex_async::kAsyncMaxBatches];
                const cudaError_t q = cudaEventQuery(b.done_ev);
                if (q == cudaSuccess) {
                    if (!cfg.reproducible) a.record_batch_ms(b);
                    ++ready_n[r];
                } else {
                    if (q != cudaErrorNotReady) { (void) cudaGetLastError(); qerr[r] = q; }
                    break;
                }
            }
        };
        if (b0 && b1) worker.run_pair([&] { const core::OnDevice on(dev[0]); probe(0); }, [&] { probe(1); });
        else if (b0) { const core::OnDevice on(dev[0]); probe(0); }
        else worker.run([&] { probe(1); });
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < ready_n[r]; ++i)
                if (!commit_promo_front(r)) break;
            if (qerr[r] != cudaSuccess)
                fail("GPU " + std::to_string(dev[r]) + " async promotion query: " + cudaGetErrorString(qerr[r]));
        }
    }

    bool settle(TpWorker& worker) {
        // A later successful sync cannot clear a failed promotion query.
        { std::lock_guard<std::mutex> lk(err_mu); if (!error.empty()) return false; }
        bool ok = true;
        for (int r = 0; r < 2; ++r) {
            if (wait_table[r]) {
                cudaError_t te = cudaSuccess;
                on_rank(r, worker, [&] { te = cudaStreamSynchronize(table_st[r]); });
                if (te != cudaSuccess) { fail("GPU " + std::to_string(dev[r]) + " table upload: " + cudaGetErrorString(te)); ok = false; continue; }
                wait_table[r] = false;
            }
            if (!inflight[r] && !async[r].busy()) continue;
            cudaError_t ce = cudaSuccess;
            on_rank(r, worker, [&] { ce = cudaStreamSynchronize(copy_st[r]); });
            if (ce != cudaSuccess) {
                fail("GPU " + std::to_string(dev[r]) + " expert copies: " + cudaGetErrorString(ce));
                ok = false;
                continue;
            }
            inflight[r] = wait_copy[r] = false;
            while (async[r].busy()) if (!commit_promo_front(r)) { ok = false; break; }
        }
        if (!ok) return false;
        { std::lock_guard<std::mutex> lk(err_mu); if (!error.empty()) return false; }
        return (async[0].retiring_slots.empty() && async[1].retiring_slots.empty()) || retire(worker, false);
    }

    void issue(TpWorker& worker) {
        if (pending[0].empty() && pending[1].empty() && async[0].queued.empty() && async[1].queued.empty()) return;
        auto issue_r = [&](int r) {
            if (!async[r].queued.empty()) {
                std::string ae;
                if (!tp_ex_async::issue_batch(async[r], copy_st[r],
                                              [&](int32_t s) { return slot_ptr(r, s); }, ae))
                    fail(ae);
                return;
            }
            if (pending[r].empty()) return;
            int last = -1;
            for (const Copy& c : pending[r]) {
                const int grp = c.layer / 4;
                cudaError_t ce = grp != last ? cudaStreamWaitEvent(copy_st[r], done_ev[r][(size_t) grp], 0) : cudaSuccess;
                last = grp;
                if (ce == cudaSuccess)
                    ce = cudaMemcpyAsync(slot_ptr(r, c.slot), c.blob, c.bytes, cudaMemcpyHostToDevice, copy_st[r]);
                if (ce != cudaSuccess) return fail(std::string("promotion copy: ") + cudaGetErrorString(ce));
            }
            if (const cudaError_t ce = cudaEventRecord(copy_done_ev[r], copy_st[r]); ce != cudaSuccess)
                return fail(std::string("copy done event: ") + cudaGetErrorString(ce));
            inflight[r] = wait_copy[r] = true;
            pending[r].clear();
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); issue_r(0); }, [&] { issue_r(1); });
    }

    // ---- the policy: lookups, recency and promotions ------------------------------------------------------------------

    // The live slot of layer l on card r a promotion takes: an empty one, else the coldest not used this pass.
    // Iterate in reverse (coldest depth first) so ties at looks==0, stamp==0 evict the coldest profile expert first.
    bool victim(int r, int l, uint64_t pass0, int32_t& vs, uint16_t& vl, uint64_t& vt, bool& empty) const {
        bool found = false;
        const auto& ls = lslots[r][(size_t) l];
        const auto& busy_s = async[r].slot_busy;
        for (auto it = ls.rbegin(); it != ls.rend(); ++it) {
            const int32_t s = *it;
            if (!live(r, s) || ((size_t) s < busy_s.size() && busy_s[(size_t) s])) continue;
            const int32_t x = slot_exp[r][(size_t) s];
            if (x < 0) {
                vs = s, vl = 0, vt = 0, empty = true;
                return true;
            }
            const size_t idx = (size_t) l * NE + x;
            if (stamp[idx] >= pass0) continue;
            if (!found || core::policy::yields_before(looks[idx], stamp[idx], vl, vt)) {
                vs = s, vl = looks[idx], vt = stamp[idx], empty = false;
                found = true;
            }
        }
        return found;
    }

    // Expert e of layer l (in RAM, earned its slot) onto the card with the colder victim (LRU-preserving DMA tie-break).
    bool promote(int l, int e, uint64_t pass0, int max_per_card, bool deferred_use_reset) {
        const size_t idx_e = (size_t) l * NE + e;
        if (promo_busy[idx_e]) return false;
        int32_t vs[2];
        uint16_t vl[2];
        uint64_t vt[2];
        bool em[2] = {false, false}, got_v[2] = {false, false}, has[2] = {false, false};
        const bool use_a[2] = {async[0].uses_async(), async[1].uses_async()};
        const bool async_any = use_a[0] || use_a[1];
        size_t q_len[2] = {0, 0};
        for (int r = 0; r < 2; ++r) {
            q_len[r] = use_a[r] ? async[r].total_pending() : pending[r].size();
            const bool sync_room = use_a[r] || (int) q_len[r] < max_per_card;
            got_v[r] = (async_any || sync_room) && victim(r, l, pass0, vs[r], vl[r], vt[r], em[r]);
            has[r] = got_v[r] && (use_a[r] ? async[r].can_queue(em[r]) : sync_room);
        }
        if (!has[0] && !has[1]) return false;
        int r = has[0] ? 0 : 1;
        if (has[0] && has[1]) {
            if (!use_a[0] && !use_a[1]) {
                r = em[0] != em[1] ? (em[0] ? 0 : 1)
                                   : (core::policy::yields_before(vl[0], vt[0], vl[1], vt[1]) ? 0 : 1);
            } else {
                const double ms0 = cfg.reproducible ? 0.0 : async[0].dma_ms_per_item;
                const double ms1 = cfg.reproducible ? 0.0 : async[1].dma_ms_per_item;
                r = tp_pick_promo_rank(em[0], em[1], vl[0], vt[0], q_len[0], ms0, vl[1], vt[1], q_len[1], ms1);
            }
        } else if (async_any) {
            // Wait for the blocked card when it holds a strictly colder victim instead of evicting a hotter resident
            // on the other card or wiping uses[idx_e] on a margin rejection against that hotter victim.
            const int o = 1 - r;
            if (got_v[o] && (em[o] || (!em[r] && core::policy::yields_before(vl[o], vt[o], vl[r], vt[r]))))
                return false;
        }
        if (!em[r] && (int) looks[idx_e] < (int) vl[r] + kAdmitMargin) {
            if (deferred_use_reset) uses[idx_e] = 0;
            return false;
        }
        if (deferred_use_reset) uses[idx_e] = 0;
        if (use_a[r]) {
            tp_ex_async::queue_promo(async[r], l, e, NE, em[r], vs[r], em[r] ? -1 : slot_exp[r][(size_t) vs[r]],
                                     blob_bytes(l), host_blob(l, e), promo_busy);
            return true;
        }
        if (!em[r]) evict(l, slot_exp[r][(size_t) vs[r]]);
        assign(l, e, r, vs[r]);
        pending[r].push_back(Copy{vs[r], l, host_blob(l, e), blob_bytes(l)});
        return true;
    }

    // One closed window's kept rows through the counts: deduplicated per layer (matching ExpertTier::lookup/promote so
    // an expert seen on 2 rows of the same window does not immediately thrash a profile-seeded resident).
    void learn_one(int b) {
        const int rows = log_rows[b];
        int kept_n = 0;
        for (int r = 0; r < rows; ++r) kept_n += kept[b][(size_t) r] != 0;
        if (kept_n == 0) return;
        if (core::policy::crosses(token, (uint64_t) kept_n, (uint64_t) kVictimHalfLife))
            for (uint16_t& u : looks) u >>= 1;
        token += (uint64_t) kept_n;
        const uint64_t pass0 = tick + 1;
        const bool async_on = async[0].uses_async() || async[1].uses_async();
        if (layer_cand.size() != (size_t) NM) layer_cand.resize((size_t) NM);
        for (int l = 0; l < NM; ++l) {
            const int32_t* ids = h_log[b] + (size_t) l * pairs;
            learn_uniq.clear();
            auto& cand = layer_cand[(size_t) l];
            cand.clear();
            for (int r = 0; r < rows; ++r) {
                if (!kept[b][(size_t) r]) continue;
                ++tick;
                for (int j = 0; j < k; ++j) {
                    const int e = ids[r * k + j];
                    if (e < 0 || e >= NE) continue;
                    const size_t idx = (size_t) l * NE + e;
                    stamp[idx] = tick;
                    lookups.fetch_add(1, std::memory_order_relaxed);
                    (log_on[b][idx] ? hits : offloaded).fetch_add(1, std::memory_order_relaxed);
                    if (std::find(learn_uniq.begin(), learn_uniq.end(), e) == learn_uniq.end()) learn_uniq.push_back(e);
                }
            }
            for (const int e : learn_uniq) {
                const size_t idx = (size_t) l * NE + e;
                core::policy::count_look(looks[idx]);
                if (owner[idx] == kCpu && !cfg.diag_tier_frozen && pinned[(size_t) l] && !promo_busy[idx]) {
                    if (async_on) {
                        if (uses[idx] < (uint16_t) kAdmitUses) ++uses[idx];
                        if (uses[idx] >= (uint16_t) kAdmitUses) cand.push_back(e);
                    } else if (core::policy::count_use(uses[idx], kAdmitUses)) {
                        cand.push_back(e);
                    }
                }
            }
            if (async_on && cand.size() > 1) {
                const size_t base = (size_t) l * NE;
                std::stable_sort(cand.begin(), cand.end(),
                                 [&](int a, int c) { return looks[base + a] > looks[base + c]; });
            }
        }
        int claims = 0;
        const int cap = std::min(kClaimsPerRow * std::max(kept_n, 1), kPromoteCap);
        const int per_card = std::max(1, (cap + 1) / 2);
        if (!async_on) {
            for (int l = 0; l < NM && claims < cap; ++l)
                for (const int e : layer_cand[(size_t) l])
                    if (claims < cap && owner[(size_t) l * NE + e] == kCpu && promote(l, e, pass0, per_card, false))
                        ++claims;
            return;
        }
        const int start = NM > 0 ? promo_cursor % NM : 0;
        int next_cursor = start;
        bool advanced = false;
        bool any = true;
        for (size_t round = 0; any && claims < cap; ++round) {
            any = false;
            for (int off = 0; off < NM && claims < cap; ++off) {
                const int l = (start + off) % NM;
                if (round >= layer_cand[(size_t) l].size()) continue;
                any = true;
                const int e = layer_cand[(size_t) l][round];
                const size_t idx = (size_t) l * NE + e;
                if (owner[idx] == kCpu && !promo_busy[idx] && promote(l, e, pass0, per_card, true)) {
                    ++claims;
                    next_cursor = (l + 1) % NM;
                    advanced = true;
                }
            }
        }
        if (NM > 0 && advanced) promo_cursor = next_cursor;
    }

    // The closed windows' logs, oldest first.
    void learn() {
        for (;;) {
            int b = -1;
            for (int i = 0; i < 2; ++i)
                if (log_closed[i] && log_rows[i] > 0 && (b < 0 || log_seq[i] < log_seq[b])) b = i;
            if (b < 0) return;
            cudaError_t ce = cudaSuccess;
            { const core::OnDevice on(dev[0]); ce = cudaEventSynchronize(log_ev[b]); }
            if (ce != cudaSuccess) return fail(std::string("choice log: ") + cudaGetErrorString(ce));
            learn_one(b);
            log_rows[b] = 0;
            log_closed[b] = false;
        }
    }

    void close_logs() {
        for (int b = 0; b < 2; ++b) log_closed[b] = log_rows[b] > 0;
    }

    // ---- the doorbell: rank 0's CPU pool computes the pairs whose expert is in RAM -------------------------------------

    void run(int layer, int rows) {
        const size_t base = (size_t) layer * NE;
        const int n_pairs = rows * k;
        for (int p = 0; p < n_pairs; ++p)
            ids_snap[(size_t) p] = std::atomic_ref<int32_t>(ids_m[p]).load(std::memory_order_relaxed);
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int nj = 0;
        for (int p = 0; p < n_pairs; ++p) {
            const int e = ids_snap[(size_t) p], r = p / k;
            if (e < 0 || e >= NE || on_gpu[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = host_blob(layer, e);
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * act_stride;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        const cpu::NativeFmt& f = fmt[(size_t) layer];
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * act_stride);
        if (nj > 0 && pool->start_split_multi_native(f, jobs.data(), nj)) pool->finish_split_multi_native();
    }

    void serve() {
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                const int layer = (int) (w >> 8 & 0xffu), rows = (int) (w >> 16);
                if (layer < NL && rows <= rows_cap) run(layer, rows);
                else fail("the doorbell rang for layer " + std::to_string(layer) + " with " + std::to_string(rows) + " rows");
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) seen = wk, busy = now;
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] { return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) || ring.load(std::memory_order_acquire) != 0; });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) { std::lock_guard<std::mutex> lk(nap_mu); nap_cv.notify_one(); }
    }

    bool free_bytes(TpWorker& worker, uint64_t out[2]) {
        bool ok = true;
        for (int r = 0; r < 2; ++r)
            on_rank(r, worker, [&] {
                size_t f = 0, t = 0;
                if (core::gpu_mem_info(&f, &t) != cudaSuccess) { cudaGetLastError(); ok = false; }
                out[r] = f;
            });
        return ok;
    }

    // Slots each card holds beside its fixed bytes, the reserve and the RAM tier's page tables; then the slot layout.
    bool size_caches(TpWorker& worker, std::string& err) {
        uint64_t fr[2];
        if (!free_bytes(worker, fr)) return refuse(err, "cannot read the cards' free memory");
        const uint64_t side = tp_cache_side_bytes(floor_bytes, ram_total, NL, NE, pairs);
        const uint64_t need[2] = {cfg.need_r0, cfg.need_r1};
        int64_t avail[2], plan_avail[2], stage_n[2];
        for (int r = 0; r < 2; ++r) avail[r] = fr[r] > need[r] + side ? (int64_t) ((fr[r] - need[r] - side) / cfg.slot_bytes) : 0;
        tp_reserve_stage_slots(avail, NM, NE, mtp, !cfg.diag_tier_frozen && !cfg.reproducible, cfg.expert_cache,
                               plan_avail, stage_n);
        const int fixed = cfg.diag_tier_vram;
        TpSlotSplit sp;
        if (cfg.expert_cache > 0) {
            if (!tp_exact_slots(sp, plan_avail, NM, NE, mtp, cfg.expert_cache, fixed, fr[0] + fr[1], cfg.vram_reserve_mib, err))
                return false;
        } else {
            sp = tp_split_slots(plan_avail, NM, NE, cfg.top_k, mtp, fixed, cfg.layer_weights);
            for (int r = 0; r < 2; ++r)
                if (sp.short_of[r] >= 0)
                    basalt::log::warn("basalt mistral5", "gpu-mode tensor experts: GPU %d holds %lld of the %lld asked a layer",
                                      dev[r], (long long) sp.short_of[r], (long long) (r == 0 ? (fixed + 1) / 2 : fixed / 2));
        }
        const int64_t* mtp_n = sp.mtp_n;
        std::vector<int64_t>* counts = sp.counts;
        const int64_t nm = std::max(NM, 1);
        // cache[r]: head staging slots [0..stage_n-1], depth-interleaved main layers [stage_n..main_slots-1];
        // mtp_cache[r]: MTP layer [main_slots..total-1]
        for (int r = 0; r < 2; ++r) {
            int64_t maxd = 0, sum = 0;
            for (int64_t c : counts[r]) maxd = std::max(maxd, c), sum += c;
            main_slots[r] = stage_n[r] + sum;
            mtp_slots[r] = mtp_n[r];
            total_slots[r] = main_slots[r] + mtp_n[r];
            async[r].init(stage_n[r], total_slots[r]);
            lslots[r].assign((size_t) NL, {});
            slot_layer[r].assign((size_t) total_slots[r], -1);
            slot_exp[r].assign((size_t) total_slots[r], -1);
            int32_t s = (int32_t) stage_n[r];
            for (int64_t d = 0; d < maxd; ++d)
                for (int l = 0; l < NM; ++l)
                    if (d < counts[r][(size_t) l]) lslots[r][(size_t) l].push_back(s), slot_layer[r][(size_t) s++] = l;
            for (int64_t i = 0; i < mtp_n[r]; ++i) lslots[r][(size_t) NM].push_back(s), slot_layer[r][(size_t) s++] = NM;
        }
        for (int r = 0; r < 2; ++r) {
            bool ok = true;
            std::string e;
            on_rank(r, worker, [&] {
                if (main_slots[r] > 0) {
                    cache[r].set_segment_bytes(kSegBytes);
                    ok = cache[r].open(main_slots[r], NM, NE, (int64_t) cfg.slot_bytes, e);
                }
                if (ok && mtp && mtp_slots[r] > 0) {
                    mtp_cache[r].set_segment_bytes(kSegBytes);
                    ok = mtp_cache[r].open(mtp_slots[r], 1, NE, (int64_t) cfg.slot_bytes, e);
                }
            });
            if (!ok) return refuse(err, "GPU " + std::to_string(dev[r]) + " cache: " + e);
            basalt::log::info("basalt mistral5", "tensor-mode experts: GPU %d holds %lld slots (%.2f GiB), %lld a main layer on "
                              "average, %lld of the drafter's, %lld async staging", dev[r], (long long) total_slots[r],
                              (double) total_slots[r] * cfg.slot_bytes / 1073741824.0,
                              (long long) ((main_slots[r] - stage_n[r]) / nm), (long long) mtp_n[r],
                              (long long) stage_n[r]);
        }
        return true;
    }

    // ---- lend / reclaim -----------------------------------------------------------------------------------------------

    // Plan host-side compaction moves for card r so both GPUs can execute D2D copies + shrink in parallel.
    void plan_compact(int r, int64_t keep_main, int64_t keep_mtp, std::vector<std::pair<int32_t, int32_t>>& moves) {
        moves.clear();
        if (keep_main >= 0) {
            std::vector<std::pair<int, int>> ev_list;
            tp_ex_async::plan_main_compact(NM, NE, keep_main, lslots[r], slot_exp[r], slot, looks, stamp,
                                           [&](int32_t s) { return live(r, s); }, moves, ev_list);
            for (const auto& [l, e] : ev_list) evicted[r].emplace_back(l, e), evict(l, e);
            tp_ex_async::apply_main_moves(moves, lslots[r], slot_layer[r], slot_exp[r],
                                          [&](int l, int e, int32_t to) { assign(l, e, r, to); });
        }
        if (mtp && keep_mtp >= 0) {
            tp_ex_async::plan_mtp_compact(NM, NE, main_slots[r] + keep_mtp, lslots[r][(size_t) NM], slot_exp[r], slot,
                                          looks, stamp, [&](int32_t s) { return live(r, s); },
                                          [&](int l, int e) { evicted[r].emplace_back(l, e), evict(l, e); },
                                          [&](int l, int e, int32_t to) { assign(l, e, r, to); }, moves);
        }
    }

    bool exec_compact_shrink(int r, int64_t keep_main_b, int64_t keep_mtp_b, const std::vector<std::pair<int32_t, int32_t>>& moves) {
        bool ok = true;
        if (!moves.empty()) {
            std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
            dsts.reserve(moves.size()); srcs.reserve(moves.size()); lens.reserve(moves.size());
            for (const auto& [from, to] : moves)
                dsts.push_back(slot_ptr(r, to)), srcs.push_back(slot_ptr(r, from)), lens.push_back((size_t) cfg.slot_bytes);
            if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                for (size_t i = 0; i < dsts.size(); ++i)
                    ok = ok && cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyDeviceToDevice, copy_st[r]) == cudaSuccess;
            ok = cudaStreamSynchronize(copy_st[r]) == cudaSuccess && ok;
            if (!ok) fail("moving experts on GPU " + std::to_string(dev[r]) + " before a lend");
        }
        if (std::string e; ok && keep_mtp_b >= 0 && !mtp_cache[r].shrink(keep_mtp_b, e)) {
            basalt::log::warn("basalt mistral5", "tensor-mode experts: GPU %d mtp lend: %s", dev[r], e.c_str()); ok = false;
        }
        if (std::string e; ok && keep_main_b >= 0 && !cache[r].shrink(keep_main_b, e)) {
            basalt::log::warn("basalt mistral5", "tensor-mode experts: GPU %d lend: %s", dev[r], e.c_str()); ok = false;
        }
        shrunk[r] = true;
        return ok;
    }

    bool shrink_cache(int r, int64_t keep_bytes, TpWorker& worker) {
        bool ok = true; std::string e;
        on_rank(r, worker, [&] {
            if (mtp_cache[r].valid() && mtp_cache[r].segmented()) ok = mtp_cache[r].shrink(keep_bytes, e) && ok;
            if (cache[r].valid() && cache[r].segmented()) ok = cache[r].shrink(keep_bytes, e) && ok;
        });
        if (!ok) basalt::log::warn("basalt mistral5", "tensor-mode experts: GPU %d lend: %s", dev[r], e.c_str());
        shrunk[r] = true;
        return ok;
    }

    int32_t empty_slot(int r, int l) const {
        for (const int32_t s : lslots[r][(size_t) l]) if (live(r, s) && slot_exp[r][(size_t) s] < 0) return s;
        return -1;
    }

    bool refill(TpWorker& worker, std::string& err) {
        std::vector<int32_t> filled[2];
        auto put = [&](int r, int l, int e) {
            const int32_t s = empty_slot(r, l);
            if (s < 0) return false;
            assign(l, e, r, s); filled[r].push_back(s); return true;
        };
        for (int r = 0; r < 2; ++r) {
            std::vector<std::pair<int, int>> rem;
            for (const auto& [l, e] : evicted[r])
                if (owner[(size_t) l * NE + e] == kCpu && !put(r, l, e)) rem.emplace_back(l, e);
            evicted[r].swap(rem);
        }
        for (int l = 0; l < NL; ++l)
            for (int rr = 0; rr < NE; ++rr)
                if (const int e = ranked(l, rr); owner[(size_t) l * NE + e] == kCpu && !put(snake(rr), l, e)) put(1 - snake(rr), l, e);
        return fill(worker, filled, err);
    }

    bool fill(TpWorker& worker, const std::vector<int32_t> slots[2], std::string& err) {
        bool ok[2] = {true, true}; std::string e[2];
        auto go = [&](int r) {
            std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
            dsts.reserve(slots[r].size()); srcs.reserve(slots[r].size()); lens.reserve(slots[r].size());
            int64_t batched_main = 0, batched_mtp = 0;
            for (const int32_t s : slots[r]) {
                const int l = slot_layer[r][(size_t) s], x = slot_exp[r][(size_t) s];
                if (x < 0) continue;
                const bool is_m = is_mtp_slot(r, s);
                if (pinned[(size_t) l]) {
                    dsts.push_back(slot_ptr(r, s)), srcs.push_back(host_blob(l, x)), lens.push_back((size_t) blob_bytes(l));
                    ++(is_m ? batched_mtp : batched_main);
                } else {
                    auto& c = is_m ? mtp_cache[r] : cache[r];
                    const int32_t ps = is_m ? (int32_t) (s - main_slots[r]) : s;
                    if (!(ok[r] = c.fill_slot_queued(ps, host_blob(l, x), e[r], (int64_t) blob_bytes(l)))) return;
                }
            }
            if (!dsts.empty()) {
                if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                    for (size_t i = 0; i < dsts.size() && ok[r]; ++i)
                        ok[r] = cuda_ok(cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyHostToDevice, copy_st[r]), "fill", e[r]);
                if (ok[r]) ok[r] = cuda_ok(cudaStreamSynchronize(copy_st[r]), "fill sync", e[r]);
                if (ok[r] && batched_main > 0) cache[r].note_filled(batched_main);
                if (ok[r] && batched_mtp > 0) mtp_cache[r].note_filled(batched_mtp);
            }
            if (ok[r] && cache[r].valid()) ok[r] = cache[r].sync_queued(e[r]);
            if (ok[r] && mtp_cache[r].valid()) ok[r] = mtp_cache[r].sync_queued(e[r]);
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); go(0); }, [&] { go(1); });
        for (int r = 0; r < 2; ++r) if (!ok[r]) return refuse(err, "filling GPU " + std::to_string(dev[r]) + ": " + e[r]);
        return true;
    }

    // Tables, log, doorbell, streams and events; every host buffer portable (both cards' contexts read it).
    bool alloc_tables(TpWorker& worker, std::string& err) {
        const unsigned portable = cudaHostAllocPortable, mapped = cudaHostAllocMapped | cudaHostAllocPortable;
        const size_t tb = tab_n() * sizeof(unsigned long long), lb = (size_t) NL * pairs * sizeof(int32_t);
        const size_t xb = (size_t) rows_cap * width * sizeof(float), ob = (size_t) pairs * width * sizeof(float);
        struct Host { void** p; size_t bytes; unsigned flags; void** dev; };
        const Host hosts[] = {{(void**) &h_tab[0], tb, portable, nullptr},      {(void**) &h_tab[1], tb, portable, nullptr},
                              {(void**) &h_ring, tb, portable, nullptr},        {(void**) &h_mask[0], tab_n(), portable, nullptr},
                              {(void**) &h_mask[1], tab_n(), portable, nullptr}, {(void**) &h_log[0], lb, portable, nullptr},
                              {(void**) &h_log[1], lb, portable, nullptr},      {(void**) &bell, sizeof(MoeBell), mapped, (void**) &bell_dev},
                              {(void**) &x_m, xb, mapped, (void**) &x_dev},     {(void**) &ids_m, (size_t) pairs * 4, mapped, (void**) &ids_dev},
                              {(void**) &out_m, ob, mapped, (void**) &out_dev}};
        bool ok[2] = {true, true};
        std::string e[2];
        on_rank(0, worker, [&] {
            for (const Host& h : hosts)
                ok[0] = ok[0] && cuda_ok(cudaHostAlloc(h.p, h.bytes, h.flags), "pinned staging", e[0]) &&
                        (!h.dev || cuda_ok(cudaHostGetDevicePointer(h.dev, *h.p, 0), "mapped staging", e[0]));
            ok[0] = ok[0] && cuda_ok(cudaMalloc(&d_ring, tb), "ring table", e[0]) &&
                    cuda_ok(cudaMalloc(&d_log, lb), "choice log", e[0]) && cuda_ok(cudaMemset(d_log, 0xff, lb), "choice log", e[0]) &&
                    cuda_ok(cudaMalloc(&seq, sizeof(uint32_t)), "bell sequence", e[0]) &&
                    cuda_ok(cudaMemset(seq, 0, sizeof(uint32_t)), "bell sequence", e[0]);
            for (cudaEvent_t* ev : {&log_ev[0], &log_ev[1], &win_ev})
                ok[0] = ok[0] && cuda_ok(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), "event", e[0]);
        });
        for (int r = 0; r < 2; ++r)
            on_rank(r, worker, [&] {
                ok[r] = ok[r] && cuda_ok(cudaMalloc(&d_tab[r], tb), "table", e[r]) &&
                        cuda_ok(cudaMalloc(&d_mask[r], tab_n()), "mask", e[r]) &&
                        cuda_ok(cudaStreamCreateWithFlags(&copy_st[r], cudaStreamNonBlocking), "copy stream", e[r]) &&
                        cuda_ok(cudaStreamCreateWithFlags(&table_st[r], cudaStreamNonBlocking), "table stream", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&up_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&copy_done_ev[r], cudaEventDisableTiming), "copy event", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&table_done_ev[r], cudaEventDisableTiming), "table event", e[r]) &&
                        async[r].init_events(e[r]);
                done_ev[r].assign((size_t) ((NM + 3) / 4), nullptr);   // 4-layer groups on the rank's own card
                for (cudaEvent_t& ev : done_ev[r])
                    ok[r] = ok[r] && cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "layer event", e[r]);
            });
        if (!ok[0] || !ok[1]) err = ok[0] ? e[1] : e[0];
        else *bell = MoeBell{};
        return ok[0] && ok[1];
    }
};

}  // namespace basalt::models::mistral5
