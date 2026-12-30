// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt_refill.hpp"
#include "models/mistral5/decode_copies.hpp"
#include "models/mistral5/routed_copies.hpp"
#include "models/mistral5/experts_learn.hpp"

#include "basalt/core/doorbell_nap.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/model.hpp"
#include "models/mistral5/peer_direct.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// Step-0 RAM fallback pays off when the drafter has most experts off-card and the card's attention and shared MLP hide
// most of the host round-trip. Larger cards finish the GPU side sooner and expose the CPU wait.
constexpr int kDraftRamMaxSms = 96;
// The copies a window carries at most when a prompt's loan comes back: about 4 ms of a PCIe 5.0 x8 link, less than a window.
constexpr int kRefillCopies = 32;
}  // namespace
struct TierExperts::Impl {
    core::ExpertTier* tier = nullptr;
    int n_layers = 0, n_expert = 0, k = 0, width = 0, learn_layers = 0;
    int sm_count = 0, mtp_on_card = 0;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    ResidencyState residency;            // on-card count, all_on_card flag, and [layer * n_expert + e] mask
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by a second card
    std::vector<int8_t> peer_card;       // [layer * n_expert + e] that card's index in the tier's peers (-1: none)
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card (unused for visit reads)
    bool tables = false, incremental = false;
    uint32_t dirty = UINT32_MAX;     // layers changed since the last target refresh
    // the tier's own tables as the last rebuild read them. The places an expert has change in them, except the card slots'
    // addresses, which change only where slots are lent or taken back, and the code that does that rebuilds (prompt_begin)
    std::vector<int32_t> seen_res, seen_ram;
    std::vector<std::vector<int32_t>> seen_peer;
    uint64_t seen_epoch = 0;
    bool seen_failed = false;
    std::unique_ptr<PeerDirect> pd;      // the second cards' pairs card to card (null: through the host)
    bool direct_on = false;              // the window being built runs card to card
    // Keep each layer's router output 16-byte aligned. A pending read uses its own window's row count.
    size_t log_stride(int rows) const { return (size_t) ((rows * k + 3) & ~3); }
    size_t log_bytes(int rows) const { return learn_layers * log_stride(rows) * sizeof(int32_t); }
    cudaEvent_t log_done = nullptr;
    int32_t* d_log = nullptr;
    int32_t* h_log = nullptr;
    int log_rows = 0;
    std::vector<uint64_t> before;        // [pairs] the recency of a layer's distinct choices before their lookup
    std::vector<uint8_t> row_kept;       // [rows_cap] the pending window's rows its sessions kept (0 until they settle)
    int layers_per_event = 1;
    std::vector<cudaEvent_t> done_ev;    // after the last merge in each group
    // mapped: the bell, the experts' inputs [rows_cap][width], the choices [pairs], the host's rows [pairs][width]
    MoeBell* bell = nullptr;
    MoeBell* bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float* x_m = nullptr;
    float* x_dev = nullptr;
    int32_t* ids_m = nullptr;
    int32_t* ids_dev = nullptr;
    float* out_m = nullptr;
    float* out_dev = nullptr;
    uint8_t* acts = nullptr;             // [rows_cap][kNativeActBytes]
    std::vector<uint8_t> quant;          // [rows_cap] a row with a pair off the card
    std::vector<int32_t> uniq;           // [pairs] a layer's distinct choices
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    std::vector<int> job_miss;           // [pairs] a job's expert among the layer's distinct ones off the cards
    kernels::NativeExpertLayout layout{};   // the card's experts' kernels, which a second card runs too (same bits)
    std::vector<int32_t> kind;              // [pairs] a visit's pairs the second card computes (2)
    std::vector<uint8_t> peer_ran;          // [card] a launch of this visit is outstanding on it
    std::thread server;
    core::DoorbellNap nap;
    mutable std::mutex err_mu;
    std::string error;

    // Optional replicas for the drafter only. The ordinary tier retains ownership
    // of the source weights and the table address captured by draft graphs stays fixed.
    uint8_t* extra = nullptr;
    // A dormant draft allocation owns no table entries. Only the next draft may publish it.
    uint8_t* saved = nullptr;
    std::vector<const uint8_t*> draft_copy;
    uint64_t draft_bytes = 0;
    bool tried = false;
    // The single-slot plan can hand banks to the prompt reader. A batch instead
    // publishes whole layers shared by all slots, invalidating the tables by epoch.
    RoutedCopies routed;
    DecodeCopies batch;
    uint64_t seen_copies_epoch = 0;
    uint32_t log_covered = 0;
    int log_partial = -1;
    std::bitset<512> log_prefix{};
    std::array<std::bitset<512>, 2> log_selected{};
    int64_t routed_hits = 0;

    bool drop_saved(std::string& err) {
        if (saved && cudaFree(saved) != cudaSuccess) {
            err = "cannot release saved draft copies";
            return false;
        }
        saved = nullptr;
        return true;
    }

    bool add_draft(cudaStream_t st, std::string& err) {
        if (tried || !draft_bytes) return true;
        tried = true;
        const int l = learn_layers;
        if (saved) {
            size_t free = 0, total = 0;
            if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
                err = "cannot query memory for saved draft copies";
                return false;
            }
            // The model weights are immutable. Reuse only the same missing experts,
            // with the full guard still available beside the saved allocation.
            bool same = free >= tier->free_floor() + (512ull << 20) && !tier->closed_wanted(0);
            for (int e = 0; same && e < n_expert; ++e) {
                const bool missing = !tier->locate(l, e).dev;
                same = missing == (draft_copy[(size_t) e] != nullptr) && (!missing || tier->pinned_blob(l, e));
            }
            if (same) {
                extra = saved;
                saved = nullptr;
                basalt::log::info("basalt mistral5", "draft copies: reused staged allocation");
                return true;
            }
            if (!drop_saved(err)) return false;
        }
        int count = 0;
        for (int e = 0; e < n_expert; ++e) {
            if (tier->locate(l, e).dev) continue;
            if (!tier->pinned_blob(l, e)) return true;
            ++count;
        }
        if (!count) return true;
        size_t free = 0, total = 0;
        const uint64_t bytes = count * draft_bytes;
        const uint64_t pad = core::ExpertCache::kReadPast;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
            err = "cannot query memory for draft copies";
            return false;
        }
        // Leave room for graph capture and eager KV growth above the configured floor.
        if (free < tier->free_floor() + bytes + pad + (512ull << 20)) return true;
        std::vector<const uint8_t*> copies((size_t) n_expert, nullptr);
        uint8_t* allocation = nullptr;
        cudaError_t rc = cudaMalloc(&allocation, bytes + pad);
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return true;
        }
        if (rc == cudaSuccess) rc = cudaMemsetAsync(allocation + bytes, 0, pad, st);
        int i = 0;
        for (int e = 0; e < n_expert && rc == cudaSuccess; ++e) {
            if (tier->locate(l, e).dev) continue;
            auto* dst = allocation + i++ * draft_bytes;
            rc = cudaMemcpyAsync(dst, tier->pinned_blob(l, e), draft_bytes, cudaMemcpyHostToDevice, st);
            copies[(size_t) e] = dst;
        }
        if (rc != cudaSuccess) {
            if (allocation) cudaFree(allocation);
            err = std::string("cannot stage draft experts: ") + cudaGetErrorString(rc);
            return false;
        }
        draft_copy.swap(copies);
        extra = allocation;
        basalt::log::info("basalt mistral5", "draft copies: %d experts, %.1f MiB", count, bytes / 1048576.0);
        return true;
    }

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            nap.request_stop();
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (extra) cudaFree(extra);
        if (saved) cudaFree(saved);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (log_done) cudaEventDestroy(log_done);
        if (d_log) cudaFree(d_log);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log})
            if (p) cudaFreeHost(p);
        if (acts) platform::free_aligned(acts);
    }

    void fail(const std::string& why) {
        {
            std::lock_guard<std::mutex> lk(err_mu);
            if (error.empty()) error = why;
        }
        basalt::log::error("basalt mistral5", "experts off the card: %s", why.c_str());
        std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }

    // The pool computes the visit's jobs whose experts are in RAM while the others are read, then each late one's as it lands.
    void finish_visit(int layer, const cpu::NativeFmt& f, int nj, const int32_t* missed, int nm, bool* reading) {
        bool landed[core::ExpertTier::kMaxK];
        std::string err;
        const bool all = compute_as_landed(
            jobs.data(), job_miss.data(), nj, reading, landed, nm,
            [&](int miss) { return tier->host_blob(layer, missed[miss]); },
            [&](cpu::ExpertJobMulti* first, int n) {
                tier->pool()->start_split_multi_native(f, first, n);
                tier->pool()->finish_split_multi_native();
            },
            [&] { return tier->next_landed(reading, landed, nm, err); });
        if (!all) fail(err);
    }

    // On the doorbell's thread: the pool computes the layer's pairs off the card, each expert's rows in jobs of up to
    // cpu::MAXT, into the mapped rows of their pairs.
    void run(int layer, int rows, bool peer_only) {
        const int n = rows * k;
        const size_t base = (size_t) layer * n_expert;
        // the second card's pairs first: it computes them from the same rows while the pool does the RAM ones
        // (with split homes a layer's experts are on both cards: each launches the pairs of the experts it holds)
        const auto& ps = tier->peers();
        bool peer_on = false;
        std::fill(peer_ran.begin(), peer_ran.end(), (uint8_t) 0);
        for (size_t c = 0; c < ps.size(); ++c) {
            bool any = false;
            for (int p = 0; p < n; ++p) {
                const int e = ids_m[p];
                kind[p] = e >= 0 && e < n_expert && on_peer[base + e] && peer_card[base + e] == (int8_t) c ? 2 : 0;
                any = any || kind[p] == 2;
            }
            if (!any) continue;
            std::string err;
            if (!ps[c]->launch_layout(layer, layout, x_m, ids_m, rows, k, kind.data(), err, out_m, rows <= kRows)) {
                fail("the second card: " + err);
                return;
            }
            peer_ran[c] = 1;
            peer_on = true;
        }
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int32_t missed[core::ExpertTier::kMaxK];
        bool reading[core::ExpertTier::kMaxK];
        int nj = 0, nm = 0;
        for (int p = 0; p < n; ++p) {
            const int e = ids_m[p], r = p / k;
            if (peer_only || e < 0 || e >= n_expert || residency.on_card[base + e] || on_peer[base + e]) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                const int miss = j < 0 ? nm++ : job_miss[(size_t) j];
                missed[miss] = e;
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = blob[base + e];
                job_miss[(size_t) j] = miss;
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * cpu::kNativeActBytes;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        if (std::string err; tier->visit_reads() && !tier->visit(layer, missed, nm, reading, err)) {
            fail(err);
            return;
        }
        const cpu::NativeFmt& f = tier->fmt(layer);
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * cpu::kNativeActBytes);
        if (tier->visit_reads()) {
            finish_visit(layer, f, nj, missed, nm, reading);
        } else if (nj > 0) {
            // Heavy multi-row jobs first so worker straggler tails stay bounded on mixed-nt visits.
            if (rows > 1 && rows <= kRows && ps.empty() && nj > 1) {
                for (int i = 1; i < nj; ++i) {
                    if (jobs[(size_t) i - 1].nt >= jobs[(size_t) i].nt) continue;
                    const cpu::ExpertJobMulti job = jobs[(size_t) i];
                    int j = i;
                    do {
                        jobs[(size_t) j] = jobs[(size_t) j - 1];
                        --j;
                    } while (j > 0 && jobs[(size_t) j - 1].nt < job.nt);
                    jobs[(size_t) j] = job;
                }
            }
            tier->pool()->start_split_multi_native(f, jobs.data(), nj);
            tier->pool()->finish_split_multi_native();
        }
        for (size_t c = 0; peer_on && c < ps.size(); ++c) {
            std::string err;
            if (peer_ran[c] && !ps[c]->finish(out_m, err)) fail("the second card: " + err);
        }
    }

    void serve() {
        // Stay off the main device: switching away from it can block behind a launch waiting for our merge.
        if (auto* peer = tier->peer()) {
            if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
                fail(std::string("selecting the peer: ") + cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = nap.wakes_relaxed(), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                run((int) (w >> 8 & 0xffu), (int) (w >> 16), (w & 2u) != 0);
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (nap.stopped()) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            nap.wait_idle(seen, busy, std::chrono::steady_clock::now(),
                          [&] { return ring.load(std::memory_order_acquire) != 0; });
        }
    }

    size_t tab_n() const { return (size_t) n_layers * n_expert; }

    // The tier's placement into the tables; false when an expert has no place at all.
    bool place(cudaStream_t stream, std::string& err, bool draft_only = false) {
        if (tier->tier_failed()) {
            tables = false;
            residency.fail();
            err = "mistral5: expert tier failed before placement";
            return false;
        }
        // With draft copies active the peer table stays all ones. Absent file
        // spill, only accepted promotions and newly published copies change
        // target layers. Prompts, KV pressure and sleep first release the copies.
        int lo = n_layers, hi = 0;
        const bool valid = tables;
        tables = false;   // a failed rebuild, peer update or upload forces a full table rewrite
        const bool main_only = valid && extra;
        // A draft-only or dirty-layer refresh keeps the count for every untouched layer.
        size_t next_on_card = residency.begin_refresh(main_only);
        const int first = draft_only && main_only ? learn_layers : 0;
        for (int l = first; l < n_layers; ++l) {
            if (main_only && incremental && !(dirty & (1u << l))) continue;
            bool changed = !valid;
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (const auto* copy = routed.get(l, e)) t = (unsigned long long) copy;
                else if (const auto* shared = batch.get(l, e)) t = (unsigned long long) shared;
                else if (extra && l == learn_layers && draft_copy[(size_t) e])
                    t = (unsigned long long) draft_copy[(size_t) e];
                else if (!s.peer && !(hb = s.pinned ? s.pinned : tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    residency.fail();
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                const int pc = !s.dev && s.peer ? tier->home_card(l, e) : -1;
                if (pd) pd->set(l, e, pc, s.dev ? nullptr : s.peer);
                peer_card[base + e] = (int8_t) pc;
                h_tab[base + e] = t;
                residency.update_entry(base + e, t != 0, main_only, next_on_card);
                blob[base + e] = hb;
                if (main_only) continue;
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
            }
            if (changed) {
                lo = std::min(lo, l);
                hi = l + 1;
            }
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) {
            residency.fail();
            return false;
        }
        if (hi) {
            const size_t start = main_only ? (size_t) lo * n_expert : 0;
            const size_t end = main_only ? (size_t) hi * n_expert : 2 * tab_n();
            if (const cudaError_t ce = cudaMemcpyAsync(d_tab + start, h_tab + start, (end - start) * sizeof(unsigned long long),
                                                       cudaMemcpyHostToDevice, stream);
                ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                residency.fail();
                return false;
            }
        }
        if (!first) dirty = extra ? 0 : UINT32_MAX;
        else if (incremental) dirty &= ~(1u << learn_layers);
        if (!extra) remember();   // temporary tables invalidate the snapshot until prompt_begin rebuilds it
        else seen_epoch = tier->backing_epoch();
        residency.commit(tab_n(), next_on_card);
        off = !residency.all_on_card;
        mtp_on_card = 0;
        if (n_layers == learn_layers + 1) {
            const size_t base = (size_t) learn_layers * n_expert;
            for (int e = 0; e < n_expert; ++e) mtp_on_card += residency.on_card[base + e] != 0;
        }
        tables = true;
        return true;
    }

    enum class Refresh { Window, Draft, Prompt };
    bool ready(cudaStream_t stream, std::string& err, Refresh kind, bool drain_restore = true) {
        if (tier->reads_open() && !tier->await_reads(err)) {
            fail(err);
            return false;
        }
        if (tier->tier_failed() || tier->backing_epoch() != seen_epoch) tables = false;
        const bool draft_only = kind == Refresh::Draft;
        // A replicated draft row never takes promotions. Its published addresses
        // remain valid even while target transfers are in flight.
        if (incremental && extra && tables && !(draft_only ? dirty & (1u << learn_layers) : dirty)) return true;
        tier->settle(kind == Refresh::Prompt && drain_restore);
        // A prompt must refresh addresses even when slot numbers did not change.
        if (kind == Refresh::Window && !extra && tables && !tier->tier_failed() && same_backing() && tier->residency_table() == seen_res) return true;
        return place(stream, err, draft_only);
    }

    void remember() {
        seen_res = tier->residency_table();
        seen_ram = tier->ram_table();
        seen_epoch = tier->backing_epoch();
        seen_failed = tier->tier_failed();
        seen_copies_epoch = batch.epoch();
        const auto& ps = tier->peers();
        seen_peer.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
    }

    // Slot numbers alone do not identify an address after a loan, reclaim or resize.
    bool same_backing() const {
        if (tier->tier_failed() != seen_failed || batch.epoch() != seen_copies_epoch ||
            tier->backing_epoch() != seen_epoch)
            return false;
        const auto& ps = tier->peers();
        if (!tier->visit_reads() && tier->ram_table() != seen_ram) return false;
        if (ps.size() != seen_peer.size()) return false;
        for (size_t i = 0; i < ps.size(); ++i)
            if (ps[i]->residency() != seen_peer[i]) return false;
        return true;
    }

    // The pending window's choices through the tier's lookups and promotions (their copies wait for the next window's
    // merges, issue_copies). With file-backed refills (`reads_open`), each layer fences on its merge group before
    // lookup() can overwrite a victim RAM slot in place (with visit_reads, the layer's RAM places are the doorbell
    // thread's until then), and the final async read finishes before returning so promotions never copy from an
    // unfinished or failed read.
    bool learn(std::string& err, bool wait_merge, const PromptLayers* kept = nullptr) {
        if (log_rows <= 0) return true;
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        if (const cudaError_t ce = core::window_sync::host_sync(log_done); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log_rows * k;
        const bool refill = tier->reads_open();
        tier->begin_token(log_rows);
        int nu = 0;
        const int32_t* ids = nullptr;
        const size_t stride = log_stride(log_rows);
        core::ExpertTier::Lookup lk;   // lookup resets the active entries
        const bool ok = learn_layers_ordered(
            learn_layers, layers_per_event, refill, wait_merge,
            [&](int l) {
                ids = h_log + (size_t) l * stride;
                std::bitset<core::ExpertTier::kMaxK> seen;
                nu = 0;
                for (int i = 0; i < n; ++i) {
                    const int32_t e = ids[i];
                    if (e < 0) continue;
                    if (e >= n_expert) {
                        nu = -1;
                        return true;
                    }
                    if (seen[e]) continue;
                    seen[e] = true;
                    uniq[nu++] = e;
                }
                return nu > 0;
            },
            [&](int group, std::string& e) {
                if (const cudaError_t ce = core::window_sync::host_sync(done_ev[(size_t) group]); ce != cudaSuccess) {
                    e = std::string("merge fence: ") + cudaGetErrorString(ce);
                    return false;
                }
                return true;
            },
            [&](int l, std::string& why) {
                if (nu < 0) {
                    why = "mistral5: router returned a bad expert id";
                    return false;
                }
                tier->stamps_of(l, uniq.data(), nu, before.data());
                if (!tier->lookup(l, uniq.data(), nu, lk, why)) return false;
                // Freeze ordinary slots during transfer and for fully replicated layers.
                // The previous window may have used a different set from the one filling now.
                const bool covered = l < 32 && ((log_covered >> l) & 1u);
                if (l < 6) {
                    for (int i = 0; i < nu; ++i) {
                        if (lk.dev[i]) continue;
                        const int e = uniq[i];
                        routed.note_miss(l, e);
                        if ((covered && (!RoutedCopies::selective(l) || log_selected[l == 5][e])) ||
                            (l == log_partial && log_prefix[e])) ++routed_hits;
                        // Once published, only the replicated experts must stay out
                        // of the regular promotion queue. The rest keep adapting.
                        if (routed.get(l, e)) lk.fetched[i] = true;
                    }
                }
                // The last window can finish after ownership moves to the prompt.
                // Still train frequencies, but do not evict the resident counterpart
                // of a complete bank just handed to the prompt reader.
                const bool retained = kept && (l == 1 || l == 2) && kept->bank[l - 1].data;
                if (!routed.held(l) && !batch.held(l) && !retained) {
                    const int64_t prior = tier->promotions();
                    tier->promote(l, lk);
                    if (incremental && prior != tier->promotions()) dirty |= 1u << l;
                }
                tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), uniq.data(), nu, before.data());
                return true;
            },
            [&](std::string& e) { return tier->await_reads(e); }, err);
        if (!ok) return false;
        log_rows = 0;
        return true;
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, bool automatic, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_expert > core::ExpertTier::kMaxK || g.n_used > 16 || n_layers > 0xff + 1) {
        err = "mistral5: the experts off the card do not fit this geometry";
        return nullptr;
    }
    std::unique_ptr<TierExperts> out(new TierExperts());
    Impl& p = *out->impl_;
    p.tier = &tier;
    p.n_layers = n_layers;
    p.n_expert = g.n_expert;
    p.k = g.n_used;
    p.width = g.n_latent;
    p.rows_cap = rows_cap;
    p.pairs = rows_cap * g.n_used;
    p.learn_layers = g.n_moe;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess)
        (void) cudaDeviceGetAttribute(&p.sm_count, cudaDevAttrMultiProcessorCount, dev);
    p.quant.assign((size_t) rows_cap, 0);
    p.row_kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.residency.reset(tab_n);
    p.on_peer.assign(tab_n, 0);
    p.peer_card.assign(tab_n, -1);
    p.peer_ran.assign(tier.peers().size(), 0);
    p.layout = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(p.layout, g.clamp);
    p.blob.assign(tab_n, nullptr);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) g.n_expert, -1);
    p.job_miss.assign((size_t) p.pairs, 0);
    p.acts = (uint8_t*) platform::alloc_aligned((size_t) rows_cap * cpu::kNativeActBytes, 64);
    const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
    if (!p.acts || cudaMalloc(&p.d_tab, 2 * tab_n * sizeof(unsigned long long)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_tab, 2 * tab_n * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
        cudaEventCreateWithFlags(&p.log_done, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc(&p.d_log, p.n_layers * p.log_stride(rows_cap) * sizeof(int32_t)) != cudaSuccess ||
        cudaHostAlloc((void**) &p.h_log, p.log_bytes(rows_cap), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &p.bell, sizeof(MoeBell), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.bell_dev, p.bell, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.x_m, (size_t) rows_cap * p.width * sizeof(float), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.x_dev, p.x_m, 0) != cudaSuccess ||
        cudaHostAlloc((void**) &p.ids_m, (size_t) p.pairs * sizeof(int32_t), mapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &p.ids_dev, p.ids_m, 0) != cudaSuccess || !(p.out_m = rows) ||
        cudaHostGetDevicePointer((void**) &p.out_dev, p.out_m, 0) != cudaSuccess ||
        cudaMalloc(&p.seq, sizeof(uint32_t)) != cudaSuccess || cudaMemset(p.seq, 0, sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        err = "mistral5: cannot set up the experts' tables and hand-off";
        return nullptr;
    }
    // RAM promotions can wait for several merges, saving external event nodes in the graph.
    // Keep peer refills, file-backed refills and doorbell order unchanged, with a release at every layer so
    // disk-backed reads start immediately after layer 0 and overlap all but the final layer (with visit_reads, so each
    // layer's RAM places are the lookups' as soon as its visit is over).
    p.layers_per_event = tier.peers().empty() && !tier.reads_open() ? 4 : 1;
    p.done_ev.assign((size_t) ((p.learn_layers + p.layers_per_event - 1) / p.layers_per_event), nullptr);
    for (cudaEvent_t& e : p.done_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mistral5: cannot create the experts' events";
            return nullptr;
        }
    std::memset(p.h_tab, 0, 2 * tab_n * sizeof(unsigned long long));
    *p.bell = MoeBell{};
    tier.settle();
    if (!tier.peers().empty()) {
        std::string why;
        p.pd = PeerDirect::make(tier, g, m.batch_rows(), why);
        if (!p.pd) basalt::log::warn("basalt mistral5", "peer exchange through the host: %s", why.c_str());
    }
    if (!p.place(nullptr, err) || cudaDeviceSynchronize() != cudaSuccess) {
        if (err.empty()) err = "mistral5: cannot write the expert tables";
        return nullptr;
    }
    const uint64_t copy_blob = m.pack().experts.empty() ? 0 : m.pack().experts.back().blob_bytes;
    const bool uniform_blobs = std::all_of(m.pack().experts.begin(), m.pack().experts.end(),
                                           [&](const auto& layer) { return layer.blob_bytes == copy_blob; });
    const DecodeCopiesConfig copy_cfg{automatic, m.slots(), m.mtp() != nullptr, tier.peer() != nullptr,
                                      tier.spill().experts != 0, core::current_device_integrated(), n_layers, g.n_moe,
                                      g.n_expert, copy_blob, uniform_blobs};
    if (decode_copies_eligible(copy_cfg) && !tier.frozen() && !tier.reads_open()) {
        if (m.slots() > 1) p.batch.enable(copy_blob);
        else {
            p.draft_bytes = copy_blob;
            p.incremental = true;
            p.routed.enable(copy_blob);
        }
    }
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.server = std::thread([&p] { p.serve(); });
    if (p.off && !tier.peer() && tier.pool()->split_for_driver(p.server))
        basalt::log::info("basalt mistral5", "expert workers grouped by %d L3 caches", tier.pool()->groups());
    if (!p.off)
        basalt::log::info("basalt mistral5", "experts: all on the card (doorbell standby)");
    else
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    return out;
}

void TierExperts::rearm_copies() { impl_->batch.rearm(); }

bool TierExperts::release_copies(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.batch.active()) return true;
    if (failed(err)) return false;
    p.tables = false;
    if (!p.batch.release(stream, err)) return false;
    if (!p.ready(stream, err, Impl::Refresh::Prompt)) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "cannot synchronize after releasing decode copies";
        return false;
    }
    return true;
}

bool TierExperts::off_card() const { return impl_->off; }
bool TierExperts::all_on_card() const { return impl_->residency.all_on_card; }
bool TierExperts::draft_ram_step0() const {
    const Impl& p = *impl_;
    if (!p.off || p.residency.all_on_card || p.tier->peer() != nullptr) return false;
    if (p.n_layers != p.learn_layers + 1 || p.n_expert <= 0) return false;
    if (p.sm_count <= 0 || p.sm_count > kDraftRamMaxSms) return false;
    return p.mtp_on_card * 4 < p.n_expert * 3;
}
const unsigned long long* TierExperts::tab(int l) const { return impl_->d_tab + (size_t) l * impl_->n_expert; }

int32_t* TierExperts::choices(int l, int rows) const {
    // Keep the drafter beyond the entire verification log, regardless of the preceding window's width.
    const Impl& p = *impl_;
    return p.d_log + (size_t) l * p.log_stride(l < p.learn_layers ? rows : p.rows_cap);
}

bool TierExperts::begin_window(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    if (!p.off && p.tables && !p.tier->tier_failed() && p.tier->backing_epoch() == p.seen_epoch) return true;
    p.nap.wake();
    return p.ready(stream, err, Impl::Refresh::Window);
}

bool TierExperts::launch_peers(int rows, std::string& err) {
    Impl& p = *impl_;
    if (!p.pd || rows > p.pd->rows()) return true;
    if (failed(err) || !p.pd->post(rows, err)) return false;   // queued by a thread of its own while this one launches the window
    p.direct_on = true;
    return true;
}

void TierExperts::peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.direct_on && l < p.pd->layers()) mistral5::peer_send(p.pd->link(l), ids, x, rows, p.k, p.width, stream);
}

// On startup and after returning prompt buffers, the tier and both
// streams are idle. A prompt can give its complete layers back only
// alongside an eligible draft. Keep the existing guard for KV growth.
bool TierExperts::prepare_copies(cudaStream_t stream, std::string& err, PromptLayers* held) {
    Impl& p = *impl_;
    if (!p.off || !p.incremental || p.learn_layers != 28 || p.n_expert != 512 || p.draft_bytes != 3342336 ||
        p.tried || p.extra || (held && (!p.saved || !held->any())) || p.tier->closed_wanted(0))
        return true;
    p.tier->settle();
    if (!p.add_draft(stream, err)) return false;
    if (!p.extra) {
        p.tried = false;
        return true;
    }
    if (held) {
        const int n = p.routed.take_back(*p.tier, *held);
        if (n) basalt::log::info("basalt mistral5", "routed copies returned after prompt: %d", n);
    } else if (!p.routed.prime(*p.tier, err)) return false;
    p.tables = false;
    if (!p.ready(stream, err, Impl::Refresh::Window)) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = "cannot finish preparing the expert tables";
        return false;
    }
    return true;
}

void TierExperts::new_request() {
    impl_->routed.new_request();
    impl_->batch.new_request();
}

void TierExperts::retry_draft() {
    if (!impl_->extra) impl_->tried = false;
    impl_->routed.retry();
}

bool TierExperts::has_draft_copies() const { return impl_->extra != nullptr; }

bool TierExperts::has_saved_draft() const { return impl_->saved != nullptr; }

bool TierExperts::drop_saved_draft(std::string& err) { return impl_->drop_saved(err); }

bool TierExperts::plan_refill(PromptRefill& plan, int bank) const {
    const auto& p = *impl_;
    return p.off && p.incremental && p.learn_layers == PromptRefill::layer && p.n_layers == p.learn_layers + 1 &&
           p.n_expert == PromptRefill::experts && p.draft_bytes == PromptRefill::bytes &&
           !p.saved && !p.extra && !p.tried && p.tier->peers().empty() && plan.plan(*p.tier, bank);
}

// Both prompt streams have drained. Defer publication to add_draft, which
// also rechecks the live mapping, the VRAM floor and the KV growth guard.
void TierExperts::accept_refill(uint8_t*& device, const PromptRefill& plan) {
    auto& p = *impl_;
    PromptRefill live;
    if (!device || !plan.count || !plan_refill(live, plan.count) || live.host != plan.host) return;
    p.draft_copy.assign((size_t) p.n_expert, nullptr);
    int i = 0;
    for (int e = 0; e < p.n_expert; ++e)
        if (plan.host[e]) p.draft_copy[e] = device + i++ * p.draft_bytes;
    p.saved = device;
    device = nullptr;
    basalt::log::info("basalt mistral5", "draft copies staged during prompt: %d experts", i);
}

bool TierExperts::priority_ready() const { return impl_->routed.priority_ready(); }

int TierExperts::filling_limit() const {
    const auto& p = *impl_;
    if (!p.incremental || !p.extra || !p.routed.filling_priority()) return 0;
    return p.routed.ready() ? 576 : 400;
}

bool TierExperts::advance_prompt(std::string& err) {
    auto& p = *impl_;
    if (!p.routed.filling_priority()) return true;
    const uint32_t prior = p.routed.ready();
    if (!p.routed.advance(*p.tier, err)) return false;
    p.dirty |= prior ^ p.routed.ready();
    if (const int l = p.routed.partial(); l >= 0) p.dirty |= 1u << l;
    return true;
}

int64_t TierExperts::routed_hits() const { return impl_->routed_hits; }

uint64_t TierExperts::copy_bytes() const {
    const auto& p = *impl_;
    if (p.batch.active()) return p.batch.size();
    return p.routed.allocated() + copy_bank_bytes(p.extra ? p.extra : p.saved, p.draft_copy, p.draft_bytes,
                                                  core::ExpertCache::kReadPast);
}

void TierExperts::report_copies(int64_t& slots, uint64_t& bytes, const PromptLayers* retained) const {
    const auto& p = *impl_;
    constexpr uint64_t pad = core::ExpertCache::kReadPast;
    uint64_t allocated = copy_bytes();
    if (retained)
        for (const auto& bank : retained->bank)
            allocated += copy_bank_bytes(bank.data, bank.table, p.draft_bytes, pad);
    p.residency.report_copies(slots, bytes, allocated, (p.extra || p.batch.active()) && p.tables);
}

bool TierExperts::begin_draft(cudaStream_t stream, std::string& err) {
    if (!impl_->tried && impl_->draft_bytes) {
        impl_->tier->settle();
        if (!impl_->add_draft(stream, err)) return false;
    }
    if (!impl_->extra) {
        if (failed(err) || !impl_->batch.advance(*impl_->tier, err)) return false;
        if (impl_->batch.epoch() != impl_->seen_copies_epoch) impl_->tables = false;
        return begin_window(stream, err);
    }
    const uint32_t prior = impl_->routed.ready();
    const bool advanced = impl_->routed.advance(*impl_->tier, err);
    impl_->dirty |= prior ^ impl_->routed.ready();
    if (const int l = impl_->routed.partial(); l >= 0) impl_->dirty |= 1u << l;
    if (!advanced || failed(err)) return false;
    impl_->nap.wake();
    return impl_->ready(stream, err, Impl::Refresh::Draft);
}

bool TierExperts::prepare_target(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    // Only target rows may be touched while the GPU uses the draft row.
    if (!p.incremental || !p.extra || !p.tables) return true;
    return p.ready(stream, err, Impl::Refresh::Window);
}

void TierExperts::ring(int l, int rows, const float* x, cudaStream_t stream) {
    Impl& p = *impl_;
    if (l < p.learn_layers && p.residency.all_on_card && p.tier->peers().empty()) return;
    moe_ring(choices(l, rows), rows, p.k, tab(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, stream, false,
             p.direct_on && l < p.pd->layers() ? p.pd->link(l).has : nullptr);
}

bool TierExperts::peer() const { return impl_->tier->peer() != nullptr; }

void TierExperts::ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev,
             p.seq, stream, /*peer_only=*/true);
}

void TierExperts::merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream) {
    Impl& p = *impl_;
    moe_merge(ids, rows, p.k, p.d_tab + p.tab_n() + (size_t) l * p.n_expert, p.out_dev, out, p.width, p.bell_dev, p.seq, stream);
}

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    if (l >= p.learn_layers || !p.residency.all_on_card || !p.tier->peers().empty())
        moe_merge(choices(l, rows), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
                  p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{});
    if (l >= p.learn_layers) return;   // draft experts do not participate in promotions
    if ((l + 1) % p.layers_per_event && l + 1 < p.learn_layers) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
    const cudaEvent_t done = p.done_ev[(size_t) (l / p.layers_per_event)];
    if (const cudaError_t ce = cudaEventRecordWithFlags(done, stream,
                                                       cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
        ce != cudaSuccess)
        p.fail(std::string("merge event: ") + cudaGetErrorString(ce));
}

void TierExperts::abort_window(const std::string& err, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.off) p.fail(err.empty() ? "incomplete expert window" : err);
    finish_peer_window(p, stream);
}

void TierExperts::issue_copies(bool scored) {
    Impl& p = *impl_;
    if (std::string ignored; !p.off || failed(ignored)) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    int first = p.learn_layers;
    learn_and_issue_ordered(
        p.learn_layers, p.layers_per_event,
        [&](std::string& err) {
            if (!p.learn(err, /*wait_merge=*/true)) return false;
            if (p.tier->refilling()) {
                p.tier->refill(kRefillCopies);
                // Refills may change layers that did not receive a promotion.
                p.dirty = UINT32_MAX;
            }
            if (!p.routed.submit(err) || !p.batch.submit(err)) return false;
            // A bounded suffix of writes can overlap the output head after the last merge.
            if (scored && p.incremental && p.extra && p.routed.complete() && p.learn_layers == 28 && p.draft_bytes == 3342336)
                return p.tier->stage_evictions(6, first, err);
            return true;
        },
        [&](int l, int group) {
            const auto range = copy_range(l, group, p.learn_layers, p.layers_per_event, first);
            if (range.end > l) p.tier->issue_after_layers(l, range.end, p.done_ev[(size_t) range.event]);
        },
        [&](const std::string& err) { p.fail(err); });
    if (p.tier->tier_failed()) p.fail("expert transfer or copy fence failed");
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!finish_peer_window(p, stream)) {
        p.tier->record_resident_routes((int64_t) rows * p.k * p.learn_layers);
        return;
    }
    p.log_rows = rows;
    p.log_covered = p.routed.ready() | p.batch.ready();
    p.log_partial = p.routed.partial();
    p.log_prefix = p.routed.prefix();
    p.log_selected = p.routed.selected();
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, p.log_bytes(rows), cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (const cudaError_t ce = cudaEventRecord(p.log_done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err, bool save_draft, PromptLayers* keep, bool drain_restore) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    if (p.batch.active()) {
        p.tables = false;
        if (!p.batch.release(stream, err)) return false;
    }
    if (p.extra) {
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            err = "cannot drain the stream before releasing expert copies";
            return false;
        }
        const bool retain = save_draft && p.incremental && !p.tier->closed_wanted(0);
        if (!p.routed.release(err, retain ? keep : nullptr)) return false;
        p.tables = false;
        p.saved = p.extra;
        p.extra = nullptr;
    }
    if ((!save_draft || !p.incremental || p.tier->closed_wanted(0)) && !p.drop_saved(err)) return false;
    p.tried = false;
    const bool refill = p.tier->reads_open();
    if (!refill && !p.ready(stream, err, Impl::Refresh::Prompt, drain_restore)) return false;
    if (!p.learn(err, /*wait_merge=*/false, keep)) {
        p.fail(err);
        return false;
    }
    return !refill || p.ready(stream, err, Impl::Refresh::Prompt, drain_restore);
}

void TierExperts::set_parked(bool parked) {
    if (!impl_->off) return;
    impl_->nap.set_parked(parked);
}

bool TierExperts::failed(std::string& err) const {
    if (impl_->pd) {
        if (const int word = impl_->pd->lost(); word != 0) {
            const int layer = (word >> 8) - 1;   // the wait's number in the low byte, its layer plus one above it
            err = "mistral5: a wait for the second card gave up (wait " + std::to_string(word & 255) +
                  (layer >= 0 ? ", layer " + std::to_string(layer) : std::string()) + ")";
            return true;
        }
    }
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: experts off the card: " + impl_->error;
    return true;
}

}  // namespace basalt::models::mistral5
