// src/models/mistral5/experts.cpp - see experts.hpp.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/decode_copies.hpp"
#include "models/mistral5/experts_learn.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/doorbell_nap.hpp"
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
    size_t l2_warm = 16ull << 20;
    int rows_cap = 0, pairs = 0;         // a window's rows and (row, slot) pairs at most: the model's batch rows
    bool off = false;
    ResidencyState residency;            // on-card count, all_on_card flag, and [layer * n_expert + e] mask
    // placement, written between windows: the device tables and their pinned staging; the host's view of each expert
    unsigned long long* d_tab = nullptr;   // [layer][n_expert] card addresses, then [layer][n_expert] the drafter's ring table
    unsigned long long* h_tab = nullptr;   // (0 for an expert the second card holds: the only ones its doorbell takes)
    std::vector<uint8_t> on_peer;        // [layer * n_expert + e] held by a second card
    std::vector<int8_t> peer_card;       // [layer * n_expert + e] that card's index in the tier's peers (-1: none)
    std::vector<const uint8_t*> blob;    // [layer * n_expert + e] the host blob of an expert off the card (visit_reads: unused)
    bool tables = false;
    uint32_t* d_tally = nullptr;           // [layer * n_expert + e] fully resident windows' pairs, ever growing (wraps)
    ResidentRoutes routes;
    DecodeCopies copies;
    uint32_t log_copies = 0;   // the published layers seen by the pending window
    int64_t copy_hits = 0;
    uint64_t seen_copies_epoch = 0;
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
    // with route_good_lossy: the router's own choices and their shares beside the log, [learn_layers] in its layout
    int32_t* d_orig_log = nullptr;
    int32_t* h_orig_log = nullptr;
    float* d_w_log = nullptr;
    float* h_w_log = nullptr;
    std::vector<int32_t> learn_ids;      // [pairs] a layer's router choice where the window kept the entry, else -1
    std::vector<int32_t> seen;           // [2 * pairs] the experts a weighted lookup stamps: final and original
    std::vector<uint64_t> seen_mark;     // [n_expert] the collect that last added the expert to `seen`
    uint64_t seen_gen = 0;
    int log_rows = 0;
    std::vector<uint64_t> before;        // [pairs, 2 * pairs with route_good_lossy] the recency of what a lookup stamps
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

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            nap.request_stop();
            server.join();
        }
        for (cudaEvent_t e : done_ev)
            if (e) cudaEventDestroy(e);
        if (seq) cudaFree(seq);
        if (d_tab) cudaFree(d_tab);
        if (d_tally) cudaFree(d_tally);
        if (log_done) cudaEventDestroy(log_done);
        for (void* p : {(void*) d_log, (void*) d_orig_log, (void*) d_w_log})
            if (p) cudaFree(p);
        for (void* p : {(void*) bell, (void*) x_m, (void*) ids_m, (void*) h_tab, (void*) h_log, (void*) h_orig_log, (void*) h_w_log})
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
    bool place(cudaStream_t stream, std::string& err, bool window = false) {
        if (tier->tier_failed()) {
            tables = false;
            residency.fail();
            err = "mistral5: expert tier failed before placement";
            return false;
        }
        const auto& res = tier->residency_table();
        const auto& ram = tier->ram_table();
        const bool check_ram = !tier->visit_reads();
        const bool incremental = window && tables && same_backing() &&
                                 res.size() == tab_n() && seen_res.size() == res.size() &&
                                 (!check_ram || (ram.size() == tab_n() && seen_ram.size() == ram.size()));
        if (incremental && res == seen_res && (!check_ram || ram == seen_ram)) return true;
        bool changed = !tables;
        size_t next_on_card = residency.begin_refresh(incremental);
        tables = false;   // a failed rebuild or upload must force a full write on retry
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = (size_t) l * n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (incremental && res[base + e] == seen_res[base + e] &&
                    (!check_ram || ram[base + e] == seen_ram[base + e])) continue;
                const core::ExpertTier::Source s = tier->locate(l, e);
                unsigned long long t = 0;
                const uint8_t* hb = nullptr;
                if (s.dev) t = (unsigned long long) s.dev;
                else if (const auto* copy = copies.get(l, e)) t = (unsigned long long) copy;
                else if (!s.peer && !(hb = tier->host_blob(l, e))) {
                    err = "mistral5: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place";
                    residency.fail();
                    return false;
                }
                changed = changed || h_tab[base + e] != t;
                const int pc = !s.dev && s.peer ? tier->home_card(l, e) : -1;
                if (pd) pd->set(l, e, pc, s.dev ? nullptr : s.peer);
                peer_card[base + e] = (int8_t) pc;
                h_tab[base + e] = t;
                const uint8_t on = t != 0 ? 1 : 0;
                residency.update_entry(base + e, on, incremental, next_on_card);
                on_peer[base + e] = !s.dev && s.peer;
                const unsigned long long r = on_peer[base + e] ? 0 : 1;
                changed = changed || h_tab[tab_n() + base + e] != r;
                h_tab[tab_n() + base + e] = r;
                blob[base + e] = hb;
            }
        }
        if (pd && !pd->push(stream, stream == nullptr, err)) {
            residency.fail();
            return false;
        }
        if (changed) {
            // With no peers the ring table stays all ones after the full upload.
            const size_t words = (incremental && tier->peers().empty() ? 1 : 2) * tab_n();
            const cudaError_t ce = cudaMemcpyAsync(d_tab, h_tab, words * sizeof(unsigned long long),
                                                    cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                err = std::string("mistral5: expert tables: ") + cudaGetErrorString(ce);
                residency.fail();
                return false;
            }
        }
        if (incremental) {
            seen_res = res;
            if (check_ram) seen_ram = ram;
        } else {
            remember();
        }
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

    // The copies the window before carried land and the tables take them.
    bool ready(cudaStream_t stream, std::string& err, bool window = false, bool drain_restore = true) {
        if (tier->reads_open() && !tier->await_reads(err)) {
            fail(err);
            return false;
        }
        tier->settle(drain_restore);
        return place(stream, err, window);
    }

    void remember() {
        seen_res = tier->residency_table();
        seen_ram = tier->ram_table();
        seen_epoch = tier->backing_epoch();
        seen_failed = tier->tier_failed();
        seen_copies_epoch = copies.epoch();
        const auto& ps = tier->peers();
        seen_peer.resize(ps.size());
        for (size_t i = 0; i < ps.size(); ++i) seen_peer[i] = ps[i]->residency();
    }

    // Between windows, when VMM backing, decode copies and peer cards have stayed put, only changed primary/RAM
    // slot indices need a new lookup. Lending, reclaiming or resizing slots bumps backing_epoch() so those paths
    // force a full rebuild.
    bool same_backing() const {
        if (tier->tier_failed() != seen_failed || copies.epoch() != seen_copies_epoch ||
            tier->backing_epoch() != seen_epoch)
            return false;
        const auto& ps = tier->peers();
        if (!ps.empty() && !tier->visit_reads() && tier->ram_table() != seen_ram) return false;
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
    bool learn(std::string& err, bool wait_merge) {
        if (log_rows <= 0) return true;
        // Consecutive prompt windows need not sync between launches. Wait only for the preceding read-back.
        if (const cudaError_t ce = core::window_sync::host_sync(log_done); ce != cudaSuccess) {
            err = std::string("choice log fence: ") + cudaGetErrorString(ce);
            return false;
        }
        const int n = log_rows * k;
        const bool refill = tier->reads_open();
        const bool weighted = d_orig_log != nullptr;
        tier->begin_token(log_rows);
        int nu = 0, n_seen = 0;
        const int32_t* ids = nullptr;
        const size_t stride = log_stride(log_rows);
        const bool ok = learn_layers_ordered(
            learn_layers, layers_per_event, refill, wait_merge,
            [&](int l) {
                ids = h_log + (size_t) l * stride;
                nu = 0;
                for (int i = 0; i < n; ++i) {
                    const int32_t e = ids[i];
                    if (e < 0) continue;
                    bool seen = false;
                    for (int j = 0; j < nu && !seen; ++j) seen = uniq[(size_t) j] == e;
                    if (!seen) uniq[(size_t) nu++] = e;
                }
                if (weighted) collect(ids, h_orig_log + (size_t) l * stride, n, nu, n_seen);
                return nu > 0;
            },
            [&](int group, std::string& e) {
                if (const cudaError_t ce = core::window_sync::host_sync(done_ev[(size_t) group]); ce != cudaSuccess) {
                    e = std::string("merge fence: ") + cudaGetErrorString(ce);
                    return false;
                }
                return true;
            },
            [&](int l, std::string& e) {
                core::ExpertTier::Lookup lk;
                if (weighted) {   // the final choices ran, the tier learns the router's own of the entries kept
                    const size_t at = (size_t) l * stride;
                    tier->stamps_of(l, seen.data(), n_seen, before.data());
                    if (!tier->lookup_weighted(l, uniq.data(), nu, h_orig_log + at, ids, h_w_log + at, n, lk, e)) return false;
                    if (DecodePlan::has(log_copies, l))
                        for (int i = 0; i < nu; ++i) copy_hits += lk.dev[i] == nullptr;
                    if (!copies.held(l)) tier->promote_weighted(l, lk);
                    tier->stamp_rows(l, learn_ids.data(), log_rows, k, row_kept.data(), seen.data(), n_seen, before.data());
                    tier->stamp_ran(l, ids, log_rows, k, row_kept.data());
                    return true;
                }
                tier->stamps_of(l, uniq.data(), nu, before.data());
                if (!tier->lookup(l, uniq.data(), nu, lk, e)) return false;
                if (DecodePlan::has(log_copies, l))
                    for (int i = 0; i < nu; ++i) copy_hits += lk.dev[i] == nullptr;
                if (!copies.held(l)) tier->promote(l, lk);
                tier->stamp_rows(l, ids, log_rows, k, row_kept.data(), uniq.data(), nu, before.data());
                return true;
            },
            [&](std::string& e) { return tier->await_reads(e); }, err);
        if (!ok) return false;
        log_rows = 0;
        return true;
    }
    void record_merge_event(int l, cudaStream_t stream) {
        if (l >= learn_layers) return;   // draft experts do not participate in promotions
        if ((l + 1) % layers_per_event && l + 1 < learn_layers) return;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        cudaStreamIsCapturing(stream, &cs);   // a captured window records the event as its own node
        const cudaEvent_t done = done_ev[(size_t) (l / layers_per_event)];
        if (const cudaError_t ce = cudaEventRecordWithFlags(done, stream,
                                                           cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
            ce != cudaSuccess)
            fail(std::string("merge event: ") + cudaGetErrorString(ce));
    }

    // A weighted layer's entries (`ids` final, `orig` the router's, [n]): learn_ids, the router's choice of each entry
    // kept; `seen`, the `nu` final experts of uniq then the originals not among them.
    void collect(const int32_t* ids, const int32_t* orig, int n, int nu, int& n_seen) {
        const uint64_t mark = ++seen_gen;
        n_seen = 0;
        for (int i = 0; i < nu; ++i) {
            seen[(size_t) n_seen++] = uniq[(size_t) i];
            seen_mark[(size_t) uniq[(size_t) i]] = mark;
        }
        for (int i = 0; i < n; ++i) {
            const int32_t e = ids[i] >= 0 ? orig[i] : -1;
            learn_ids[(size_t) i] = e >= 0 && e < n_expert ? e : -1;
            if (learn_ids[(size_t) i] < 0 || seen_mark[(size_t) e] == mark) continue;
            seen_mark[(size_t) e] = mark;
            seen[(size_t) n_seen++] = e;
        }
    }
};

TierExperts::TierExperts() : impl_(std::make_unique<Impl>()) {}
TierExperts::~TierExperts() = default;

std::unique_ptr<TierExperts> TierExperts::make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, bool automatic, std::string& err) {
    const Geometry& g = m.geo();
    const int n_layers = (int) m.pack().experts.size();
    const int rows_cap = m.window_rows();
    if (rows_cap < kRows || rows_cap > kBatchCap || g.n_used > 16 || n_layers > 0xff + 1) {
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
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void) cudaDeviceGetAttribute(&p.sm_count, cudaDevAttrMultiProcessorCount, dev);
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) == cudaSuccess && l2 > 0)
            p.l2_warm = ((size_t) l2 * 7u / 12u) & ~size_t(127);
    }
    p.quant.assign((size_t) rows_cap, 0);
    p.row_kept.assign((size_t) rows_cap, 0);
    p.before.assign((size_t) p.pairs, 0);
    p.kind.assign((size_t) p.pairs, 0);
    p.uniq.assign((size_t) p.pairs, 0);
    const size_t tab_n = (size_t) p.n_layers * p.n_expert;
    p.residency.reset(tab_n);
    p.on_peer.assign(tab_n, 0);
    p.routes.reset(tab_n);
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
        cudaMalloc(&p.d_tally, tab_n * sizeof(uint32_t)) != cudaSuccess ||
        cudaMemset(p.d_tally, 0, tab_n * sizeof(uint32_t)) != cudaSuccess ||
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
    if (tier.route_good_lossy()) {   // the router's own choices and shares beside the log (route_good_lossy's)
        const size_t words = (size_t) p.learn_layers * p.log_stride(rows_cap);
        if (cudaMalloc(&p.d_orig_log, words * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&p.d_w_log, words * sizeof(float)) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_orig_log, p.log_bytes(rows_cap), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &p.h_w_log, p.log_bytes(rows_cap), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            err = "mistral5: cannot set up the lossy routing's choice logs";
            return nullptr;
        }
        p.learn_ids.assign((size_t) p.pairs, -1);
        p.seen.assign((size_t) 2 * p.pairs, 0);
        p.seen_mark.assign((size_t) p.n_expert, 0);
        p.before.assign((size_t) 2 * p.pairs, 0);
    }
    // RAM promotions can wait for several merges, saving external event nodes in the graph.
    // Keep peer refills, file-backed refills and doorbell order unchanged, with a release at every layer so
    // disk-backed reads start immediately after layer 0 and overlap all but the final layer (with visit_reads, so each
    // layer's RAM places are the lookups' as soon as its visit is over).
    p.learn_layers = g.n_moe;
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
    if (decode_copies_eligible(copy_cfg)) p.copies.enable(copy_blob);
    // the hand-off stays up even with every expert on the card: SLEEP gives the card's copies back
    p.server = std::thread([&p] { p.serve(); });
    if (!p.off)
        basalt::log::info("basalt mistral5", "experts: all on the card (doorbell standby)");
    else
        basalt::log::info("basalt mistral5", "experts: the card's from its tables, the others through the doorbell (%d pool workers%s)",
                          tier.pool()->workers(), tier.peer() ? ", beside the second card's" : "");
    return out;
}

uint64_t TierExperts::copy_bytes() const { return impl_->copies.size(); }
void TierExperts::report_copies(int64_t& slots, uint64_t& bytes) const {
    impl_->residency.report_copies(slots, bytes, copy_bytes(), impl_->tables);
}
int64_t TierExperts::copy_hits() const { return impl_->copy_hits; }
void TierExperts::new_request() { impl_->copies.new_request(); }
void TierExperts::rearm_copies() { impl_->copies.rearm(); }

bool TierExperts::release_copies(cudaStream_t stream, std::string& err) {
    Impl& p = *impl_;
    if (!p.off || !p.copies.active()) return true;
    if (failed(err)) return false;
    p.tables = false;
    if (!p.copies.release(stream, err)) return false;
    if (!p.ready(stream, err)) return false;
    if (p.d_orig_log) p.tier->publish_held(stream, p.copies.ready());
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

uint32_t* TierExperts::tally(int l) const {
    const Impl& p = *impl_;
    return p.off || l >= p.learn_layers ? nullptr : p.d_tally + (size_t) l * p.n_expert;
}

void TierExperts::note_routes() {
    Impl& p = *impl_;
    if (!p.routes.sample([&](uint32_t* dst, size_t n) {
            return core::device_copy(dst, p.d_tally, n * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess;
        })) {
        cudaGetLastError();   // the map goes without this second's counts; the next read has them
        return;
    }
    p.tier->note_resident_routes(p.routes.delta);
}

int32_t* TierExperts::choices(int l, int rows) const {
    // Keep the drafter beyond the entire verification log, regardless of the preceding window's width.
    const Impl& p = *impl_;
    return p.d_log + (size_t) l * p.log_stride(l < p.learn_layers ? rows : p.rows_cap);
}

bool TierExperts::route_good_lossy() const { return impl_->d_orig_log != nullptr; }
int32_t* TierExperts::orig_choices(int l, int rows) const {
    const Impl& p = *impl_;
    return p.d_orig_log ? p.d_orig_log + (size_t) l * p.log_stride(rows) : nullptr;
}
float* TierExperts::orig_weights(int l, int rows) const {
    const Impl& p = *impl_;
    return p.d_w_log ? p.d_w_log + (size_t) l * p.log_stride(rows) : nullptr;
}
kernels::ResidentTabs TierExperts::held_tabs(int l) const { return impl_->tier->held_tabs(l); }
unsigned long long* TierExperts::route_counts() const { return impl_->tier->route_counts(); }

bool TierExperts::begin_window(cudaStream_t stream, std::string& err, bool draft) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    if (!p.off && p.tables) return true;
    p.nap.wake();
    if (draft) {
        const uint64_t before = p.copies.epoch();
        if (!p.copies.advance(*p.tier, err)) return false;
        if (p.copies.epoch() != before) p.tables = false;
    }
    // The drafter uses the final layer. Only earlier layers promote experts, within their own
    // slots. With its table still current, leave those copies in flight until the next window.
    if (draft && p.tables && p.tier->peers().empty() && !p.tier->tier_failed() && p.same_backing() &&
        p.n_layers == p.learn_layers + 1) {
        const auto& res = p.tier->residency_table();
        const auto& ram = p.tier->ram_table();
        const bool ram_ok = p.tier->visit_reads() ||
                            (ram.size() == p.seen_ram.size() && ram.size() == p.tab_n() &&
                             std::equal(ram.end() - p.n_expert, ram.end(), p.seen_ram.end() - p.n_expert));
        if (res.size() == p.seen_res.size() && res.size() == p.tab_n() &&
            std::equal(res.end() - p.n_expert, res.end(), p.seen_res.end() - p.n_expert) && ram_ok)
            return true;
    }
    if (!p.ready(stream, err, /*window=*/true, /*drain_restore=*/false)) return false;
    // the experts the GPUs hold as the window's tables do, for route_good_lossy
    if (!draft && p.d_orig_log) p.tier->publish_held(stream, p.copies.ready());
    return true;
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

size_t TierExperts::l2_warm_bytes() const { return impl_->l2_warm; }

void TierExperts::merge(int l, int rows, float* out, cudaStream_t stream, const void* warm,
                        size_t warm_bytes) {
    Impl& p = *impl_;
    if (l >= p.learn_layers || !p.residency.all_on_card || !p.tier->peers().empty())
        moe_merge(choices(l, rows), rows, p.k, tab(l), p.out_dev, out, p.width, p.bell_dev, p.seq, stream, warm, warm_bytes,
                  p.direct_on && l < p.pd->layers() ? p.pd->link(l) : PeerLink{});
    p.record_merge_event(l, stream);
}

void TierExperts::merge_combine(int l, int rows, const float* weights, const float* card_rows, const float* norm,
                                float eps, float* out, cudaStream_t stream, const WarmRanges& warm) {
    Impl& p = *impl_;
    moe_merge_combine(choices(l, rows), weights, rows, tab(l), p.out_dev, card_rows, norm, eps, out, p.bell_dev, p.seq,
                      stream, warm, p.sm_count);
    p.record_merge_event(l, stream);
}

void TierExperts::abort_window(const std::string& err, cudaStream_t stream) {
    Impl& p = *impl_;
    if (p.off) p.fail(err.empty() ? "incomplete expert window" : err);
    finish_peer_window(p, stream);
}

void TierExperts::issue_copies() {
    Impl& p = *impl_;
    if (std::string ignored; !p.off || failed(ignored)) return;
    // the window before's choices, read while this window runs (its own log lands after its kernels, end_window)
    learn_and_issue_ordered(
        p.learn_layers, p.layers_per_event,
        [&](std::string& err) {
            if (!p.learn(err, /*wait_merge=*/true)) return false;
            p.tier->refill(kRefillCopies);
            return p.copies.submit(err);
        },
        [&](int l, int group) {
            const auto range = copy_range(l, group, p.learn_layers, p.layers_per_event, /*first_staged=*/p.learn_layers);
            if (range.end > l) p.tier->issue_after_layers(l, range.end, p.done_ev[(size_t) range.event]);
        },
        [&](const std::string& err) { p.fail(err); });
    if (p.tier->tier_failed()) p.fail("VRAM expert tier copy submission failed");
}

void TierExperts::end_window(int rows, cudaStream_t stream) {
    Impl& p = *impl_;
    if (!finish_peer_window(p, stream)) {
        p.tier->record_resident_routes((int64_t) rows * p.k * p.learn_layers);
        return;
    }
    p.log_rows = rows;
    p.log_copies = p.copies.ready();
    std::fill(p.row_kept.begin(), p.row_kept.end(), (uint8_t) 0);
    if (const cudaError_t ce = cudaMemcpyAsync(p.h_log, p.d_log, p.log_bytes(rows), cudaMemcpyDeviceToHost, stream);
        ce != cudaSuccess)
        p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
    if (p.d_orig_log) {
        const cudaError_t ce = cudaMemcpyAsync(p.h_orig_log, p.d_orig_log, p.log_bytes(rows), cudaMemcpyDeviceToHost, stream);
        const cudaError_t cw = cudaMemcpyAsync(p.h_w_log, p.d_w_log, p.log_bytes(rows), cudaMemcpyDeviceToHost, stream);
        if (ce != cudaSuccess || cw != cudaSuccess)
            p.fail(std::string("router choice log read-back: ") + cudaGetErrorString(ce != cudaSuccess ? ce : cw));
    }
    if (const cudaError_t ce = cudaEventRecord(p.log_done, stream); ce != cudaSuccess)
        p.fail(std::string("choice log event: ") + cudaGetErrorString(ce));
}

void TierExperts::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    if (!p.off || p.log_rows <= 0) return;
    for (int r = row0; r < row0 + kept && r < p.log_rows; ++r) p.row_kept[(size_t) r] = 1;
}

bool TierExperts::prompt_begin(cudaStream_t stream, std::string& err, bool drain_restore) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    if (p.tier->reads_open()) {
        if (!p.learn(err, /*wait_merge=*/false)) {
            p.fail(err);
            return false;
        }
        return p.ready(stream, err, /*window=*/false, drain_restore);
    }
    if (p.copies.active()) p.tables = false;
    if (!p.copies.release(stream, err)) return false;
    if (!p.ready(stream, err, /*window=*/false, drain_restore)) return false;
    if (!p.learn(err, /*wait_merge=*/false)) {
        p.fail(err);
        return false;
    }
    return true;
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
