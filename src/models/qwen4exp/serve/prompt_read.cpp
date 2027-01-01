// src/models/qwen4exp/serve/prompt_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/image_loan.hpp"
#include "admission.hpp"
#include "prompt_read.hpp"
#include "session.hpp"
#include "slot_read.hpp"
#include "tp_prompt_coord.hpp"

#include <system_error>
#include <unordered_set>

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;
}  // namespace

struct Engine::LoanEvents {
    LoanReturn& job;
    std::string error;
    bool copy_failed;

    // Snapshot the worker's error after acquiring done; reading its tail requires joining.
    explicit LoanEvents(LoanReturn& job)
        : job(job), copy_failed(job.done.load(std::memory_order_acquire) && !job.copy_error.empty()) {}

    bool failed() const { return copy_failed || !error.empty(); }
    void remember(cudaError_t status) {
        if (status == cudaSuccess) return;
        if (error.empty()) error = cudaGetErrorString(status);
        (void) cudaGetLastError();
    }

    serve_loans::LoanEvent query(size_t batch) {
        using serve_loans::LoanEvent;
        if (batch >= job.recorded.load(std::memory_order_acquire)) return LoanEvent::Pending;
        const cudaError_t status = cudaEventQuery(job.events[batch]);
        if (status == cudaSuccess) {
            // Retire the worker before the final batch can clear its entries.
            const size_t count = job.state.entries.size();
            if (loan_return_batch_end(batch * kLoanReturnBatch, count) == count) join();
            return LoanEvent::Landed;
        }
        if (status == cudaErrorNotReady) return LoanEvent::Pending;
        remember(status);
        return LoanEvent::Failed;
    }

    void join() {
        if (!job.worker.joinable()) return;
        job.worker.join();
        copy_failed = !job.copy_error.empty();
        if (!copy_failed || job.tail != nullptr) {
            const size_t recorded = job.recorded.load(std::memory_order_relaxed);
            cudaEvent_t last = job.tail;
            if (last == nullptr && recorded != 0) last = job.events[recorded - 1];
            if (last == nullptr) return;
            const cudaError_t status = cudaEventSynchronize(last);
            if (status == cudaSuccess) return;
            remember(status);
        }
        // A failed fence must not leave copies running against slots the next read can reuse.
        remember(cudaStreamSynchronize(job.stream));
    }
};

// The slots are lent just before the batched read. The synchronous return covers the paths that require the
// whole cache before their next window.
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool PromptRead::refill_issue(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    return p.cache->refill_queued(*rt_.srcp, p.lent, e);
}

bool PromptRead::refill_wait(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    // the table names the slots once the copies are there: a failure leaves the loan as it was, to be tried again
    if (!basalt::program::return_loan(p.lent, rt_.host_res, [&] { return p.cache->sync_queued(e); })) return false;
    p.lent_chunk = 0;
    return true;
}

bool PromptRead::refill_one(PfPart& p, std::string& e) {
    if (p.lent.empty()) return true;
    if (ov_copied) {
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
        p.lent.clear();
        p.lent_chunk = 0;
        ov_copied = false;
        return true;
    }
    return refill_issue(p, e) && refill_wait(p, e);
}

// the memory a read beside the decoding slots holds its buffers in, given back: Prefill exposes no wait for the
// prompt path's streams of its own, and another stream (a draft layer's K/V work during the read) may still read
// rows from the region
void PromptRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const basalt::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    rt_.repro_prompt_note(p.cache, 0);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool PromptRead::refill(std::string& e) {
    int64_t n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) ++n_parts;
    if (n_parts > 1) {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0) rt_.res_upload();
    ov_copied = false;
    return true;
}

bool Engine::begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist) {
    // Only the doorbell path is known to send a temporarily missing expert to the CPU. A multi-slot server
    // takes the async return too, but every window then waits for the return's full publication before it
    // routes (batch.cpp, solo.cpp), so no window sees a temporarily missing expert.
    LoanReturn& job = loan_return_;
    if (!loan_return_ready_ || !loan_part_complete_ || o.reproducible || o.adapt_swaps == 0 ||
        o.no_pool || o.diag_fixed_experts ||
        turns || !stages.empty() || peer.valid() || !xpeers.empty() || !ver.loan_cpu_misses() ||
        d_res == nullptr || p.cache != &xcache || p.own != nullptr || p.lent.empty() ||
        srcp != &src || ba_job || xq_stage != 0 || !pending.empty() || job.state.active() || job.residency_pending)
        return false;

    auto entries = p.lent;
    order_loan_return(entries, hist, prof_rank);
    // The order of unclaimed entries can change between batches. Keep each source keyed by expert.
    std::vector<const uint8_t*> blobs(host_res.size());
    for (const auto& [expert, slot] : entries) {
        const int64_t layer = expert / g.n_expert, id = expert % g.n_expert;
        const uint8_t* blob = src.resident_blob(layer, id);
        if (blob == nullptr || !src.pinned(layer, id) || xcache.device_slot(slot) == nullptr ||
            host_res[(size_t) expert] != basalt::core::kNotResident)
            return false;   // pageable or file-backed copies keep the synchronous path
        blobs[(size_t) expert] = blob;
    }

    const basalt::core::OnDevice on(0);
    if (job.stream == nullptr) {
        if (cudaStreamCreateWithFlags(&job.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const size_t batches = (entries.size() + kLoanReturnBatch - 1) / kLoanReturnBatch;
    job.events.reserve(batches);
    while (job.events.size() < batches) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        job.events.push_back(event);
    }
    job.state.begin(std::move(entries), host_res.size());
    job.recorded.store(0, std::memory_order_relaxed);
    job.done.store(false, std::memory_order_relaxed);
    job.stop_after_batch.store(false, std::memory_order_relaxed);
    job.lent_chunk = p.lent_chunk;
    job.part = &p;
    job.windows = 0;
    try {
        job.worker = std::thread([this, blobs = std::move(blobs)] {
            copy_loan_batches(blobs);
            loan_return_.done.store(true, std::memory_order_release);
        });
    } catch (const std::system_error&) {
        job.state.clear();
        return false;
    }
    p.lent.clear();
    p.lent_chunk = 0;
    basalt::log::info("basalt batch", "async loan return: %zu slots, batch %zu", job.state.entries.size(), kLoanReturnBatch);
    return true;
}

void Engine::copy_loan_batches(const std::vector<const uint8_t*>& blobs) {
    LoanReturn& job = loan_return_;
    if (const cudaError_t device = cudaSetDevice(0); device != cudaSuccess) {
        job.copy_error = cudaGetErrorString(device);
        return;
    }
    const auto& layout = basalt::kernels::cpu::expert_layout();
#ifdef BASALT_TEST_INJECTION
    // Test-only failure injection (BASALT_TEST_INJECTION builds only): BASALT_TEST_LOAN_FAIL_BATCH=N
    // fails the copies of batch N (0-based) as if a fill had errored there, for the multi-slot
    // loan-return regression test. Malformed values parse as unset, never as batch 0.
    static const long fail_batch = [] {
        const char* v = std::getenv("BASALT_TEST_LOAN_FAIL_BATCH");
        if (v == nullptr || *v == '\0') return -1L;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return (end != v && *end == '\0') ? parsed : -1L;
    }();
#endif
    auto fill = [&](int32_t expert, int32_t slot, const uint8_t* blob) {
        return xcache.fill_slot(slot, blob, job.stream, job.copy_error,
                                (int64_t) layout.blob_size(expert / g.n_expert, expert % g.n_expert));
    };
    size_t batch = 0;
    while (batch * kLoanReturnBatch < job.state.entries.size()) {
        if (job.stop_after_batch.load(std::memory_order_acquire)) break;
#ifdef BASALT_TEST_INJECTION
        if (static_cast<long>(batch) == fail_batch) {
            job.copy_error = "injected loan copy failure (BASALT_TEST_LOAN_FAIL_BATCH)";
            break;
        }
#endif
        if (!job.state.copy_batch(blobs, fill)) break;
        const cudaEvent_t event = job.events[batch];
        if (const cudaError_t record = cudaEventRecord(event, job.stream); record != cudaSuccess) {
            job.copy_error = cudaGetErrorString(record);
            break;
        }
        ++batch;
        job.recorded.store(batch, std::memory_order_release);
        if (const cudaError_t landed = cudaEventSynchronize(event); landed != cudaSuccess) {
            job.copy_error = cudaGetErrorString(landed);
            return;
        }
    }
    if (!job.copy_error.empty()) {
        // Fence the partial batch for draining, not for publication.
        (void) cudaGetLastError();
        const cudaEvent_t event = job.events[batch];
        if (cudaEventRecord(event, job.stream) == cudaSuccess) job.tail = event;
        else (void) cudaGetLastError();
    }
}

bool Engine::finish_loan_return(bool wait, std::string& e, bool allow_reloan) {
    LoanReturn& job = loan_return_;
    if (auto latched = latched_loan_return_error(wait, o.batch > 1, job.failed)) {
        e = *latched;
        return false;
    }
    if (!job.state.active() && !job.residency_pending) return true;
    const basalt::core::OnDevice on(0);
    if (wait && allow_reloan)
        if (const auto r = try_reloan_loan_return(e)) return *r;
    cudaError_t upload_error = cudaSuccess;
    auto upload = [&] {
        const cudaError_t status = res_put(d_res);
        job.residency_pending = status != cudaSuccess;
        if (job.residency_pending) {
            if (upload_error == cudaSuccess) upload_error = status;
            (void) cudaGetLastError();
        }
        return !job.residency_pending;
    };
    bool copy_failed = false;
    std::string copy_error_text;
    if (!job.state.active()) {
        if (upload()) return true;
    } else {
        LoanEvents events(job);
        const size_t total = job.state.entries.size();
        if (const auto restored = job.state.finish(wait, events, host_res, upload)) {
            const std::string& copy_error = job.copy_error.empty() ? events.error : job.copy_error;
            copy_failed = !copy_error.empty();
            copy_error_text = copy_error;
            if (copy_failed) job.failed = copy_error;
            if (!copy_error.empty() || upload_error != cudaSuccess) {
                basalt::log::warn("basalt batch", "async loan return: %zu/%zu slots landed; copies: %s; residency: %s",
                                  *restored, total, copy_error.empty() ? "ok" : copy_error.c_str(),
                                  upload_error == cudaSuccess ? "ok" : cudaGetErrorString(upload_error));
            } else {
                basalt::log::info("basalt batch", "async loan return: restored %zu slots, %zu windows before full publication",
                                  *restored, job.windows);
            }
            job.recorded.store(0, std::memory_order_relaxed);
            job.windows = 0;
            job.tail = nullptr;
            job.copy_error.clear();
        }
    }
    // A multi-slot window was promised the whole publication; a failed copy leaves experts missing, so the
    // turn fails instead of routing around them (the single-slot partial path still warns and continues).
    if (copy_failed) {
        if (auto latched = latched_loan_return_error(wait, o.batch > 1, copy_error_text)) {
            e = *latched;
            return false;
        }
    }
    if (!job.residency_pending) return true;
    e = std::string("expert loan residency: ") + cudaGetErrorString(upload_error);
    return false;
}

PromptHead Engine::prompt_head(bool beside) const {
    if (beside || !stages.empty() || !o.prefill_auto_fit) return PromptHead::None;
    const bool overlap_ple = !o.reproducible && shape_index() == kA3bShape &&
        ss.ple.ready() && ss.ple.table && ss.ple.table->mode() == basalt::kernels::PleIo::Direct &&
        xcache.slots() < g.n_layers * g.n_expert && src.complement_ready() && !pf_parts.empty() &&
        can_overlap_ple(o.gpus.mode, src.resident_bytes(), src.pinned_bytes(), src.resident_backed_top(),
                        xcache.full_slots() - pf_parts.front().first) && sp.uses_fused_fp4(kHeadChunk / 2);
    return overlap_ple ? PromptHead::OverlapPle : PromptHead::LongOnly;
}

uint64_t Engine::read_room_wanted(int64_t tokens) {
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0) return 0;
    // A part the verify windows read lays out no prompt buffers.
    if (tokens <= o.short_read) return 0;
    // A parked conversation only releases room for the prompt above the held KV floor.
    if (!park_frees_vram(0)) return 0;
    return own_chunk_shortfall(admission_chunk(tokens, read_cap(), prompt_head(false)), tokens).value_or(0);
}

// What a cold prompt of `prompt_tokens` tokens (backing up to `positions` positions; 0 before a read) needs from
// unripe idle slots (`idle[0..n_idle)`) so backing and lending do not shrink the prompt chunk, hit the cache floor,
// or collapse the live expert cache by more than half. 0 when the read runs cleanly beside those idle slots.
uint64_t Engine::slot_preempt_room_wanted(int b, int64_t positions, int64_t prompt_tokens,
                                          const basalt::model::ModelSession* const* idle, int n_idle) {
    if (kv_floor <= 0 || prompt_tokens <= 0) return 0;
    const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    uint64_t want = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        if (!sd.cache->segmented()) continue;
        const basalt::core::SessionState& u = stage_state((size_t) k, b);
        int64_t add = 0;
        int64_t read_new = 0;
        if (positions > 0 && (o.batch <= 0 || cells_needed(u, positions) > basalt::core::session_kv_cells(u))) {
            const int64_t had = basalt::core::session_kv_cells(u);
            const int64_t need_cells = cells_needed(u, positions);
            const int64_t cells = o.batch > 0
                ? slot_cells(u, positions)
                : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
            add = std::max<int64_t>(0, kv_fresh_bytes(sd, u, cells));
            read_new = std::max<int64_t>(0, need_cells - had);
        }
        if (add == 0 && !park_frees_vram(k)) continue;
        // Reclaimable physical VRAM held by unripe idle slots on this side (deduplicated against `u` and each other).
        std::unordered_set<unsigned long long> seen;
        (void) basalt::core::session_kv_unique_mapped_bytes(u, seen);
        uint64_t other_kv = 0;
        if (idle != nullptr && n_idle > 0) {
            for (int i = 0; i < n_idle; ++i) {
                const auto* s_idle = dynamic_cast<const Session*>(idle[i]);
                if (s_idle == nullptr || &s_idle->e_ != this) continue;
                const basalt::core::SessionState& other = stage_state((size_t) k, s_idle->slot());
                if (&other != &u) other_kv += basalt::core::session_kv_unique_mapped_bytes(other, seen);
            }
        } else if (o.batch > 1 && (size_t) k < bslot_ss.size()) {
            for (const auto& sp_slot : bslot_ss[(size_t) k])
                if (sp_slot.get() != &u) other_kv += basalt::core::session_kv_unique_mapped_bytes(*sp_slot, seen);
        }
        if (other_kv == 0) continue;
        // Pages returned into a held KV floor offset `add` directly; only pages above the floor return to driver VRAM.
        uint64_t gain = other_kv;
        if ((size_t) k < kv_pools.size() && kv_pools[(size_t) k]->reservoir.active() &&
            kv_pools[(size_t) k]->reservoir.floor_bytes() > 0) {
            const uint64_t owned_b = kv_pools[(size_t) k]->reservoir.owned_bytes();
            const uint64_t floor_b = kv_pools[(size_t) k]->reservoir.floor_bytes();
            const uint64_t above_floor = owned_b > floor_b ? owned_b - floor_b : 0;
            const uint64_t to_vram = std::min(other_kv, above_floor);
            const uint64_t to_floor = other_kv - to_vram;
            gain = to_vram + std::min<uint64_t>(to_floor, (uint64_t) add);
        }
        if (gain == 0) continue;
        const basalt::core::OnDevice on(sd.dev);
        const int64_t room = read_kv_vram_room(k, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom());
        const int64_t mapped = sd.cache->mapped_bytes();
        const int64_t full_b = sd.cache->full_bytes();
        const auto project_slots = [&](int64_t delta) -> int64_t {
            if (delta < 0) {
                const int64_t keep = std::max<int64_t>(0, (mapped + delta) / gran * gran);
                return sd.cache->slots_after_shrink(keep);
            }
            return sd.cache->slots_within(mapped + delta);
        };
        const int64_t gain_i = (int64_t) std::min<uint64_t>(gain, (uint64_t) (std::numeric_limits<int64_t>::max() / 4));
        const int64_t slots_after = project_slots(room - add);
        const int64_t slots_best = project_slots(room + gain_i - add);
        int64_t want_chunk = 0, chunk_after = 0;
        if (prompt_tokens > o.short_read) {
            const PfPart* part = nullptr;
            for (const PfPart& p : pf_parts)
                if (p.cache == sd.cache) part = &p;
            if (part != nullptr && part->first >= 0) {
                int64_t c_best = 0;
                (void) loan_plan(*part, slots_best, c_best);
                (void) loan_plan(*part, slots_after, chunk_after);
                want_chunk = admission_chunk(prompt_tokens, c_best, prompt_head(false));
            }
        }
        const int64_t base_floor = cache_floor_slots_side(sd);
        const int64_t split_floor = k == 0 && o.batch > 1 ? split_floor_slots() : 0;
        const int peers = k == 0 && o.batch > 1 ? peers_with_cells(sd, u) : 0;
        const int64_t floor_slots = admission_floor_slots(base_floor, split_floor, read_new, kReadCells, peers);
        if (prompt_preempt_needed(prompt_tokens, o.short_read, kReadCells, add, room, sd.cache->slots(),
                                  slots_after, slots_best, floor_slots, want_chunk, chunk_after)) {
            const int64_t free_room = std::max<int64_t>(0, room);
            const uint64_t shortfall = add > free_room
                ? (uint64_t) (add - free_room)
                : (uint64_t) std::max<int64_t>(1, full_b - mapped);
            want = std::max(want, shortfall);
        }
    }
    return want;
}

std::optional<uint64_t> Engine::own_chunk_shortfall(int64_t chunk, int64_t tokens) {
    if (pf_parts.empty()) return 0;
    if (pf_parts.size() != 1 || !stages.empty()) return std::nullopt;
    if (pf_parts[0].first < 0) return 0;
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    if (keep_loan) return std::nullopt;
    PfPart& p = pf_parts[0];
    const basalt::core::OnDevice on(p.dev);
    const uint64_t need =
        chunk > 0 ? basalt::prefill::Prefill::bytes_needed(g, *p.ses, chunk, false, p.wt, p.lb, p.le) : 0;
    if (need == 0) return std::nullopt;
    // a held region passes unless a read of several chunks may have taken it with the one-chunk headroom
    if (p.own_bytes >= need && (o.batch > 1 || tokens <= chunk)) return 0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return std::nullopt;
    }
    // the held region goes back before a bigger one is taken (lend), so its bytes count as free
    const uint64_t free_now = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) +
                           own_headroom(o.batch, tokens, chunk);
    return own_buffers_fit(free_now, floor, need) ? 0 : floor + need - std::min<uint64_t>(free_now, floor + need);
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool PromptRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head) {
    // As at the chunk boundaries: the latch is drained so an error is named where it was first seen, and the
    // read fails on it.
    if (!basalt::core::cuda_drain_error("an error was first seen at the prompt read's lend")) {
        e = "a CUDA error was pending at the prompt read's lend";
        return false;
    }
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = false;   // a read owns the card: the slots wait for it (the shared engine reads one prompt at a time)
    if (rt_.pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    // Idle conversations parked for this read still back their cells, because a loan was out. A part longer than the loan's
    // chunk gives the loan back and takes that room before it plans its own.
    if (rt_.stages.empty() && tokens > rt_.o.prefill_chunk && rt_.trims_due()) {
        if (!refill(e)) return false;
        rt_.trims_due_apply();
        rt_.room_take();
    }
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    basalt::prefill::Prefill::set_ring_depth(beside_ ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    int64_t cap = rt_.read_cap();
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and, where the RAM copy backs lent slots, takes only slots whose expert has one (a lent slot is then
    // refilled from RAM, never read from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
    if (beside_)
        loan_lim = serve_loans::beside_loan_limit(rt_.kLendCapDecoding, rt_.src.complement_ready() && rt_.o.lent_backed,
                                                  rt_.src.resident_backed_top(), rt_.xcache.full_slots() - rt_.xcache.slots());
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, rt_.prompt_head(beside_));
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    // the loans lie in every loaned part's cache for the shared chunk relend() chose (the least over the parts): a read
    // never asks for a bigger one
    bool loaned = false;
    for (const PfPart& p : rt_.pf_parts) loaned = loaned || p.first >= 0;
    const int64_t want = loaned && rt_.o.prefill_chunk > 0 ? std::min<int64_t>(want_full, rt_.o.prefill_chunk) : want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    const int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(want);
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - rt_.part_slots(p, want)));
        // A read lends nothing when the card has room for its buffers of its own: its layout then sits outside the
        // cache, so no expert leaves its slot, nothing is refilled after the prompt and every window computes it
        // where it lies.  (The loan's guard, `move_routed_below`, needs the adaptive tier's usage table, which does not exist
        // when every expert is resident - the same case in which the card has room.)  One prompt path only: with
        // stages the read is exclusive and lends as idle.
        if (!keep_loan && (beside_ || rt_.stages.empty()) && rt_.pf_parts.size() == 1) {
            const basalt::core::OnDevice on_own(p.dev);
            // the exact bytes of this chunk's layout at the ring depth set above (`part_slots` rounds them to slots)
            const uint64_t need = basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want, false, p.wt, p.lb, p.le);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = false;
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + own_headroom(rt_.o.batch, tokens, want);
            // a bigger region than the part holds: the held one goes back first, so its bytes count as free below
            // (the prompt path is idle inside `lend`, and `relayout` needs nothing of an earlier layout)
            // With one slot a held region may come from a part of one chunk: a longer part tests the free memory again.
            if (p.own != nullptr && (p.own_bytes < need || (rt_.o.batch <= 1 && tokens > want))) free_own(p);
            if (p.own_bytes < need) {
                void* ptr = nullptr;
                mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                if (!mem_read) (void) cudaGetLastError();   // a refused read of the free memory: this code's own error
                const bool room = mem_read && own_buffers_fit((uint64_t) free_b, own_floor, need);
                bool kept = false;
                if (room) {
                    kept = cudaMalloc(&ptr, (size_t) need) == cudaSuccess;
                    if (!kept) (void) cudaGetLastError();   // a refused malloc: this code's own error
                }
                if (kept) {
                    p.own = ptr;
                    p.own_bytes = need;
                    rt_.repro_prompt_note(p.cache, (uint64_t) need);
                    basalt::log::info("basalt batch", "a read keeps its buffers in %.2f "
                                         "GiB of memory of its own and lends no cache slot",
                                      (double) need / 1073741824.0);
                }
            }
            if (p.own != nullptr) {   // the region holds this chunk: the layout sits on it
                // the adaptive tier's copies in flight land before the read starts, as on the loan path
                rt_.ba_join();
                if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
                // an earlier part of this prompt was read alone with a loan out: it goes back, table and all
                if (!p.lent.empty()) {
                    if (!refill_one(p, e)) return false;
                    rt_.res_upload();
                }
                if (!p.own_now || want != p.sp->chunk() || p.sp->ring_depth() != ring_now) {
                    if (!p.sp->relayout(want, p.own, need, e)) {
                        // the layout did not bind on the region: the read lends cache slots below
                        basalt::log::warn("basalt batch", "a read cannot lay its buffers "
                                             "out in memory of its own (%s): lending cache slots", e.c_str());
                        free_own(p);
                        e.clear();
                    } else {
                        p.own_now = true;
                        p.first_now = -1;   // no cache layout: the next loan from the cache always relayouts
                    }
                }
                if (p.own_now) {
                    p.lent_chunk = 0;
                    continue;   // nothing is lent: no table entry moves, nothing to upload, no slot to move out
                }
            }
            // the card has no room for the buffers, or their layout did not bind: the read lends cache slots below
            // the line below carries the sizes: a refused read of the free memory shows 0.00 and must leave no error
            if (!mem_read && basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
            basalt::log::info("basalt batch", "a read lends cache slots for a part of "
                                 "%lld tokens (chunk %lld): its buffers need %.2f GiB, %.2f GiB is free and %.2f GiB "
                                 "of it stays free",
                              (long long) tokens, (long long) want, (double) need / 1073741824.0,
                              (double) free_b / 1073741824.0, (double) own_floor / 1073741824.0);
        }
        std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
        if (!p.lent.empty()) {
            // a re-plan (relend: the cache shrank or grew) leaves first_now at -1: the old layout may sit in unmapped slots
            if (want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied && p.first_now == first &&
                (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): they join the new loan's list after the refill, and
            // their table entries stay kNotResident the whole time - an upload between here and the
            // marking loop (xq_drain's) would advertise prompt-buffer bytes as expert weights
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            const bool had_back = !p.lent.empty();
            const bool refilled = refill_one(p, e);
            for (const auto& t : again) p.lent.emplace_back(t);
            if (!refilled) return false;
            // refill_one restores the returned slots in host_res; upload d_res even if the shrunk
            // tail lends no new slots (all remaining slots in `again` were already kNotResident).
            if (had_back) any = true;
        }
        const basalt::core::OnDevice on(p.dev);
        const bool ram_tail_ok =
            rt_.srcp != &rt_.src || (rt_.src.complement_ready() && rt_.src.resident_backed_top() > 0);
        const bool move_routed =
            beside_ ||
            (rt_.read_others_ &&
             keep_between_loan(rt_.o.reproducible, rt_.o.diag_fixed_experts, rt_.o.adapt_swaps, rt_.turns,
                               !rt_.stages.empty(), rt_.peer.valid(), !rt_.xpeers.empty(), rt_.tp.active, rt_.o.no_pool,
                               rt_.ver.loan_cpu_misses(), rt_.pf_parts.size(), true, p.own != nullptr, ram_tail_ok));
        if (move_routed && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            rt_.ba_join();   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now) {
            // the layout straddles [device_slot(first), +part_bytes): the cache's mapped extent must
            // cover the whole span - a shrunk tail's slots keep their addresses but hold no segments
            const uint64_t off = (uint64_t) p.cache->bytes_of(first);
            const uint64_t span = rt_.part_bytes(p, first);
            if (off + span > (uint64_t) p.cache->mapped_bytes()) {
                e = "the prompt buffers do not fit the cache's mapped extent: slot " + std::to_string(first) +
                    " starts at " + std::to_string(off) + " bytes, the span is " + std::to_string(span) +
                    " bytes and " + std::to_string(p.cache->mapped_bytes()) + " are mapped";
                return false;
            }
            if (!p.sp->relayout(want, p.cache->device_slot(first), span, e)) return false;
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
        }
        for (int64_t l = p.lb; l < p.le; ++l)              // this participant's layers only
            for (int64_t ex = 0; ex < rt_.g.n_expert; ++ex) {
                const size_t i = (size_t) (l * rt_.g.n_expert + ex);
                if (rt_.host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, rt_.host_res[i]);
                    rt_.host_res[i] = basalt::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want;
    }
    if (any) rt_.res_upload();
    return true;
}


bool PromptRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [this, &head](const float* R_rows_in, int64_t T, int64_t p0, std::string& ce) -> bool {
        const float* R_rows = R_rows_in;
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = ids[(size_t) (p0 + t + 1)];
        // a layer split's rows sit on the last stage's card, maybe in its cache's elastic tail: VMM memory only that
        // card may read, and these cards have no peer access, so the drafter on CUDA0 gets them through pinned host
        // memory (the prompt path synchronised the stage's stream before this call).  The drafter reads only the rows
        // from its window on: the rows before it (cut to whole prefill groups) are never read, so they are not copied;
        // the rest go over in blocks through one pinned buffer, cut at the same group boundaries as one call would use.
        bool bounced = false;
        const int owner = rt_.mtp_store_for_slot(slot_);
        const int64_t first_needed = rt_.mtp.prompt_first_needed(last + 1);
        if (rt_.multi_gpu && rt_.mtp_on && !rt_.stages.empty()) {
            static constexpr int64_t kBounceRows = 2048;   // a multiple of the prefill group (kVerifySegMaxT at most)
            static_assert(kBounceRows % basalt::kernels::kVerifySegMaxT == 0, "a block holds whole prefill groups");
            // the bounced prefill runs the drafter's prefill graphs too: the base table, as below
            const bool ok = drafter_prefill_at_base(rt_.vis_sel_off_,
                [&](int32_t off) { rt_.vis_table_shift(off); },
                [&] {
                    const int64_t HCN = (int64_t) rt_.g.hc * rt_.g.n_embd;
                    const int64_t G = rt_.mtp.prefill_group();
                    const int64_t r0 = basalt::core::split_bounce_first_row(first_needed, p0, T, G);
                    if (r0 > 0 && !rt_.mtp.prefill_store(owner, R_rows_in, nxt.data(), r0, p0, ce, first_needed))
                        return false;   // skipped rows are never dereferenced
                    const int64_t blk = kBounceRows / G * G;
                    const size_t cap = (size_t) (kBounceRows * HCN) * sizeof(float);
                    if (cap > rt_.rows_host_bytes_) {
                        if (rt_.rows_host_ != nullptr) cudaFreeHost(rt_.rows_host_);
                        rt_.rows_host_ = nullptr;
                        rt_.rows_host_bytes_ = 0;
                        if (cudaHostAlloc(&rt_.rows_host_, cap, cudaHostAllocPortable) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ce = "mtp prefill: pinned memory for the relayed rows refused";
                            return false;
                        }
                        rt_.rows_host_bytes_ = cap;
                    }
                    // one bounce buffer serves every block: reusing rows_host_ relies on prefill_cur's cudaStreamSynchronize(cs_),
                    // which ends each block's prefill before the next block's copy writes the buffer
                    for (int64_t off = r0; off < T; off += blk) {
                        const int64_t n = std::min<int64_t>(blk, T - off);
                        const size_t nbytes = (size_t) (n * HCN) * sizeof(float);
                        {
                            const basalt::core::OnDevice on(rt_.stages.back()->dev);
                            if (cudaMemcpy(rt_.rows_host_, R_rows_in + (size_t) (off * HCN), nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ce = "mtp prefill: copying the rows off the last stage failed";
                                return false;
                            }
                        }
                        if (!rt_.mtp.prefill_store(owner, static_cast<const float*>(rt_.rows_host_), nxt.data() + off,
                                                   n, p0 + off, ce, first_needed)) return false;
                    }
                    return true;
                });
            if (!ok) return false;
            bounced = true;
        }
        if (!ce.empty()) return false;
        if (rt_.mtp_on && !bounced) {
            const auto set_table = [&](int32_t off) { rt_.vis_table_shift(off); };
            if (!rt_.multi_gpu) {
                if (!prompt_draft_kv_write(rt_.sp, rt_.mtp, owner, first_needed, R_rows, nxt.data(), T, p0, ce,
                                           rt_.vis_sel_off_, set_table)) return false;
            } else if (!drafter_prefill_at_base(rt_.vis_sel_off_, set_table,
                           [&] { return rt_.mtp.prefill_store(owner, R_rows, nxt.data(), T, p0, ce, first_needed); })) return false;
        }
        if (rt_.df_on) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const int64_t nt = head.dflash2_tap_rows(T);
            const int64_t tail = p0 + T - nt;
            if (nt < T) rt_.dflash2.skip_prompt_gap(rt_.df_read_sess, tail);
            const basalt::core::OnDevice on_df(0);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, 0, (int) nt, tail, nullptr, ce,
                                    rt_.multi_gpu ? head.last_dflash2_taps() : nullptr))
                return false;
        }
        if (rt_.dm_on) {   // the DMTP drafter's context: the same chunk rows
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            if (!rt_.dmtp.commit(1, rt_.df_read_sess, 0, (int) nt, p0 + T - nt, nullptr, ce)) return false;
        }
        if (progress_) progress_(p0 + T);
        basalt::core::progress_at("reading the prompt (batched), done up to token", p0 + T);
        basalt::core::progress_beat();
        return true;
    };
    head.on_chunk_needs_rows = rt_.mtp_on;
    // beside the windows the drafters' prompt lane and the progress run on the serving thread, after the chunk's stream
    if (rt_.mail_.on()) {
        head.on_chunk = [this, &on_chunk](const float* R_rows, int64_t T, int64_t p0, std::string& ce) {
            bool ok = false;
            rt_.mail_.run([&] { ok = on_chunk(R_rows, T, p0, ce); });
            return ok;
        };
    } else {
        head.on_chunk = on_chunk;
    }
    SplitPlan split;
    bool ok = false;
    rt_.mail_.run([&] {   // the loan, or the region of its own, is laid out on the serving thread
        split = split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
        ok = lend(b0 - a0, e, split.chunk, split.head);
        // the layers may start as soon as this job ends: said here, on the serving thread, so that no window it runs next
        // shrinks the expert cache before the worker is seen to be busy
        bool lent = false;
        for (const PfPart& p : rt_.pf_parts) lent = lent || !p.lent.empty();
        // backing the slot's cells just before may have shrunk the cache: with an expert out, the windows wait for the layers
        const bool home = experts_home(rt_.host_res, 0, rt_.g.n_layers * rt_.g.n_expert);
        if (rt_.mail_.on() && ok && split.chunk <= 0 && !lent && home) rt_.beside_busy_.store(true, std::memory_order_release);
    });
    bool ran = true;
    if (ok) {
        if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else ok = read_part(a0, b0, e);
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            basalt::log::warn("basalt serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    head.on_chunk = nullptr;
    head.on_chunk_needs_rows = true;
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool PromptRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    if (rt_.tp.active) {
        rt_.tp_recover(true);
        // Run Rank 0 and Rank 1 concurrently over the FULL prompt [a0, b0) so async next-chunk PLE prefetching
        // overlaps GPU compute, while synchronizing cancellation at every chunk/layer boundary via `TpChunkBarrier`
        // and sharing Rank 0's gathered PLE rows with Rank 1 via `TpPleShare` (zero duplicate SSD reads).
        basalt::prefill::TpPleShare ple_share;
        const auto stop_fn = rt_.sp.should_stop;
        rt_.sp.set_tp_ple_share(&ple_share);
        rt_.tp.sp.set_tp_ple_share(&ple_share);
        rt_.tp.sp.embd_rows = rt_.sp.embd_rows;
        rt_.tp.sp.set_head_chunk(0);
        rt_.sp.set_head_chunk(0);
        struct Restore {
            basalt::prefill::Prefill& sp0;
            basalt::prefill::Prefill& sp1;
            std::function<bool()> fn;
            ~Restore() {
                sp0.set_tp_ple_share(nullptr);
                sp1.set_tp_ple_share(nullptr);
                sp0.should_stop = std::move(fn);
                sp1.should_stop = nullptr;
                sp1.embd_rows = nullptr;
            }
        } restore{rt_.sp, rt_.tp.sp, stop_fn};

        const int64_t total = b0 - a0;
        return run_tp_prompt_pair(
            stop_fn,
            [this](auto&& fn) { rt_.tp.pf_runner.run(std::forward<decltype(fn)>(fn)); },
            [this] { rt_.tp.pf_runner.join(); },
            [this, a0, total](const std::function<bool()>& sync_stop, std::string& e0) {
                rt_.sp.should_stop = sync_stop;
                return rt_.sp.run(ids + a0, total, a0, e0);
            },
            [this, a0, total](const std::function<bool()>& sync_stop, std::string& e1) {
                const basalt::core::OnDevice on1(rt_.tp.dev);
                rt_.tp.sp.should_stop = sync_stop;
                return rt_.tp.sp.run(ids + a0, total, a0, e1);
            },
            [&ple_share] { ple_share.abort(); },
            [this](int rank) { basalt::kernels::tp_sync_abort(rt_.tp.pf_sync[rank]); },
            [this](std::string& drain_err) {
                const cudaError_t s0 = cudaDeviceSynchronize();
                cudaError_t s1 = cudaSuccess;
                {
                    const basalt::core::OnDevice on1(rt_.tp.dev);
                    s1 = cudaDeviceSynchronize();
                }
                if (s0 != cudaSuccess || s1 != cudaSuccess) {
                    drain_err = std::string("TP=2 prefill cancel drain: ") +
                                cudaGetErrorString(s0 != cudaSuccess ? s0 : s1);
                    return false;
                }
                return true;
            },
            e);
    }
    if (rt_.mail_.on()) {
        // beside the windows: the layers run on this thread over buffers of the read's own, with no CPU pool (the windows'
        // own). A read that had to lend cache slots, or found an expert out of the cache, runs on the serving thread instead,
        // the windows waiting for it.
        if (!rt_.beside_busy_.load(std::memory_order_acquire)) {   // (set with the loan, in read)
            bool ok = false;
            rt_.mail_.run([&] { ok = rt_.sp.run(ids + a0, b0 - a0, a0, e); });
            return ok;
        }
        const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
        rt_.beside_busy_.store(false, std::memory_order_release);
        return ok;
    }
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    rt_.sp.stage_reserve_bytes = ((uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20) + rt_.pool_headroom();
    const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    return ok;
}

void Engine::release_kept_own() {
    // a read claims its slot before it can lend a kept region, so the reclaim is ordered against the claim: swap the
    // regions out under the claim's lock - a read that claims after this finds them gone and lends fresh ones - then
    // give them back off the lock, where the device sync and the free run.
    struct Freed { void* ptr; int dev; const basalt::core::ExpertCache* cache; };
    std::vector<Freed> freed;
    if (!reading_claims.reclaim_if_no_read([&] {
            for (PfPart& p : pf_parts) {
                if (p.own == nullptr) continue;
                freed.push_back({p.own, p.dev, p.cache});
                p.own = nullptr;
                p.own_bytes = 0;
                p.own_now = false;
                p.first_now = -1;   // laid out again at the next loan
            }
        })) return;
    for (const Freed& f : freed) {
        const basalt::core::OnDevice on(f.dev);
        (void) cudaDeviceSynchronize();
        (void) cudaFree(f.ptr);
        repro_prompt_note(f.cache, 0);
    }
}

bool PromptRead::finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own) {
    // A stopped or failed read returns without Run::finish()'s stream syncs, and the loan return overwrites its
    // buffers from the legacy stream, which does not wait for non-blocking streams: drain first.  A completed
    // single-card read has synchronised its streams, so it keeps the async return's overlap.
    if (!rt_.loan_part_complete_ || !rt_.stages.empty() || rt_.pf_parts.size() > 1) {
        for (PfPart& p : rt_.pf_parts) {
            if (p.lent.empty()) continue;
            // a -1 part is CUDA0, whose number startup captured: the thread may sit on a stage's device
            const basalt::core::OnDevice on(p.dev >= 0 ? p.dev : rt_.home_dev());
            // an ordinary split read's drain is steady-state traffic and stays quiet; an unfinished read's is
            // named - the line is the witness that the device was drained before the loan went back
            if (!rt_.loan_part_complete_)
                basalt::log::info("basalt batch", "draining the device before a stopped or failed read's loan goes back");
            const cudaError_t s = cudaDeviceSynchronize();
            if (s != cudaSuccess) {
                e = std::string("the read's own work, before the loan return: ") + cudaGetErrorString(s);
                return false;
            }
        }
    }
    if (!(rt_.pf_parts.size() == 1 && rt_.begin_loan_return(rt_.pf_parts[0], hist)) && !refill(e)) return false;
    rt_.loan_part_complete_ = false;
    // a read's own memory goes back: the elastic KV prices its ceiling on the free VRAM, so between requests it must not hold any
    if (release_own && !rt_.keep_own_)
        for (PfPart& p : rt_.pf_parts) free_own(p);
    return true;
}

std::optional<bool> Engine::try_reloan_loan_return(std::string& e) {
    LoanReturn& job = loan_return_;
    if (o.batch > 1 || !job.state.active() || job.residency_pending || pf_parts.size() != 1 ||
        job.part == nullptr || job.part != &pf_parts[0] || job.lent_chunk <= 0 || !job.failed.empty() ||
        !job.copy_error.empty())
        return std::nullopt;
    const int64_t chunk = job.lent_chunk;
    const size_t total = job.state.entries.size();
    job.stop_after_batch.store(true, std::memory_order_release);
    if (job.worker.joinable()) job.worker.join();
    const cudaError_t sync = cudaStreamSynchronize(job.stream);
    if (sync != cudaSuccess && job.copy_error.empty()) job.copy_error = cudaGetErrorString(sync);
    if (sync != cudaSuccess || !job.copy_error.empty()) {
        (void) cudaGetLastError();
        job.stop_after_batch.store(false, std::memory_order_release);
        return std::nullopt;
    }
    const size_t landed =
        serve_loans::loan_return_landed_entries(job.recorded.load(std::memory_order_acquire), total);
    std::vector<LentEntry> keep = job.state.finish_partial(landed, host_res, pf_parts[0].cache->slots());
    const cudaError_t up = res_put(d_res);
    job.residency_pending = up != cudaSuccess;
    pf_parts[0].lent = std::move(keep);
    pf_parts[0].lent_chunk = pf_parts[0].lent.empty() ? 0 : chunk;
    const size_t kept = pf_parts[0].lent.size();
    job.recorded.store(0, std::memory_order_relaxed);
    job.windows = 0;
    job.tail = nullptr;
    job.lent_chunk = 0;
    job.part = nullptr;
    job.stop_after_batch.store(false, std::memory_order_release);
    if (job.residency_pending) {
        (void) cudaGetLastError();
        e = std::string("expert loan residency: ") + cudaGetErrorString(up);
        return false;
    }
    basalt::log::info("basalt batch", "async loan return: published %zu/%zu slots at batch boundary, %zu left lent",
                      landed, total, kept);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
