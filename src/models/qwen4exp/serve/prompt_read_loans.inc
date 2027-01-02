// src/models/qwen4exp/serve/prompt_read_loans.inc - PromptRead refill and Engine loan-return helpers extracted from prompt_read.cpp.
#pragma once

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
        if (blob == nullptr || !src.pinned_logical(layer, id) || xcache.device_slot(slot) == nullptr ||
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
        can_overlap_ple(o.gpus.mode, src.resident_bytes(), src.pinned_bytes_logical(), src.resident_backed_top(),
                        xcache.full_slots() - pf_parts.front().first) && sp.uses_fused_fp4(kHeadChunk / 2);
    return overlap_ple ? PromptHead::OverlapPle : PromptHead::LongOnly;
}

std::optional<bool> Engine::try_reloan_loan_return(std::string& e) {
    LoanReturn& job = loan_return_;
    if (o.batch > 1 || !job.state.active() || job.residency_pending || pf_parts.size() != 1 ||
        job.part == nullptr || job.part != &pf_parts[0] || job.lent_chunk <= 0 || !job.failed.empty())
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
