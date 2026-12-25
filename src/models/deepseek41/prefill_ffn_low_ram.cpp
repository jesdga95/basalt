// src/models/deepseek41/prefill_ffn_low_ram.cpp - PrefillFfnImpl with --low-ram: a layer's routed experts while the
// drives, the bus and the card all work.
//
// A prompt's layer needs most of its experts, and more of them come from the drives and over the bus than the card can
// wait for. So nothing here waits for a whole step: the drives read ahead (PromptReads), and the bus carries the next
// layer's likely experts into a pool of card slots while its attention runs. What likely means comes from that layer's
// router, run on this layer's input (`h_next_`). Once the routing is known, the experts already on the card run first, then
// the others in the order they arrive. The products and their rows are those of routed(); only their order differs.
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <chrono>

namespace basalt::models::deepseek41 {

namespace {

constexpr int kBatch = 8;          // experts of one copy batch
constexpr int kFlying = 3;         // copy batches queued ahead of the routing: a landed guess waits behind no more than these
constexpr int kLeastLaunch = 12;   // experts that make a launch worth its overhead while more are on their way

// A launch's table: the experts' two weight pointers, the bounds of their rows, the rows' tokens.
constexpr size_t kTokensAt = (2 * kStageExperts * sizeof(void*) + (kStageExperts + 1) * 4 + 15) / 16 * 16;
constexpr size_t table_bytes(int rows) { return kTokensAt + ((size_t) rows * 4 + 15) / 16 * 16; }

bool ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: staging prompt experts: ") + cudaGetErrorString(rc);
    return false;
}

}  // namespace

bool pooled_prompts(const DsModel& m) {
    if (!m.low_ram() || m.pack().experts.empty()) return false;
    for (const ExpertLayer& e : m.pack().experts)
        if (layer_is_exl3(e) || e.has_per_expert() || !direct_weights(e, m.geo())) return false;
    return true;
}

bool PrefillFfnImpl::open_pool(std::string& err) {
    pool_.clear();
    for (const Stage& b : stage_)
        for (int q = 0; q < kStageExperts; ++q) pool_.push_back({b.blobs + slot_ * (size_t) q, -1, 0});
    const int more = prefillp::pool_experts(cap_);
    if (more > 0) {
        uint8_t* p = nullptr;
        if (!dev(p, slot_ * (size_t) more)) {
            err = "out of memory for the prefill expert buffers";
            return false;
        }
        for (int q = 0; q < more; ++q) pool_.push_back({p + slot_ * (size_t) q, -1, 0});
    }
    for (Launch& l : launches_) {
        if (!pin(l.host, table_bytes((int) max_rows_)) || !dev(l.dev, table_bytes((int) max_rows_)) ||
            cudaEventCreateWithFlags(&l.done, cudaEventDisableTiming) != cudaSuccess) {
            err = "out of memory for the prefill launch tables";
            return false;
        }
    }
    for (cudaEvent_t& e : batch_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "deepseek41: cannot create a CUDA event";
            return false;
        }
    for (int i = (int) pool_.size() - 1; i >= 0; --i) free_slots_.push_back(i);
    return true;
}

void PrefillFfnImpl::close_pool() {
    for (Launch& l : launches_)
        if (l.done) cudaEventDestroy(l.done);
    for (cudaEvent_t e : batch_ev_)
        if (e) cudaEventDestroy(e);
}

PromptReads::Blob PrefillFfnImpl::file_blob(int tl, int e) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + tl)];
    return {tl * g_.n_expert + e, m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes, el.blob_bytes, false};
}

// What layer `tl` may route to, likeliest first: what the forecast over `forecast` tokens names, what the last prompts and
// chunks used, then by the profile. The file's go to the drives now, the forecast ones of RAM to the bus when it is free.
void PrefillFfnImpl::guess_layer(int tl, int forecast) {
    guess_layer_ = tl;
    guess_ram_.clear();
    const float* const used = &m_.prompt_host().file_use[(size_t) tl * g_.n_expert];
    std::vector<float> score(used, used + g_.n_expert);   // under 2
    for (int i = 0; i < forecast * g_.n_used; ++i)
        if (const int e = h_next_[i]; e >= 0 && e < g_.n_expert) score[(size_t) e] += 2.f;
    const float likely = forecast > 0 ? 2.f : 1.f;
    std::vector<int> file;
    for (int r = 0; r < g_.n_expert; ++r) {
        const int e = tier_->ranked(tl, r);
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (src.dev) continue;
        if (!src.pinned) file.push_back(e);
        else if (score[(size_t) e] >= likely) guess_ram_.push_back(e);
    }
    const auto better = [&](int a, int b) { return score[(size_t) a] > score[(size_t) b]; };
    std::stable_sort(file.begin(), file.end(), better);
    std::stable_sort(guess_ram_.begin(), guess_ram_.end(), better);
    std::vector<PromptReads::Blob> blobs;
    for (int e : file) {
        blobs.push_back(file_blob(tl, e));
        blobs.back().likely = score[(size_t) e] >= likely;
    }
    files_->guess(blobs);
}

// A free slot of the pool, -1 when none is; with `wait` the oldest launch is waited for.
int PrefillFfnImpl::free_slot(bool wait) {
    while (launch_done_ < launch_n_ && (free_slots_.empty() || cudaEventQuery(launches_[launch_done_ % kLaunches].done) == cudaSuccess)) {
        Launch& l = launches_[launch_done_ % kLaunches];
        if (cudaEventQuery(l.done) != cudaSuccess) {
            if (!wait) return -1;
            cudaEventSynchronize(l.done);
        }
        free_slots_.insert(free_slots_.end(), l.slots.begin(), l.slots.end());
        l.slots.clear();
        ++launch_done_;
    }
    if (free_slots_.empty()) return -1;
    const int s = free_slots_.back();
    free_slots_.pop_back();
    return s;
}

// Copies `n` experts into free slots as one batch: from RAM places or the ring's.
bool PrefillFfnImpl::copy_batch(int tl, const int* e, const uint8_t* const* src, const int* slot, int n, std::string& err) {
    const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + tl)];
    ++batch_n_;
    for (int i = 0; i < n; ++i) {
        PoolSlot& s = pool_[(size_t) slot[i]];
        s.key = tl * g_.n_expert + e[i];
        s.batch = batch_n_;
        if (!ok(cudaMemcpyAsync(s.at, src[i], el.blob_bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
    }
    cudaEvent_t ev = batch_ev_[batch_n_ % kBatches];
    if (!ok(cudaEventSynchronize(ev), err) || !ok(cudaEventRecord(ev, copy_), err)) return false;
    (void) cudaStreamQuery(copy_);   // submit the copies now
    return true;
}

// Experts of the next layer go to the card before its routing is known: file guesses that landed, then RAM's likeliest.
// Returns whether a batch was started.
bool PrefillFfnImpl::copy_guesses(bool& started, std::string& err) {
    started = false;
    if (guess_layer_ < 0) return true;
    if (batch_n_ >= kFlying && cudaEventQuery(batch_ev_[(batch_n_ - kFlying + 1) % kBatches]) != cudaSuccess) return true;
    const uint8_t* src[kBatch];
    int e[kBatch], slot[kBatch], n = 0;
    while (n < kBatch && (slot[n] = free_slot(false)) >= 0) ++n;
    const int got = n;
    std::vector<PromptReads::Landed> landed;
    files_->take_guesses(landed, (size_t) got);
    n = 0;
    for (const PromptReads::Landed& l : landed) {
        e[n] = l.key - guess_layer_ * g_.n_expert;
        src[n++] = l.data;
    }
    size_t at = 0;
    for (; n < got && at < guess_ram_.size(); ++at) {
        e[n] = guess_ram_[at];
        src[n] = tier_->locate(guess_layer_, e[n]).pinned;
        n += src[n] != nullptr;
    }
    guess_ram_.erase(guess_ram_.begin(), guess_ram_.begin() + (ptrdiff_t) at);
    for (int i = n; i < got; ++i) free_slots_.push_back(slot[i]);
    if (n == 0) return true;
    for (int i = 0; i < n; ++i) guessed_slots_.push_back(slot[i]);
    started = true;
    if (!copy_batch(guess_layer_, e, src, slot, n, err)) return false;
    if (!files_->release(landed, copy_)) {
        err = "deepseek41: cannot record the end of a prompt expert's copy";
        return false;
    }
    return true;
}

// The layer's ids are on the host. Until then the bus carries what the layer will probably route to.
bool PrefillFfnImpl::await_ids(std::string& err) {
    while (ids_staged_layer_ >= 0) {
        const cudaError_t q = cudaEventQuery(ids_ev_out_);
        if (q == cudaSuccess) return true;
        if (q != cudaErrorNotReady) return ok(q, err);
        bool started = false;
        if (!copy_guesses(started, err)) return false;
        if (!started) std::this_thread::sleep_for(std::chrono::microseconds(30));
    }
    return true;
}

// Runs the experts `run` (slot -1: in its VRAM slot) as launches of at most max_rows_ rows; their rows start at `pos`.
bool PrefillFfnImpl::launch_pool(int il, const std::vector<PoolExpert>& run, const std::vector<std::vector<int32_t>>& by, int64_t& pos,
                                 cudaStream_t st, std::string& err) {
    namespace mmq = basalt::prefill::mmq;
    const int K = g_.n_used, buf = il & 1;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    for (size_t b0 = 0; b0 < run.size();) {
        while (launch_n_ - launch_done_ >= kLaunches) {   // the tables of the oldest launch come free
            const int s = free_slot(true);
            if (s >= 0) free_slots_.push_back(s);
            if (launch_n_ - launch_done_ >= kLaunches) {
                Launch& o = launches_[launch_done_ % kLaunches];
                if (!ok(cudaEventSynchronize(o.done), err)) return false;
                free_slots_.insert(free_slots_.end(), o.slots.begin(), o.slots.end());
                o.slots.clear();
                ++launch_done_;
            }
        }
        Launch& B = launches_[launch_n_ % kLaunches];
        const void** const gu_h = (const void**) B.host;
        const void** const dn_h = gu_h + kStageExperts;
        int32_t* const bnd_h = (int32_t*) (dn_h + kStageExperts);
        int32_t* const tok_h = (int32_t*) (B.host + kTokensAt);
        int nb = 0;
        int64_t rows = 0, max_rows = 0, batch = 0;
        while (b0 + (size_t) nb < run.size() && nb < kStageExperts) {
            const PoolExpert& x = run[b0 + (size_t) nb];
            const int64_t c = (int64_t) by[(size_t) x.e].size();
            if (nb > 0 && rows + c > max_rows_) break;
            const uint8_t* at = x.dev;
            if (x.slot >= 0) {
                at = pool_[(size_t) x.slot].at;
                batch = std::max(batch, pool_[(size_t) x.slot].batch);
                B.slots.push_back(x.slot);
            }
            gu_h[nb] = at;
            dn_h[nb] = at + L.down_off;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        ++launch_n_;
        int32_t* const map_h = h_map_[buf];
        int32_t n = 0;
        bnd_h[0] = 0;
        for (int q = 0; q < nb; ++q) {
            for (int32_t p : by[(size_t) run[b0 + (size_t) q].e]) {
                map_h[(size_t) p] = (int32_t) (pos + n);
                tok_h[n++] = p / K;
            }
            bnd_h[q + 1] = n;
        }
        // one small kernel takes the table over: a copy of it would queue behind the experts on the bus
        copy_rows((const float*) B.host, (float*) B.dev, (int) (table_bytes(n) / 4), st);
        const void* const* const gu_d = (const void* const*) B.dev;
        const void* const* const dn_d = gu_d + kStageExperts;
        const int32_t* const bnd_d = (const int32_t*) (dn_d + kStageExperts);
        if (batch > batch_n_ - kBatches && batch > 0 && !ok(cudaStreamWaitEvent(st, batch_ev_[batch % kBatches], 0), err)) return false;
        mmq::gather_q8(xq_tok_, layer_rows_, (const int32_t*) (B.dev + kTokensAt), xq1_, rows, g_.n_embd, st);
        mmq::Product p;
        p.w_ptrs = gu_d;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) g_.n_ff_exp;
        p.w_cols = g_.n_embd;
        p.expert_bytes = staged_stride(el);
        p.n = nb;
        p.xq = xq1_;
        p.bounds = bnd_d;
        p.ids = ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        ctx_.run(p, st);
        const mmq::ClampedTails tails = clamped_tails_of(el, gu_d, nullptr, bnd_d, nb);
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
        mmq::Product d;
        d.w_ptrs = dn_d;
        d.type = el.d_type;
        d.w_rows = g_.n_embd;
        d.w_cols = g_.n_ff_exp;
        d.expert_bytes = staged_stride(el);
        d.n = nb;
        d.xq = xq2_;
        d.bounds = bnd_d;
        d.ids = ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = rows_;
        d.ld_dst = g_.n_embd;
        ctx_.run(d, st);
        if (!ok(cudaEventRecord(B.done, st), err)) return false;
        b0 += (size_t) nb;
        pos += rows;
    }
    return true;
}

bool PrefillFfnImpl::routed_low_ram(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used,
                                    int forecast, int64_t& pos, cudaStream_t st, std::string& err) {
    const int tl = il - tier_lo_, NE = g_.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    layer_rows_ = T;
    if (!used.empty()) basalt::prefill::mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

    // where each routed expert is: a VRAM slot, the pool, RAM or the file
    std::vector<int> here((size_t) NE, -1);
    std::vector<uint8_t> want((size_t) NE, 0);
    for (int e : used) want[(size_t) e] = 1;
    for (int s : guessed_slots_) {
        const int e = pool_[(size_t) s].key - tl * NE;
        if (guess_layer_ == tl && e >= 0 && e < NE && want[(size_t) e] && here[(size_t) e] < 0) here[(size_t) e] = s;
        else free_slots_.push_back(s);   // a copy still flying is ahead of the slot's next one on the same stream
    }
    guessed_slots_.clear();
    std::vector<PoolExpert> run, later;
    std::vector<int> ram;
    std::vector<PromptReads::Blob> file;
    for (int e : used) {
        if (here[(size_t) e] >= 0) {
            later.push_back({e, here[(size_t) e], nullptr});
            continue;
        }
        const core::ExpertTier::Source src = tier_->locate(tl, e);
        if (src.dev) run.push_back({e, -1, src.dev});
        else if (src.pinned) ram.push_back(e);
        else file.push_back(file_blob(tl, e));
    }
    files_->want(file);
    float* const seen = &m_.prompt_host().file_use[(size_t) tl * NE];
    for (int e = 0; e < NE; ++e) seen[e] = 0.5f * seen[e] + (by[(size_t) e].empty() ? 0.f : 1.f);
    if (tl + 1 < run_layers_) guess_layer(tl + 1, forecast);
    else guess_layer_ = -1;

    // The pool's light experts first: they give their slots back soon. The heavy ones, and those that hold no slot, keep the
    // card busy between the arrivals.
    const auto lighter = [&](const PoolExpert& a, const PoolExpert& b) { return by[(size_t) a.e].size() < by[(size_t) b.e].size(); };
    std::sort(later.begin(), later.end(), lighter);
    std::sort(run.begin(), run.end(), lighter);
    const size_t light = file.empty() && ram.empty() ? later.size() : later.size() / 2;
    std::vector<PoolExpert> kept(later.begin() + (ptrdiff_t) light, later.end());
    kept.insert(kept.end(), run.begin(), run.end());
    size_t kept_at = 0;
    run.assign(later.begin(), later.begin() + (ptrdiff_t) light);
    if (!launch_pool(il, run, by, pos, st, err)) return false;
    run.clear();
    // the file's experts as they land; RAM's fill the bus between them
    size_t files_left = file.size(), ram_at = 0;
    std::vector<PromptReads::Landed> landed;
    while (files_left > 0 || ram_at < ram.size()) {
        const uint8_t* src[kBatch];
        int e[kBatch], slot[kBatch], n = 0;
        while (n < kBatch && (slot[n] = free_slot(false)) >= 0) ++n;
        if (n == 0) {   // every slot is in use: what is copied runs, and the oldest launch makes room
            run.insert(run.end(), kept.begin() + (ptrdiff_t) kept_at, kept.end());
            kept_at = kept.size();
            if (!launch_pool(il, run, by, pos, st, err)) return false;
            run.clear();
            if ((slot[0] = free_slot(true)) < 0) {
                err = "deepseek41: the prompt's expert slots ran out";
                return false;
            }
            n = 1;
        }
        const int got = n;
        n = 0;
        if (files_left > 0) {
            landed.clear();
            const size_t least = ram_at < ram.size() ? 0 : 1;
            if (!files_->take(landed, least, (size_t) got)) {
                err = "deepseek41: short read of an expert blob";
                return false;
            }
            for (const PromptReads::Landed& l : landed) {
                e[n] = l.key - tl * NE;
                src[n++] = l.data;
            }
            files_left -= landed.size();
        }
        if (n == 0)
            for (; n < got && ram_at < ram.size(); ++ram_at) {
                e[n] = ram[ram_at];
                src[n++] = tier_->locate(tl, ram[ram_at]).pinned;
            }
        for (int i = n; i < got; ++i) free_slots_.push_back(slot[i]);
        if (!copy_batch(tl, e, src, slot, n, err)) return false;
        if (!landed.empty() && !files_->release(landed, copy_)) {
            err = "deepseek41: cannot record the end of a prompt expert's copy";
            return false;
        }
        landed.clear();
        for (int i = 0; i < n; ++i) run.push_back({e[i], slot[i], nullptr});
        if ((int) run.size() >= kLeastLaunch || (files_left == 0 && ram_at == ram.size())) {
            if (!launch_pool(il, run, by, pos, st, err)) return false;
            const size_t k = std::min<size_t>(kept.size() - kept_at, kStageExperts / 2);
            run.assign(kept.begin() + (ptrdiff_t) kept_at, kept.begin() + (ptrdiff_t) (kept_at + k));
            kept_at += k;
            if (!launch_pool(il, run, by, pos, st, err)) return false;
            run.clear();
        }
    }
    run.insert(run.end(), kept.begin() + (ptrdiff_t) kept_at, kept.end());
    if (!launch_pool(il, run, by, pos, st, err)) return false;
    bool started = false;
    return copy_guesses(started, err);
}

}  // namespace basalt::models::deepseek41
