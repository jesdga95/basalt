// src/models/deepseek41/ops_kernels_ghost.cpp - lab: LAB_GHOST: while a layer waits for the drive the next layers run without what is missing, to learn which experts they will ask for.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/core/lab_clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace basalt::models::deepseek41 {

// The card's share of a token's experts: the ones the VRAM tier holds, one group each, writing the row of their router index (a captured
// launch per layer and count, which reads the plan at replay).
bool KernelOps::launch_share(int il, const kernels::NativeExpertLayout& L, const core::ExpertTier::Lookup& lk, const void* act, int& nhits,
                             void* stream, std::string& err) {
    const kernels::GroupedTokens tokens(1);
    cudaStream_t st = (cudaStream_t) stream;
    ExpertPlan& pl = *h_plan_;
    int m = 0;
    for (int k = 0; k < g_.n_used; ++k) {
        if (!lk.dev[k] || lk.fetched[k]) continue;
        pl.ptr[m] = (unsigned long long) lk.dev[k];
        pl.start[m] = m;
        pl.dst[m] = k;
        pl.tok[m] = 0;
        ++m;
    }
    pl.start[m] = m;
    pl.ng[0] = m;
    nhits = m;
    if (m == 0) return true;
    cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) m];
    if (!exec) {
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            err = "deepseek41: cannot capture a layer's experts";
            return false;
        }
        const auto body = [&] {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, m, m, act,
                                                   ex_scr_, ex_rows_, stream);
        };
        body();
        const cudaError_t ce = cudaStreamEndCapture(st, &g);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
        if (g) cudaGraphDestroy(g);
        if (ce == cudaSuccess && ci == cudaErrorMemoryAllocation) {   // lab: a full card has no room for one more graph: the same kernels one by one
            (void) cudaGetLastError();
            exec = nullptr;
            body();
            return true;
        }
        if (ci != cudaSuccess) {
            err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
            return false;
        }
    }
    if (core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
        err = "deepseek41: launching a layer's experts failed";
        return false;
    }
    return true;
}

bool KernelOps::ghost_buffers(std::string& err) {
    if (gh_sum_) return true;
    const size_t R = kMaxT;
    gh_x_.resize(R * (size_t) g_.n_embd);
    if (alloc((void**) &gh_x2_, R * ghost_->n_x2 * 4) && alloc((void**) &gh_coef_, R * ghost_->n_coef * 4) &&
        alloc((void**) &gh_w_, R * kMaxK * 4) && alloc((void**) &gh_sel_, R * (kTopK + kMaxCandBlocks + 2) * 4) &&
        alloc((void**) &gh_zero_, (size_t) g_.n_embd * 4) && alloc((void**) &gh_sum_, R * g_.n_embd * 4)) return true;
    return oom(err);
}

// What the true pass still needs of layer il and the layers after it write over: the sum so far, the weights, the streams, the mixes and
// the last selection of the compressed rows.
void KernelOps::ghost_keep(int il, int T, const float* w, const float* out, void* stream) {
    CopySpans s;
    s.add(out, gh_sum_, T * g_.n_embd);
    s.add(w, gh_w_, T * g_.n_used);
    s.add(ghost_->x2, gh_x2_, T * ghost_->n_x2);
    s.add(ghost_->coef[il & 1], gh_coef_, T * ghost_->n_coef);
    s.add(ids_, gh_sel_, T * kTopK);
    s.add(cand_, gh_sel_ + kMaxT * kTopK, T * kMaxCandBlocks);
    s.add(idn_, gh_sel_ + kMaxT * (kTopK + kMaxCandBlocks), T);
    s.add(cand_n_, gh_sel_ + kMaxT * (kTopK + kMaxCandBlocks + 1), T);
    copy_spans(s, stream);
}

void KernelOps::ghost_back(int il, int T, void* stream) {
    CopySpans s;
    s.add(gh_x2_, ghost_->x2, T * ghost_->n_x2);
    s.add(gh_coef_, ghost_->coef[il & 1], T * ghost_->n_coef);
    s.add(gh_sel_, ids_, T * kTopK);
    s.add(gh_sel_ + kMaxT * kTopK, cand_, T * kMaxCandBlocks);
    s.add(gh_sel_ + kMaxT * (kTopK + kMaxCandBlocks), idn_, T);
    s.add(gh_sel_ + kMaxT * (kTopK + kMaxCandBlocks + 1), cand_n_, T);
    copy_spans(s, stream);
}

// The layers after il are looked at while il's reads are on their way; then the experts read are computed from the rows kept.
bool KernelOps::ghost_wait(int il, int T, core::ExpertTier::Lookup& lk, const int* start, const int* tok, const int* row, std::string& err) {
    auto& lab = lab::Clock::get();
    auto lap = lab::Clock::C::now();
    for (int k = 0; k < T * g_.n_used; ++k) h_ids_[k] = kIdPending;
    sc_->ids_read = false;
    const auto from = lap;
    if (!ghost_->run(ghost_->ctx, il)) return false;
    lab.lap(lab::kReadWait, lap);
    tier_->note_wait(std::chrono::duration<double, std::milli>(lap - from).count());
    if (!tier_->run_reading_cpu(il - tier_lo_, gh_x_.data(), lk, start, tok, row, h_rows_, err)) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gh_t0_).count();
    gh_ms_ += 0.05 * (std::min(ms, 20.0) - gh_ms_);
    return true;
}

// Another layer takes about 0.4 ms, and the true pass can only go on after it: none is begun when the reads should land before its half.
bool KernelOps::ghost_go() {
    if (tier_->reads_landed()) return false;
    tier_->invite_landed();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gh_t0_).count() < gh_ms_ - 0.4;
}

// The same for a window of several rows: each distinct expert once.
bool KernelOps::ghost_window(int il, int T, bool compute, const float* w, float* out, float* shared_out, void* stream, bool& on, std::string&) {
    const kernels::GroupedTokens tokens(T);
    const int tl = il - tier_lo_, K = g_.n_used, n = g_.n_embd;
    on = false;
    await_ids((cudaStream_t) stream, T * K);
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0, uidx[kLookupK], start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    int32_t id[kLookupK];
    for (int r = 0; r < T * K; ++r) {
        const int32_t e = id[r] = h_ids_[r];
        h_ids_[r] = kIdPending;
        int u = 0;
        while (u < nu && uniq[u] != e) ++u;
        if (u == nu) uniq[nu++] = e;
        uidx[r] = u;
        if (e != -1) ++start[u + 1];
    }
    sc_->ids_read = false;
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (id[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    core::ExpertTier::Lookup lk;
    tier_->peek(tl, uniq, nu, lk);
    tier_->touch(tl, uniq, nu);
    for (int u = 0; u < nu; ++u)
        if (lk.dropped[u] && uniq[u] >= 0) tier_->early(tl, uniq[u], uniq, nu);
    for (int u = 0; u < nu; ++u)
        if (lk.host[u]) tier_->invite(tl, uniq[u]);
    if (!compute || tier_->reads_landed()) return true;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    bool cpu = false;
    for (int u = 0; u < nu; ++u) cpu = cpu || lk.host[u];
    if (cpu) tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
    // one compact plan: [ptr (2 ng) | start (ng + 1) | ng | dst (ne) | tok (ne)], as routed_shared_window packs it
    uint32_t words[3 * core::ExpertTier::kMaxK + 2 * kLookupK + 4];
    int ng = 0, ne = 0;
    for (int u = 0; u < nu; ++u)
        if (lk.dev[u]) ++ng, ne += start[u + 1] - start[u];
    if (ng > 0) {
        const int at_start = 2 * ng, at_ng = at_start + ng + 1, at_dst = at_ng + 1, at_tok = at_dst + ne;
        int g = 0, e = 0;
        for (int u = 0; u < nu; ++u) {
            if (!lk.dev[u]) continue;
            const unsigned long long p = (unsigned long long) lk.dev[u];
            std::memcpy(words + 2 * g, &p, 8);
            words[at_start + g++] = (uint32_t) e;
            for (int j = start[u]; j < start[u + 1]; ++j, ++e) words[at_dst + e] = (uint32_t) row[j], words[at_tok + e] = (uint32_t) tok[j];
        }
        words[at_start + g] = (uint32_t) e;
        words[at_ng] = (uint32_t) ng;
        put_words(words, ex_plan_, at_tok + ne, stream);
        auto* dp = static_cast<uint32_t*>(ex_plan_);
        kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], reinterpret_cast<const unsigned long long*>(dp),
                                               reinterpret_cast<const int32_t*>(dp + at_start), reinterpret_cast<const int32_t*>(dp + at_ng),
                                               reinterpret_cast<const int32_t*>(dp + at_dst), reinterpret_cast<const int32_t*>(dp + at_tok),
                                               ng, ne, ex_xq_, ex_scr_, ex_rows_, stream);
    }
    if (cpu) tier_->finish_cpu();
    WindowRowPtrs rp{};
    for (int r = 0; r < T * K; ++r)
        rp.p[r] = lk.dev[uidx[r]] ? ex_rows_ + (size_t) r * n : lk.host[uidx[r]] ? d_rows_ + (size_t) r * n : gh_zero_;
    weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
    on = true;
    return true;
}

bool KernelOps::ghost_layer(int il, int T, bool compute, const float* w, float* out, float* shared_out, void* stream, bool& on, std::string& err) {
    if (T > 1) return ghost_window(il, T, compute, w, out, shared_out, stream, on, err);
    const int tl = il - tier_lo_, K = g_.n_used, n = g_.n_embd;
    on = false;
    await_ids((cudaStream_t) stream, K);
    int32_t id[kMaxK];
    for (int k = 0; k < K; ++k) id[k] = h_ids_[k], h_ids_[k] = kIdPending;
    sc_->ids_read = false;
    core::ExpertTier::Lookup lk;
    tier_->peek(tl, id, K, lk);
    tier_->touch(tl, id, K);
    for (int k = 0; k < K; ++k)
        if (lk.dropped[k] && id[k] >= 0) tier_->early(tl, id[k], id, K);
    for (int k = 0; k < K; ++k)
        if (lk.host[k]) tier_->invite(tl, id[k]);
    if (!compute || tier_->reads_landed()) return true;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    static const bool with_cpu = [] { const char* v = std::getenv("LAB_GHOST_CPU"); return v == nullptr || v[0] != '0'; }();
    bool cpu = false;
    for (int k = 0; k < K; ++k) cpu = cpu || (with_cpu && lk.host[k]);
    if (cpu) tier_->start_cpu(tl, h_x_, lk, h_rows_);
    int nhits = 0;
    const bool ok = launch_share(il, L, lk, ex_xq_, nhits, stream, err);
    if (cpu) tier_->finish_cpu();
    if (!ok) return false;
    RowPtrs rp{};
    for (int k = 0; k < K; ++k)
        rp.p[k] = lk.dev[k] ? ex_rows_ + (size_t) k * n : cpu && lk.host[k] ? d_rows_ + (size_t) k * n : gh_zero_;
    weighted_sum_row_ptrs(rp, w, K, n, out, stream, shared_out);
    on = true;
    return true;
}

}  // namespace basalt::models::deepseek41
