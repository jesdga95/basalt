// src/models/deepseek41/ops_kernels_lab.cpp - lab: KernelOps beside the usual routed experts: windows that the cards plan themselves (LAB_PLAN), a layer's books kept late, what the look ahead is told, traces and checks.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/core/lab_clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace basalt::models::deepseek41 {

// lab: LAB_TRACE names a file; every layer of every decode window appends {layer, rows, k, width or 0} int32, the ids int32 and, with LAB_TRACE_X set,
// the experts' input rows as fp16 (with LAB_TRACE_L the router's logits of all experts instead)
static std::FILE* lab_trace_file() {
    static std::FILE* f = [] { const char* p = std::getenv("LAB_TRACE"); std::FILE* o = p != nullptr ? std::fopen(p, "wb") : nullptr; if (o != nullptr) std::setvbuf(o, nullptr, _IOFBF, 1 << 24); return o; }();
    return f;
}

// a prompt of `tokens` tokens stands between the windows here: {-1, tokens, 0, 0}
void lab_trace_mark(int tokens) {
    const int32_t head[4] = {-1, tokens, 0, 0};
    if (std::FILE* const f = lab_trace_file(); f != nullptr) std::fwrite(head, sizeof head, 1, f), std::fflush(f);
}

void lab_trace(int il, int rows, int k, int width, const int32_t* ids, const float* x, int n_expert, const float* logits) {
    std::FILE* const f = lab_trace_file();
    static const bool with_l = std::getenv("LAB_TRACE_L") != nullptr, with_x = std::getenv("LAB_TRACE_X") != nullptr || with_l;
    if (f == nullptr) return;
    if (with_l) width = logits != nullptr ? n_expert : 0, x = logits;
    static const std::string only = [] { const char* v = std::getenv("LAB_TRACE_XL"); std::string s = v != nullptr ? "," + std::string(v) + "," : std::string(); std::replace(s.begin(), s.end(), '+', ','); return s; }();   // LAB_TRACE_XL=3+10: the rows of these layers alone
    const bool wide = with_x && (only.empty() || only.find("," + std::to_string(il) + ",") != std::string::npos);
    const int32_t head[4] = {il, rows, k, wide ? width : 0};
    std::fwrite(head, sizeof head, 1, f);
    std::fwrite(ids, 4, (size_t) rows * k, f);
    if (!wide) return;
    static std::vector<_Float16> h;
    h.resize((size_t) rows * width);
    for (size_t i = 0; i < h.size(); ++i) h[i] = (_Float16) x[i];
    std::fwrite(h.data(), 2, h.size(), f);
}

static bool finite_row(const float* x, int n) {
    bool ok = true;
    for (int i = 0; i < n; ++i) ok = ok && std::isfinite(x[i]);
    return ok;
}

// lab: LAB_SIZES=file: for every expert of a window {int32 layer, int32 expert, fp32 weight, fp32 squared length of its output, fp32 squared length of the layer's whole sum}: written when the layer comes round again
// (the words of its last window have landed by then). For exact runs without the look ahead (LAB_GHOST=0): with it a layer that waits sums in two parts
static std::FILE* size_file() {
    static std::FILE* const f = [] { const char* v = std::getenv("LAB_SIZES"); return v != nullptr ? std::fopen(v, "wb") : nullptr; }();
    return f;
}

void KernelOps::size_note(int il, int T) {
    std::FILE* const f = size_file();
    if (f == nullptr) return;
    if (size_.empty()) {
        size_.resize((size_t) g_.n_layers);
        if (cudaHostAlloc((void**) &size_host_, (size_t) g_.n_layers * kSizeFloats * 4, cudaHostAllocMapped) != cudaSuccess) std::abort();
    }
    SizeNote& s = size_[(size_t) il];
    const float* const h = size_host_ + (size_t) il * kSizeFloats;
    const int K = g_.n_used, N = (int) s.ids.size();
    for (int r = 0; s.out && r < N; ++r) {
        const struct { int32_t il, e; float w, e2, out2; } rec{il, s.ids[(size_t) r], h[N + r], h[r], h[2 * N + r / K]};
        if (rec.e >= 0) std::fwrite(&rec, sizeof rec, 1, f);
    }
    s.ids.assign(h_ids_, h_ids_ + T * K);
    s.out = false;
}

float* KernelOps::size_out(int il) {
    if (size_file() == nullptr || size_.empty() || size_[(size_t) il].ids.size() * 2 + 32 > kSizeFloats) return nullptr;
    size_[(size_t) il].out = true;
    return size_host_ + (size_t) il * kSizeFloats;
}

void KernelOps::nan_inputs(int il, int T, int planned) {
    if (nan_.empty()) {
        nan_.resize((size_t) g_.n_layers);
        if (cudaHostAlloc((void**) &nan_mask_, (size_t) 2 * g_.n_layers * 8, cudaHostAllocMapped) != cudaSuccess) std::abort();
        std::fill(nan_mask_, nan_mask_ + 2 * g_.n_layers, 0ull);
    }
    nan_[(size_t) il].T = T, nan_[(size_t) il].planned = planned;
    for (int t = 0; t < T; ++t)
        if (!finite_row(h_x_ + (size_t) t * g_.n_embd, g_.n_embd) && nan_said_++ < 200)
            basalt::log::warn("basalt deepseek41", "lab nan: layer %d, row %d of %d (%s): the experts' input is broken", il, t, T, planned ? "planned" : "usual");
}

void KernelOps::nan_places(int il, const core::ExpertTier::Lookup& lk, bool reading, const char* what) {
    static long looked = 0, lost = 0;
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading || lk.host[i] == nullptr) continue;
        const bool ok = tier_->lab_still(il - tier_lo_, lk.experts[i], lk.host[i]);
        ++looked, lost += !ok;
        if (!ok && nan_said_++ < 200)
            basalt::log::warn("basalt deepseek41", "lab places: layer %d, expert %d (%s, %s) lost its place while the processor was at it", il, lk.experts[i], what, reading ? "read" : "RAM");
        if (looked % 5000 == 0) basalt::log::info("basalt deepseek41", "lab places: %ld experts of the processor looked at, %ld lost their place", looked, lost);
    }
}

void KernelOps::nan_host(const char* what, int il, const core::ExpertTier::Lookup& lk, const int* start, const int* row, const float* rows, bool reading) {
    nan_places(il, lk, reading, what);
    for (int i = 0; i < lk.k; ++i) {
        if (lk.dev[i] || lk.peer[i] || lk.dropped[i] || lk.reading[i] != reading) continue;
        for (int j = start[i]; j < start[i + 1]; ++j) {
            if (finite_row(rows + (size_t) row[j] * g_.n_embd, g_.n_embd)) continue;
            if (nan_said_++ < 200)
                basalt::log::warn("basalt deepseek41", "lab nan: layer %d, entry %d, expert %d (%s, %s): the processor's row is broken; %s", il, row[j], lk.experts[i], what, reading ? "read" : "RAM",
                                  tier_->lab_where(il - tier_lo_, lk.experts[i], lk.host[i], false).c_str());
            break;
        }
    }
}

void KernelOps::nan_card(int il, int T, const core::ExpertTier::Lookup& lk, const int* uidx, const float* out, void* stream) {
    NanLayer& l = nan_[(size_t) il];
    const int N = std::min(T * g_.n_used, 64);
    for (int r = 0; r < N; ++r) l.id[r] = lk.experts[uidx[r]], l.dev[r] = lk.dev[uidx[r]];
    if (stream == nullptr) return;
    mark_broken_rows(ex_rows_, N, g_.n_embd, nan_mask_ + il, stream);
    mark_broken_rows(out, T, g_.n_embd, nan_mask_ + g_.n_layers + il, stream);
}

void KernelOps::nan_report(int64_t pos, int n_tokens) {
    if (nan_.empty()) return;
    for (int il = 0; il < g_.n_layers; ++il) {
        const unsigned long long rows = nan_mask_[il], sum = nan_mask_[g_.n_layers + il];
        nan_mask_[il] = nan_mask_[g_.n_layers + il] = 0;
        const NanLayer& l = nan_[(size_t) il];
        for (int r = 0; r < 64 && rows != 0; ++r)
            if ((rows >> r & 1ull) && l.dev[r] != nullptr && nan_said_++ < 200)
                basalt::log::warn("basalt deepseek41", "lab nan: position %lld, layer %d, entry %d, expert %d: the card's row is broken; %s", (long long) pos, il, r, l.id[r],
                                  tier_->lab_where(il - tier_lo_, l.id[r], l.dev[r], true).c_str());
        if (sum != 0 && nan_said_++ < 200)
            basalt::log::warn("basalt deepseek41", "lab nan: position %lld, layer %d (%d rows, %s): the sum is broken in rows %llx", (long long) pos, il, n_tokens, l.planned ? "planned" : "usual", sum);
    }
}

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
void KernelOps::far_send(int il, int T, const float* x, void* stream) {
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);   // as shared_impl
    m_.far()->send(card_, il, T, sh_q1_, stream);
}

// CUDA loads a kernel at its first launch, and that may wait for the whole card: behind a word that the host has yet to raise it would wait for good. So the kernels that
// planned_window launches behind its word run once here, with nothing to do.
void KernelOps::set_plan(const int32_t* ids) {
    plan_ids_ = ids;
    if (ids == nullptr || plan_loaded_) return;
    core::OnDevice here(dev_);
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) return;
    make_card_plan(ids, {}, nullptr, 0, 1, static_cast<CardPlan*>(ex_plan_), s);
    weighted_sum_choices(ids, {}, ex_rows_, ex_rows_, ex_rows_, 1, 0, 0, ex_rows_, s, nullptr);
    weighted_sum_late(ids, {}, ex_rows_, ex_rows_, ex_rows_, nullptr, nullptr, ex_rows_, 1.f, 1, 0, 0, ex_rows_, s, nullptr);
    if (std::getenv("LAB_FAR_CHECK") != nullptr) {
        unsigned long long* c = nullptr;
        cudaHostAlloc((void**) &c, 64, cudaHostAllocMapped);
        count_differing(ex_rows_, ex_rows_, 1, c, s);
    }
    if (far_in_ == nullptr && (cudaStreamCreateWithFlags(&far_in_, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&far_ev_[0], cudaEventDisableTiming) != cudaSuccess ||
                               cudaEventCreateWithFlags(&far_ev_[1], cudaEventDisableTiming) != cudaSuccess))
        far_in_ = nullptr;
    if (nan_on()) {
        unsigned long long* m = nullptr;
        cudaHostAlloc((void**) &m, 8, cudaHostAllocMapped);
        mark_broken_rows(ex_rows_, 1, 1, m, s);
    }
    kernels::wait_word(d_join_, *h_join_, s);
    cudaStreamSynchronize(s);
    cudaStreamDestroy(s);
    plan_loaded_ = true;
}

// lab: LAB_PLAN=1: the same for a window that waits for no read (ExpertTier::waits_for_reads). What the card computes is settled by what it was told at the window's start,
// so its share, the sum behind the host's word and the next layer's head are launched before the choices are known here: the card never waits for a launch. The host then
// reads the choices, has the processor compute what RAM holds and raises the word.
bool KernelOps::planned_window(int il, int T, const float* w, float* out, float* shared_out, void* stream, std::string& err) {
    const int tl = il - tier_lo_, K = g_.n_used, n = g_.n_embd, N = T * K;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    const kernels::GroupedTokens tokens(T);
    auto& lab = lab::Clock::get();
    if (il == 0) lab.window(T);
    auto lap = lab::Clock::C::now();
    const kernels::ResidentTabs held = tier_->held_tabs(tl);
    const bool far = far_ != nullptr && far_in_ != nullptr;
    if (far) {   // the shared expert's result comes from the other card while this one computes its experts
        after(st, far_in_, far_ev_[0]);
        far_->take(card_, il, T, shared_out, far_in_);
        cudaEventRecord(far_ev_[1], far_in_);
    }
    auto* const plan = static_cast<CardPlan*>(ex_plan_);
    make_card_plan(plan_ids_, held, tier_->card_addrs(tl), N, K, plan, stream);
    const int spare = kernels::native_grouped_set_spare(far ? 1 : 0);   // the wait for the other card's result stands beside them
    kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], plan->ptr, plan->start, &plan->ng, plan->dst, plan->tok, N, N, ex_xq_, ex_scr_, ex_rows_, stream);
    kernels::native_grouped_set_spare(spare);
    static const bool check = std::getenv("LAB_PLAN_CHECK") != nullptr;   // lab: the host makes the same plan and compares
    static cudaStream_t check_st[2] = {};
    static cudaEvent_t check_ev[2] = {};
    if (check) {
        if (check_st[card_] == nullptr) cudaStreamCreateWithFlags(&check_st[card_], cudaStreamNonBlocking), cudaEventCreateWithFlags(&check_ev[card_], cudaEventDisableTiming);
        cudaEventRecord(check_ev[card_], st);
    }
    core::JoinWord jw;
    CpuJoin join;
    jw.word = h_join_;
    jw.value = ++sc_->join_seq;
    jw.armed = true;
    kernels::wait_word(d_join_, jw.value, stream);
    if (far) cudaStreamWaitEvent(st, far_ev_[1], 0);
    if (behind_ != nullptr) cudaStreamWaitEvent(st, behind_, 0), behind_ = nullptr;
    const bool before = late_open_, later = plan_late() && il + 1 < g_.n_layers && m_.card_of(il + 1) == card_ && N <= kLateRows;   // the last layer's experts from RAM come in here; this layer's go to the next one
    if (before || later)
        weighted_sum_late(plan_ids_, held, ex_rows_, d_rows_, w, later ? sc_->d_pend[il & 1] : nullptr, before ? sc_->d_pend[(il - 1) & 1] : nullptr, sc_->d_late[(il - 1) & 1],
                          late_most(), T, K, n, out, stream, shared_out, tier_->in_time());
    else
        weighted_sum_choices(plan_ids_, held, ex_rows_, d_rows_, w, T, K, n, out, stream, shared_out);
    if (nan_on() && nan_mask_ != nullptr) mark_broken_rows(ex_rows_, std::min(N, 64), n, nan_mask_ + il, stream), mark_broken_rows(out, T, n, nan_mask_ + g_.n_layers + il, stream);
    if (static const bool far_check = std::getenv("LAB_FAR_CHECK") != nullptr; far && far_check) {   // lab: the same here, compared value by value (its first launches happen behind the word: only
        static float* own[2] = {};                                                                   // where the kernels ran before)
        static unsigned long long* counts[2] = {};
        static long long times = 0;
        if (own[card_] == nullptr) cudaMalloc((void**) &own[card_], (size_t) FarShared::kRows * n * 4), cudaHostAlloc((void**) &counts[card_], 64, cudaHostAllocMapped), counts[card_][0] = counts[card_][1] = 0;
        const DevTensor *gt = m_.tensor(il, "ffn_gate_shexp.weight"), *up = m_.tensor(il, "ffn_up_shexp.weight"), *dn = m_.tensor(il, "ffn_down_shexp.weight");
        const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, n, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, n, nf, T, stream);
        kernels::swiglu_clamped_q8_1(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_q2_, (int64_t) nf * T, stream);
        kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, own[card_], nf, n, T, stream);
        count_differing(own[card_], shared_out, T * n, counts[card_], stream);
        if (++times % 8000 == 0) basalt::log::info("basalt deepseek41", "lab far: card %d: %llu values of the other card compared, %llu differ", card_, counts[card_][1], counts[card_][0]);
    }
    settle();   // the last layer's books, now that the card has work
    tier_->pump(tl, 0);
    next_head(tl, true, st);
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    lab.lap(lab::kLaunch, lap);
    if (!await_ids(st, N, /*blocked=*/true)) {
        err = "deepseek41: layer " + std::to_string(il) + "'s choices never came";
        return false;
    }
    if (before) {   // done long since as a rule: the processor had the time from the last layer's choices to these
        lab.lap(lab::kIds, lap);
        tier_->finish_cpu();
        late_open_ = false;
        if (nan_on() && books_.promote && books_.tl == tl - 1) nan_places(il - 1, books_.lk, false, "a layer late");   // the last layer's lookup stands in its books
        lab.lap(lab::kCpu, lap);
    }
    if (nan_on()) nan_inputs(il, T, 1);
    if (tier_->learning()) take_wants(T), lab_quiet(il);
    lab.lap(lab::kIds, lap);
    take_choices(il, T);
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK], start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int r = 0; r < N; ++r) {
        const int32_t e = h_ids_[r];
        int u = 0;
        while (u < nu && uniq[u] != e) ++u;
        if (u == nu) uniq[nu++] = e;
        uidx[r] = u;
        if (e != -1) ++start[u + 1];
    }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < N; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    for (int r = 0; r < N; ++r) h_ids_[r] = kIdPending;   // before the word: the next layer's head stands behind the sum and writes its own
    sc_->ids_read = false;
    core::ExpertTier::Lookup lk;
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    if (nan_on()) nan_card(il, T, lk, uidx, nullptr, nullptr);
    if (check) {
        static CardPlan* got = [] { void* p = nullptr; cudaHostAlloc(&p, sizeof(CardPlan), cudaHostAllocPortable); return static_cast<CardPlan*>(p); }();
        static long long plans = 0, wrong = 0, groups = 0;
        cudaEventSynchronize(check_ev[card_]);
        cudaMemcpyAsync(got, plan, sizeof(CardPlan), cudaMemcpyDeviceToHost, check_st[card_]);
        cudaStreamSynchronize(check_st[card_]);
        int g = 0, e = 0;
        bool same = true;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            same = same && got->ptr[g] == (unsigned long long) lk.dev[i] && got->start[g] == e;
            for (int j = start[i]; j < start[i + 1]; ++j, ++e) same = same && got->dst[e] == row[j] && got->tok[e] == tok[j];
            ++g;
        }
        same = same && got->ng == g && got->start[g] == e;
        ++plans, wrong += !same, groups += g;
        if (plans % 4000 == 0) basalt::log::info("basalt deepseek41", "lab plan: %lld plans of the cards compared with the host's (%.1f experts each), %lld differ", plans, (double) groups / (double) plans, wrong);
    }
    bool cpu = false, reading = false;
    for (int i = 0; i < nu; ++i) {
        reading = reading || lk.reading[i];
        const bool now = !lk.dev[i] && !lk.reading[i] && !lk.dropped[i];
        cpu = cpu || now;
        lab.now_ += now;
    }
    if (later) {
        // What the card counts as RAM's goes to the next layer's sum. What it does not know of (landed since the window began), what weighs much (LAB_LATE_MOST) and what the
        // drive has to bring counts in this one and has to be there before the word; a light row of such an expert lies ready for the next sum as well.
        bool any = false, now = false;
        core::ExpertTier::Lookup rest = lk, here = lk;
        for (int i = 0; i < nu; ++i) {
            if (lk.dev[i] || lk.dropped[i] || lk.reading[i]) continue;
            bool waits = !tier_->published_in_ram(tl, uniq[i]);
            for (int j = start[i]; !waits && j < start[i + 1]; ++j) waits = !comes_late(sc_->h_rw, row[j], K, late_most()) || (row[j] / K < 32 && (tier_->in_time() >> (row[j] / K) & 1u));
            rest.dropped[i] = waits, here.dropped[i] = !waits;
            any = any || !waits, now = now || waits;
        }
        const auto also_late = [&](const core::ExpertTier::Lookup& of, bool read) {
            for (int i = 0; i < nu; ++i)
                if (!of.dev[i] && !of.dropped[i] && of.reading[i] == read && tier_->published_in_ram(tl, uniq[i]))
                    for (int j = start[i]; j < start[i + 1]; ++j) std::memcpy(sc_->h_late[il & 1] + (size_t) row[j] * n, h_rows_ + (size_t) row[j] * n, (size_t) n * 4);
        };
        if (now) tier_->start_cpu_rows(tl, h_x_, here, start, tok, row, h_rows_), tier_->finish_cpu(), also_late(here, false);
        if (nan_on() && now) nan_host("planned", il, here, start, row, h_rows_, false);
        if (reading) {
            if (!tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;
            if (nan_on()) nan_host("planned", il, lk, start, row, h_rows_, true);
            also_late(lk, true);
        }
        lab.lap(lab::kCpu, lap);
        tier_->cpu_aside(two_windows_);
        if (any) tier_->start_cpu_rows(tl, h_x_, rest, start, tok, row, sc_->h_late[il & 1]);   // it takes the inputs at once: the next head may write its own after the word
        tier_->cpu_aside(false);
        late_open_ = true;
        jw.raise();
        if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
        keep_books(tl, T, lk, uniq, nu, cpu || reading, 2 + T, st);
        lab.lap(lab::kLaunch, lap);
        return overlap_ok;
    }
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
        join.tier = tier_.get();
    }
    if (sc_->h_early) ask_early(il, T);
    lab.lap(lab::kLaunch, lap);
    if (cpu) join.now();
    if (sc_->h_early) tier_->warm_start(card_ & 1);
    lab.lap(lab::kCpu, lap);
    if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
    if (reading && !tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err)) return false;   // it left RAM since the window began
    lap = lab::Clock::C::now();
    jw.raise();
    keep_books(tl, T, lk, uniq, nu, cpu || reading, 2 + T, st);
    lab.lap(lab::kRest, lap);
    return overlap_ok;
}

void KernelOps::keep_books(int tl, int T, const core::ExpertTier::Lookup& lk, const int32_t* ids, int n, bool promote, int pieces, cudaStream_t st) {
    static const bool later = [] { const char* v = std::getenv("LAB_BOOKS"); return v == nullptr || v[0] != '0'; }();
    books_.open = true, books_.promote = promote, books_.tl = tl, books_.T = T, books_.n = n, books_.pieces = pieces;
    std::copy(ids, ids + n, books_.ids);
    if (promote) books_.lk = lk;
    if (!later && promote) tier_->promote(tl, lk), books_.promote = false;
    if (!gap_marked_) tier_->mark_gap(st, later && promote);
    gap_marked_ = false;
    if (!later) settle();
}

// The next layer's head behind this layer's sum, while the processor still computes. The mark for the copies to the card stands between the two.
void KernelOps::next_head(int tl, bool copies, cudaStream_t st) {
    (void) tl;
    if (next_fn_ == nullptr) return;
    auto fn = next_fn_;
    next_fn_ = nullptr;
    tier_->mark_gap(st, copies);
    gap_marked_ = true;
    (void) fn(next_ctx_);   // where it did not go out the session launches it itself, and says why it cannot
}

void KernelOps::settle() {
    if (!books_.open) return;
    books_.open = false;
    if (n_choice_ == books_.T * g_.n_used && n_choice_ > 0) {
        float reach[kLookupK];   // how likely a row is reached at all, about: the drafter is right seven times in eight
        for (int t = 0; t < books_.T; ++t) reach[t] = t == 0 ? 1.0f : reach[t - 1] * 0.875f;
        tier_->note_choices(books_.tl, choice_, books_.T, g_.n_used, reach);
    }
    n_choice_ = 0;
    if (books_.promote) tier_->promote(books_.tl, books_.lk);
    tier_->pump(-1, books_.pieces);
    if (tier_->learning()) learn_wants(books_.tl, books_.T, books_.ids, books_.n);
}

void KernelOps::set_late(bool on) {
    settle();
    if ((late_ram_n_ > 0 || late_open_) && tier_) tier_->finish_cpu();   // a window that failed
    late_open_ = false;
    late_ram_n_ = 0;
    late_ram_on_ = on && late_ram() > 0.f && sc_ && sc_->h_rw != nullptr && tier_ && !tier_->waits_for_reads();   // not in a reply's first tokens (LAB_WAIT_START)
}

// lab: the window's missing experts by the plain routing, the first choices of all rows before the second ones. They were
// written before the ids; a window without the lossy flags writes none.
void KernelOps::learn_wants(int tl, int T, const int32_t* ids, int k) {
    if (n_want_ != T * g_.n_used) return;
    n_want_ = 0;
    tier_->learn(tl, want_, T * g_.n_used, ids, k);
}

// lab: from the last layer to the second no background read starts: the next window's n-gram rows are read meanwhile, and layer 1 waits for them.
// LAB_QUIET=N: the last layers it goes for (what is out has to land by then: one, and one more for every 3 pieces in flight).
void KernelOps::lab_quiet(int il) const {
    static const int last = [] { const char* v = std::getenv("LAB_QUIET"); return v != nullptr ? std::atoi(v) : 1 + core::LabQueueReads::low_depth() / 3; }();
    core::LabQueueReads::quiet(1, !two_windows_ && (il == 0 || il >= g_.n_layers - last));
    if (!two_windows_ && il > 0) core::LabQueueReads::quiet(2, false);   // nothing stays behind of two windows in flight
}

void KernelOps::take_choices(int il, int T) {
    n_choice_ = 0;
    const int K = g_.n_used;
    if (core::ExpertTier::lab_rule() != 1 || n_want_ != T * K) return;
    if (core::ExpertTier::see_learns()) {
        ++heavy_layers_;
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k)
                if (const int32_t e = h_ids_[t * K + k] >= 0 ? h_ids_[t * K + k] : want_[k * T + t]; want_heavy_[k * T + t] && e >= 0) heavy_.push_back(t << 20 | (il * g_.n_expert + e));
    }
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) choice_[t * K + k] = h_ids_[t * K + k] >= 0 ? h_ids_[t * K + k] : want_[k * T + t];
    n_choice_ = T * K;
}

// Right behind the ids: a look ahead routes the next layers into the same words.
void KernelOps::take_wants(int T) {
    volatile int32_t* const w = sc_->h_wants;
    const int K = g_.n_used;
    n_want_ = 0;
    if (w[0] == kIdPending) return;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < K; ++r) {
            const int32_t e = w[t * K + r];
            want_heavy_[r * T + t] = e == kernels::kWantHeavyHere || (e > 0 && (e & kernels::kWantHeavy) != 0);
            want_[r * T + t] = e < 0 ? -1 : e & (kernels::kWantHeavy - 1);
            w[t * K + r] = kIdPending;
        }
    n_want_ = T * K;
}

// lab: layer il's rows were shown to the router of the layer LAB_EARLY further on. The experts it would choose there (their biased score at
// least LAB_EARLY_BORDER above the middle between the last chosen and the first left out), and that only the file holds, are read ahead, the
// surest first, at most LAB_EARLY_MOST a row. A guess never changes the output: the layer's own router decides.
void KernelOps::ask_early(int il, int T) {
    static const float border = [] { const char* v = std::getenv("LAB_EARLY_BORDER"); return v != nullptr ? (float) std::atof(v) : 0.0f; }();
    static const int most = [] { const char* v = std::getenv("LAB_EARLY_MOST"); return v != nullptr ? std::atoi(v) : 2; }();
    const int to = il + core::ExpertTier::lab_early(), E = g_.n_expert, K = g_.n_used, warm = core::ExpertTier::lab_warm();
    kernels::cpu::ExpertPool* const pool = warm > 0 && tier_->pool() != nullptr && tier_->pool()->groups() > 1 ? tier_->pool() : nullptr;   // both cards' tiers share it
    if (pool) pool->warm_clear(card_ & 1, tier_->cpu_batch_active());
    if (m_.early_gate(il) == nullptr || to >= g_.n_layers) return;
    const int card = m_.card_of(to);
    core::ExpertTier* const tier = m_.shared_tier(card).tier.get();
    if (warm > 0) {   // the cards named them: by rank, all rows' first choices before the second ones
        if (tier == nullptr || !named_) return;
        named_ = false;
        volatile int32_t* const names = (volatile int32_t*) (sc_->h_early + (size_t) il * sc_->early_rows * E);
        const int n = T * kEarlyIds;
        bool here = false;
        for (int spin = 0; !here && spin < 1 << 14; ++spin) {   // a few microseconds: later they are of no use
            here = true;
            for (int i = 0; i < n; ++i) here = here && names[i] != kIdPending;
            if (!here) platform::cpu_relax();
        }
        int m = 0;
        for (int r = 0; here && pool != nullptr && r < kEarlyIds && m < warm; ++r)
            for (int t = 0; t < T && m < warm; ++t) {
                const int32_t e = names[t * kEarlyIds + r];
                bool twice = false;
                for (int i = 0; i < r * T + t && !twice; ++i) twice = names[(i % T) * kEarlyIds + i / T] == e;
                if (e >= 0 && e < E && !twice) m += tier->warm(to - m_.tier_lo(card), e, card_ & 1);
            }
        for (int i = 0; i < n; ++i) names[i] = kIdPending;
        return;
    }
    if (tier == nullptr) return;
    const int tl = to - m_.tier_lo(card);
    const core::OnDevice there(m_.card_device(card));   // the layer may be the other card's
    const std::vector<float>& bias = m_.early_bias(to);
    float* const z = sc_->h_early + (size_t) il * sc_->early_rows * E;
    const volatile int32_t* const landed = (const volatile int32_t*) z;
    const int n = T * E;
    for (int s = 0, i = 0; i < n; ++i)
        while (landed[i] == kIdPending) {
            if (++s > 1 << 16) return;   // not there within some 100 us: no guess
            platform::cpu_relax();
        }
    std::atomic_thread_fence(std::memory_order_acquire);
    float s[512], o[512], near[512];   // near: an expert's best distance from a row's border between chosen and left out
    std::fill(near, near + E, -1e9f);
    for (int t = 0; t < T; ++t) {
        const float* const x = z + (size_t) t * E;
        for (int e = 0; e < E; ++e) s[e] = std::sqrt(x[e] > 20.0f ? x[e] : std::log1p(std::exp(x[e]))) + bias[(size_t) e];
        std::copy(s, s + E, o);
        std::nth_element(o, o + K, o + E, std::greater<float>());
        const float next = o[K], last = *std::min_element(o, o + K), line = 0.5f * (last + next) + border;
        for (int e = 0; e < E; ++e) near[e] = std::max(near[e], s[e] - 0.5f * (last + next));
        for (int m = 0; m < most; ++m) {
            int b = -1;
            for (int e = 0; e < E; ++e)
                if (s[e] > line && (b < 0 || s[e] > s[b]) && !tier->at_hand(tl, e)) b = e;
            if (b < 0) break;
            tier->early(tl, b);
            s[b] = -1e9f;
        }
    }
    for (int i = 0; i < n; ++i) ((int32_t*) z)[i] = kIdPending;
    for (int m = 0; pool != nullptr && m < warm;) {   // the surest first; what there is no time for is not read
        const int e = (int) (std::max_element(near, near + E) - near);
        if (near[e] < -0.05f) break;
        near[e] = -1e9f;
        m += tier->warm(tl, e, card_ & 1);
    }
}

}  // namespace basalt::models::deepseek41
