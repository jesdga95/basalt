// src/prefill/peer_share_bufs.cpp - PeerShare buffer sizing, on-demand dynamic buffers, and teardown.
#include "peer_share_internal.hpp"

namespace basalt::prefill {
using namespace peer_share_detail;

bool PeerShare::Impl::ensure_act() {
    if (h) return true;
    const core::OnDevice od(peer);
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, (size_t) active_launch_rows * (size_t) d.n_ff * 4);
    if (e != cudaSuccess) {
        note_err(e);
        return false;
    }
    h = (float*) p;
    h_lazy = true;
    return true;
}

int PeerShare::Impl::ensure_nonreduce_out() {
    const core::OnDevice od(peer);
    const size_t bytes = (size_t) active_launch_rows * (size_t) d.n_embd * 4;
    const size_t need = malloc_bytes_or_zero(bytes);
    const size_t keep = extra_stage_keep_bytes(d);
    int avail = 1;
    for (int b = 1; b < d.bufs; ++b) {
        if (out[b]) {
            ++avail;
            continue;
        }
        size_t free_b = 0, total_b = 0;
        if (d.peer_reserve_bytes > 0 && (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < sat_add(need, keep)))
            break;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        size_t after_b = 0;
        if (d.peer_reserve_bytes > 0 && (cudaMemGetInfo(&after_b, &total_b) != cudaSuccess || after_b < keep)) {
            cudaFree(p);
            (void) cudaGetLastError();
            break;
        }
        out[b] = (float*) p;
        out_lazy[b] = true;
        ++avail;
    }
    return avail;
}

void PeerShare::Impl::free_lazy_out() {
    for (int b = 1; b < kMaxBufs; ++b) {
        if (out_lazy[b] && out[b]) {
            cudaFree(out[b]);
            out[b] = nullptr;
            out_lazy[b] = false;
        }
    }
}

void PeerShare::Impl::free_extra_stage() {
    if (stage_count <= d.stage_bufs) return;
    drain();
    const core::OnDevice od(peer);
    if (s_stage) cudaStreamSynchronize(s_stage);
    if (s_prod) cudaStreamSynchronize(s_prod);
    if (s_out) cudaStreamSynchronize(s_out);
    for (int k = d.stage_bufs; k < stage_count; ++k) {
        if (stage[k]) cudaFree(stage[k]), stage[k] = nullptr;
        if (w_ptrs[k]) cudaFree(w_ptrs[k]), w_ptrs[k] = nullptr;
        if (ev_staged[k]) cudaEventDestroy(ev_staged[k]), ev_staged[k] = nullptr;
        if (ev_free[k]) cudaEventDestroy(ev_free[k]), ev_free[k] = nullptr;
    }
    stage_count = d.stage_bufs;
    next_sb = 0;
}

int64_t PeerShare::Impl::fit_launch_rows(int n_tokens, bool want_reduce) const {
    const int64_t want = target_launch_rows(d, n_tokens);
    if (!d.reduce_primary || n_tokens <= 0) return want;
    const size_t acc_need = want_reduce ? malloc_bytes_or_zero((size_t) n_tokens * (size_t) d.n_embd * 4) : 0;
    const size_t act_need = malloc_bytes_or_zero((size_t) n_tokens * act_row_stride(d));
    const core::OnDevice od(peer);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return want;
    const size_t cur_lb = launch_scratch_bytes(d, active_launch_rows);
    // The launch buffers are allocated before ensure_act_dev and ensure_reduce. Neither cached allocation
    // is available to pay for scratch, even when this launch skips reduction.
    const size_t pool = sat_add(free_b, cur_lb);
    const size_t acc_held = malloc_bytes_or_zero(d_acc_bytes), act_held = malloc_bytes_or_zero(d_act_bytes);
    return pick_launch_rows(d, n_tokens, want_reduce, acc_need > acc_held ? acc_need - acc_held : 0,
                            act_need > act_held ? act_need - act_held : 0, pool,
                            [&](int64_t rows) { return launch_scratch_bytes(d, rows); });
}

bool PeerShare::Impl::ensure_launch_bufs(int64_t want_rows) {
    if (!d.reduce_primary || want_rows == active_launch_rows) return true;
    if (want_rows > active_launch_rows) free_extra_stage();
    drain();
    const core::OnDevice od(peer);
    if (s_prod) cudaStreamSynchronize(s_prod);
    if (s_out) cudaStreamSynchronize(s_out);
    free_lazy_out();
    if (h_lazy && h) {
        cudaFree(h);
        h = nullptr;
        h_lazy = false;
    }
    if (xq) cudaFree(xq), xq = nullptr;
    if (h_scratch) cudaFree(h_scratch), h_scratch = nullptr;
    if (out[0]) cudaFree(out[0]), out[0] = nullptr;
    if (gu) cudaFree(gu), gu = nullptr;
    if (hq) cudaFree(hq), hq = nullptr;
    active_launch_rows = 0;
    auto try_alloc = [&](int64_t rows) -> bool {
        if (d.custom_products) {
            void *ph = nullptr, *pout = nullptr;
            const bool ok = cudaMalloc(&ph, (size_t) rows * (size_t) d.n_ff * sizeof(uint16_t)) == cudaSuccess &&
                            cudaMalloc(&pout, (size_t) rows * (size_t) d.n_embd * 4) == cudaSuccess;
            if (!ok) {
                if (pout) cudaFree(pout);
                if (ph) cudaFree(ph);
                (void) cudaGetLastError();
                return false;
            }
            h_scratch = ph;
            out[0] = (float*) pout;
            active_launch_rows = rows;
            return true;
        }
        void *pxq = nullptr, *pout = nullptr, *pgu = nullptr, *phq = nullptr;
        const bool ok = cudaMalloc(&pxq, mmq::q8_bytes(rows, d.n_embd)) == cudaSuccess &&
                        cudaMalloc(&pout, (size_t) rows * (size_t) d.n_embd * 4) == cudaSuccess &&
                        cudaMalloc(&pgu, (size_t) rows * (size_t) d.n_ff * 2 * 4) == cudaSuccess &&
                        cudaMalloc(&phq, mmq::q8_bytes(rows, d.n_ff)) == cudaSuccess;
        if (!ok) {
            if (phq) cudaFree(phq);
            if (pgu) cudaFree(pgu);
            if (pout) cudaFree(pout);
            if (pxq) cudaFree(pxq);
            (void) cudaGetLastError();
            return false;
        }
        xq = pxq;
        out[0] = (float*) pout;
        gu = (float*) pgu;
        hq = phq;
        active_launch_rows = rows;
        return true;
    };
    if (try_alloc(want_rows)) return true;
    const int64_t min_step = std::min<int64_t>(d.launch_rows, 1024);
    return want_rows > min_step && try_alloc(min_step);
}

bool PeerShare::Impl::ensure_act_dev(size_t need) {
    if (!d.reduce_primary || need == 0) return true;
    if (d_act && d_act_bytes >= need && d_act_bytes < need + (32ull << 20)) return true;
    if (d_act_bytes < need) free_extra_stage();
    drain();
    if (main >= 0 && s_main) {
        const core::OnDevice om(main);
        cudaStreamSynchronize(s_main);
    }
    const core::OnDevice od(peer);
    if (s_prod) cudaStreamSynchronize(s_prod);
    if (d_act) {
        cudaFree(d_act);
        d_act = nullptr;
        d_act_bytes = 0;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, need) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    d_act = p;
    d_act_bytes = need;
    return true;
}

bool PeerShare::Impl::ensure_reduce(size_t need) {
    if (need == 0) return false;
    if (d_acc_fixed) return d_acc != nullptr && d_acc_bytes >= need;
    if (d_acc && d_acc_bytes >= need && (!d.reduce_primary || d_acc_bytes < need + (64ull << 20))) return true;
    if (d.reduce_primary && d_acc_bytes < need) free_extra_stage();
    drain();
    const core::OnDevice od(peer);
    if (s_prod) cudaStreamSynchronize(s_prod);
    if (s_out) cudaStreamSynchronize(s_out);
    free_lazy_out();
    if (d_acc) {
        cudaFree(d_acc);
        d_acc = nullptr;
        d_acc_bytes = 0;
    }
    size_t free_b = 0, total_b = 0;
    const size_t need_gran = malloc_bytes_or_zero(need);
    const size_t keep = reduce_keep_bytes(d);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < sat_add(need_gran, keep)) return false;
    void* p = nullptr;
    if (cudaMalloc(&p, need) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    size_t after_b = 0;
    if (cudaMemGetInfo(&after_b, &total_b) != cudaSuccess || after_b < keep) {
        cudaFree(p);
        (void) cudaGetLastError();
        return false;
    }
    d_acc = (float*) p;
    d_acc_bytes = need;
    return true;
}

void PeerShare::Impl::ensure_extra_stage(int prepared_n) {
    if (!d.reduce_primary || d.group_bytes == 0) return;
    const int rpb = ram_per_buf(d);
    const int want_max = std::min(kMaxStageBufs, std::max(d.stage_bufs, (kMaxDynamicStageExperts + rpb - 1) / rpb));
    if (stage_count >= want_max) return;
    const size_t wp_bytes = (size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*);
    const size_t one_need =
        (size_t) core::cuda_malloc_bytes(d.group_bytes) + (size_t) core::cuda_malloc_bytes(wp_bytes);
    const size_t extra_keep = extra_stage_keep_bytes(d);
    const core::OnDevice od(peer);
    size_t free_b = 0, total_b = 0;
    const size_t required = sat_add(one_need, extra_keep);
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < required) return;
    drain();
    const int old_sb = stage_count;
    while (stage_count < want_max && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
           free_b >= required) {
        void *sp = nullptr, *wp = nullptr;
        cudaEvent_t es = nullptr, ef = nullptr;
        const bool ok = cudaMalloc(&sp, d.group_bytes) == cudaSuccess && cudaMalloc(&wp, wp_bytes) == cudaSuccess &&
                        cudaEventCreateWithFlags(&es, cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreateWithFlags(&ef, cudaEventDisableTiming) == cudaSuccess;
        size_t after_b = 0;
        if (!ok || cudaMemGetInfo(&after_b, &total_b) != cudaSuccess || after_b < extra_keep) {
            if (es) cudaEventDestroy(es);
            if (ef) cudaEventDestroy(ef);
            if (wp) cudaFree(wp);
            if (sp) cudaFree(sp);
            (void) cudaGetLastError();
            break;
        }
        stage[stage_count] = (uint8_t*) sp;
        w_ptrs[stage_count] = (const void**) wp;
        ev_staged[stage_count] = es;
        ev_free[stage_count] = ef;
        ++stage_count;
    }
    if (stage_count > old_sb && prepared_n > 0) next_sb = old_sb;
}

void PeerShare::Impl::free_reduce() {
    free_extra_stage();
    if (d_acc && !d_acc_fixed) {
        drain();
        const core::OnDevice od(peer);
        if (s_prod) cudaStreamSynchronize(s_prod);
        if (s_out) cudaStreamSynchronize(s_out);
        cudaFree(d_acc);
        d_acc = nullptr;
        d_acc_bytes = 0;
    }
    if (d.reduce_primary && d_act) {
        drain();
        if (main >= 0 && s_main) {
            const core::OnDevice om(main);
            cudaStreamSynchronize(s_main);
        }
        const core::OnDevice od(peer);
        if (s_prod) cudaStreamSynchronize(s_prod);
        cudaFree(d_act);
        d_act = nullptr;
        d_act_bytes = 0;
    }
}

PeerShare::Impl::~Impl() {
    if (worker.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        worker.join();
    }
    if (main >= 0) {
        const core::OnDevice od(main);
        for (cudaStream_t s : {s_main, s_rows})
            if (s) (void) cudaStreamQuery(s);
    }
    if (peer >= 0) {
        const core::OnDevice od(peer);
        for (cudaStream_t s : {s_stage, s_prod, s_out})
            if (s) (void) cudaStreamQuery(s);
        for (cudaStream_t s : {s_stage, s_prod, s_out})
            if (s) cudaStreamSynchronize(s);
    }
    if (main >= 0) {
        const core::OnDevice od(main);
        for (cudaStream_t s : {s_main, s_rows})
            if (s) cudaStreamSynchronize(s);
    }
    if (peer >= 0) {
        const core::OnDevice od(peer);
        for (cudaStream_t s : {s_stage, s_prod, s_out})
            if (s) cudaStreamDestroy(s);
        if (ev_xin) cudaEventDestroy(ev_xin);
        if (ev_acc_out) cudaEventDestroy(ev_acc_out);
        for (int k = d.stage_bufs; k < stage_count; ++k) {
            if (stage[k]) cudaFree(stage[k]);
            if (w_ptrs[k]) cudaFree(w_ptrs[k]);
        }
        for (int k = 0; k < kMaxStageBufs; ++k) {
            if (ev_staged[k]) cudaEventDestroy(ev_staged[k]);
            if (ev_free[k]) cudaEventDestroy(ev_free[k]);
        }
        for (int b = 0; b < kMaxBufs; ++b)
            for (cudaEvent_t e : {ev_done[b], ev_out[b], ev_p2p_ret[b]})
                if (e) cudaEventDestroy(e);
        ctx.reset();
        if (d_acc && !d_acc_fixed) cudaFree(d_acc);
        if (d.reduce_primary) {
            if (d_act) cudaFree(d_act);
            if (h_scratch) cudaFree(h_scratch);
            if (xq) cudaFree(xq);
            if (out[0]) cudaFree(out[0]);
            if (gu) cudaFree(gu);
            if (hq) cudaFree(hq);
        }
        if (h_lazy && h) cudaFree(h);
        free_lazy_out();
        for (void* p : dev_peer) cudaFree(p);
    }
    if (main >= 0) {
        const core::OnDevice od(main);
        for (cudaStream_t s : {s_main, s_rows})
            if (s) cudaStreamDestroy(s);
        for (cudaEvent_t e : {ev_x, ev_xq, ev_end})
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : ev_rows)
            if (e) cudaEventDestroy(e);
        if (dxq) cudaFree(dxq);
        if (dw_main) cudaFree(dw_main);
        for (int b = 0; b < kMaxBufs; ++b)
            if (d_ret[b]) cudaFree(d_ret[b]);
    }
    for (void* p : host) cudaFreeHost(p);
}

uint64_t PeerShare::peer_bytes(const Dims& d) {
    uint64_t sum = 0;
    layout(d, [&](size_t b) { sum += core::cuda_malloc_bytes(b); }, [](size_t) {});
    return sum;
}

uint64_t PeerShare::main_bytes(const Dims& d) {
    uint64_t sum = core::cuda_malloc_bytes(main_dxq_bytes(d));
    if (const size_t rb = main_p2p_ret_bytes(d); rb > 0) sum += (uint64_t) d.bufs * core::cuda_malloc_bytes(rb);
    if (const size_t wb = main_w_bounce_bytes(d); wb > 0) sum += core::cuda_malloc_bytes(wb);
    return sum;
}

uint64_t PeerShare::host_bytes(const Dims& d) {
    uint64_t sum = 0;
    layout(d, [](size_t) {}, [&](size_t b) { sum += b; });
    return sum;
}

bool PeerShare::can_reduce(int n_tokens) const {
    if (!m_ || n_tokens <= 0 || n_tokens > m_->d.max_tokens) return false;
    const size_t need = (size_t) n_tokens * (size_t) m_->d.n_embd * 4;
    if (m_->d_acc_fixed) return m_->d_acc != nullptr && m_->d_acc_bytes >= need;
    if (m_->d_acc_bytes >= need) return true;
    const core::OnDevice od(m_->peer);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    size_t pool = free_b + malloc_bytes_or_zero(m_->d_acc_bytes) + m_->extra_stage_bytes();
    if (m_->d.reduce_primary) {
        const size_t act_need = malloc_bytes_or_zero((size_t) n_tokens * act_row_stride(m_->d));
        const size_t cur_lb = launch_scratch_bytes(m_->d, m_->active_launch_rows);
        const int64_t min_rows = std::min<int64_t>(target_launch_rows(m_->d, n_tokens), 1024);
        const size_t want_lb = launch_scratch_bytes(m_->d, min_rows);
        const size_t add = malloc_bytes_or_zero(m_->d_act_bytes) + cur_lb;
        const size_t sub = act_need + want_lb;
        pool = pool + add > sub ? pool + add - sub : 0;
    }
    return pool >= sat_add(malloc_bytes_or_zero(need), reduce_keep_bytes(m_->d));
}

int PeerShare::stage_capacity(int n_tokens) const {
    if (!m_) return 0;
    const int rpb = ram_per_buf(m_->d);
    if (n_tokens <= 0 || !m_->d.reduce_primary || m_->d.group_bytes == 0) return m_->active_stage_bufs() * rpb;
    const int want_max = std::min(kMaxStageBufs, std::max(m_->d.stage_bufs, (kMaxDynamicStageExperts + rpb - 1) / rpb));
    const core::OnDevice od(m_->peer);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return m_->d.stage_bufs * rpb;
    const size_t pool =
        free_b + malloc_bytes_or_zero(m_->d_acc_bytes) + malloc_bytes_or_zero(m_->d_act_bytes) + m_->extra_stage_bytes();
    const size_t acc_need = malloc_bytes_or_zero((size_t) n_tokens * (size_t) m_->d.n_embd * 4);
    const size_t act_need = malloc_bytes_or_zero((size_t) n_tokens * act_row_stride(m_->d));
    const size_t cur_lb = launch_scratch_bytes(m_->d, m_->active_launch_rows);
    const size_t want_lb = launch_scratch_bytes(m_->d, target_launch_rows(m_->d, n_tokens));
    const size_t eff_pool = pool + cur_lb > want_lb ? pool + cur_lb - want_lb : 0;
    const size_t keep = sat_add(sat_add(acc_need, act_need), extra_stage_keep_bytes(m_->d));
    const size_t wp_bytes = (size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*);
    const size_t one_need =
        (size_t) core::cuda_malloc_bytes(m_->d.group_bytes) + (size_t) core::cuda_malloc_bytes(wp_bytes);
    const int extra = eff_pool > keep ? (int) std::min<size_t>((eff_pool - keep) / one_need, (size_t) (want_max - m_->d.stage_bufs)) : 0;
    return (m_->d.stage_bufs + extra) * rpb;
}

void PeerShare::release_reduce() {
    if (m_) m_->free_reduce();
}

}  // namespace basalt::prefill
