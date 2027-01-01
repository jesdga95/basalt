// src/models/deepseek41/prefill_ffn_dual.cpp - dual-chunk layer-major routed MoE FFN sharing one read-ahead H2D pass.
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <algorithm>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {
bool stage_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: staging prompt experts: ") + cudaGetErrorString(rc);
    return false;
}
}  // namespace

void PrefillFfnImpl::disable_dual() {
    core::OnDevice here(device_);
    if (ids1_staged_layer_ >= 0 && ids1_ev_out_) cudaEventSynchronize(ids1_ev_out_);
    release_dual();
}

void PrefillFfnImpl::release_dual() {
    for (int i = 0; i < 2; ++i) {
        if (h_done1_[i]) {
            cudaEventSynchronize(h_done1_[i]);
            cudaEventDestroy(h_done1_[i]);
            h_done1_[i] = nullptr;
        }
    }
    if (ids1_ev_in_) { cudaEventDestroy(ids1_ev_in_); ids1_ev_in_ = nullptr; }
    if (ids1_ev_out_) { cudaEventDestroy(ids1_ev_out_); ids1_ev_out_ = nullptr; }
    for (void* p : dual_dev_) cudaFree(p);
    dual_dev_.clear();
    for (void* p : dual_pinned_) cudaFreeHost(p);
    dual_pinned_.clear();
    xq_tok1_ = nullptr;
    rows1_ = nullptr;
    map1_ = tok_all1_ = bnd_all1_ = nullptr;
    h_ids1_ = nullptr;
    h_tok1_[0] = h_tok1_[1] = h_map1_[0] = h_map1_[1] = h_bnd1_[0] = h_bnd1_[1] = nullptr;
    ids1_staged_layer_ = -1;
    ids1_staged_tokens_ = 0;
    dual_ready_ = false;
}

bool PrefillFfnImpl::enable_dual(std::string& err) {
    if (dual_ready_) return true;
    if (peer_windows_ || has_stq_ || all_stq_ || m_.cards() > 1 || has_share()) {
        err = "dual-chunk prefill requires single-card native experts";
        return false;
    }
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    namespace iq = basalt::prefill::iq;
    // Ensure ahead_pool_ is allocated first so dual buffers never crowd it out.
    if (!ahead_buffers()) {
        cudaGetLastError();
        err = "out of device memory for read-ahead pool";
        return false;
    }
    auto ddev = [&](auto*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dual_dev_.push_back(v);
        p = (std::remove_reference_t<decltype(p)>) v;
        return true;
    };
    auto dpin = [&](auto*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        dual_pinned_.push_back(v);
        p = (std::remove_reference_t<decltype(p)>) v;
        return true;
    };
    const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
    const size_t E = (size_t) cap_ * K;
    const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
    const size_t xq_tok_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) cap_, g_.n_embd),
                                                 has_iq_ ? iq::act_bytes((int64_t) cap_, g_.n_embd) : 0);
    bool ok = ddev(xq_tok1_, xq_tok_bytes) && ddev(rows1_, E * n * 4) && ddev(map1_, E * 4) &&
              ddev(tok_all1_, E * 4) && ddev(bnd_all1_, bnd_cap * 4) && dpin(h_ids1_, E * 4) &&
              cudaEventCreateWithFlags(&ids1_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids1_ev_out_, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < 2; ++i) {
        ok = dpin(h_tok1_[i], E * 4) && dpin(h_map1_[i], E * 4) && dpin(h_bnd1_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done1_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    if (!ok) {
        release_dual();
        cudaGetLastError();
        err = "out of memory for dual-chunk FFN buffers";
        return false;
    }
    dual_ready_ = true;
    return true;
}

bool PrefillFfnImpl::can_dual_ahead(int T0) const {
    // lab: this branch's own ways of reading a prompt's experts know one chunk at a time
    return !peer_windows_ && !has_stq_ && !has_share() && tier_ && !own_read_ahead() && reads_ahead(T0) &&
           !chunk_all_vram_iq(T0);
}

bool PrefillFfnImpl::quantize_routed_input(int il, int T, const float* x, int slot, void* stream, std::string& err) {
    (void) err;
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    void* dst = slot == 0 ? xq_tok_ : xq_tok1_;
    if (T <= 0) return true;
    if (iq_layer(el)) basalt::prefill::iq::quantize_act(x, T, g_.n_embd, dst, st);
    else basalt::prefill::mmq::quantize(x, nullptr, dst, el.gu_type, g_.n_embd, g_.n_embd, T, st);
    return true;
}

bool PrefillFfnImpl::prepare_routed_slot(int il, int T, const int32_t* ids, int slot, void* stream, std::string& err) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    const size_t bytes = (size_t) T * (size_t) g_.n_used * sizeof(*ids);
    if (slot == 0) {
        if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
        ids_staged_layer_ = -1;
        ids_x_f16_ready_ = false;
        if (il == tier_lo_) {
            if (!stage_ok(stop_prefetch(), err)) return false;
            ahead_ = false;
            ahead_primed_ = true;
            if (!can_dual_ahead(T)) {
                err = "deepseek41: dual-chunk read-ahead unavailable";
                return false;
            }
            ahead_ = start_ahead();
            if (!ahead_) {
                err = "deepseek41: failed to start read-ahead for dual-chunk prefill";
                return false;
            }
            while (can_issue_next(-1))
                if (!issue_next(err)) return false;
        }
        if (!stage_ok(cudaEventRecord(ids_ev_in_, st), err) ||
            !stage_ok(cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0), err) ||
            !stage_ok(cudaMemcpyAsync(h_ids_, ids, bytes, cudaMemcpyDeviceToHost, ids_st_), err) ||
            !stage_ok(cudaEventRecord(ids_ev_out_, ids_st_), err))
            return false;
        ids_staged_layer_ = il;
        ids_staged_tokens_ = T;
        return true;
    }
    if (ids1_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids1_ev_out_), err)) return false;
    ids1_staged_layer_ = -1;
    if (!stage_ok(cudaEventRecord(ids1_ev_in_, st), err) ||
        !stage_ok(cudaStreamWaitEvent(ids_st_, ids1_ev_in_, 0), err) ||
        !stage_ok(cudaMemcpyAsync(h_ids1_, ids, bytes, cudaMemcpyDeviceToHost, ids_st_), err) ||
        !stage_ok(cudaEventRecord(ids1_ev_out_, ids_st_), err))
        return false;
    ids1_staged_layer_ = il;
    ids1_staged_tokens_ = T;
    return true;
}

bool PrefillFfnImpl::routed_dual(int il, int T0, int T1, void* stream, std::string& err) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    namespace mmq = basalt::prefill::mmq;
    namespace iq = basalt::prefill::iq;
    if (!ahead_) {
        err = "deepseek41: routed_dual called without active read-ahead";
        return false;
    }
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    if (ids1_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids1_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    ids1_staged_layer_ = -1;
    const int buf = il & 1;
    if (!stage_ok(cudaEventSynchronize(h_done_[buf]), err) ||
        !stage_ok(cudaEventSynchronize(h_done1_[buf]), err))
        return false;

    const int K = g_.n_used, NE = g_.n_expert;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    struct Range {
        int q0 = 0, q1 = 0;
        int64_t rows = 0, max_rows = 0;
        size_t bnd_off = 0;
    };
    struct Plan {
        int T = 0;
        int32_t tok_n = 0;
        size_t bnd_total = 0;
        std::vector<int64_t> start;
        std::vector<std::vector<Range>> granges;
    };
    auto build_plan = [&](int T, const int32_t* h_ids, int32_t* map_h, int32_t* tok_h, int32_t* bnd_base, Plan& pl) {
        pl.T = T;
        std::vector<std::vector<int32_t>> by((size_t) NE);
        for (int e = 0; e < T * K; ++e) {
            if (h_ids[e] < 0 || h_ids[e] >= NE) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids[e]].push_back(e);
        }
        pl.start.assign((size_t) NE + 1, 0);
        pl.tok_n = 0;
        for (int e = 0; e < NE; ++e) {
            for (int32_t p : by[(size_t) e]) {
                map_h[(size_t) p] = pl.tok_n;
                tok_h[pl.tok_n++] = p / K;
            }
            pl.start[(size_t) e + 1] = (int64_t) pl.tok_n;
        }
        pl.granges.assign((size_t) G, {});
        pl.bnd_total = 0;
        for (int g = 0; g < G; ++g) {
            const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
            for (int q0 = e0; q0 < e1;) {
                if (by[(size_t) q0].empty()) {
                    ++q0;
                    continue;
                }
                int q1 = q0, last = q0;
                int64_t rows = 0, max_rows = 0;
                while (q1 < e1 && (q1 == q0 || rows + (int64_t) by[(size_t) q1].size() <= max_rows_)) {
                    const int64_t c = (int64_t) by[(size_t) q1].size();
                    rows += c;
                    max_rows = std::max<int64_t>(max_rows, c);
                    if (c > 0) last = q1;
                    ++q1;
                }
                q1 = last + 1;
                int32_t* const bnd_h = bnd_base + pl.bnd_total;
                for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (pl.start[(size_t) q] - pl.start[(size_t) q0]);
                pl.granges[(size_t) g].push_back({q0, q1, rows, max_rows, pl.bnd_total});
                pl.bnd_total += (size_t) (q1 - q0 + 1);
                q0 = q1;
            }
        }
        return true;
    };

    Plan pl[2];
    if (!build_plan(T0, h_ids_, h_map_[buf], h_tok_[buf], h_bnd_[buf], pl[0]) ||
        !build_plan(T1, h_ids1_, h_map1_[buf], h_tok1_[buf], h_bnd1_[buf], pl[1]))
        return false;

    if (pl[0].tok_n > 0) cudaMemcpyAsync(tok_all_, h_tok_[buf], (size_t) pl[0].tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map_, h_map_[buf], (size_t) T0 * K * 4, cudaMemcpyHostToDevice, st);
    if (pl[0].bnd_total > 0) cudaMemcpyAsync(bnd_all_, h_bnd_[buf], pl[0].bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[buf], st);

    if (pl[1].tok_n > 0) cudaMemcpyAsync(tok_all1_, h_tok1_[buf], (size_t) pl[1].tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map1_, h_map1_[buf], (size_t) T1 * K * 4, cudaMemcpyHostToDevice, st);
    if (pl[1].bnd_total > 0) cudaMemcpyAsync(bnd_all1_, h_bnd1_[buf], pl[1].bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done1_[buf], st);

    const bool use_iq = iq_layer(el);
    const bool zero_copy = use_iq || direct_weights(el, g_);
    void* const xq_toks[2] = {xq_tok_, xq_tok1_};
    const int32_t* const tok_alls[2] = {tok_all_, tok_all1_};
    const int32_t* const bnd_alls[2] = {bnd_all_, bnd_all1_};
    float* const row_bufs[2] = {rows_, rows1_};

    for (int g = 0; g < G; ++g) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        Stage& D = dstage_[consumed_ % kAheadDesc];
        const int e0 = g * kStageExperts;
        cudaStreamWaitEvent(st, D.copied, 0);
        for (int s = 0; s < 2; ++s) {
            for (const Range& rg : pl[s].granges[(size_t) g]) {
                const int q0 = rg.q0, q1 = rg.q1;
                const int64_t rows = rg.rows, max_rows = rg.max_rows;
                const int32_t* const bnd_d = bnd_alls[s] + rg.bnd_off;
                const int32_t* tk = tok_alls[s] + pl[s].start[(size_t) q0];
                const int32_t* pr = ident_ + pl[s].start[(size_t) q0];
                uint8_t* blobs = zero_copy ? nullptr : (D.blobs + staged_stride(el) * (size_t) (q0 - e0));
                const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
                const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
                if (use_iq) {
                    iq::group_from_bounds(bnd_d, q1 - q0, iq_scr_, st);
                    iq::run(iq_geom(il, el, L), q1 - q0, rows, w_gu, iq_scr_, xq_toks[s], tk, gu_,
                            row_bufs[s] + (size_t) pl[s].start[(size_t) q0] * g_.n_embd, nullptr, st);
                    continue;
                }
                mmq::gather_q8(xq_toks[s], pl[s].T, tk, xq1_, rows, g_.n_embd, st);
                mmq::Product p;
                p.w = zero_copy ? nullptr : blobs;
                p.w_ptrs = w_gu;
                p.type = el.gu_type;
                p.w_rows = 2 * (int64_t) g_.n_ff_exp;
                p.w_cols = g_.n_embd;
                p.expert_bytes = staged_stride(el);
                p.n = q1 - q0;
                p.xq = xq1_;
                p.bounds = bnd_d;
                p.ids = ident_;
                p.total_rows = rows;
                p.max_rows = max_rows;
                p.dst = gu_;
                p.ld_dst = p.w_rows;
                ctx_.run(p, st);
                const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
                mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
                mmq::Product d;
                d.w = zero_copy ? nullptr : (blobs + L.down_off);
                d.w_ptrs = w_dn;
                d.type = el.d_type;
                d.w_rows = g_.n_embd;
                d.w_cols = g_.n_ff_exp;
                d.expert_bytes = staged_stride(el);
                d.n = q1 - q0;
                d.xq = xq2_;
                d.bounds = bnd_d;
                d.ids = pr;
                d.total_rows = rows;
                d.max_rows = max_rows;
                d.dst = row_bufs[s];
                d.ld_dst = g_.n_embd;
                ctx_.run(d, st);
            }
        }
        cudaEventRecord(D.done, st);
        ++consumed_;
        while (can_issue_next(-1))
            if (!issue_next(err)) return false;
    }
    return true;
}

void PrefillFfnImpl::finish_dual_slot(int slot, int T, const float* w, float* out, void* stream) {
    core::OnDevice here(device_);
    weighted_sum_tokens(slot == 0 ? rows_ : rows1_, slot == 0 ? map_ : map1_, w, T, g_.n_used, g_.n_embd, out, stream,
                        nullptr);
}

}  // namespace basalt::models::deepseek41
