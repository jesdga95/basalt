// src/models/deepseek41/prefill_ffn_pipe.cpp - PrefillFfnImpl over two interleaved sub-chunks of a long chunk.
//
// The chunk's rows split in two sub-chunks. Each one's routing starts the second card on its share at once, so the
// second card computes one sub-chunk's experts while the main card reads the other's attention. The main card's own
// experts of a layer run once both sub-chunks are routed, each staged group serving both, so the read-ahead takes every
// group once in layer order as in one chunk. A sub-chunk keeps its rows, row map and token list in its own part of the
// chunk's buffers (from row r0 * n_used on), so one sub-chunk's next layer never writes what the other still reads.
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <cstdlib>

namespace basalt::models::deepseek41 {

bool PrefillFfnImpl::pipe_open(int T, int r, int layers) {
    core::OnDevice here(device_);
    const int K = g_.n_used;
    if (!tier_ && !tier_tried_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_.expert_tier(terr);
    }
    // the Engram scratch of a sub-chunk lives in its rows (pipe_scratch): five rows of n_embd per token
    layers = std::min(layers, run_layers_);
    if (!tier_ || has_stq_ || tier_lo_ != 0 || K < 5 || layers < 1 || r <= 0 || r >= T ||
        (int64_t) T * K < prefillp::kAheadPairs || !has_share())
        return false;
    for (int il = 0; il < layers; ++il)
        if (layer_is_exl3(m_.pack().experts[(size_t) il])) return false;
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    stop_prefetch();
    pipe_plan_ = true;
    ahead_ = start_ahead();
    pipe_plan_ = false;
    if (!ahead_) return false;
    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
    const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
    std::string ignored;
    while (issued_ < target)
        if (!issue_next(ignored)) break;
    ahead_primed_ = false;
    pipe_tokens_ = T;
    pipe_[0] = PipeSub{};
    pipe_[1] = PipeSub{};
    pipe_[0].r0 = 0;
    pipe_[0].n = r;
    pipe_[1].r0 = r;
    pipe_[1].n = T - r;
    for (PipeSub& p : pipe_) p.base = (int64_t) p.r0 * K;
    pipe_on_ = true;
    return true;
}

bool PrefillFfnImpl::pipe_rows(int c0, int r) {
    if (!pipe_on_ || !ahead_ || c0 < 0 || r <= 0 || c0 + r >= pipe_tokens_) return false;
    const int K = g_.n_used;
    pipe_[0] = PipeSub{};
    pipe_[1] = PipeSub{};
    pipe_[0].r0 = c0;
    pipe_[0].n = r;
    pipe_[1].r0 = c0 + r;
    pipe_[1].n = pipe_tokens_ - c0 - r;
    for (PipeSub& p : pipe_) p.base = (int64_t) p.r0 * K;
    return true;
}

void PrefillFfnImpl::pipe_ids(int sub, const int32_t* ids, void* stream) {
    core::OnDevice here(device_);
    const PipeSub& P = pipe_[sub];
    cudaStream_t st = (cudaStream_t) stream;
    cudaEventRecord(ids_ev_in_, st);
    cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
    cudaMemcpyAsync(h_ids_, ids + P.base, (size_t) P.n * (size_t) g_.n_used * 4, cudaMemcpyDeviceToHost, ids_st_);
    cudaEventRecord(ids_ev_out_, ids_st_);
}

bool PrefillFfnImpl::pipe_route(int il, int sub, const float* x, const float* w, void* stream, std::string& err) {
    core::OnDevice here(device_);
    PipeSub& P = pipe_[sub];
    cudaStream_t st = (cudaStream_t) stream;
    const int K = g_.n_used, NE = g_.n_expert, T = P.n;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const int tl = il - tier_lo_;
    cudaEventSynchronize(ids_ev_out_);
    cudaEventSynchronize(h_done_[sub]);
    int32_t* const map_h = h_map_[sub];
    int32_t* const tok_h = h_tok_[sub];
    std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot, t of the sub-chunk
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    const std::vector<uint8_t>& away = on_peer_[(size_t) tl];
    auto here_rows = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
    int32_t tok_n = 0;
    P.start.assign((size_t) NE + 1, 0);
    for (int e = 0; e < NE; ++e) {
        if (!away[(size_t) e]) {
            for (int32_t p : by[(size_t) e]) {
                map_h[(size_t) p] = (int32_t) (P.base + tok_n);
                tok_h[tok_n++] = P.r0 + p / K;
            }
        }
        P.start[(size_t) e + 1] = (int64_t) tok_n;
    }
    const std::vector<int> peer = peer_order(tl);
    P.peer = false;
    P.peer_acc = nullptr;
    static const bool joint_env = [] {
        const char* e = std::getenv("BASALT_EXP_PIPE_JOINT");
        return e && e[0] == '1';
    }();
    const int Tj = pipe_[0].n + pipe_[1].n;
    if (sub == 0) {
        joint_ = false;
        if (joint_env && !peer.empty() && pipe_[1].r0 == P.r0 + P.n && active_share(tl)->can_reduce(Tj)) {
            const size_t need = (size_t) Tj * (size_t) g_.n_embd * 4;
            if (joint_cap_ < need) {
                if (joint_acc_) cudaFree(joint_acc_);
                joint_acc_ = nullptr;
                joint_cap_ = 0;
                if (cudaMalloc((void**) &joint_acc_, need) == cudaSuccess) joint_cap_ = need;
                else cudaGetLastError();
            }
            joint_ = joint_acc_ != nullptr;
        }
    }
    if (joint_ && sub == 0) {   // the second card runs this sub-chunk's pairs with the next one's
        joint_by_.assign((size_t) NE, {});
        for (int e : peer) {
            joint_by_[(size_t) e] = by[(size_t) e];
            for (int32_t p : by[(size_t) e]) map_h[(size_t) p] = -1;
        }
        P.peer = true;
        P.peer_acc = joint_acc_;
    } else if (joint_) {
        const int64_t off = (int64_t) pipe_[0].n * K;
        std::vector<std::vector<int32_t>> both((size_t) NE);
        for (int e : peer) {
            std::vector<int32_t>& b = both[(size_t) e];
            b = joint_by_[(size_t) e];
            for (int32_t p : by[(size_t) e]) b.push_back((int32_t) (p + off));
        }
        std::vector<int32_t> map_j((size_t) Tj * (size_t) K, 0);
        int64_t end = 0;
        const PipeSub& A = pipe_[0];
        if (!start_peer(il, Tj, x + (size_t) A.r0 * (size_t) g_.n_embd, w + A.base, both, peer, 0, end, map_j.data(),
                        P.peer_acc, st, err, joint_acc_))
            return false;
        for (int e : peer)
            for (int32_t p : by[(size_t) e]) map_h[(size_t) p] = -1;
        P.peer = true;
        P.peer_acc = joint_acc_ + (size_t) A.n * (size_t) g_.n_embd;
        P.peer_set = active_share(tl)->last_set();
        pipe_[0].peer_set = P.peer_set;
    } else if (!peer.empty()) {
        int64_t end = 0;
        if (!start_peer(il, T, x + (size_t) P.r0 * (size_t) g_.n_embd, w + P.base, by, peer, P.base + tok_n, end, map_h,
                        P.peer_acc, st, err))
            return false;
        P.peer = true;
        P.peer_set = active_share(tl)->last_set();
    }
    // the second sub-chunk takes the same experts of this layer; after it, the next layer's
    if (sub == 0) {
        if (!joint_) prepare_peer(il);
    }
    else if (tl + 1 < run_layers_) prepare_peer(il + 1);

    P.granges.assign((size_t) G, {});
    int32_t* const bnd_h0 = h_bnd_[sub];
    size_t bnd_total = 0;
    for (int g = 0; g < G; ++g) {
        const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
        for (int q0 = e0; q0 < e1;) {
            if (here_rows(q0) == 0) {
                ++q0;
                continue;
            }
            int q1 = q0, last = q0;
            int64_t rows = 0, max_rows = 0;
            while (q1 < e1 && (q1 == q0 || rows + here_rows(q1) <= max_rows_)) {
                rows += here_rows(q1);
                max_rows = std::max<int64_t>(max_rows, here_rows(q1));
                if (here_rows(q1) > 0) last = q1;
                ++q1;
            }
            q1 = last + 1;
            int32_t* const bnd_h = bnd_h0 + bnd_total;
            for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (P.start[(size_t) q] - P.start[(size_t) q0]);
            P.granges[(size_t) g].push_back({q0, q1, rows, max_rows, bnd_total});
            bnd_total += (size_t) (q1 - q0 + 1);
            q0 = q1;
        }
    }
    if (tok_n > 0) cudaMemcpyAsync(tok_all_ + P.base, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(map_ + P.base, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
    if (bnd_total > 0)
        cudaMemcpyAsync(bnd_all_ + (size_t) sub * bnd_cap_, bnd_h0, bnd_total * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(h_done_[sub], st);
    return true;
}

bool PrefillFfnImpl::pipe_products(int il, const float* x, void* stream, std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    cudaStream_t st = (cudaStream_t) stream;
    const int NE = g_.n_expert;
    const int G = (NE + kStageExperts - 1) / kStageExperts;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
    mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, pipe_tokens_, st);
    for (int g = 0; g < G; ++g) {
        while (issued_ <= consumed_)
            if (!issue_next(err)) return false;
        Stage& D = dstage_[consumed_ % prefillp::kAheadSlots];
        const int e0 = g * kStageExperts;
        cudaStreamWaitEvent(st, D.copied, 0);
        for (int sub = 0; sub < 2; ++sub) {
            const PipeSub& P = pipe_[sub];
            for (const PipeRange& rg : P.granges[(size_t) g]) {
                const int q0 = rg.q0, q1 = rg.q1;
                const int64_t rows = rg.rows, max_rows = rg.max_rows;
                const int32_t* const bnd_d = bnd_all_ + (size_t) sub * bnd_cap_ + rg.bnd_off;
                const int32_t* tk = tok_all_ + P.base + P.start[(size_t) q0];
                const int32_t* pr = ident_ + P.base + P.start[(size_t) q0];
                uint8_t* blobs = D.blobs + staged_stride(el) * (size_t) (q0 - e0);
                const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
                const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
                mmq::gather_q8(xq_tok_, pipe_tokens_, tk, xq1_, rows, g_.n_embd, st);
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
                mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il],
                                             st, &tails);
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
                d.dst = rows_;
                d.ld_dst = g_.n_embd;
                ctx_.run(d, st);
            }
        }
        cudaEventRecord(D.done, st);
        ++consumed_;
        while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, (int64_t) run_layers_ * G))
            if (!issue_next(err)) return false;
    }
    return true;
}

bool PrefillFfnImpl::pipe_finish(int il, int sub, const float* w, float* out, void* stream, std::string& err) {
    core::OnDevice here(device_);
    const PipeSub& P = pipe_[sub];
    if (P.peer && !active_share(il - tier_lo_)->join_set(P.peer_set, stream, err)) return false;
    weighted_sum_tokens(rows_, map_ + P.base, w + P.base, P.n, g_.n_used, g_.n_embd, out + (size_t) P.r0 * g_.n_embd,
                        stream, P.peer_acc);
    if (sub == 1 && il == tier_lo_ + run_layers_ - 1) bal_release();   // the balance's room goes back after the chunk
    return true;
}

float* PrefillFfnImpl::pipe_scratch(int sub) { return rows_ + (size_t) pipe_[sub].base * (size_t) g_.n_embd; }

}  // namespace basalt::models::deepseek41
