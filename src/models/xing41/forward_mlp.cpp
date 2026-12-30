// src/models/xing41/forward_mlp.cpp - Xing4.1-Flash dense SwiGLU and MoE (router + core::ExpertTier + shared experts).
#include "models/xing41/forward.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"
#include "models/xing41/prompt_moe.hpp"
#include "models/xing41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <string>

namespace basalt::models::xing41 {
namespace {

struct PeerArm {
    core::PeerExperts* peer = nullptr;
    ~PeerArm() {
        std::string e;
        if (peer) peer->raise(0, nullptr, nullptr, e);
    }
};

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("xing41 mlp: ") + what + " failed: " + cudaGetErrorString(e);
    return false;
}

}  // namespace

bool XingForward::swiglu_down(const DevTensor* w_d, int T, int ff_dim, float* out, std::string& err) {
    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);
    if (T <= kMmvqCols && dq8_ && w_d && kernels::native_mmvq_supported(w_d->type) && (ff_dim % 32) == 0) {
        kernels::native_swiglu_quantize_q8_1(s_.ff_g, s_.ff_u, dq8_, ff_dim, T, st);
        return proj(w_d, s_.ff_h, out, T, E, ff_dim, err, /*q8_ready=*/true);
    }
    if (T > 8 && mmq_ && w_d && prefill::mmq::supported(w_d->type) && prefill::mmq::fits(w_d->type, E) &&
        (ff_dim % 4) == 0) {
        if (!grow_mmq(T, err)) return false;
        prefill::mmq::swiglu_clamped_quantize(s_.ff_g, s_.ff_u, mmq_xq_, w_d->type, T, ff_dim, /*limit=*/0.0f, st,
                                              /*tails=*/nullptr, /*exact_exp=*/true);
        mmq_xq_type_ = w_d->type;
        mmq_xq_k_ = ff_dim;
        mmq_xq_t_ = T;
        return proj(w_d, s_.ff_h, out, T, E, ff_dim, err, /*q8_ready=*/true);
    }
    swiglu_f32(s_.ff_g, s_.ff_u, (int64_t) T * ff_dim, s_.ff_h, st);
    return proj(w_d, s_.ff_h, out, T, E, ff_dim, err);
}

bool XingForward::finish_pending_moe(std::string& err) {
    if (!pend_.active) return true;
    pend_.active = false;
    if (pend_.cpu) pend_.tier->finish_cpu();
    if (pend_.reading) {
        if (!pend_.tier->await_reads(err)) {
            pend_.jw.raise();
            return false;
        }
        pend_.tier->start_cpu_window(pend_.tl, h_x_, pend_.lk, pend_.use, model_.host_rows(card_), /*reading=*/true);
        pend_.tier->finish_cpu();
    }
    bool peer_ok = true;
    if (pend_.peer) peer_ok = pend_.peer->finish(nullptr, err);
    pend_.jw.raise();
    if (!peer_ok) return false;
    if (pend_.cpu || pend_.reading) pend_.tier->promote(pend_.tl, pend_.lk);
    pend_.tier->mark_gap(model_.stream(card_));
    return true;
}

bool XingForward::shared_experts(int layer, const float* normed, int T, float* out, std::string& err,
                                 const void* q8_override) {
    const int sh = geo_.n_shared * geo_.n_ff_exp;
    if (sh <= 0) return true;
    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);
    const DevTensor* w_g = model_.tensor(layer, "ffn_gate_shexp.weight");
    const DevTensor* w_u = model_.tensor(layer, "ffn_up_shexp.weight");
    const DevTensor* w_d = model_.tensor(layer, "ffn_down_shexp.weight");
    const bool all_stq = w_g && w_u && w_d && w_g->dense_stq && w_u->dense_stq && w_d->dense_stq;
    for (int a0 = 0; a0 < T; a0 += kAttStripe) {
        const int A = std::min(kAttStripe, T - a0);
        const float* x_s = normed + (size_t) a0 * (size_t) E;
        float* y_s = out + (size_t) a0 * (size_t) E;
        if (all_stq) {
            if (!run_dense_stq_mlp(*w_g, *w_u, *w_d, x_s, y_s, A, sh, E, err)) return false;
            continue;
        }
        const void* q8_in = (T <= kMmvqCols && a0 == 0) ? q8_override : nullptr;
        if (!q8_in && !quantize_act(x_s, A, E, w_g ? w_g->type : -1, err)) return false;
        const void* q8_act = q8_in ? q8_in : dq8_;
        if (A <= kMmvqCols && q8_act && q8x_mmvq_supported(E) && w_g && w_u && w_g->type == 8 && w_u->type == 8) {
            const Q8xMat mats[2] = {{w_g->ptr, q8_act, s_.ff_g, sh}, {w_u->ptr, q8_act, s_.ff_u, sh}};
            q8x_mmvq(mats, 2, E, A, st);
        } else {
            if (!proj(w_g, x_s, s_.ff_g, A, sh, E, err, /*q8_ready=*/true, q8_in)) return false;
            if (!proj(w_u, x_s, s_.ff_u, A, sh, E, err, /*q8_ready=*/true, q8_in)) return false;
        }
        if (!swiglu_down(w_d, A, sh, y_s, err)) return false;
    }
    return true;
}

void XingForward::run_stq_gpu_group(const ExpertLayer& el, const int32_t* uniq, const core::ExpertTier::Lookup& lk,
                                    const core::ExpertTier::Use* use, int nu, bool only_fetched, const float* x_fp32,
                                    void* dev_plan, void* ex_scr, float* ex_rows, cudaStream_t st) {
    const int E = geo_.n_embd;
    const int F = geo_.n_ff_exp;
    constexpr int kMaxV8Words = 9 * kMaxSumRows + 4;
    uint32_t words[kMaxV8Words];
    unsigned long long ptr[kMaxSumRows];
    int32_t gstart[kMaxSumRows + 1];
    int32_t ent_dst[kMaxSumRows], ent_tok[kMaxSumRows];
    uint32_t vec_off[kMaxSumRows], dn_off[kMaxSumRows];
    int gu_t_of[kMaxSumRows], d_t_of[kMaxSumRows];
    size_t up_off_of[kMaxSumRows];
    int ng = 0, ne = 0;
    for (int i = 0; i < nu; ++i) {
        if (!lk.dev[i] || lk.fetched[i] != only_fetched) continue;
        const int e = uniq[i];
        const int gut = el.gu_type_of(e), dt = el.d_type_of(e);
        const kernels::NativeExpertLayout Lb = kernels::exl3_expert_layout(gut, dt, E, F);
        ptr[ng] = reinterpret_cast<unsigned long long>(lk.dev[i]);
        gstart[ng] = ne;
        vec_off[ng] = (uint32_t) (Lb.bytes - kernels::cpu::exl3_vec_bytes(E, F));
        dn_off[ng] = (uint32_t) Lb.down_off;
        gu_t_of[ng] = gut;
        d_t_of[ng] = dt;
        up_off_of[ng] = Lb.up_off;
        for (int j = 0; j < use[i].nt; ++j) {
            ent_dst[ne] = use[i].row[j];
            ent_tok[ne] = use[i].tok[j];
            ++ne;
        }
        ++ng;
    }
    if (ng == 0) return;
    gstart[ng] = ne;

    int32_t gu_idx[kMaxSumRows], d_idx[kMaxSumRows];
    kernels::Exl3RateBucket gu_b[kMaxSumRows], d_b[kMaxSumRows];
    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
    bool gdone[kMaxSumRows] = {}, ddone[kMaxSumRows] = {};
    for (int g0 = 0; g0 < ng; ++g0) {
        if (!gdone[g0]) {
            const int t = gu_t_of[g0], off = gpos;
            for (int g = g0; g < ng; ++g) {
                if (!gdone[g] && gu_t_of[g] == t) {
                    gdone[g] = true;
                    gu_idx[gpos++] = g;
                }
            }
            gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
        }
        if (!ddone[g0]) {
            const int t = d_t_of[g0], off = dpos;
            for (int g = g0; g < ng; ++g) {
                if (!ddone[g] && d_t_of[g] == t) {
                    ddone[g] = true;
                    d_idx[dpos++] = g;
                }
            }
            d_b[n_d++] = {t, off, dpos - off, 0};
        }
    }

    const int off_start = 2 * ng;
    const int off_ng = off_start + ng + 1;
    const int off_dst = off_ng + 1;
    const int off_tok = off_dst + ne;
    const int off_vec = off_tok + ne;
    const int off_dn = off_vec + ng;
    const int off_gui = off_dn + ng;
    const int off_di = off_gui + ng;
    const int total_words = off_di + ng;
    std::memcpy(words, ptr, (size_t) ng * 8u);
    std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4u);
    words[off_ng] = (uint32_t) ng;
    std::memcpy(words + off_dst, ent_dst, (size_t) ne * 4u);
    std::memcpy(words + off_tok, ent_tok, (size_t) ne * 4u);
    std::memcpy(words + off_vec, vec_off, (size_t) ng * 4u);
    std::memcpy(words + off_dn, dn_off, (size_t) ng * 4u);
    std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4u);
    std::memcpy(words + off_di, d_idx, (size_t) ng * 4u);
    put_words_chunked(words, dev_plan, total_words, st);

    auto* dp = static_cast<const uint32_t*>(dev_plan);
    kernels::exl3_expert_grouped_v8(E, F, reinterpret_cast<const unsigned long long*>(dp),
                                    reinterpret_cast<const int32_t*>(dp + off_start),
                                    reinterpret_cast<const int32_t*>(dp + off_ng),
                                    reinterpret_cast<const int32_t*>(dp + off_dst),
                                    reinterpret_cast<const int32_t*>(dp + off_tok), dp + off_vec, dp + off_dn,
                                    reinterpret_cast<const int32_t*>(dp + off_gui), gu_b, n_gu,
                                    reinterpret_cast<const int32_t*>(dp + off_di), d_b, n_d, ne, x_fp32, ex_scr,
                                    ex_rows, st);
}

bool XingForward::mlp(int layer, const float* normed, int T, std::string& err) {
    const int E = geo_.n_embd;
    cudaStream_t st = model_.stream(card_);

    // Leading dense MLP layers (0..n_dense-1), striped by kAttStripe.
    if (geo_.is_dense_mlp(layer)) {
        const DevTensor* w_g = model_.tensor(layer, "ffn_gate.weight");
        const DevTensor* w_u = model_.tensor(layer, "ffn_up.weight");
        const DevTensor* w_d = model_.tensor(layer, "ffn_down.weight");
        const bool all_stq = w_g && w_u && w_d && w_g->dense_stq && w_u->dense_stq && w_d->dense_stq;
        for (int a0 = 0; a0 < T; a0 += kAttStripe) {
            const int A = std::min(kAttStripe, T - a0);
            const float* x_s = normed + (size_t) a0 * (size_t) E;
            float* y_s = s_.ffn_out + (size_t) a0 * (size_t) E;
            if (all_stq) {
                if (!run_dense_stq_mlp(*w_g, *w_u, *w_d, x_s, y_s, A, geo_.n_ff, E, err)) return false;
                continue;
            }
            if (!quantize_act(x_s, A, E, w_g ? w_g->type : -1, err)) return false;
            if (A <= kMmvqCols && dq8_ && q8x_mmvq_supported(E) && w_g && w_u && w_g->type == 8 && w_u->type == 8) {
                const Q8xMat mats[2] = {{w_g->ptr, dq8_, s_.ff_g, geo_.n_ff}, {w_u->ptr, dq8_, s_.ff_u, geo_.n_ff}};
                q8x_mmvq(mats, 2, E, A, st);
            } else {
                if (!proj(w_g, x_s, s_.ff_g, A, geo_.n_ff, E, err, /*q8_ready=*/true)) return false;
                if (!proj(w_u, x_s, s_.ff_u, A, geo_.n_ff, E, err, /*q8_ready=*/true)) return false;
            }
            if (!swiglu_down(w_d, A, geo_.n_ff, y_s, err)) return false;
        }
        return true;
    }

    // MoE layers (n_dense..n_layers-1). Router (`s_.rids`, `s_.rweights`) already ran in `run_layer_range` graph.
    core::ExpertTier* tier = model_.tier(card_);
    const int tl = model_.tier_layer(layer);
    if (!tier || tl < 0 || !model_.has_experts(layer)) {
        err = "xing41 mlp: layer " + std::to_string(layer) + " has no opened expert tier";
        return false;
    }

    const int K = geo_.n_used;
    const ExpertLayer& el = model_.pack().experts[(size_t) layer];
    const bool is_stq = is_stq_layer(el);
    const kernels::NativeExpertLayout& L = model_.expert_layout(layer);

    // Batched prompt prefill path (T > kExpertRows): write shared_experts directly into s_.ffn_out (or zero it) while
    // overlapping router-ID D2H, then stream routed experts directly into s_.ffn_out via accum_weighted_rows.
    if (T > kExpertRows && prompt_moe_) {
        if (!finish_pending_moe(err)) return false;
        if (!ensure_host_rows(T, err)) return false;
        if (!prompt_moe_->start_ids(s_.rids, h_ids_, T, err)) return false;
        if (geo_.n_shared * geo_.n_ff_exp > 0) {
            if (!shared_experts(layer, normed, T, s_.ffn_out, err)) return false;
        } else if (!ck(cudaMemsetAsync(s_.ffn_out, 0, (size_t) T * (size_t) E * sizeof(float), st), "ffn_out clear",
                       err)) {
            return false;
        }
        if (!prompt_moe_->wait_ids(err)) return false;
        return prompt_moe_->routed(layer, T, normed, h_ids_, s_.rweights, s_.ffn_out, err);
    }

    // Queue D2H of router ids and activations BEFORE finishing the prior layer's CPU/Peer join so GPU stream
    // immediately unblocks and runs prior combine + current attention + router + D2H as soon as join raises!
    if (!ensure_host_rows(T, err) ||
        !ck(cudaMemcpyAsync(h_ids_, s_.rids, (size_t) T * (size_t) K * sizeof(int32_t), cudaMemcpyDeviceToHost, st),
            "router ids download", err))
        return false;

    core::PeerExperts* peer = tier->peer_for(tl);
    PeerArm armed;

    for (int t0 = 0; t0 < T; t0 += kExpertRows) {
        const int nt = std::min(kExpertRows, T - t0);
        if (!ck(cudaMemcpyAsync(h_x_, normed + (size_t) t0 * (size_t) E, (size_t) nt * (size_t) E * sizeof(float),
                                cudaMemcpyDeviceToHost, st),
                "router act download", err))
            return false;
        if (!finish_pending_moe(err)) return false;
        if (!ck(core::window_sync::host_sync(st), "router sync", err)) return false;
        if (peer) {
            std::memcpy(model_.host_act(card_), h_x_, (size_t) nt * (size_t) E * sizeof(float));
            if (!peer->arm(L, model_.host_act(card_), nt, K, core::policy::peer_groups(nt), err)) return false;
            armed.peer = peer;
        }
        tier->pump(tl, 2 + nt);
        const float* x_blk = normed + (size_t) t0 * (size_t) E;
        if (!is_stq) kernels::native_quantize_q8_1(x_blk, x_q8_, E, nt, st);

        int32_t uniq[kMaxSumRows];
        int uidx[kMaxSumRows];
        core::ExpertTier::Use use[kMaxSumRows];
        int nu = 0;
        for (int t = 0; t < nt; ++t) {
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[(size_t) (t0 + t) * (size_t) K + (size_t) k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu] = e;
                    use[nu] = core::ExpertTier::Use{};
                    ++nu;
                }
                uidx[t * K + k] = u;
                core::ExpertTier::Use& us = use[u];
                us.tok[us.nt] = t;
                us.row[us.nt] = t * K + k;
                ++us.nt;
            }
        }

        core::ExpertTier::Lookup lk;
        if (!tier->lookup(tl, uniq, nu, lk, err)) return false;
        const int n_fetched = tier->fetch(tl, lk, use);

        if (peer) {
            int32_t kind[kMaxSumRows];
            for (int r = 0; r < nt * K; ++r) {
                const int i = uidx[r];
                kind[r] = !lk.peer[i] ? 0 : lk.fetched[i] ? 3 : 2;
            }
            if (!peer->raise(tl, h_ids_ + (size_t) t0 * (size_t) K, kind, err)) return false;
        }

        bool cpu = false;
        bool reading = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            reading = reading || lk.reading[i];
        }
        if (cpu) tier->start_cpu_window(tl, h_x_, lk, use, model_.host_rows(card_));

        RowPtrs rp{};
        for (int r = 0; r < nt * K; ++r) {
            const int i = uidx[r];
            rp.p[r] = lk.dev[i] ? (ex_rows_ + (size_t) r * (size_t) E)
                                : lk.dropped[i] ? tier->zero_row()
                                                : (model_.host_rows_dev(card_) + (size_t) r * (size_t) E);
        }

        if (is_stq) {
            run_stq_gpu_group(el, uniq, lk, use, nu, /*only_fetched=*/false, x_blk, plan_dev_[0], ex_scr_, ex_rows_, st);
            if (peer && !peer->run_fetched(err)) return false;
            if (!shared_experts(layer, x_blk, nt, s_.sh_out, err, /*q8_override=*/nullptr)) return false;
            if (n_fetched) {
                if (!tier->await_fetch(st, err)) return false;
                run_stq_gpu_group(el, uniq, lk, use, nu, /*only_fetched=*/true, x_blk, plan_dev_[1], ex_scr_, ex_rows_,
                                  st);
                tier->release_fetch(st);
            }
        } else {
            auto run_gpu = [&](ExpertPlan& pl, int ngroups, int nentries, void* dev_plan) {
                put_words(&pl, dev_plan, kPlanWords, st);
                const auto* dp = static_cast<const ExpertPlan*>(dev_plan);
                kernels::native_expert_grouped(L, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ngroups, nentries,
                                               x_q8_, ex_scr_, ex_rows_, st);
            };

            ExpertPlan held{};
            ExpertPlan fetched{};
            int ngh = 0, neh = 0, ngf = 0, nef = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i]) continue;
                ExpertPlan& pl = lk.fetched[i] ? fetched : held;
                int& ng = lk.fetched[i] ? ngf : ngh;
                int& ne = lk.fetched[i] ? nef : neh;
                pl.ptr[ng] = reinterpret_cast<unsigned long long>(lk.dev[i]);
                pl.start[ng] = ne;
                for (int j = 0; j < use[i].nt; ++j) {
                    pl.dst[ne] = use[i].row[j];
                    pl.tok[ne] = use[i].tok[j];
                    ++ne;
                }
                ++ng;
            }
            held.start[ngh] = neh;
            held.ng[0] = ngh;
            if (ngh) run_gpu(held, ngh, neh, plan_dev_[0]);
            if (peer && !peer->run_fetched(err)) return false;
            // Run shared experts BEFORE awaiting PCIe expert fetches so GPU 0 overlaps dense work with DMA + CPU + Peer.
            // x_q8_ already holds native_q8_1(normed + t0*E), avoiding a duplicate quantization kernel.
            if (!shared_experts(layer, x_blk, nt, s_.sh_out, err, x_q8_)) return false;
            if (n_fetched) {
                fetched.start[ngf] = nef;
                fetched.ng[0] = ngf;
                if (!tier->await_fetch(st, err)) return false;
                if (ngf) run_gpu(fetched, ngf, nef, plan_dev_[1]);
                tier->release_fetch(st);
            }
        }

        core::JoinWord jw;
        if (cpu || reading || peer) {
            jw.word = static_cast<uint32_t*>(h_join_);
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_flag_ge(static_cast<const uint32_t*>(d_join_), jw.value, st);
        }
        weighted_sum_block(rp, s_.rweights + (size_t) t0 * (size_t) K, nt, K, E,
                           s_.ffn_out + (size_t) t0 * (size_t) E, st);
        if (geo_.n_shared * geo_.n_ff_exp > 0) {
            kernels::add_inplace(s_.ffn_out + (size_t) t0 * (size_t) E, s_.sh_out, (int64_t) nt * E, st);
        }

        // When single-block decode (T <= kExpertRows) has CPU/Peer work, defer the join so the host immediately
        // queues Layer l+1's CUDA graph + router D2H while CPU/Peer finish Layer l in parallel!
        if (T <= kExpertRows && (cpu || reading || peer)) {
            pend_.active = true;
            pend_.tl = tl;
            pend_.tier = tier;
            pend_.peer = peer;
            pend_.cpu = cpu;
            pend_.reading = reading;
            pend_.lk = lk;
            for (int i = 0; i < nu; ++i) pend_.use[i] = use[i];
            pend_.jw = jw;
            jw.armed = false;
            armed.peer = nullptr;
            continue;
        }

        if (cpu) tier->finish_cpu();
        if (reading) {
            if (!tier->await_reads(err)) return false;
            tier->start_cpu_window(tl, h_x_, lk, use, model_.host_rows(card_),
                                   /*reading=*/true);
            tier->finish_cpu();
        }
        bool peer_ok = true;
        if (peer) peer_ok = peer->finish(nullptr, err);
        jw.raise();
        if (!peer_ok) return false;
        if (cpu || reading) tier->promote(tl, lk);
        tier->mark_gap(st);
    }
    return true;
}

}  // namespace basalt::models::xing41
