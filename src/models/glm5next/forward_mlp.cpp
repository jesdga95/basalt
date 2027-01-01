// src/models/glm5next/forward_mlp.cpp - the forward pass's MLP: dense and routed experts, the peer share and the shared rows.
#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"

#include "basalt/artifact/dequant.hpp"        // the host dequantizers for an embedding row the pack stores packed
#include "basalt/artifact/gguf_reader.hpp"  // ggml_type_name, for the dense types a pack carries
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"   // add_inplace, the drafter block's residual adds
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/platform/file.hpp"  // pread_all, for one embedding row
#include "basalt/prefill/moe_mmq.hpp"  // the wide-window product against a packed weight

#include "models/glm5next/kernels/cell_expand.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/kernels/head_transpose.hpp"
#include "models/glm5next/kernels/idx_score.hpp"
#include "models/glm5next/kernels/idx_select.hpp"
#include "models/glm5next/kernels/kda.hpp"
#include "models/glm5next/kernels/kda_front.hpp"
#include "models/glm5next/kernels/kda_norm.hpp"
#include "models/glm5next/kernels/kpool.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

// A second-card share armed for a block that never reached its plan still has to be released: its kernels wait on the
// card for the plan word, and the next `arm` waits for that share to leave the stream. Releasing a share that was
// raised costs nothing (core::PeerExperts::raise returns at once when nothing is armed).
struct PeerArm {
    core::PeerExperts* peer = nullptr;
    ~PeerArm() {
        std::string e;
        if (peer) peer->raise(0, nullptr, nullptr, e);
    }
};

/// The MLP of one layer: the dense lead layers' SwiGLU, the rest the router over the resident experts plus the shared
/// ones added on top. The result lands in `ffn_out`.
bool GlmForward::mlp(int layer, const float* normed, int T, std::string& err) {
    Scratch* s = s_;
    const int E = geo_.n_embd;
    // A pack states the SwiGLU clamp per block (swiglu_clamp_exp / swiglu_clamp_shexp); one that states none, or 0 for a
    // layer, wants the unclamped gate.
    auto clamp_of = [](const std::vector<float>& v, int l) { return l < (int) v.size() ? v[(size_t) l] : 0.f; };
    const float clamp_exp = clamp_of(geo_.clamp_exp, layer), clamp_shexp = clamp_of(geo_.clamp_shexp, layer);
    if (layer < geo_.leading_dense) {
        const bool q8 = T <= kMmvqCols;   // the gate and the up projection read the same row
        if (q8 && !quantize_act(normed, T, E, err)) return false;
        if (!proj(model_.tensor(layer, "ffn_gate.weight"), normed, s->g_d, T, geo_.n_ff, E, err, q8)) return false;
        if (!proj(model_.tensor(layer, "ffn_up.weight"), normed, s->u_d, T, geo_.n_ff, E, err, q8)) return false;
        if (clamp_exp > 0.f)
            kernels::swiglu_clamped(s->g_d, s->u_d, clamp_exp, s->h_d, T, geo_.n_ff, geo_.n_ff, session_.stream());
        else
            kernels::swiglu_scaled(s->g_d, s->u_d, nullptr, nullptr, s->h_d, T, geo_.n_ff, geo_.n_ff, session_.stream());
        return proj(model_.tensor(layer, "ffn_down.weight"), s->h_d, s->ffn_out, T, E, geo_.n_ff, err);
    }
    core::ExpertTier* tier = layer == mtp_layer() ? model_.draft_tier() : model_.tier();
    // The drafter's block has a tier of its own because its experts are a section of their own, in formats of their
    // own: that tier covers one layer, so it knows its block as layer 0.
    const int tlayer = layer == mtp_layer() ? 0 : layer;
    if (!tier || (layer != mtp_layer() && !model_.has_experts(layer))) {
        err = "glm5next forward: layer " + std::to_string(layer) +
              " routes to experts and the model opened no expert tier for them";
        return false;
    }
    const int K = geo_.n_used;
    const kernels::NativeExpertLayout& L =
        layer == mtp_layer() ? model_.draft_expert_layout() : model_.expert_layout(layer);
    const float* gate = weight(layer, "ffn_gate_inp.weight", err);
    const float* bias = weight(layer, "exp_probs_b.bias", err);
    if (!gate || !bias) return false;
    kernels::RouterArgs ra;
    ra.n_expert = geo_.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = geo_.expert_scale;
    // The pack's own gate (expert_gating_func); open_pack refuses a pack that states any other, so this is the only
    // one a glm5next pack can reach. DeepSeek 4.1, which shares this router, leaves the default sqrt-softplus because
    // that is its model's gate.
    ra.gate = kernels::RouterGate::Sigmoid;
    kernels::router(normed, gate, bias, T, ra, s->rlogits, s->rids, s->rweights, session_.stream());
    // A prompt chunk: the experts batched per expert on the cards (prompt_moe.hpp), the ids read on the host on a
    // non-blocking stream while the shared expert runs on the main stream; the weights stay on the card for the sum.
    if (prompt_ && T > kExpertRows && layer != mtp_layer()) {
        if (!pin_rows(T, err) || !prompt_->start_ids(s->rids, h_ids_, T, err)) return false;
        const bool shared_ok = shared_rows(layer, normed, T, clamp_shexp, err);
        std::string wait_err;
        const bool wait_ok = prompt_->wait_ids(shared_ok ? err : wait_err);
        if (!shared_ok || !wait_ok ||
            !prompt_->routed(layer, T, normed, h_ids_, s->rweights, clamp_exp, s->ffn_out, err))
            return false;
        add_shared(T);
        return true;
    }
    // The tier takes its ids on the host and its CPU pool reads the activation there, so the router's ids and weights
    // and this window's rows come across once per layer. What each side writes stays where it was written: the pool's
    // rows in the pinned block, the card's in `ex_rows_`, and one kernel per block sums the two.
    // Both into pinned rows on the stream, and one wait for the two: the weights stay on the card, where the sum reads
    // them, and every row of the sum is written by its block, so nothing is cleared first.
    if (!pin_rows(T, err) ||
        !ck(cudaMemcpyAsync(h_ids_, s->rids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost,
                            session_.stream()), "expert ids", err) ||
        !ck(cudaMemcpyAsync(h_x_, normed, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, session_.stream()),
            "expert activation", err) ||
        !ck(core::window_sync::host_sync(session_.stream()), "expert ids", err))
        return false;
    // The second card that holds this layer's experts, if the tier was dealt one. It computes its experts' rows with the
    // same grouped kernels the card's own experts use, reading this block's activations from the model's pinned block,
    // and scatters the rows into the same pinned rows the CPU pool writes into: neither card here can read the other's
    // memory (no peer access between consumer cards), so every row a peer computes comes home over the host - and the
    // sum already reads those rows for every pick the card did not write itself.
    core::PeerExperts* peer = tier->peer_for(tlayer);
    kernels::NativeExpertLayout playout = L;   // the peer's grouped kernels take the SwiGLU clamp inside the layout
    playout.swiglu_limit = clamp_exp;
    PeerArm armed;
    // The window in blocks of the tier's size. Everything a block needs is decided by one lookup of its distinct
    // picks, so the pool, the card's link and the card itself all start on this block's experts at once.
    for (int t0 = 0; t0 < T; t0 += kExpertRows) {
        const int nt = std::min(kExpertRows, T - t0);
        // The peer's share goes out before anything else: its kernels wait on the card for the plan, so it computes
        // while this block's lookups and the card's launches go out. Its activations are the block's rows, which the
        // pool reads from the pageable copy, so they are copied to the pinned block the peer's card maps.
        if (peer) {
            std::memcpy(model_.host_act(), h_x_ + (size_t) t0 * E, (size_t) nt * E * sizeof(float));
            if (!peer->arm(playout, model_.host_act(), nt, K, core::policy::peer_groups(nt), err)) return false;
            armed.peer = peer;
        }
        // what this layer's head left the bus of the promotions queued before it
        tier->pump(tlayer, 2 + nt);
        // one q8_1 activation per token of the block, for native-quantized experts (EXL3 reads fp32 directly)
        if (!is_exl3_type(L.gu_type))
            kernels::native_quantize_q8_1(normed + (size_t) t0 * E, x_q8_, E, nt, session_.stream());
        // the block's distinct picks, and which of its rows each one covers
        int32_t uniq[kMaxSumRows];
        int uidx[kMaxSumRows];   // [t * K + k] -> index into uniq
        core::ExpertTier::Use use[kMaxSumRows];
        int nu = 0;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[(size_t) (t0 + t) * K + k];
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
                us.row[us.nt] = t * K + k;   // the same row index in the pool's block, the card's, and the sum's
                ++us.nt;
            }
        core::ExpertTier::Lookup lk;
        if (!tier->lookup(tlayer, uniq, nu, lk, err)) return false;
        const int n_fetched = tier->fetch(tlayer, lk, use);   // the pinned misses the card's link copies in
        // The peer's plan, raised before its rows are needed and before the pool starts: entry t * K + k of the block,
        // 0 not its expert, 2 one of the experts it holds, 3 one the tier is copying into its scratch slots. A pick
        // the router dropped has no source at all, so the peer is told nothing about it.
        if (peer) {
            int32_t kind[kMaxSumRows];
            for (int r = 0; r < nt * K; ++r) {
                const int i = uidx[r];
                kind[r] = !lk.peer[i] ? 0 : lk.fetched[i] ? 3 : 2;
            }
            if (!peer->raise(tlayer, h_ids_ + (size_t) t0 * K, kind, err)) return false;
        }
        bool cpu = false, reading = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            reading = reading || lk.reading[i];
        }
        // The pool's share goes first: it takes the longest, and its workers run while the card's share launches.
        if (cpu) tier->start_cpu_window(tlayer, h_x_ + (size_t) t0 * E, lk, use, model_.host_rows());
        // Where every row of the block will come from: the card's own experts, the pool's pinned rows (mapped, so one
        // launch reads both), or nothing at all for a pick the router dropped.
        RowPtrs rp{};
        for (int r = 0; r < nt * K; ++r) {
            const int i = uidx[r];
            rp.p[r] = lk.dev[i] ? ex_rows_ + (size_t) r * E
                                : lk.dropped[i] ? tier->zero_row()
                                                : model_.host_rows_dev() + (size_t) r * E;
        }
        // The card's share: the experts the tier homes, in a plan of its own, and behind it the ones its link is still
        // copying in. The plan travels to the device in a kernel's parameters, so it goes out in stream order and this
        // thread may reuse it on the next line.
        const auto gpu_share = [&](ExpertPlan& pl, int ngroups, int nentries, void* dev_plan) {
            put_words(&pl, dev_plan, kPlanWords, session_.stream());
            const ExpertPlan* dp = (const ExpertPlan*) dev_plan;
            if (is_exl3_type(L.gu_type)) {
                kernels::exl3_expert_grouped(L, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ngroups, nentries,
                                             normed + (size_t) t0 * E, ex_scr_, ex_rows_, session_.stream(), 0,
                                             clamp_exp);
            } else {
                kernels::native_expert_grouped_clamped(L, clamp_exp, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok,
                                                       ngroups, nentries, x_q8_, ex_scr_, ex_rows_, session_.stream());
            }
        };
        ExpertPlan held{}, fetched{};
        int ngh = 0, neh = 0, ngf = 0, nef = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            ExpertPlan& pl = lk.fetched[i] ? fetched : held;
            int& ng = lk.fetched[i] ? ngf : ngh;
            int& ne = lk.fetched[i] ? nef : neh;
            pl.ptr[ng] = (unsigned long long) lk.dev[i];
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
        if (ngh) gpu_share(held, ngh, neh, plan_dev_[0]);
        if (n_fetched) {
            fetched.start[ngf] = nef;
            fetched.ng[0] = ngf;
            if (!tier->await_fetch(session_.stream(), err)) return false;   // the copies the fetch started, now landed
            if (ngf) gpu_share(fetched, ngf, nef, plan_dev_[1]);
        }
        // The experts the peer is fetching into its own scratch slots go behind their copies, on its card.
        if (peer && !peer->run_fetched(err)) return false;
        // The shared expert goes out here, ahead of the sum's wait: the card multiplies it while the pool and the second
        // card finish their rows, and it is added after the routed sum, as before.
        if (t0 == 0 && !shared_rows(layer, normed, T, clamp_shexp, err)) return false;
        // The sum reads the pool's and the peer's rows too, so it goes out now, behind a word this thread raises once
        // those landed: the card starts it the moment the last row arrives, not when this thread gets back from
        // waiting for the writers. JoinWord raises the word on every way out of the block, so the stream never waits
        // for good. The wait is ">=", not equality: this thread may queue the next block's wait, and raise its word,
        // while the card is still working through this one, so a word that has moved on has to pass the block behind it.
        core::JoinWord jw;
        if (cpu || reading || peer) {
            jw.word = (uint32_t*) h_join_;
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_flag_ge((const uint32_t*) d_join_, jw.value, session_.stream());
        }
        weighted_sum_block(rp, s->rweights + (size_t) t0 * K, nt, K, E, s->ffn_out + (size_t) t0 * E,
                           session_.stream());
        // The pool's rows have landed by the time the sum runs, and a place still being read from the pack joins the
        // pool's share once its read does.
        if (cpu) tier->finish_cpu();
        if (reading) {
            if (!tier->await_reads(err)) return false;
            tier->start_cpu_window(tlayer, h_x_ + (size_t) t0 * E, lk, use, model_.host_rows(),
                                   /*reading=*/true);
            tier->finish_cpu();
        }
        // The peer's rows are in the same pinned rows by now: the host waits for the peer the way it waits for the
        // pool, with both cards still working while it does.
        bool peer_ok = true;
        if (peer) peer_ok = peer->finish(nullptr, err);
        jw.raise();
        if (!peer_ok) return false;
        if (cpu || reading) tier->promote(tlayer, lk);
        tier->mark_gap(session_.stream());   // the promotions' copies start behind the sum
    }
    add_shared(T);
    return true;
}

bool GlmForward::shared_rows(int layer, const float* normed, int T, float clamp_shexp, std::string& err) {
    Scratch* s = s_;
    const int E = geo_.n_embd;
    const int sh = geo_.shared_ffn() * geo_.n_shared;
    if (sh > 0) {
        const bool q8 = T <= kMmvqCols;   // the shared gate and up projection read the same row
        if (q8 && !quantize_act(normed, T, E, err)) return false;
        if (!proj(model_.tensor(layer, "ffn_gate_shexp.weight"), normed, s->sh_g, T, sh, E, err, q8)) return false;
        if (!proj(model_.tensor(layer, "ffn_up_shexp.weight"), normed, s->sh_u, T, sh, E, err, q8)) return false;
        if (clamp_shexp > 0.f)
            kernels::swiglu_clamped(s->sh_g, s->sh_u, clamp_shexp, s->sh_h, T, sh, sh, session_.stream());
        else
            kernels::swiglu_scaled(s->sh_g, s->sh_u, nullptr, nullptr, s->sh_h, T, sh, sh, session_.stream());
        if (!proj(model_.tensor(layer, "ffn_down_shexp.weight"), s->sh_h, s->g_d, T, E, sh, err)) return false;
    }
    return true;
}

void GlmForward::add_shared(int T) {
    if (geo_.shared_ffn() * geo_.n_shared > 0)
        kernels::add_scaled(s_->ffn_out, s_->g_d, nullptr, (int64_t) T * geo_.n_embd, session_.stream());
}

}  // namespace basalt::models::glm5next
