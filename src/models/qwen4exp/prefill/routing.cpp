#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8_peer.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::moe(int64_t l, const core::LayerView& v) {
    if (g.dense()) {
        // ======================= a dense model's feed-forward =======================
        const core::WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                              *wd = need(v, "ffn_down.weight", err);
        if (!wg || !wu || !wd) return false;
        using basalt::models::qwen4exp::Proj;
        // the dense STQ-Trellis form (meta.dense_stq): all three projections in that form, or none of the three
        const bool ffn_stq = wg->has_stq() || wu->has_stq() || wd->has_stq();
        if (ffn_stq && (!wg->has_stq() || !wu->has_stq() || !wd->has_stq())) {
            err = "prefill: the dense feed-forward's STQ-Trellis projections must all three be in that form";
            return false;
        }
        if (ffn_stq && !adapted(l, Proj::Gate) && !adapted(l, Proj::Up) && !adapted(l, Proj::Down) && m.tp_sync == nullptr) {
            // the fused prompt MLP: gate+up+SwiGLU+down in one stq_prompt_mlp per chunk of stq_chunk rows - the BF16
            // image's rows in, the FP32 product widened to the BF16 rows the hyper-connection write reads
            if (m.stq_chunk <= 0) {
                err = "prefill: the dense feed-forward's STQ-Trellis projections ran before init carved their scratch";
                return false;
            }
            basalt::kernels::StqDenseMat mg, mu, md;
            if (!stq_mat_of(*wg, mg) || !stq_mat_of(*wu, mu) || !stq_mat_of(*wd, md)) {
                err = "prefill: the dense feed-forward's STQ form is incomplete";
                return false;
            }
            for (int64_t t0 = 0; t0 < T; t0 += m.stq_chunk) {
                const int M = (int) std::min<int64_t>(m.stq_chunk, T - t0);
                basalt::kernels::stq_prompt_mlp(mg, mu, md, m.mixed_bf + t0 * N, true, m.stq_out, N, M, m.stq_scr, m.cs);
                to_bf16(m.stq_out, m.bo + t0 * N, (int64_t) M * N, m.cs);
            }
            return true;
        }
        if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"ffn_gate.weight", wg, m.sgate}, {"ffn_up.weight", wu, m.sup}},
                        err, i8::Epilogue::StoreBF16, &m, m.mixed_bf))
            return false;
        adapt(l, {{Proj::Gate, m.sgate, g.n_ff}, {Proj::Up, m.sup, g.n_ff}}, m.mixed_h);
        if (!g.native_dense && !ffn_stq) swiglu_pair_i8(m.sgate, m.sup, m.gemm.i8_plane(), T, m.cs, g.n_ff);
        if (g.native_dense || adapted(l, Proj::Down) || ffn_stq)   // the FP16 rows of the product: native GGUF blocks', an adapter's, the STQ down's
            swiglu_pair_f16(m.sgate, m.sup, m.sgate, T, g.n_ff, m.cs);
        if (!dense_proj(m.gemm, g.native_dense, v, (g.native_dense || ffn_stq) ? m.sgate : nullptr, T,
                        {{"ffn_down.weight", wd, m.bo}}, err, i8::Epilogue::StoreBF16, &m, nullptr))
            return false;
        adapt(l, {{Proj::Down, m.bo, N}}, m.sgate);
        return true;
    }
    // ======================= MoE =======================
    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                          *wsu = need(v, "ffn_up_shexp.weight", err),
                          *wsd = need(v, "ffn_down_shexp.weight", err);
    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
    // the router and the shared expert's scalar gate read the same rows: one launch when both are resident BF16
    const bool gate_with_router = wr->i8 == nullptr && wr->kind == core::WeightKind::Bf16InF32 && wr->data &&
                                  wgi->kind == core::WeightKind::Bf16InF32 && wgi->data && wr->ne0 == wgi->ne0;
    if (gate_with_router) {
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wr->data, m.logits, wr->ne1 > 0 ? wr->ne1 : 1, 0},
                                       {(const uint16_t*) wgi->data, m.sg, 1, 1}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wr->ne0);
    } else if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err)) {
        return false;
    }
    route(m.logits, m.ids, m.w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
    if (m.hist_on) route_count(m.ids, T * K, m.hist + l * m.g->n_expert, (int) m.g->n_expert, m.cs);
    if (!publish_route(l)) return false;
    if (ahead_n > 0 && l + 1 < c_le && !skip_last_layer_tail(l + 1) && needs_route_guess(m.host_res, l + 1, g.n_expert)) {
        const core::LayerView vn(*m.wt, l + 1);
        const core::WeightRef* wrn = vn.get("ffn_gate_inp.weight");
        std::string e2;
        if (wrn != nullptr && bf16_proj(m.gemm, wrn, m.mixed_bf, m.logits, T, vn.name("ffn_gate_inp.weight"), e2)) {
            route(m.logits, m.guess_ids, m.guess_w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
            copy_i32(m.guess_host_dev, m.guess_ids, T * K, m.cs);
            guess_for = l + 1;
        }
    }
    if (!shared_expert(v, wgi, wsg, wsu, wsd, gate_with_router)) return false;
    Experts experts(*this, l);
    return experts.execute();
}

bool Prefill::Run::Chunk::Experts::Group::group() {
    // group the (token, k) pairs by expert on the host
    // (the sync below also orders this layer's writes of slot/src/bounds after the previous
    // layer's kernels that read them)
    if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
    else if (cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
        err = "prefill: cannot read expert IDs";
        return false;
    }
    // Widen before the routing sync so both the CPU copy and the GPU products see the same FP32 rows.
    if (cpu_maybe) m.mixed32(T, m.cs);
    // a stall here is the GPU (this layer's attention and router, or the previous layer's
    // work), not the host: the watchdog's report says so (only its text changes)
    core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                      l, p0);
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = "prefill: waiting for expert routing failed";
        return false;
    }
    core::progress_at("reading the prompt (batched): layer", l, p0);
    if (guess_for == l + 1) {   // the guessed rows per expert of the next layer
        m.guess_rows.assign((size_t) m.g->n_expert, 0);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = m.guess_host[(size_t) i];
            if (e >= 0 && e < (int32_t) m.g->n_expert) ++m.guess_rows[(size_t) e];
        }
        m.guess_layer = l + 1;
    }
    std::fill(m.cnt.begin(), m.cnt.end(), 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
        ++m.cnt[(size_t) e];
    }
    // multi-GPU: balance the peer's resident experts against main GPU compute + PCIe streaming; the peer's rows go
    // last (before any CPU rows) as one contiguous block [rows_local, rows_local + rows_peer).
    if (ppc && (pre_mmq || (mx8_l && ppc->mx8))) {
        on_peer.assign((size_t) m.g->n_expert, 0);
        int64_t n_main_exp = 0, main_comp_rows = 0;
        uint64_t ram_bytes = 0;
        std::vector<PeerCand> cands;
        cands.reserve((size_t) m.g->n_expert);
        const bool ahead_ok = ahead_n > 0 && m.ahead_layer[l & 1] == l;
        const bool peer_excl = m.ring_peer != nullptr && m.ring_peer->exclusive();
        const double cpu_share = (cpu_maybe && m.cpu_share_now > 0.0) ? m.cpu_share_now : 0.0;
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0) continue;
            const bool on_main = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
            if (on_main) {
                ++n_main_exp;
                main_comp_rows += fp4_l ? peer_pad_fp4_rows(c) : (int64_t) c;
                continue;
            }
            const uint64_t eb = (uint64_t) lay.blob_size(l, e);
            if (ppc->peer && ppc->peer->has(l, e)) {
                cands.push_back(PeerCand{e, c, eb});
            } else {
                const bool in_ahead = ahead_ok && m.ahead_slot[l & 1][(size_t) e] >= 0;
                ++n_main_exp;
                main_comp_rows += fp4_l ? peer_pad_fp4_rows(c) : (int64_t) c;
                if (!in_ahead) ram_bytes += eb;
            }
        }
        const int64_t red_cap = (ppc->share && ppc->share->can_reduce((int) T)) ? T : 0;
        const uint64_t act_b = mx8_l ? (uint64_t) T * (uint64_t) mxfp8_peer::row_bytes(N)
                                     : peer_act_payload_bytes(T, N);
        const bool p2p_1hop = mx8_l && ppc->mx8 && ppc->share && ppc->share->p2p_active();
        const PeerDecision dec = balance_peer_layer(
            ppc->rates, fp4_l, peer_excl, ppc->cap_rows, n_main_exp, main_comp_rows, ram_bytes,
            N * (int64_t) sizeof(float), act_b, cands, cpu_share, red_cap, p2p_1hop);
        for (int i = 0; i < dec.take; ++i) {
            on_peer[(size_t) cands[(size_t) i].expert] = 1;
            rows_peer += cands[(size_t) i].rows;
        }
        peer_reduce = dec.reduce;
        rows_local = T * K - rows_peer;
    }
    cpu_select();
    {
        int32_t r = 0;
        for (int32_t e = 0; e < m.g->n_expert; ++e)
            if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                m.off[(size_t) e] = r;
                r += m.cnt[(size_t) e];
            }
        // the peer's rows in order_peer's order: its groups need them contiguous
        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)
            if (on_peer[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
            if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        m.off[(size_t) m.g->n_expert] = r;
    }
    std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        const int32_t p = fill[(size_t) e]++;
        slot_h[(size_t) i] = p;
        src_h[(size_t) p] = (int32_t) (i / K);
    }
    // Reuse dead m.ids_host to hold routing-weight indices for peer slots only when PeerShare::Reduce won.
    if (peer_reduce) {
        const int32_t lo = (int32_t) rows_local;
        const int32_t hi = (int32_t) (rows_local + rows_peer);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t p = slot_h[(size_t) i];
            if (p >= lo && p < hi) m.ids_host[(size_t) p] = (int32_t) i;
        }
    }
    if (grp_mapped) {
        copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
        copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
    } else {
        const size_t bytes = (size_t) T * K * sizeof(int32_t);
        if (cudaMemcpyAsync(m.slot_dev, slot_h, bytes, cudaMemcpyHostToDevice, m.cs) != cudaSuccess ||
            cudaMemcpyAsync(m.src_dev, src_h, bytes, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: cannot submit expert row indexes";
            return false;
        }
    }
    // the experts, in id order: resident ones from VRAM, the others through the staging ring
    for (int32_t e = 0; e < m.g->n_expert; ++e)
        if (m.cnt[(size_t) e] > 0 && (on_cpu.empty() || !on_cpu[(size_t) e]))
            (!on_peer.empty() && on_peer[(size_t) e] ? order_peer : order).push_back(e);
    return true;
}

}  // namespace basalt::prefill
