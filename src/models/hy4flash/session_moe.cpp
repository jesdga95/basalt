// src/models/hy4flash/session_moe.cpp - Session FFN and MoE: tier opening, the MoE head and tail, replayed and batched layers, and the fp4 checks.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

bool Session::ffn(int l, int R, std::string& err, bool fuse_tail) {
    q8_sc_reset();
    const int E = g_.n_embd;
    if (l < g_.n_dense) {
        float *xn0 = xn_, *ml0 = mlp_;
        const DevTensor* wg = T(l, "ffn_gate.weight");
        const DevTensor* wu = T(l, "ffn_up.weight");
        const DevTensor* wdn = T(l, "ffn_down.weight");
        for (int off = 0; off < R; off += arows_) {
            const int n = std::min(arows_, R - off);
            xn_ = xn0 + (size_t) off * E;
            mlp_ = ml0 + (size_t) off * E;
            float *gate = gu_, *up = gu_ + (size_t) n * g_.n_ff;
            if (!win(n) && xq_xn_ && q8_ok(wg, E, g_.n_ff, n) && q8_ok(wu, E, g_.n_ff, n)) {
                namespace q8 = basalt::prefill::q8;
                q8::quantize(xn_, n, E, E, xq_xn_, stream_);
                const q8::Segment segs[2] = {
                    {static_cast<const int8_t*>(wg->ptr), g_.n_ff, q8_sc_get(wg, E, g_.n_ff), gate, g_.n_ff},
                    {static_cast<const int8_t*>(wu->ptr), g_.n_ff, q8_sc_get(wu, E, g_.n_ff), up, g_.n_ff},
                };
                q8::gemm_segmented(segs, 2, E, xq_xn_, n, q8::Epilogue::Store, stream_);
            } else if (win(n) && q8p_pair(wg, wu)) {
                quant_n(n);
                q8p_mmvq_pair(wg, wu, xq_n_, gate, g_.n_ff, up, g_.n_ff, E, n);
            } else {
                quant_n(n);
                gemm_n(wg, gate, g_.n_ff, n);
                gemm_n(wu, up, g_.n_ff, n);
            }
            adapt(l, {{At::MlpGate, gate}, {At::MlpUp, up}}, xn_, n);
            namespace mmq = basalt::prefill::mmq;
            if (!win(n) && q8_ok(wdn, g_.n_ff, E, n)) {
                namespace q8 = basalt::prefill::q8;
                swiglu_q8_planes(gate, up, n, g_.n_ff, mmq_xq_, stream_);
                q8::gemm(static_cast<const int8_t*>(wdn->ptr), q8_sc_get(wdn, g_.n_ff, E),
                         E, g_.n_ff, mmq_xq_, n, mlp_, E, q8::Epilogue::Store, stream_);
                if (adapts(l, At::MlpDown)) {
                    bk::swiglu_scaled(gate, up, nullptr, nullptr, h_, n, g_.n_ff, g_.n_ff, stream_);
                    adapt(l, {{At::MlpDown, mlp_}}, h_, n);
                }
            } else if (n > kMaxWindow && !wdn->q8_planes && mmq::built() && mmq::fits(wdn->type, E) && g_.n_ff % 4 == 0 && g_.n_ff <= 16384) {
                if (loaded_.insert({(int) wdn->type + 100 * card_, E}).second) mmq::load(wdn->type, E);
                mmq::swiglu_clamped_quantize(gate, up, mmq_xq_, wdn->type, n, g_.n_ff, 0.0f, stream_, nullptr,
                                             /*exact_exp=*/true);
                gemm_mmq_q8(wdn, mmq_xq_, mlp_, g_.n_ff, E, n);
                if (adapts(l, At::MlpDown)) {
                    bk::swiglu_scaled(gate, up, nullptr, nullptr, h_, n, g_.n_ff, g_.n_ff, stream_);
                    adapt(l, {{At::MlpDown, mlp_}}, h_, n);
                }
            } else {
                bk::swiglu_scaled(gate, up, nullptr, nullptr, h_, n, g_.n_ff, g_.n_ff, stream_);
                gemm(wdn, h_, mlp_, g_.n_ff, E, n);
                adapt(l, {{At::MlpDown, mlp_}}, h_, n);
            }
            adapt(l, {{At::DownAfter, mlp_}}, mlp_, n);
        }
        xn_ = xn0;
        mlp_ = ml0;
        return true;
    }
    return moe(l, R, err, fuse_tail);
}

// Small pinned staging (h_x, h_rows) for the current card, separated so split loads allocate every card's staging
// before any card's ExpertTier pins host RAM.
bool Session::ensure_tier_staging(std::string& err) {
    if (d_rows_ && d_x_) return true;
    const int card = card_;
    Hy4Model::SharedTier& shared = m_.shared_tier(card);
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    const int rows = m_.batch_rows();
    if ((!shared.h_x && cudaHostAlloc((void**) &shared.h_x, (size_t) rows * g_.n_latent * 4, kMapped) != cudaSuccess) ||
        (!shared.h_rows && cudaHostAlloc((void**) &shared.h_rows, (size_t) rows * kMaxUsed * g_.n_latent * 4, kMapped) != cudaSuccess)) {
        cudaGetLastError();
        err = "cannot allocate the pinned expert staging";
        return false;
    }
    const auto map = [&](float*& dst, float* host, const char* name) {
        void* mapped = nullptr;
        const auto status = cudaHostGetDevicePointer(&mapped, host, 0);
        if (status == cudaSuccess) { dst = static_cast<float*>(mapped); return true; }
        err = std::string("cannot map the expert ") + name + ": " + cudaGetErrorString(status);
        return false;
    };
    return map(d_rows_, shared.h_rows, "rows") && map(d_x_, shared.h_x, "inputs");
}

// The expert tier, opened by the first session while the model starts and shared by the rest: the sessions run one at a
// time over the same pinned rows. With a split, every card gets the tier of its own layers, opened on its own device.
bool Session::ensure_tier(std::string& err) {
    if (tier_) return true;
    if (!ensure_tier_staging(err)) return false;
    const int card = card_;
    Hy4Model::SharedTier& shared = m_.shared_tier(card);
    if (!shared.tier) {
        const int rows = m_.batch_rows();
        core::PeerExperts::set_capacity((int64_t) rows * g_.n_used);   // a batch window's entries on a second card
        auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card));
        const core::ExpertTier::Reserve r = tier_reserve();
        core::LoadPlan* reads = m_.planning();
        if (reads == nullptr) {
            err = "the expert tier opens only while the model starts";
            return false;
        }
        if (!t->open(r, shared.h_rows, *reads, err)) return false;
        // The split's two tiers share one pool: the first tier to open pins it, the second joins it.
        if (t->pool() && t->pool()->groups() == 0) t->pool()->split_by_groups(platform::cpu_l3_groups(/*respect_affinity=*/true));
        shared.tier = std::move(t);
    }
    tier_ = shared.tier;
    const auto& layers = m_.pack().experts;
    warm_routes_ = !split_ && tier_->pool() && tier_->pool()->groups() > 0 &&
                   !tier_->all_on_main() && tier_->spill().experts == 0 &&
                   std::all_of(layers.begin(), layers.end(), [](const ExpertLayer& e) {
                       return !e.present || (e.gu_type == kTypeNvfp4 && e.d_type == kTypeNvfp4);
                   });
    h_x_ = shared.h_x;
    h_rows_ = shared.h_rows;
    return true;
}

// The latent MoE of a layer over its R normed rows: the router and routed_down and the shared expert for all rows, the
// routed experts in groups of up to 8 rows (the tier places them: the card's slots and the second cards' on the GPUs, the rest
// on the CPU), then routed_up.
bool Session::moe(int l, int R, std::string& err, bool fuse_tail) {
    const int E = g_.n_embd, K = g_.n_used, L = g_.n_latent;
    const int tl = l - tier_lo_c_;   // the tier's layer
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool exl3 = layer_is_exl3(el);
    kernels::NativeExpertLayout lay =
        exl3 ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, L, g_.n_ff_exp);
    if (exl3) {   // the layer's own rates and shape, so the second card's arm() dispatches the same kernels
        lay.gu_type = el.gu_type;
        lay.up_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.n_embd = L;
        lay.n_ff = g_.n_ff_exp;
    }
    if (!exl3 && !el.has_per_expert() && lay.bytes != el.blob_bytes) {
        err = "layer " + std::to_string(l) + "'s expert blob size does not match the layout";
        return false;
    }
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g_.expert_scale;
    ra.gate = bk::RouterGate::Sigmoid;
    const bool batched = !win(R);   // more rows than a session's window: a prompt chunk or a batch window
    moe_head(l, R, batched);
    if (batched && (basalt::prefill::mmq::built() || exl3)) {
        if (exl3) {
            if (!moe_prompt_stq(l, tl, R, err)) return false;
        } else if (!moe_prompt(l, tl, R, lay, err)) {
            return false;
        }
    } else if (!bsegs_.empty()) {   // a batch window's rows in one group
        if (!moe_group(l, tl, lay, 0, R, err)) return false;
    } else {
        for (int g0 = 0; g0 < R; g0 += kMaxWindow)
            if (!moe_group(l, tl, lay, g0, std::min(kMaxWindow, R - g0), err)) return false;
    }
    if (diag(l)) dump("moe_lat-" + std::to_string(l), lat_out_, (int64_t) R * L);
    if (diag(l)) dump("xlat-" + std::to_string(l), xlat_, (int64_t) R * L);
    if (fuse_tail) {
        gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, R);
        adapt(l, {{At::LatUp, moe_out_}}, lat_out_, R);
        adapt(l, {{At::LatUpAfter, moe_out_}}, moe_out_, R);
    } else {
        moe_tail(l, R);
    }
    return true;
}

void Session::moe_router(int l, int R, int32_t* ids, float* weights, bool lossy) {
    const int E = g_.n_embd, K = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g_.expert_scale;
    ra.gate = bk::RouterGate::Sigmoid;
    if (lossy) {   // a decode window with the lossy routing flags: the experts the GPUs hold
        ra.held = lossy_->held_tabs(l - tier_lo_c_);
        ra.prior = lossy_->route_prior();
    }
    const DevTensor* gate = T(l, "ffn_gate_inp.weight");
    if (gate->type == 30)
        bk::router_bf16(xn_, (const uint16_t*) gate->ptr, F(l, "exp_probs_b.bias"), R, ra, rlog_, ids, weights, stream_);
    else
        bk::router(xn_, (const float*) gate->ptr, F(l, "exp_probs_b.bias"), R, ra, rlog_, ids, weights, stream_);
    if (lossy && lossy_->route_tail_skip() > 0)   // each group of rows the tier places together
        for (int g0 = 0; g0 < R; g0 += kMaxWindow)
            bk::route_tail_skip(ids + (size_t) g0 * K, weights + (size_t) g0 * K, ra.held, std::min(kMaxWindow, R - g0) * K, K,
                                lossy_->route_tail_skip(), g_.n_expert, lossy_->route_counts(), stream_, lossy_->route_file_frac());
}

// The router, routed_down and, for a window, its first group to the host; the shared expert behind them, which runs while
// the host places the experts. No position in it: a decode window replays it from a graph.
void Session::moe_head(int l, int R, bool prompt) {
    namespace mmq = basalt::prefill::mmq;
    const int E = g_.n_embd, K = g_.n_used, L = g_.n_latent;
    moe_router(l, R, ids_, rw_, lossy_ && !prompt);
    const bool fp4_head_skip = prompt && fp4_all_main(l, R);
    if (prompt && hid_pin_ && !fp4_head_skip) {   // overlap router ids D2H on high-priority ids_st_ with routed_down + quantize(xlat_) + shared expert
        cudaEventRecord(ids_ev_, stream_);
        cudaStreamWaitEvent(ids_st_, ids_ev_, 0);
        cudaMemcpyAsync(hid_pin_, ids_, (size_t) R * K * 4, cudaMemcpyDeviceToHost, ids_st_);
        cudaEventRecord(ids_done_, ids_st_);
    }
    const DevTensor* wrd = T(l, "ffn_routed_down.weight");
    const DevTensor* wsg = T(l, "ffn_gate_shexp.weight");
    const DevTensor* wsu = T(l, "ffn_up_shexp.weight");
    const DevTensor* wsdn = T(l, "ffn_down_shexp.weight");
    if (prompt && stq_out_ != nullptr) {
        if (q8_ok(wrd, E, L, R) && q8_ok(wsg, E, g_.n_ff_exp, R) && q8_ok(wsu, E, g_.n_ff_exp, R) &&
            q8_ok(wsdn, g_.n_ff_exp, E, R)) {
            namespace q8 = basalt::prefill::q8;
            uint16_t* sc_rd = q8_sc_get(wrd, E, L);
            uint16_t* sc_sg = q8_sc_get(wsg, E, g_.n_ff_exp);
            uint16_t* sc_su = q8_sc_get(wsu, E, g_.n_ff_exp);
            uint16_t* sc_dn = q8_sc_get(wsdn, g_.n_ff_exp, E);
            const int step = std::min({arows_, q8_max_rows(E), q8_max_rows(g_.n_ff_exp)});
            for (int r0 = 0; r0 < R; r0 += step) {
                const int nb = std::min(step, R - r0);
                float *sg = gu_, *su = gu_ + (size_t) nb * g_.n_ff_exp;
                q8::quantize(xn_ + (size_t) r0 * E, nb, E, E, mmq_xq_, stream_);
                const q8::Segment segs[3] = {
                    {static_cast<const int8_t*>(wrd->ptr), L, sc_rd, xlat_ + (size_t) r0 * L, L},
                    {static_cast<const int8_t*>(wsg->ptr), g_.n_ff_exp, sc_sg, sg, g_.n_ff_exp},
                    {static_cast<const int8_t*>(wsu->ptr), g_.n_ff_exp, sc_su, su, g_.n_ff_exp},
                };
                q8::gemm_segmented(segs, 3, E, mmq_xq_, nb, q8::Epilogue::Store, stream_);
                adapt(l, {{At::LatDown, xlat_ + (size_t) r0 * L}}, xn_ + (size_t) r0 * E, nb);
                adapt(l, {{At::MlpGate, sg}, {At::MlpUp, su}}, xn_ + (size_t) r0 * E, nb);
                swiglu_q8_planes(sg, su, nb, g_.n_ff_exp, mmq_xq_, stream_);
                q8::gemm(static_cast<const int8_t*>(wsdn->ptr), sc_dn, E, g_.n_ff_exp, mmq_xq_, nb,
                         sh_ + (size_t) r0 * E, E, q8::Epilogue::Store, stream_);
                if (adapts(l, At::MlpDown)) {
                    bk::swiglu_scaled(sg, su, nullptr, nullptr, h_, nb, g_.n_ff_exp, g_.n_ff_exp, stream_);
                    adapt(l, {{At::MlpDown, sh_ + (size_t) r0 * E}}, h_, nb);
                }
                adapt(l, {{At::DownAfter, sh_ + (size_t) r0 * E}}, sh_ + (size_t) r0 * E, nb);
            }
        } else {
            for (int r0 = 0; r0 < R; r0 += arows_) {
                const int nb = std::min(arows_, R - r0);
                float *sg = gu_, *su = gu_ + (size_t) nb * g_.n_ff_exp;
                gemm(wrd, xn_ + (size_t) r0 * E, xlat_ + (size_t) r0 * L, E, L, nb);
                adapt(l, {{At::LatDown, xlat_ + (size_t) r0 * L}}, xn_ + (size_t) r0 * E, nb);
                gemm(wsg, xn_ + (size_t) r0 * E, sg, E, g_.n_ff_exp, nb);
                gemm(wsu, xn_ + (size_t) r0 * E, su, E, g_.n_ff_exp, nb);
                adapt(l, {{At::MlpGate, sg}, {At::MlpUp, su}}, xn_ + (size_t) r0 * E, nb);
                bk::swiglu_scaled(sg, su, nullptr, nullptr, h_, nb, g_.n_ff_exp, g_.n_ff_exp, stream_);
                gemm(wsdn, h_, sh_ + (size_t) r0 * E, g_.n_ff_exp, E, nb);
                adapt(l, {{At::MlpDown, sh_ + (size_t) r0 * E}}, h_, nb);
                adapt(l, {{At::DownAfter, sh_ + (size_t) r0 * E}}, sh_ + (size_t) r0 * E, nb);
            }
        }
        return;
    }
    float *sg = gu_, *su = gu_ + (size_t) R * g_.n_ff_exp;
    if (prompt && q8_ok(wrd, E, L, R) && q8_ok(wsg, E, g_.n_ff_exp, R) && q8_ok(wsu, E, g_.n_ff_exp, R)) {
        namespace q8 = basalt::prefill::q8;
        uint16_t* sc_rd = q8_sc_get(wrd, E, L);
        uint16_t* sc_sg = q8_sc_get(wsg, E, g_.n_ff_exp);
        uint16_t* sc_su = q8_sc_get(wsu, E, g_.n_ff_exp);
        const int max_r = q8_max_rows(E);
        for (int r0 = 0; r0 < R; r0 += max_r) {
            const int nb = std::min(max_r, R - r0);
            q8::quantize(xn_ + (size_t) r0 * E, nb, E, E, mmq_xq_, stream_);
            const q8::Segment segs[3] = {
                {static_cast<const int8_t*>(wrd->ptr), L, sc_rd, xlat_ + (size_t) r0 * L, L},
                {static_cast<const int8_t*>(wsg->ptr), g_.n_ff_exp, sc_sg, sg + (size_t) r0 * g_.n_ff_exp, g_.n_ff_exp},
                {static_cast<const int8_t*>(wsu->ptr), g_.n_ff_exp, sc_su, su + (size_t) r0 * g_.n_ff_exp, g_.n_ff_exp},
            };
            q8::gemm_segmented(segs, 3, E, mmq_xq_, nb, q8::Epilogue::Store, stream_);
        }
        adapt(l, {{At::LatDown, xlat_}}, xn_, R);
    } else if (prompt && xq_xn_ && !wrd->q8_planes && !wsg->q8_planes && !wsu->q8_planes &&
               wrd->type == wsg->type && wrd->type == wsu->type &&
               mmq::fits(wrd->type, L) && mmq::fits(wsg->type, g_.n_ff_exp)) {
        if (loaded_.insert({(int) wrd->type + 100 * card_, L}).second) mmq::load(wrd->type, L);
        if (loaded_.insert({(int) wsg->type + 100 * card_, g_.n_ff_exp}).second) mmq::load(wsg->type, g_.n_ff_exp);
        for (int r0 = 0; r0 < R; r0 += arows_) {
            const int nb = std::min(arows_, R - r0);
            mmq::quantize(xn_ + (size_t) r0 * E, nullptr, xq_xn_, wrd->type, E, E, nb, stream_);
            gemm_mmq_q8(wrd, xq_xn_, xlat_ + (size_t) r0 * L, E, L, nb);
            gemm_mmq_q8(wsg, xq_xn_, sg + (size_t) r0 * g_.n_ff_exp, E, g_.n_ff_exp, nb);
            gemm_mmq_q8(wsu, xq_xn_, su + (size_t) r0 * g_.n_ff_exp, E, g_.n_ff_exp, nb);
        }
        adapt(l, {{At::LatDown, xlat_}}, xn_, R);
    } else {
        quant_n(R);
        gemm_n(wrd, xlat_, L, R);
        adapt(l, {{At::LatDown, xlat_}}, xn_, R);
        if (!prompt) publish(0, bsegs_.empty() ? std::min(kMaxWindow, R) : R);   // a batch window's rows in one group
        if (win(R) && q8p_pair(wsg, wsu)) {
            q8p_mmvq_pair(wsg, wsu, xq_n_, sg, g_.n_ff_exp, su, g_.n_ff_exp, E, R);
        } else {
            gemm_n(wsg, sg, g_.n_ff_exp, R);
            gemm_n(wsu, su, g_.n_ff_exp, R);
        }
    }
    adapt(l, {{At::MlpGate, sg}, {At::MlpUp, su}}, xn_, R);
    if (prompt && xq_lat_ && !fp4_head_skip && !layer_is_exl3(m_.pack().experts[(size_t) l])) {
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        mmq::quantize(xlat_, nullptr, xq_lat_, el.gu_type, L, L, R, stream_);
    }
    if (prompt && q8_ok(wsdn, g_.n_ff_exp, E, R)) {
        namespace q8 = basalt::prefill::q8;
        uint16_t* sc_dn = q8_sc_get(wsdn, g_.n_ff_exp, E);
        const int max_r = q8_max_rows(g_.n_ff_exp);
        for (int r0 = 0; r0 < R; r0 += max_r) {
            const int nb = std::min(max_r, R - r0);
            swiglu_q8_planes(sg + (size_t) r0 * g_.n_ff_exp, su + (size_t) r0 * g_.n_ff_exp,
                             nb, g_.n_ff_exp, mmq_xq_, stream_);
            q8::gemm(static_cast<const int8_t*>(wsdn->ptr), sc_dn, E, g_.n_ff_exp, mmq_xq_, nb,
                     sh_ + (size_t) r0 * E, E, q8::Epilogue::Store, stream_);
        }
        if (adapts(l, At::MlpDown)) {
            bk::swiglu_scaled(sg, su, nullptr, nullptr, h_, R, g_.n_ff_exp, g_.n_ff_exp, stream_);
            adapt(l, {{At::MlpDown, sh_}}, h_, R);
        }
    } else if (prompt && !wsdn->q8_planes && mmq::fits(wsdn->type, E) && g_.n_ff_exp % 4 == 0 && g_.n_ff_exp <= 16384) {
        if (loaded_.insert({(int) wsdn->type + 100 * card_, E}).second) mmq::load(wsdn->type, E);
        for (int r0 = 0; r0 < R; r0 += arows_) {
            const int nb = std::min(arows_, R - r0);
            mmq::swiglu_clamped_quantize(sg + (size_t) r0 * g_.n_ff_exp, su + (size_t) r0 * g_.n_ff_exp, mmq_xq_,
                                         wsdn->type, nb, g_.n_ff_exp, 0.0f, stream_, nullptr, /*exact_exp=*/true);
            gemm_mmq_q8(wsdn, mmq_xq_, sh_ + (size_t) r0 * E, g_.n_ff_exp, E, nb);
        }
        if (adapts(l, At::MlpDown)) {
            bk::swiglu_scaled(sg, su, nullptr, nullptr, h_, R, g_.n_ff_exp, g_.n_ff_exp, stream_);
            adapt(l, {{At::MlpDown, sh_}}, h_, R);
        }
    } else {
        bk::swiglu_scaled(sg, su, nullptr, nullptr, h_, R, g_.n_ff_exp, g_.n_ff_exp, stream_);
        gemm(wsdn, h_, sh_, g_.n_ff_exp, E, R);
        adapt(l, {{At::MlpDown, sh_}}, h_, R);
    }
    adapt(l, {{At::DownAfter, sh_}}, sh_, R);
}

void Session::moe_tail(int l, int R) {
    gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, R);
    adapt(l, {{At::LatUp, moe_out_}}, lat_out_, R);
    adapt(l, {{At::LatUpAfter, moe_out_}}, moe_out_, R);
    add_vectors(moe_out_, sh_, mlp_, R * g_.n_embd, stream_);
}

// A decode window's MoE layer: the attention's query part, the hyper-connection collapse and norm before it (graph 0);
// the cells and the cache rows (by position); the attention's output, its expansion, the FFN's collapse, the router,
// routed_down, the doorbell and the shared expert (graph 1); the experts (placed by the host); routed_up and the FFN's
// expansion (graph 2). The same kernels in the same order as the direct path.
bool Session::layer_replayed(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err) {
    const int E = g_.n_embd;
    const int tl = l - tier_lo_c_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool exl3 = layer_is_exl3(el);
    kernels::NativeExpertLayout lay =
        exl3 ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
    if (exl3) {   // the layer's own rates and shape, so the second card's arm() dispatches the same kernels
        lay.gu_type = el.gu_type;
        lay.up_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.n_embd = g_.n_latent;
        lay.n_ff = g_.n_ff_exp;
    }
    if (!exl3 && !el.has_per_expert() && lay.bytes != el.blob_bytes) {
        err = "layer " + std::to_string(l) + "'s expert blob size does not match the layout";
        return false;
    }
    float *xa = X_, *xb = Xn_;
    const auto head = [&] {
        moe_head(l, R, false);
        const int k = l + 1;
        if (!warm_routes_ || k >= g_.n_layers) return;
        // Predict with the shared expert while the routed experts are still being placed.
        // The real sum still needs xb, sh_ (also cur_), coef_ and rw_. The attention buffers are free.
        add_norm_hc_post(sh_, nullptr, F(l, "post_ffw_norm.weight"), g_.rms_eps, xb, coef_, bk::kHcCoef, R, E, xa, stream_);
        bk::hc_mixes_plain(xa, F(k, "hc_ffn_fn.weight"), F(k, "hc_ffn_scale.weight"), F(k, "hc_ffn_base.weight"), R, 8, hc, hcws_, attn_raw_, stream_);
        bk::hc_pre_rms_norm(xa, attn_raw_, bk::kHcCoef, F(k, "ffn_norm.weight"), R, E, g_.rms_eps, attn_, xn_, stream_);
        moe_router(k, R, d_ids_ + hint_offset(tl + 1), attn_raw_, false);
    };
    if (g_.swa[(size_t) l]) {   // a sliding-window layer's attention is one graph: its row spans come from pos_d_ on the card
        const uint32_t seq0 = sc_->seq_want;
        if (!replay(l, R, 0, [&] {
                bk::hc_mixes_plain(xa, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
                bk::hc_pre_rms_norm(xa, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
                std::string e;
                attention_step(l, pos0, R, 0, e, kQuery | kCells | kDevMeta | kOutput | kRaw);
                add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, R, E, xb, stream_);
                bk::hc_mixes_plain(xb, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
                bk::hc_pre_rms_norm(xb, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
                head();
            }, err))
            return false;
        sc_->seq_want = seq0 + 1;
    } else {
    if (!replay(l, R, 0, [&] {
            bk::hc_mixes_plain(xa, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(xa, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
            std::string e;
            attention_step(l, pos0, R, 0, e, kQuery);
        }, err))
        return false;
    if (!attention_step(l, pos0, R, 0, err, kCells)) return false;
    const uint32_t seq0 = sc_->seq_want;
    if (!replay(l, R, 1, [&] {
            std::string e;
            attention_step(l, pos0, R, 0, e, kOutput | kRaw);
            add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, R, E, xb, stream_);
            bk::hc_mixes_plain(xb, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), R, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(xb, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), R, E, g_.rms_eps, cur_, xn_, stream_);
            head();
        }, err))
        return false;
    sc_->seq_want = seq0 + 1;   // the doorbell in the graph rings once a replay
    }
    if (warm_routes_ && l + 1 < g_.n_layers && cudaEventRecord(hint_event(tl + 1), stream_) != cudaSuccess) {
        err = "the reader could not record the next expert hint";
        return false;
    }
    std::swap(X_, Xn_);
    if (!moe_group(l, tl, lay, 0, R, err)) return false;
    xa = X_;
    xb = Xn_;
    if (!replay(l, R, 2, [&] {
            gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, R);
            add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, R, E, xb, stream_);
        }, err))
        return false;
    std::swap(X_, Xn_);
    return true;
}

// A batch window's MoE layer: graph 0 (the attention's collapse, norm and query products: no position, no session), the
// cells, the cache rows and the attention per segment over each session's caches, graph 1 (the attention's output, its
// expansion, the FFN's collapse, the router, routed_down, the doorbell and the shared expert), the experts, graph 2. The
// graphs hold no session's state, so they are keyed by the row count alone. The same kernels in the same order as a solo
// window's layer, per row.
bool Session::layer_batched(int l, int64_t pos0, int R, const bk::HcPlainArgs& hc, std::string& err) {
    const int E = g_.n_embd;
    const int tl = l - tier_lo_c_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool exl3 = layer_is_exl3(el);
    kernels::NativeExpertLayout lay =
        exl3 ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
    if (exl3) {   // the layer's own rates and shape, so the second card's arm() dispatches the same kernels
        lay.gu_type = el.gu_type;
        lay.up_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.n_embd = g_.n_latent;
        lay.n_ff = g_.n_ff_exp;
    }
    if (!exl3 && !el.has_per_expert() && lay.bytes != el.blob_bytes) {
        err = "layer " + std::to_string(l) + "'s expert blob size does not match the layout";
        return false;
    }
    const int Rb = bucket(R);   // the graphs' rows; the cells, the attention and the experts take the window's own
    float *xa = X_, *xb = Xn_;
    if (!replay_in(sc_->gbx, m_.batch_rows(), l, Rb, 0, [&] {
            bk::hc_mixes_plain(xa, F(l, "hc_attn_fn.weight"), F(l, "hc_attn_scale.weight"), F(l, "hc_attn_base.weight"), Rb, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(xa, coef_, bk::kHcCoef, F(l, "attn_norm.weight"), Rb, E, g_.rms_eps, cur_, xn_, stream_);
            std::string e;
            attention_step(l, pos0, Rb, 0, e, kQuery);
        }, err))
        return false;
    if (!attention_step(l, pos0, R, 0, err, kCells | kAttend)) return false;
    const uint32_t seq0 = sc_->seq_want;
    if (!replay_in(sc_->gbx, m_.batch_rows(), l, Rb, 1, [&] {
            std::string e;
            attention_step(l, pos0, Rb, 0, e, kOutput | kTail | kRaw);
            add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, Rb, E, xb, stream_);
            bk::hc_mixes_plain(xb, F(l, "hc_ffn_fn.weight"), F(l, "hc_ffn_scale.weight"), F(l, "hc_ffn_base.weight"), Rb, 8, hc, hcws_, coef_, stream_);
            bk::hc_pre_rms_norm(xb, coef_, bk::kHcCoef, F(l, "ffn_norm.weight"), Rb, E, g_.rms_eps, cur_, xn_, stream_);
            moe_head(l, Rb, false);
        }, err))
        return false;
    sc_->seq_want = seq0 + 1;   // the doorbell in the graph rings once a replay
    std::swap(X_, Xn_);
    if (!moe_group(l, tl, lay, 0, R, err)) return false;
    xa = X_;
    xb = Xn_;
    if (!replay_in(sc_->gbx, m_.batch_rows(), l, Rb, 2, [&] {
            gemm(T(l, "ffn_routed_up.weight"), lat_out_, moe_out_, g_.n_latent, g_.n_embd, Rb);
            add_norm_hc_post(moe_out_, sh_, F(l, "post_ffw_norm.weight"), g_.rms_eps, xa, coef_, bk::kHcCoef, Rb, E, xb, stream_);
        }, err))
        return false;
    std::swap(X_, Xn_);
    return true;
}

// Whether layer `l` can run its prompt routed experts on the GPU-grouped 2-term W4A8 FP4 tensor-core kernels.
bool Session::fp4_bufs_fit(int R) const {
    namespace fp4 = basalt::prefill::fp4;
    const int64_t np = (int64_t) R * g_.n_used;
    const size_t out_b = ((size_t) np * std::max(g_.n_ff_exp, g_.n_latent) * 2 + 255) & ~(size_t) 255;
    const size_t a4h_b = (fp4::a4_bytes(np, 2 * g_.n_ff_exp, g_.n_expert) + 255) & ~(size_t) 255;
    const size_t a4x_b = (2 * fp4::token_bytes(R, g_.n_latent) + 255) & ~(size_t) 255;
    if (a4x_b > h_bytes_) return false;
    return out_b + a4h_b <= pair_rows_bytes_ || (out_b <= pair_rows_bytes_ && a4h_b <= gu_bytes_);
}

bool Session::layer_fp4_prompt(int l, int R) const {
    if (R < kFp4MinRows || !fp4_bounds_ || !fp4_blobs_[0] || !h_fp4_blobs_[0] || !tier_ || g_.n_expert > 512) return false;
    const int tl = l - tier_lo_c_;
    if (tier_->share_for(tl)) return false;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    if (el.gu_type != kTypeNvfp4 || el.d_type != kTypeNvfp4) return false;
    return fp4_bufs_fit(R);
}

bool Session::fp4_all_main(int l, int R) const {
    if (!layer_fp4_prompt(l, R) || !tier_->all_on_main()) return false;
    const int tl = l - tier_lo_c_;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!tier_->locate(tl, e).dev) return false;
    return true;
}

}  // namespace basalt::models::hy4flash
