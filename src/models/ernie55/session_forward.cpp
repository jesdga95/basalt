// src/models/ernie55/session_forward.cpp - ERNIE-5.5-Flash session: the forward over rows and over a card's part of the layers.
#include "models/ernie55/session_internal.hpp"

namespace basalt::models::ernie55 {

// One forward of T rows across the whole cut: card 0 runs layers [0, cut_), the rows cross on hand_off, the head
// card runs the rest (and the logits). Without a split it is the single part it always was.
bool ErnieSession::forward_rows(const int32_t* tokens, int64_t pos0, int T, bool want_logits, bool use_prompt_moe,
                  std::string& err) {
    if (!split_) return forward_part(tokens, pos0, T, want_logits, use_prompt_moe, 0, g_.n_layers, err);
    if (!forward_part(tokens, pos0, T, /*want_logits=*/false, use_prompt_moe, 0, cut_, err)) return false;
    if (!hand_off(T, err)) return false;
    set_card(1);
    const bool ok = forward_part(tokens, pos0, T, want_logits, use_prompt_moe, cut_, g_.n_layers, err);
    set_card(0);
    return ok;
}

// `T` rows at pos0.., layers [l0, l1), on the current card: its row buffers, its caches, its tier, its ring.
bool ErnieSession::forward_part(const int32_t* tokens, int64_t pos0, int T, bool want_logits, bool use_prompt_moe, int l0,
                  int l1, std::string& err) {
    const int H = g_.n_embd;
    const bool fp8 = m_.cache_fp8();

    // Select row buffers (temporary PromptBufs when T > kAttRows, else permanent kAttRows buffers)
    const bool big = big_.ready && big_.own_row_bufs && T > kAttRows;
    int32_t* p_pos = big ? big_.pos : d_pos_;
    float* p_res_a = big ? big_.res_a : d_res_a_;
    float* p_res_b = big ? big_.res_b : d_res_b_;
    float* p_x_in = big ? big_.x_in : d_x_in_;
    float* p_x_norm = big ? big_.x_norm : d_x_norm_;
    float* p_sub_out = big ? big_.sub_out : d_sub_out_;
    float* p_mhc_ws = big ? big_.mhc_ws : d_mhc_ws_;
    float* p_mhc_coef = big ? big_.mhc_coef : d_mhc_coef_;
    float* p_ff_g = big ? big_.ff_g : d_ff_g_;
    float* p_ff_u = big ? big_.ff_u : d_ff_u_;
    float* p_ff_h = big ? big_.ff_h : d_ff_h_;
    float* p_rlogits = big ? big_.rlogits : d_rlogits_;
    int32_t* p_exp_ids = big ? big_.exp_ids : d_exp_ids_;
    float* p_exp_w = big ? big_.exp_w : d_exp_w_;
    float* p_x_lat = big ? big_.x_lat : d_x_lat_;
    float* p_lat_sum = big ? big_.lat_sum : d_lat_sum_;
    float* p_lat_norm = big ? big_.lat_norm : d_lat_norm_;
    float* p_routed_out = big ? big_.routed_out : d_routed_out_;

    if (!staged_ && l0 == 0) {   // a decode window stages its rows before its graph (stage_rows)
        if ((int) h_pos_.size() < T) h_pos_.resize(T);
        if ((int) h_emb_.size() < T * H) h_emb_.resize((size_t) T * H);
        for (int t = 0; t < T; ++t) {
            h_pos_[(size_t) t] = (int32_t) (pos0 + t);
            if (!m_.embedding_row(tokens[t], h_emb_.data() + (size_t) t * H)) {
                err = "ernie55: token id out of vocabulary range";
                return false;
            }
        }
        cudaMemcpyAsync(p_pos, h_pos_.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(p_x_in, h_emb_.data(), (size_t) T * (size_t) H * sizeof(float), cudaMemcpyHostToDevice,
                        stream_);
    } else if (!staged_) {   // the rows came over the cut already: this card's part only needs its positions
        cudaMemcpyAsync(p_pos, h_pos_.data(), (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }
    if (l0 == 0)   // the mHC streams start in the embedding; a later part reads the rows that crossed the cut
        broadcast_streams(p_x_in, T, H, p_res_a, stream_);

    core::ExpertTier* tier_ptr = m_.shared_tier(card_).tier.get();
    const bool lossy_route = (want_logits || staged_) && !use_prompt_moe && tier_ptr && tier_ptr->route_lossy();
    if (lossy_route && !staged_) {
        tier_ptr->publish_held(stream_);
        after_join();
    }

    float* res = p_res_a;
    float* res_next = p_res_b;

    peer_prepared_ = -1;
    if (use_prompt_moe && ring_ && T >= kRingRows) {   // a ring outlives one chunk: start the layer slots fresh
        ring_join();
        ring_layer_[0] = ring_layer_[1] = -1;
    }
    // A split decode window's graphs, opened and closed around the launches below (which are the same whether
    // they are captured or replayed): the dense layers of this card's range hold no host work at all and run as
    // one graph of theirs, and every MoE layer runs as two with the host's expert placement between them. A card
    // whose tier is not there (graphs_ off) and a window too wide for the host's plan stay on the plain path.
    const bool dec_moe = graphs_ && dec_window_ && !use_prompt_moe && T <= kMaxDecodeWindow &&
                         (int64_t) T * g_.n_used <= kLookupK;
    GraphPart dense_part, head_part;
    bool dense_open = false;
    for (int l = l0; l < l1; ++l) {
        const bool moe_layer = dec_moe && l >= g_.n_dense;
        GraphPart moe0, moe1;
        if (dec_moe && l < g_.n_dense) {   // the dense prefix holds no host work: one graph for the rows
            if (!dense_open) {
                dense_part.start(*this, &gx_dense_[(size_t) T - 1], err);
                if (!dense_part.ok()) return false;
                dense_open = true;
            }
            if (dense_part.replayed()) continue;   // graph already executed all dense layers (res stays res_a)
        } else if (dense_open) {   // the last dense layer's graph goes out before the first MoE layer's work
            if (!dense_part.stop(err)) return false;
            dense_open = false;
        }
        if (moe_layer) {
            moe0.start(*this, &gx_moe_layer(l, T, 0), err);
            if (!moe0.ok()) return false;
            if (moe0.replayed()) {
                std::swap(res, res_next);   // Part 0 wrote attention mhc_post into res_next
                ++seq_want_;                // Part 0 rang the doorbell once on the card
                const DevTensor* ln = req_t(l, "ffn_latent_norm.weight", err);
                if (!ln) return false;
                if (!moe_group(l, l - m_.tier_lo(card_), T, (const float*) ln->ptr, err)) return false;
                moe1.start(*this, &gx_moe_layer(l, T, 1), err);
                if (!moe1.ok()) return false;
                if (moe1.replayed()) {
                    std::swap(res, res_next);   // Part 1 wrote FFN mhc_post back into res_a
                    continue;
                }
                const DevTensor* lu = req_t(l, "ffn_routed_up.weight", err);
                if (!lu) return false;
                const Q8xMat mlu{lu->ptr, d_xq_, p_routed_out, H};
                q8_run(&mlu, 1, g_.n_latent, T);
                mhc_post(p_sub_out, res, p_mhc_coef, kHcCoef, T, H, res_next, stream_, p_routed_out);
                std::swap(res, res_next);
                if (drafter_ && card_ == m_.head_card()) {
                    const int slot = drafter_->feature_slot(l);
                    if (slot >= 0) {
                        const int tap = std::min(T, kDsparkWindow);
                        const int t0 = T - tap;
                        mhc_stream_mean(res + (size_t) t0 * kHcMult * H, tap, H, d_feat_ + (size_t) slot * H,
                                        drafter_->feature_floats(), stream_);
                    }
                }
                if (!moe1.stop(err)) return false;
                continue;
            }
        }
        if (use_prompt_moe) {
            // Keep Basalt's 60s serve stall watchdog informed during large prompt chunks (e.g. 8K tokens @ 130K+ ctx)
            core::progress_beat();
            core::progress_tick();
            core::progress_at("ernie55 prompt chunk: layer", l, pos0);
            if (l == m_.tier_lo(card_) && T >= kPeerPrepareRows) prepare_peer(0, tier_ptr);
            // this card's first layer kicks its tier's MoE layer 0 onto the ring stream (global layer 0 elsewhere)
            if (l == l0) ring_ahead(T);
        }
        // ---- Attention sublayer (mHC on full T; attention itself sliced to <= kAttRows = 128) ----
        const DevTensor *hc_fn = req_t(l, "hc_attn_fn.weight", err),
                        *hc_sc = req_t(l, "hc_attn_scale.weight", err),
                        *hc_bs = req_t(l, "hc_attn_base.weight", err),
                        *anorm = req_t(l, "attn_norm.weight", err),
                        *vha_m = req_t(l, "attn_vha_mix.weight", err),
                        *agate = req_t(l, "attn_gate.weight", err),
                        *asink = req_t(l, "attn_sinks.weight", err);
        if (!hc_fn || !hc_sc || !hc_bs || !anorm || !vha_m || !agate || !asink) return false;

        // a window (T <= 8) takes the fused launches (kernels.hpp: the same bits as the sequences they replace)
        const bool fuse = T <= kMaxDecodeWindow;
        if (fuse) {   // x_norm and its Q8_1 in d_xq_
            mhc_pre_norm(res, (const float*) hc_fn->ptr, (const float*) hc_sc->ptr, (const float*) hc_bs->ptr, T, H,
                         g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, (const float*) anorm->ptr, g_.rms_eps, p_mhc_ws,
                         d_mhc_cnt_, p_mhc_coef, p_x_norm, d_xq_, stream_);
        } else {
            mhc_mixes(res, (const float*) hc_fn->ptr, (const float*) hc_sc->ptr, (const float*) hc_bs->ptr, T, H,
                      g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, p_mhc_ws, p_mhc_coef, stream_);
            mhc_pre(res, p_mhc_coef, kHcCoef, T, H, p_x_in, stream_);
            kernels::rms_norm_rows(p_x_in, (const float*) anorm->ptr, T, H, g_.rms_eps, p_x_norm, stream_);
        }

        if (!g_.is_dsa(l)) {
            const DevTensor *qa = req_t(l, "attn_q_a.weight", err), *qan = req_t(l, "attn_q_a_norm.weight", err),
                            *qb = req_t(l, "attn_q_b.weight", err), *wkv = req_t(l, "attn_kv.weight", err),
                            *kvn = req_t(l, "attn_kv_a_norm.weight", err), *oa = req_t(l, "attn_output_a.weight", err),
                            *ob = req_t(l, "attn_output_b.weight", err), *cape = req_t(l, "attn_compressor_ape.weight", err),
                            *ckv = req_t(l, "attn_compressor_kv.weight", err), *cg = req_t(l, "attn_compressor_gate.weight", err),
                            *cn = req_t(l, "attn_compressor_norm.weight", err);
            if (!qa || !qan || !qb || !wkv || !kvn || !oa || !ob || !cape || !ckv || !cg || !cn) return false;

            auto& hs = hca_[(size_t) l];
            const int ratio = std::max(1, g_.compress_ratios[(size_t) l]);
            const int hpg = g_.hca_heads / g_.hca_o_groups;
            const int gin = hpg * g_.hca_head_dim;
            const int gout = g_.hca_o_lora;
            const int gate_w = g_.hca_o_groups * g_.hca_o_lora;
            const size_t oa_grp_bytes = (size_t) gout * (size_t) (gin / 32) * 34;

            const bool hca_full_t = use_prompt_moe && big &&
                                    2 * gate_w <= g_.n_used * g_.n_latent &&
                                    g_.hca_q_lora <= std::max(g_.n_ff_exp, 2 * g_.n_expert) &&
                                    g_.hca_head_dim <= std::max(g_.n_ff_exp, g_.n_latent) &&
                                    2 * g_.hca_head_dim <= H;
            if (hca_full_t) {
                // Full-T HCA prefill: run qa, wkv, ckv, cg, parallel hca_compress, agate, and ob over full chunk
                // (reusing idle MoE PromptBufs: ff_g, ff_u, x_in, pair_rows) instead of 64x 128-row weight re-reads!
                float* p_qr_full = big_.ff_g;
                float* p_kv_full = big_.ff_u;
                float* p_ckv_full = big_.x_in;
                float* p_cg_full = big_.x_in + (size_t) T * g_.hca_head_dim;
                uint16_t* p_bf16_full = reinterpret_cast<uint16_t*>(big_.pair_rows);

                prefill::mmq::quantize(p_x_norm, nullptr, big_.xq1, kTypeQ8_0, H, H, T, stream_);
                matmul_q8_prequant(qa, big_.xq1, p_qr_full, H, g_.hca_q_lora, T);
                matmul_q8_prequant(wkv, big_.xq1, p_kv_full, H, g_.hca_head_dim, T);
                kernels::rms_norm_rows(p_qr_full, (const float*) qan->ptr, T, g_.hca_q_lora, g_.rms_eps, p_qr_full,
                                       stream_);
                hca_kv_norm_rope(p_kv_full, (const float*) kvn->ptr, p_pos, T, g_.hca_head_dim, g_.rms_eps,
                                 hca_rope_, p_kv_full, stream_);

                kernels::f32_to_bf16_bulk(p_x_norm, p_bf16_full, (int64_t) T * H, stream_);
                matmul_bf16_preconv(ckv, p_bf16_full, p_ckv_full, H, g_.hca_head_dim, T);
                matmul_bf16_preconv(cg, p_bf16_full, p_cg_full, H, g_.hca_head_dim, T);
                hca_compress(p_ckv_full, p_cg_full, (const float*) cape->ptr, (const float*) cn->ptr, p_pos, T,
                             ratio, g_.hca_head_dim, g_.rms_eps, hca_rope_, hs.state_kv, hs.state_score,
                             hs.comp_cache, fp8, stream_, pos0);

                float* p_gate_full = big_.pair_rows;
                float* p_z_full = big_.pair_rows + (size_t) T * gate_w;
                prefill::mmq::quantize(p_qr_full, nullptr, big_.xq2, kTypeQ8_0, g_.hca_q_lora, g_.hca_q_lora, T,
                                       stream_);
                matmul_q8_prequant(agate, big_.xq2, p_gate_full, g_.hca_q_lora, gate_w, T);

                for (int a0 = 0; a0 < T; a0 += kAttRows) {
                    const int A = std::min(kAttRows, T - a0);
                    const int32_t* pos_s = p_pos + a0;
                    const float* qr_s = p_qr_full + (size_t) a0 * g_.hca_q_lora;
                    const float* kv_s = p_kv_full + (size_t) a0 * g_.hca_head_dim;
                    float* z_s = p_z_full + (size_t) a0 * gate_w;

                    quantize_q8_input(qr_s, d_xq_, g_.hca_q_lora, A);
                    matmul_q8_prequant(qb, d_xq_, d_q_, g_.hca_q_lora, g_.hca_heads * g_.hca_head_dim, A);
                    hca_q_rope(d_q_, pos_s, A, g_.hca_heads, g_.hca_head_dim, g_.rms_eps, hca_rope_, stream_);
                    hca_attention(d_q_, hs.comp_cache, hs.win_cache, kv_s, (const float*) asink->ptr, pos_s, A,
                                  g_.hca_heads, g_.hca_head_dim, g_.window, ratio, fp8, d_attn_o_, stream_,
                                  win_cap_);
                    hca_win_commit(kv_s, pos_s, A, g_.hca_head_dim, g_.window, hs.win_cache, fp8, stream_,
                                   win_cap_);
                    vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.hca_heads, g_.hca_head_dim,
                                    d_attn_o2_, stream_);
                    hca_inv_rope(d_attn_o2_, pos_s, A, g_.hca_heads, g_.hca_head_dim, hca_rope_, stream_);

                    if (A > kMaxDecodeWindow) {
                        ensure_oa_plan(A);
                        if (loaded_mmq_.insert({kTypeQ8_0, gout}).second) prefill::mmq::load(kTypeQ8_0, gout);
                        prefill::mmq::quantize(d_attn_o2_, big_.oa_ids, big_.xq1, kTypeQ8_0, gin, gin,
                                               (int64_t) g_.hca_o_groups * A, stream_);
                        prefill::mmq::Product op;
                        op.w = oa->ptr;
                        op.type = kTypeQ8_0;
                        op.w_rows = gout;
                        op.w_cols = gin;
                        op.expert_bytes = oa_grp_bytes;
                        op.n = g_.hca_o_groups;
                        op.xq = big_.xq1;
                        op.bounds = big_.oa_bounds;
                        op.ids = big_.oa_ids;
                        op.total_rows = (int64_t) g_.hca_o_groups * A;
                        op.max_rows = A;
                        op.dst = z_s;
                        op.ld_dst = gout;
                        mmq_->run(op, stream_);
                    } else {
                        for (int grp = 0; grp < g_.hca_o_groups; ++grp) {
                            DevTensor sub_w{(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, kTypeQ8_0,
                                            oa_grp_bytes, {}};
                            hca_group_split_f32(d_attn_o2_, A, g_.hca_o_groups, grp, gin, d_x_in_, stream_);
                            matmul_q8(&sub_w, d_x_in_, d_ff_h_, gin, gout, A);
                            hca_group_merge_f32(d_ff_h_, A, g_.hca_o_groups, grp, gout, z_s, stream_);
                        }
                    }
                }

                sigmoid_gate_mul_f32(p_z_full, p_gate_full, (int64_t) T * gate_w, stream_);
                const int ob_chunk = std::max(kAttRows, big_.rows / 2);
                for (int a0 = 0; a0 < T; a0 += ob_chunk) {
                    const int tw = std::min(ob_chunk, T - a0);
                    if (tw <= kMaxDecodeWindow) {
                        matmul_q8(ob, p_z_full + (size_t) a0 * gate_w, p_sub_out + (size_t) a0 * H, gate_w, H, tw);
                    } else {
                        prefill::mmq::quantize(p_z_full + (size_t) a0 * gate_w, nullptr, big_.xq1, kTypeQ8_0,
                                               gate_w, gate_w, tw, stream_);
                        matmul_q8_prequant(ob, big_.xq1, p_sub_out + (size_t) a0 * H, gate_w, H, tw);
                    }
                }
            } else {
            for (int a0 = 0; a0 < T; a0 += kAttRows) {
                const int A = std::min(kAttRows, T - a0);
                const float* x_s = p_x_norm + (size_t) a0 * H;
                const int32_t* pos_s = p_pos + a0;
                float* out_s = p_sub_out + (size_t) a0 * H;

                const bool win = A <= kMaxDecodeWindow;
                if (win) {
                    if (!fuse) quant8(x_s, H, A);
                    q8_products({{qa, d_qr_}, {wkv, d_kv_}}, {g_.hca_q_lora, g_.hca_head_dim}, H, A);
                } else {
                    quantize_q8_input(x_s, d_xq_, H, A);
                    matmul_q8_prequant(qa, d_xq_, d_qr_, H, g_.hca_q_lora, A);
                    matmul_q8_prequant(wkv, d_xq_, d_kv_, H, g_.hca_head_dim, A);
                }
                if (win) {
                    rms_norm_q8(d_qr_, (const float*) qan->ptr, A, g_.hca_q_lora, g_.rms_eps, nullptr, d_xq_, stream_);
                    q8_products({{qb, d_q_}, {agate, d_gate_}},
                                {g_.hca_heads * g_.hca_head_dim, g_.hca_o_groups * g_.hca_o_lora}, g_.hca_q_lora, A);
                } else {
                    kernels::rms_norm_rows(d_qr_, (const float*) qan->ptr, A, g_.hca_q_lora, g_.rms_eps, d_qr_, stream_);
                    quantize_q8_input(d_qr_, d_xq_, g_.hca_q_lora, A);
                    matmul_q8_prequant(qb, d_xq_, d_q_, g_.hca_q_lora, g_.hca_heads * g_.hca_head_dim, A);
                    matmul_q8_prequant(agate, d_xq_, d_gate_, g_.hca_q_lora, g_.hca_o_groups * g_.hca_o_lora, A);
                }
                // a window commits its rows before the attention when the ring keeps them apart from the ones it reads
                const bool commit_early = win && win_cap_ >= g_.window + kMaxDecodeWindow;
                if (commit_early) {
                    hca_qkv_rope_commit(d_q_, d_kv_, (const float*) kvn->ptr, pos_s, A, g_.hca_heads, g_.hca_head_dim,
                                        g_.rms_eps, hca_rope_, d_kv_, win_cap_, hs.win_cache, fp8, stream_);
                } else {
                    hca_q_rope(d_q_, pos_s, A, g_.hca_heads, g_.hca_head_dim, g_.rms_eps, hca_rope_, stream_);
                    hca_kv_norm_rope(d_kv_, (const float*) kvn->ptr, pos_s, A, g_.hca_head_dim, g_.rms_eps, hca_rope_,
                                     d_kv_, stream_);
                }

                if (win) {
                    matmul_bf16(ckv, x_s, d_ckv_, H, g_.hca_head_dim, A);
                    matmul_bf16(cg, x_s, d_cscore_, H, g_.hca_head_dim, A);
                } else {
                    kernels::f32_to_bf16_bulk(x_s, d_bf16_x_, (int64_t) A * H, stream_);
                    matmul_bf16_preconv(ckv, d_bf16_x_, d_ckv_, H, g_.hca_head_dim, A);
                    matmul_bf16_preconv(cg, d_bf16_x_, d_cscore_, H, g_.hca_head_dim, A);
                }
                hca_compress(d_ckv_, d_cscore_, (const float*) cape->ptr, (const float*) cn->ptr, pos_s, A, ratio,
                             g_.hca_head_dim, g_.rms_eps, hca_rope_, hs.state_kv, hs.state_score, hs.comp_cache,
                             fp8, stream_, win ? -1 : (pos0 + a0));

                if (A <= kMaxDecodeWindow && g_.hca_head_dim == 512)
                    hca_attention_split(d_q_, hs.comp_cache, hs.win_cache, d_kv_, (const float*) asink->ptr, pos_s,
                                        A, g_.hca_heads, g_.window, ratio, fp8, d_attn_o_, d_attn_part_, stream_,
                                        win_cap_);
                else
                    hca_attention(d_q_, hs.comp_cache, hs.win_cache, d_kv_, (const float*) asink->ptr, pos_s, A,
                                  g_.hca_heads, g_.hca_head_dim, g_.window, ratio, fp8, d_attn_o_, stream_, win_cap_);
                if (!commit_early)
                    hca_win_commit(d_kv_, pos_s, A, g_.hca_head_dim, g_.window, hs.win_cache, fp8, stream_, win_cap_);

                if (win) {   // the groups side by side: the mix, rotation, split and quantization in one launch, a
                             // matmul a group, then the merge, gate and quantization in one launch
                    const int G = g_.hca_o_groups;
                    const size_t col = kernels::native_q8_1_bytes(gin, 1);
                    hca_post_rope_q8(d_attn_o_, (const float*) vha_m->ptr, pos_s, A, g_.hca_heads, g_.hca_head_dim, hpg,
                                     hca_rope_, d_xq_, stream_);
                    Q8xMat og[kQ8xMats];
                    for (int grp = 0; grp < G; ++grp)
                        og[grp] = {(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, (uint8_t*) d_xq_ + (size_t) grp * A * col,
                                   d_ff_h_ + (size_t) grp * A * gout, gout};
                    q8_run(og, G, gin, A);
                    merge_gate_q8(d_ff_h_, d_gate_, A, G, gout, d_xq_, stream_);
                    const Q8xMat o{ob->ptr, d_xq_, out_s, H};
                    q8_run(&o, 1, G * gout, A);
                } else {
                    vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.hca_heads, g_.hca_head_dim, d_attn_o2_,
                                    stream_);
                    hca_inv_rope(d_attn_o2_, pos_s, A, g_.hca_heads, g_.hca_head_dim, hca_rope_, stream_);
                    if (big_.ready) {
                        ensure_oa_plan(A);
                        if (loaded_mmq_.insert({kTypeQ8_0, gout}).second) prefill::mmq::load(kTypeQ8_0, gout);
                        prefill::mmq::quantize(d_attn_o2_, big_.oa_ids, big_.xq1, kTypeQ8_0, gin, gin,
                                               (int64_t) g_.hca_o_groups * A, stream_);
                        prefill::mmq::Product op;
                        op.w = oa->ptr;
                        op.type = kTypeQ8_0;
                        op.w_rows = gout;
                        op.w_cols = gin;
                        op.expert_bytes = oa_grp_bytes;
                        op.n = g_.hca_o_groups;
                        op.xq = big_.xq1;
                        op.bounds = big_.oa_bounds;
                        op.ids = big_.oa_ids;
                        op.total_rows = (int64_t) g_.hca_o_groups * A;
                        op.max_rows = A;
                        op.dst = d_z_;
                        op.ld_dst = gout;
                        mmq_->run(op, stream_);
                    } else {
                        for (int grp = 0; grp < g_.hca_o_groups; ++grp) {
                            DevTensor sub_w{(uint8_t*) oa->ptr + (size_t) grp * oa_grp_bytes, kTypeQ8_0, oa_grp_bytes, {}};
                            hca_group_split_f32(d_attn_o2_, A, g_.hca_o_groups, grp, gin, d_x_in_, stream_);
                            matmul_q8(&sub_w, d_x_in_, d_ff_h_, gin, gout, A);
                            hca_group_merge_f32(d_ff_h_, A, g_.hca_o_groups, grp, gout, d_z_, stream_);
                        }
                    }
                    sigmoid_gate_mul_f32(d_z_, d_gate_, (int64_t) A * g_.hca_o_groups * g_.hca_o_lora, stream_);
                    matmul_q8(ob, d_z_, out_s, g_.hca_o_groups * g_.hca_o_lora, H, A);
                }
            }
            }
        } else {
            const DevTensor *qa = req_t(l, "attn_q_a.weight", err), *qan = req_t(l, "attn_q_a_norm.weight", err),
                            *qb = req_t(l, "attn_q_b.weight", err), *kva = req_t(l, "attn_kv_a_mqa.weight", err),
                            *kvn = req_t(l, "attn_kv_a_norm.weight", err), *kvb = req_t(l, "attn_kv_b.weight", err),
                            *wo = req_t(l, "attn_output.weight", err), *iqb = req_t(l, "indexer.attn_q_b.weight", err),
                            *ikw = req_t(l, "indexer.attn_k.weight", err), *iknw = req_t(l, "indexer.k_norm.weight", err),
                            *iknb = req_t(l, "indexer.k_norm.bias", err), *ipr = req_t(l, "indexer.proj.weight", err);
            if (!qa || !qan || !qb || !kva || !kvn || !kvb || !wo || !iqb || !ikw || !iknw || !iknb || !ipr)
                return false;

            auto& ds = dsa_[(size_t) l];
            const int sel_w = g_.idx_top_k + g_.window;
            const bool use_f16_kvb = big_.ready && T > kMaxDecodeWindow &&
                                     g_.mla_kv_lora == 512 && g_.mla_qk_rope == 64;
            if (use_f16_kvb) {
                const int64_t kvb_blocks = (int64_t) g_.mla_heads * (g_.mla_qk_nope + g_.mla_v_dim) *
                                           (g_.mla_kv_lora / 32);
                dequant_q8_0_to_f16(kvb->ptr, big_.kvb_f16, kvb_blocks, stream_);
            }
            const bool dsa_full_t = use_prompt_moe && big &&
                                    g_.mla_q_lora <= std::max(g_.n_ff_exp, 2 * g_.n_expert) &&
                                    (g_.mla_kv_lora + g_.mla_qk_rope) <= std::max(g_.n_ff_exp, g_.n_latent) &&
                                    (g_.idx_dim + g_.idx_heads) <= H;
            float* p_qr_full = big_.ff_g;
            float* p_kv_full = big_.ff_u;
            float* p_ik_full = big_.x_in;
            float* p_iw_full = big_.x_in + (size_t) T * g_.idx_dim;
            if (dsa_full_t) {
                prefill::mmq::quantize(p_x_norm, nullptr, big_.xq1, kTypeQ8_0, H, H, T, stream_);
                matmul_q8_prequant(qa, big_.xq1, p_qr_full, H, g_.mla_q_lora, T);
                matmul_q8_prequant(kva, big_.xq1, p_kv_full, H, g_.mla_kv_lora + g_.mla_qk_rope, T);
                kernels::rms_norm_rows(p_qr_full, (const float*) qan->ptr, T, g_.mla_q_lora, g_.rms_eps, p_qr_full,
                                       stream_);
                uint16_t* p_bf16_full = reinterpret_cast<uint16_t*>(big_.pair_rows);
                kernels::f32_to_bf16_bulk(p_x_norm, p_bf16_full, (int64_t) T * H, stream_);
                matmul_bf16_preconv(ikw, p_bf16_full, p_ik_full, H, g_.idx_dim, T);
                matmul_bf16_preconv(ipr, p_bf16_full, p_iw_full, H, g_.idx_heads, T);
            }
            for (int a0 = 0; a0 < T; a0 += kAttRows) {
                const int A = std::min(kAttRows, T - a0);
                const float* x_s = p_x_norm + (size_t) a0 * H;
                const int32_t* pos_s = p_pos + a0;
                float* out_s = p_sub_out + (size_t) a0 * H;

                const bool win = A <= kMaxDecodeWindow;
                const float* qr_s = dsa_full_t ? (p_qr_full + (size_t) a0 * g_.mla_q_lora) : d_qr_;
                const float* kv_s = dsa_full_t ? (p_kv_full + (size_t) a0 * (g_.mla_kv_lora + g_.mla_qk_rope)) : d_kv_;
                float* ik_s = dsa_full_t ? (p_ik_full + (size_t) a0 * g_.idx_dim) : d_ik_;
                const float* iw_s = dsa_full_t ? (p_iw_full + (size_t) a0 * g_.idx_heads) : d_iw_;

                if (!dsa_full_t) {
                    if (win) {
                        if (!fuse) quant8(x_s, H, A);
                        q8_products({{qa, d_qr_}, {kva, d_kv_}}, {g_.mla_q_lora, g_.mla_kv_lora + g_.mla_qk_rope}, H, A);
                    } else {
                        quantize_q8_input(x_s, d_xq_, H, A);
                        matmul_q8_prequant(qa, d_xq_, d_qr_, H, g_.mla_q_lora, A);
                        matmul_q8_prequant(kva, d_xq_, d_kv_, H, g_.mla_kv_lora + g_.mla_qk_rope, A);
                    }
                }
                if (win && !dsa_full_t) {
                    rms_norm_q8(d_qr_, (const float*) qan->ptr, A, g_.mla_q_lora, g_.rms_eps, nullptr, d_xq_, stream_);
                    q8_products({{agate, d_gate_}, {qb, d_q_}, {iqb, d_iq_}},
                                {g_.mla_heads * g_.mla_v_dim, g_.mla_heads * (g_.mla_qk_nope + g_.mla_qk_rope),
                                 g_.idx_heads * g_.idx_dim}, g_.mla_q_lora, A);
                } else {
                    if (!dsa_full_t)
                        kernels::rms_norm_rows(d_qr_, (const float*) qan->ptr, A, g_.mla_q_lora, g_.rms_eps, d_qr_, stream_);
                    quantize_q8_input(qr_s, d_xq_, g_.mla_q_lora, A);
                    matmul_q8_prequant(agate, d_xq_, d_gate_, g_.mla_q_lora, g_.mla_heads * g_.mla_v_dim, A);
                    matmul_q8_prequant(qb, d_xq_, d_q_, g_.mla_q_lora, g_.mla_heads * (g_.mla_qk_nope + g_.mla_qk_rope), A);
                    matmul_q8_prequant(iqb, d_xq_, d_iq_, g_.mla_q_lora, g_.idx_heads * g_.idx_dim, A);
                }

                dsa_qkv_rope_and_store(d_q_, kv_s, (const float*) kvn->ptr, pos_s, A, g_.mla_heads, g_.mla_qk_nope,
                                       g_.mla_qk_rope, g_.mla_kv_lora, g_.rms_eps, dsa_rope_, ds.kv_cache, fp8,
                                       stream_);

                if (!dsa_full_t) {
                    if (win) {
                        matmul_bf16(ikw, x_s, d_ik_, H, g_.idx_dim, A);
                        matmul_bf16(ipr, x_s, d_iw_, H, g_.idx_heads, A);
                    } else {
                        kernels::f32_to_bf16_bulk(x_s, d_bf16_x_, (int64_t) A * H, stream_);
                        matmul_bf16_preconv(ikw, d_bf16_x_, d_ik_, H, g_.idx_dim, A);
                        matmul_bf16_preconv(ipr, d_bf16_x_, d_iw_, H, g_.idx_heads, A);
                    }
                }
                dsa_indexer_prepare(d_iq_, ik_s, (const float*) iknw->ptr, (const float*) iknb->ptr, pos_s, A,
                                    g_.idx_heads, g_.idx_dim, g_.mla_qk_rope, g_.rms_eps, dsa_rope_, ds.idx_k_cache,
                                    fp8, stream_);
                const bool use_tc_indexer = big_.ready && A > kMaxDecodeWindow && g_.idx_dim == 128 &&
                                            g_.idx_heads <= 64 && big_.idx_q_bf16 && big_.idx_k_bf16 &&
                                            big_.idx_dots;
                if (use_tc_indexer) {
                    const int64_t slice_older = std::max<int64_t>(0, (pos0 + a0 + A - 1) + 1 - g_.window);
                    if (slice_older > g_.idx_top_k) {
                        kernels::f32_to_bf16_bulk(d_iq_, big_.idx_q_bf16,
                                                  (int64_t) A * g_.idx_heads * g_.idx_dim, stream_);
                    }
                    const float alpha = 1.0f, beta = 0.0f;
                    // Reuse idle big_.pair_rows (unused during the DSA attention loop) to batch up to all A = 128
                    // query tokens per k0 pass, cutting idx_k_cache FP4->BF16 dequantization by up to 16x and
                    // widening the Tensor-Core GEMM N dimension from 512 to 8192.
                    const size_t pair_floats = big_.pair_rows
                                                   ? (size_t) big_.rows * (size_t) g_.n_used * (size_t) g_.n_latent
                                                   : 0;
                    const int score_stride =
                        (int) std::max<int64_t>(1, std::min<int64_t>(m_.context(), pos0 + a0 + A));
                    const size_t per_tok_floats =
                        (size_t) g_.idx_heads * (size_t) kIdxKeyTile + (size_t) score_stride;
                    const int idx_step = (per_tok_floats > 0 &&
                                          pair_floats / per_tok_floats > (size_t) kMaxDecodeWindow)
                                             ? std::min(A, (int) (pair_floats / per_tok_floats))
                                             : kMaxDecodeWindow;
                    const bool use_pair_idx = idx_step > kMaxDecodeWindow;
                    float* idx_dots_buf = use_pair_idx ? big_.pair_rows : big_.idx_dots;
                    float* idx_scores_buf =
                        use_pair_idx
                            ? (big_.pair_rows + (size_t) idx_step * (size_t) g_.idx_heads * (size_t) kIdxKeyTile)
                            : d_idx_scores_;
                    const int idx_scores_stride = use_pair_idx ? score_stride : (int) m_.context();
                    for (int t0 = 0; t0 < A; t0 += idx_step) {
                        const int tw = std::min(idx_step, A - t0);
                        const int tw_older =
                            (int) std::max<int64_t>(0, (pos0 + a0 + t0 + tw - 1) + 1 - g_.window);
                        if (tw_older > g_.idx_top_k) {
                            const uint16_t* q_bf16 = big_.idx_q_bf16 + (size_t) t0 * g_.idx_heads * g_.idx_dim;
                            for (int k0 = 0; k0 < tw_older; k0 += kIdxKeyTile) {
                                const int kn = std::min(kIdxKeyTile, tw_older - k0);
                                dsa_dequant_idx_k_bf16(ds.idx_k_cache, k0, kn, g_.idx_dim, fp8, big_.idx_k_bf16,
                                                       stream_);
                                cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, kn, tw * g_.idx_heads, g_.idx_dim,
                                             &alpha, big_.idx_k_bf16, CUDA_R_16BF, g_.idx_dim, q_bf16, CUDA_R_16BF,
                                             g_.idx_dim, &beta, idx_dots_buf, CUDA_R_32F, kn, CUBLAS_COMPUTE_32F,
                                             CUBLAS_GEMM_DEFAULT);
                                dsa_indexer_reduce_tile(idx_dots_buf, iw_s + (size_t) t0 * g_.idx_heads, pos_s + t0,
                                                        tw, g_.idx_heads, g_.idx_dim, g_.idx_top_k, g_.window, k0,
                                                        kn, idx_scores_buf, idx_scores_stride, stream_);
                            }
                        }
                        dsa_indexer_select_cached(idx_scores_buf, idx_scores_stride, pos_s + t0, tw, g_.idx_top_k,
                                                  g_.window, d_sel_idx_ + (size_t) t0 * sel_w, stream_);
                    }
                } else {
                    for (int t0 = 0; t0 < A; t0 += kMaxDecodeWindow) {
                        const int tw = std::min(kMaxDecodeWindow, A - t0);
                        dsa_indexer_topk_merge(d_iq_ + (size_t) t0 * g_.idx_heads * g_.idx_dim,
                                               iw_s + (size_t) t0 * g_.idx_heads, ds.idx_k_cache, pos_s + t0, tw,
                                               g_.idx_heads, g_.idx_dim, g_.idx_top_k, g_.window, fp8,
                                               d_sel_idx_ + (size_t) t0 * sel_w, stream_, d_idx_scores_,
                                               (int) m_.context(), d_idx_sel_ws_);
                    }
                }

                if (use_f16_kvb && A > kMaxDecodeWindow) {
                    // Tensor-Core batched FP16 W_UK^T -> pure pre-absorbed sparse attention -> batched FP16 W_UV
                    dsa_pack_q_nope_f16(d_q_, big_.q_nope_f16, A, g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope,
                                        stream_);
                    const float alpha = 1.0f, beta = 0.0f;
                    const long long stride_kvb = (long long) (g_.mla_qk_nope + g_.mla_v_dim) * g_.mla_kv_lora;
                    cublasGemmStridedBatchedEx(
                        cublas_, CUBLAS_OP_N, CUBLAS_OP_N, g_.mla_kv_lora, A, g_.mla_qk_nope, &alpha, big_.kvb_f16,
                        CUDA_R_16F, g_.mla_kv_lora, stride_kvb, big_.q_nope_f16, CUDA_R_16F, g_.mla_qk_nope,
                        (long long) A * g_.mla_qk_nope, &beta, d_attn_o_, CUDA_R_32F, g_.mla_kv_lora,
                        (long long) A * g_.mla_kv_lora, g_.mla_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    dsa_mla_attention_preabsorbed(d_attn_o_, d_q_, ds.kv_cache, (const float*) asink->ptr,
                                                  d_sel_idx_, A, g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope,
                                                  g_.mla_kv_lora, sel_w, fp8, big_.o_lat_f16, stream_);
                    const uint16_t* w_uv_f16 = big_.kvb_f16 + (size_t) g_.mla_qk_nope * g_.mla_kv_lora;
                    cublasGemmStridedBatchedEx(
                        cublas_, CUBLAS_OP_T, CUBLAS_OP_N, g_.mla_v_dim, A, g_.mla_kv_lora, &alpha, w_uv_f16,
                        CUDA_R_16F, g_.mla_kv_lora, stride_kvb, big_.o_lat_f16, CUDA_R_16F, g_.mla_kv_lora,
                        (long long) A * g_.mla_kv_lora, &beta, d_attn_o_, CUDA_R_32F, g_.mla_v_dim,
                        (long long) A * g_.mla_v_dim, g_.mla_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.mla_heads, g_.mla_v_dim, d_attn_o2_,
                                    stream_, /*head_major=*/true);
                } else {
                    if (A > kMaxDecodeWindow ||
                        !dsa_mla_attention_split(d_q_, ds.kv_cache, kvb->ptr, (const float*) asink->ptr, d_sel_idx_, pos_s, A,
                                                 g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope, g_.mla_kv_lora,
                                                 g_.mla_v_dim, sel_w, fp8, d_attn_o_, d_attn_part_, d_attn_qlat_, stream_))
                        dsa_mla_attention(d_q_, ds.kv_cache, kvb->ptr, (const float*) asink->ptr, d_sel_idx_, A,
                                          g_.mla_heads, g_.mla_qk_nope, g_.mla_qk_rope, g_.mla_kv_lora, g_.mla_v_dim,
                                          sel_w, fp8, d_attn_o_, stream_);
                    vha_postmix_f32(d_attn_o_, (const float*) vha_m->ptr, A, g_.mla_heads, g_.mla_v_dim, d_attn_o2_,
                                    stream_);
                }
                if (win) {   // the gate and the quantization in one launch
                    merge_gate_q8(d_attn_o2_, d_gate_, A, 1, g_.mla_heads * g_.mla_v_dim, d_xq_, stream_);
                    const Q8xMat o{wo->ptr, d_xq_, out_s, H};
                    q8_run(&o, 1, g_.mla_heads * g_.mla_v_dim, A);
                } else {
                    sigmoid_gate_mul_f32(d_attn_o2_, d_gate_, (int64_t) A * g_.mla_heads * g_.mla_v_dim, stream_);
                    matmul_q8(wo, d_attn_o2_, out_s, g_.mla_heads * g_.mla_v_dim, H, A);
                }
            }
        }

        mhc_post(p_sub_out, res, p_mhc_coef, kHcCoef, T, H, res_next, stream_);
        std::swap(res, res_next);

        // ---- FFN / Latent MoE sublayer ----
        const DevTensor *fh_fn = req_t(l, "hc_ffn_fn.weight", err),
                        *fh_sc = req_t(l, "hc_ffn_scale.weight", err),
                        *fh_bs = req_t(l, "hc_ffn_base.weight", err),
                        *fnorm = req_t(l, "ffn_norm.weight", err);
        if (!fh_fn || !fh_sc || !fh_bs || !fnorm) return false;

        if (fuse) {   // x_norm and its Q8_1 in d_xq_
            mhc_pre_norm(res, (const float*) fh_fn->ptr, (const float*) fh_sc->ptr, (const float*) fh_bs->ptr, T, H,
                         g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, (const float*) fnorm->ptr, g_.rms_eps, p_mhc_ws,
                         d_mhc_cnt_, p_mhc_coef, p_x_norm, d_xq_, stream_);
        } else {
            mhc_mixes(res, (const float*) fh_fn->ptr, (const float*) fh_sc->ptr, (const float*) fh_bs->ptr, T, H,
                      g_.rms_eps, g_.hc_eps, g_.sinkhorn_iters, p_mhc_ws, p_mhc_coef, stream_);
            mhc_pre(res, p_mhc_coef, kHcCoef, T, H, p_x_in, stream_);
            kernels::rms_norm_rows(p_x_in, (const float*) fnorm->ptr, T, H, g_.rms_eps, p_x_norm, stream_);
        }

        if (l < g_.n_dense) {
            const DevTensor *fg = req_t(l, "ffn_gate.weight", err),
                            *fu = req_t(l, "ffn_up.weight", err),
                            *fd = req_t(l, "ffn_down.weight", err);
            if (!fg || !fu || !fd) return false;
            for (int a0 = 0; a0 < T; a0 += kAttRows) {
                const int A = std::min(kAttRows, T - a0);
                matmul_q8(fg, p_x_norm + (size_t) a0 * H, d_ff_g_, H, g_.n_ff, A);
                matmul_q8(fu, p_x_norm + (size_t) a0 * H, d_ff_u_, H, g_.n_ff, A);
                situ_glu_f32(d_ff_g_, d_ff_u_, A, g_.n_ff, g_.gate_softcap, g_.up_softcap, d_ff_h_, stream_);
                matmul_q8(fd, d_ff_h_, p_sub_out + (size_t) a0 * H, g_.n_ff, H, A);
            }
        } else {
            const DevTensor *rg = req_t(l, "ffn_gate_inp.weight", err),
                            *rb = req_t(l, "exp_probs_b.bias", err),
                            *rs = req_t(l, "exp_probs_scale.weight", err),
                            *ld = req_t(l, "ffn_routed_down.weight", err),
                            *ln = req_t(l, "ffn_latent_norm.weight", err),
                            *lu = req_t(l, "ffn_routed_up.weight", err),
                            *sg = req_t(l, "ffn_gate_shexp.weight", err),
                            *su = req_t(l, "ffn_up_shexp.weight", err),
                            *sd = req_t(l, "ffn_down_shexp.weight", err);
            if (!rg || !rb || !rs || !ld || !ln || !lu || !sg || !su || !sd) return false;

            // Split-feature routing (with optional decode-only --route-prior / --route-tail-skip)
            const int moe_l = l - m_.tier_lo(card_);
            router_logits(rg, p_x_norm, p_rlogits, T);
            kernels::ResidentTabs held{};
            float prior = 0.0f;
            if (lossy_route) {
                held = tier_ptr->held_tabs(moe_l);
                prior = tier_ptr->route_prior();
            }
            split_sigmoid_route(p_rlogits, (const float*) rb->ptr, (const float*) rs->ptr, T, g_.n_expert,
                                g_.n_used, g_.norm_topk_prob, p_exp_ids, p_exp_w, stream_, held, prior);
            if (lossy_route && tier_ptr->route_tail_skip() > 0) {
                for (int g0 = 0; g0 < T; g0 += kMaxDecodeWindow) {
                    const int tw = std::min(kMaxDecodeWindow, T - g0);
                    kernels::route_tail_skip(p_exp_ids + (size_t) g0 * g_.n_used,
                                             p_exp_w + (size_t) g0 * g_.n_used, held, tw * g_.n_used, g_.n_used,
                                             tier_ptr->route_tail_skip(), g_.n_expert, tier_ptr->route_counts(),
                                             stream_, tier_ptr->route_file_frac());
                }
            }

            // Routed experts in latent space. A decode layer rings the doorbell with the window's latent rows and
            // the router's ids, runs the shared expert while the host reads them, and places the experts there;
            // a prompt chunk streams the ids to the host and runs its rows through the experts by expert.
            if (use_prompt_moe) {
                // Kick async D2H of routed expert IDs on copy_stream_ immediately after split_sigmoid_route
                const size_t n_pairs = (size_t) T * (size_t) g_.n_used;
                cudaEventRecord(big_.ev_route, stream_);
                cudaStreamWaitEvent(copy_stream_, big_.ev_route, 0);
                cudaMemcpyAsync(big_.h_ids, p_exp_ids, n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                copy_stream_);
                cudaEventRecord(big_.ev_ids, copy_stream_);

                // Quantize p_x_norm ONCE for full T, then run ld + shared expert (sg, su, sd) on stream_
                // while IDs transfer and moe_prompt buckets + starts GPU-0/GPU-1 PCIe staging in parallel.
                prefill::mmq::quantize(p_x_norm, nullptr, big_.xq1, kTypeQ8_0, H, H, T, stream_);
                matmul_q8_prequant(ld, big_.xq1, p_x_lat, H, g_.n_latent, T);
                cudaEventRecord(big_.ev_xlat, stream_);
                matmul_q8_prequant(sg, big_.xq1, p_ff_g, H, g_.n_ff_exp, T);
                matmul_q8_prequant(su, big_.xq1, p_ff_u, H, g_.n_ff_exp, T);
                situ_glu_f32(p_ff_g, p_ff_u, T, g_.n_ff_exp, g_.gate_softcap, g_.up_softcap, p_ff_h, stream_);
                prefill::mmq::quantize(p_ff_h, nullptr, big_.xq2, kTypeQ8_0, g_.n_ff_exp, g_.n_ff_exp, T, stream_);
                matmul_q8_prequant(sd, big_.xq2, p_sub_out, g_.n_ff_exp, H, T);

                if (!moe_prompt(l, moe_l, T, p_x_lat, p_exp_w, p_lat_sum, err)) return false;
                kernels::rms_norm_rows(p_lat_sum, (const float*) ln->ptr, T, g_.n_latent, g_.rms_eps, p_lat_norm, stream_);
                matmul_q8(lu, p_lat_norm, p_routed_out, g_.n_latent, H, T);
                add_f32(p_sub_out, p_routed_out, (int64_t) T * H, stream_);
            } else if (moe_layer) {
                // routed_down and the shared expert's gate and up read one quantization; the doorbell is the
                // layer's first graph's last work, so the host has the ids while the card still has the expert
                // products to run
                if (!fuse) quant8(p_x_norm, H, T);
                q8_products({{ld, p_x_lat}}, {g_.n_latent}, H, T);
                kernels::doorbell_publish(p_x_lat, p_exp_ids, nullptr, (int64_t) T * g_.n_latent,
                                          (int64_t) T * g_.n_used, d_x_, d_ids_dec_, nullptr, d_words_, stream_);
                q8_products({{sg, p_ff_g}, {su, p_ff_u}}, {g_.n_ff_exp, g_.n_ff_exp}, H, T);
                situ_glu_q8(p_ff_g, p_ff_u, T, g_.n_ff_exp, g_.gate_softcap, g_.up_softcap, d_xq_, stream_);
                const Q8xMat msh{sd->ptr, d_xq_, p_sub_out, H};
                q8_run(&msh, 1, g_.n_ff_exp, T);
                if (!layer_is_exl3(m_.pack().experts[(size_t) l]))
                    kernels::native_quantize_q8_1(p_x_lat, d_xq_lat_, g_.n_latent, T, stream_);
                if (!moe0.stop(err)) return false;   // the graph is out; its doorbell rings once, on the card
                ++seq_want_;   // the ids of this ring are the ones the host reads now, captured or replayed
                // the experts, the tier placing them, and their sum behind the word the host's join writes
                if (!moe_group(l, moe_l, T, (const float*) ln->ptr, err)) return false;
                moe1.start(*this, &gx_moe_layer(l, T, 1), err);   // routed_up and the update, in the second graph
                if (!moe1.ok()) return false;
                if (moe1.replayed()) {
                    std::swap(res, res_next);
                    continue;
                }
                const Q8xMat mlu{lu->ptr, d_xq_, p_routed_out, H};
                q8_run(&mlu, 1, g_.n_latent, T);
            } else {
                matmul_q8(ld, p_x_norm, p_x_lat, H, g_.n_latent, T);
                matmul_q8(sg, p_x_norm, p_ff_g, H, g_.n_ff_exp, T);
                matmul_q8(su, p_x_norm, p_ff_u, H, g_.n_ff_exp, T);
                situ_glu_f32(p_ff_g, p_ff_u, T, g_.n_ff_exp, g_.gate_softcap, g_.up_softcap, p_ff_h, stream_);
                matmul_q8(sd, p_ff_h, p_sub_out, g_.n_ff_exp, H, T);
                if (!run_moe_experts_decode(moe_l, T, p_x_lat, p_exp_ids, err)) return false;
                weighted_sum_f32(d_exp_out_, p_exp_w, T, g_.n_used, g_.n_latent, p_lat_sum, stream_);
                kernels::rms_norm_rows(p_lat_sum, (const float*) ln->ptr, T, g_.n_latent, g_.rms_eps, p_lat_norm, stream_);
                matmul_q8(lu, p_lat_norm, p_routed_out, g_.n_latent, H, T);
                add_f32(p_sub_out, p_routed_out, (int64_t) T * H, stream_);
            }
        }

        // the decode layer's routed output joins the shared expert's in the update (add_f32's sum)
        mhc_post(p_sub_out, res, p_mhc_coef, kHcCoef, T, H, res_next, stream_,
                 moe_layer ? p_routed_out : nullptr);
        std::swap(res, res_next);

        // DSpark feature tap: stream-averaged mHC OUTPUT of each target layer [40, 41, 42] (all on the head card)
        if (drafter_ && card_ == m_.head_card()) {
            const int slot = drafter_->feature_slot(l);
            if (slot >= 0) {
                const int tap = std::min(T, kDsparkWindow);
                const int t0 = T - tap;
                mhc_stream_mean(res + (size_t) t0 * kHcMult * H, tap, H, d_feat_ + (size_t) slot * H,
                                drafter_->feature_floats(), stream_);
            }
        }
        if (moe_layer && !moe1.stop(err)) return false;   // the layer's second graph goes out here
    }
    if (dense_open && !dense_part.stop(err)) return false;   // the dense prefix's graph, last of the layers here

    // The output head: the last layer leaves its rows in res_a, so the head is the same launches every window of
    // these rows and runs as a graph of its own on the card that samples.
    if (want_logits) {
        head_part.start(*this, (graphs_ && T <= kMaxDecodeWindow) ? &gx_head_[(size_t) T - 1] : nullptr, err);
        if (!head_part.ok()) return false;
        if (!head_part.replayed()) {
            const DevTensor *hfn = req_t("hc_head_fn.weight", err),
                            *hsc = req_t("hc_head_scale.weight", err),
                            *hbs = req_t("hc_head_base.weight", err),
                            *onorm = req_t("output_norm.weight", err),
                            *head = req_t("output.weight", err),
                            *mmr = req_t("output_multimax_ranges", err),
                            *mmt = req_t("output_multimax_ts", err);
            if (!hfn || !hsc || !hbs || !onorm || !head || !mmr || !mmt) return false;

            mhc_contract(res, (const float*) hfn->ptr, (const float*) hsc->ptr, (const float*) hbs->ptr, T, H,
                         g_.rms_eps, g_.hc_eps, p_mhc_ws, p_mhc_coef, p_x_in, stream_);
            if (head->type == kTypeQ8_0 && T <= kMaxDecodeWindow) {   // one norm+quantize, then the head reads it (the
                rms_norm_q8(p_x_in, (const float*) onorm->ptr, T, H, g_.rms_eps, nullptr, d_xq_, stream_);
                const Q8xMat m{head->ptr, d_xq_, d_logits_, g_.n_vocab};   // same bits as quantize + matmul_q8's MMVQ
                q8_run(&m, 1, H, T);
            } else {
                kernels::rms_norm_rows(p_x_in, (const float*) onorm->ptr, T, H, g_.rms_eps, p_x_norm, stream_);
                if (head->type == kTypeQ8_0) matmul_q8(head, p_x_norm, d_logits_, H, g_.n_vocab, T);
                else matmul_bf16(head, p_x_norm, d_logits_, H, g_.n_vocab, T);
            }
            multimax_f32(d_logits_, (const float*) mmr->ptr, (const float*) mmt->ptr, T, g_.n_vocab, stream_);
            if (!head_part.stop(err)) return false;
        }
    }
    return true;
}

}  // namespace basalt::models::ernie55
