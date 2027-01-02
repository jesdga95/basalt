// src/models/deepseek41/ops_kernels_attn.cpp - KernelOps attention: compressor arguments, attention rows and the tier check.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/kernels/pdl.hpp"

namespace basalt::models::deepseek41 {

CompressArgs KernelOps::compress_args(int il) {
    const int ratio = g_.compress_ratio[(size_t) il];
    auto T = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wc = T("attn_compressor_kv.weight"), *cn = T("attn_compressor_norm.weight");
    const DevTensor *wg = ratio == 2 ? T("attn_compressor_gate.weight") : nullptr;
    const DevTensor *ik = T("indexer.attn_k.weight"), *ikn = T("indexer.k_norm.weight");
    CompressArgs ca;
    ca.ratio = ratio;
    ca.format = fmt_;
    ca.rms_eps = g_.rms_eps;
    ca.n_embd = kAttnEmbd;
    ca.w_kv = wc ? (const uint16_t*) wc->ptr : nullptr;
    ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
    ca.norm_w = cn ? (const float*) cn->ptr : nullptr;
    ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
    ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
    ca.rope_freq = freq_[1];
    ca.state_kv = st_kv_[il];
    ca.state_score = st_sc_[il];
    ca.comp_kv = comp_kv_[il];
    ca.comp_ik = comp_ik_[il];
    return ca;
}

// Attention of T staged tokens (T == 1: the single-token decode; T > 1 or a window: the verify pass): one segment.
bool KernelOps::attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    KernelOps* self = this;
    const int row0 = 0;
    return attn_rows(il, 1, &self, &row0, &T, T, dpos_ + il * kPosStride, x, out, stream, err);
}

bool KernelOps::attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                    const float* x, float* out, void* stream, std::string& err) {
    KernelOps* ops[kMaxRows];
    if (n_segs < 1 || n_segs > kMaxRows || rows < 1 || rows > m_.batch_rows()) {
        err = "deepseek41: a batch window of " + std::to_string(rows) + " rows";
        return false;
    }
    int covered = 0;
    for (int i = 0; i < n_segs; ++i) {
        ops[i] = static_cast<KernelOps*>(segs[i]);
        if (n[i] < 1 || row0[i] != covered || covered + n[i] > rows) {
            err = "deepseek41: window attention segment row range out of bounds";
            return false;
        }
        if (n[i] > ops[i]->staged_T_ || n[i] > kMaxT) {
            err = "deepseek41: window attention called for a window that was not staged";
            return false;
        }
        covered += n[i];
    }
    if (covered != rows) {
        err = "deepseek41: window attention segments do not cover every row";
        return false;
    }
    return attn_rows(il, n_segs, ops, row0, n, rows, pos, x, out, stream, err);
}

const int32_t* KernelOps::window_positions(const int32_t* pos, int rows, void* stream) {
    put_words(pos, sc_->wpos, rows, stream);
    return sc_->wpos;
}

// Attention of a window's rows on the card's scratch: the projections over every row (each row's bits its own:
// native_mmvq's columns), each segment's ring, compressor, indexer and sparse attention through its session's
// state, as its own window of that many rows. `qpos`: the rows' positions on the device.
bool KernelOps::attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
               const float* x, float* out, void* stream, std::string& err) {
    const int ratio = g_.compress_ratio[(size_t) il];
    const int kind = ratio ? 1 : 0;
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                    *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa = W("attn_output_a.weight"),
                    *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
    if (!wkv || !kvn || !qa || !qan || !qb || !ob || !sk) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
        return false;
    }
    // the output's low-rank matrix: the eight dense EXL3 slices of the repack, or the legacy single matrix (non-dense only)
    const DevTensor* oa_slice[kAttnGroups];
    int n_slices = 0;
    for (int g = 0; g < kAttnGroups; ++g) {
        oa_slice[g] = m_.attn_out_a_slice(il, g);
        if (oa_slice[g]) ++n_slices;
    }
    if (n_slices != 0 && n_slices != kAttnGroups) {
        err = "deepseek41: layer " + std::to_string(il) + " has " + std::to_string(n_slices) + " of " +
              std::to_string(kAttnGroups) + " attn_output_a slices";
        return false;
    }
    const bool sliced = n_slices == kAttnGroups;
    if (!sliced && !oa) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks attention output weights";
        return false;
    }
    const bool wkv_dense = is_dense_exl3(wkv), qa_dense = is_dense_exl3(qa), qb_dense = is_dense_exl3(qb);
    const bool ob_dense = is_dense_exl3(ob);
    const bool a_dense = sliced ? is_dense_exl3(oa_slice[0]) : is_dense_exl3(oa);
    if (sliced && !a_dense) {
        err = "deepseek41: layer " + std::to_string(il) + " has sliced attn_output_a of a type no decode kernel reads";
        return false;
    }
    if (!sliced && a_dense) {
        // a single dense EXL3 attn_output_a.weight is the old grouped block-diagonal blob [8192 rows][4096]: decode
        // cannot multiply it as one [K, 8192] matrix; the dense pack carries the eight slices
        err = "deepseek41: decode cannot use the single dense EXL3 blk." + std::to_string(il) +
              ".attn_output_a.weight: the dense EXL3 pack carries the eight dense EXL3 attn_output_a.slice.<g>.weight "
              "tensors (a single block-diagonal blob cannot be multiplied as one [K, 8192] matrix)";
        return false;
    }
    if (sliced) {
        const int k2_a = kernels::dense_exl3_k2(oa_slice[0]->type);
        for (int g = 1; g < kAttnGroups; ++g) {
            if (kernels::dense_exl3_k2(oa_slice[g]->type) != k2_a) {
                err = "deepseek41: layer " + std::to_string(il) + " mixes dense EXL3 types across attn_output_a slices";
                return false;
            }
        }
    }
    if (ob_dense != a_dense) {
        err = "deepseek41: layer " + std::to_string(il) + " mixes dense EXL3 " +
              (ob_dense ? std::string("attn_output_b with a non-dense attn_output_a")
                        : std::string("attn_output_a with a non-dense attn_output_b"));
        return false;
    }
    const bool dense_out = ob_dense && a_dense;
    if ((wkv_dense || qa_dense || qb_dense || dense_out) && R > kAttnMaxRows) {
        err = "deepseek41: dense EXL3 attention of " + std::to_string(R) + " rows exceeds kAttnMaxRows";
        return false;
    }
    cudaStream_t ms = (cudaStream_t) stream;
    const auto failed = [&](const char* what) {
        err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    const auto dpos = [&](int i) { return seg[i]->dpos_ + il * kPosStride; };   // pos, window start, rows, visible rows

    // window latents, beside the query path: one product over every row, each segment's rows into its ring
    kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
    if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
    const int ks = ratio ? kv_source(il) : -1;
    const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
    IndexerArgs ia;
    const auto index_seg = [&](int i) {   // the indexer's head weights then its selection share one workspace
        ia.comp_ik = seg[i]->comp_ik_[ks];
        ia.cand_ids = cand_ + (size_t) row0[i] * kMaxCandBlocks;
        ia.cand_n = cand_n_ + row0[i];
        ia.out_ids = ids_ + (size_t) row0[i] * kTopK;
        ia.out_n = idn_ + row0[i];
        indexer_weights(ia, x + (size_t) row0[i] * kAttnEmbd, nr[i], iws_, br_[1]);
    };
    {
        const kernels::PdlScope pdl_off(false);
        if (wkv_dense) {
            // br_[0] must not share CardScratch::exl3 with the main stream's qa/qb products (no event between here and :250)
            kernels::dense_mul1_gemm(wkv->ptr, x, kvraw_, kAttnEmbd, kLatent, R, kernels::dense_exl3_k2(wkv->type), exl3_br_,
                                     exl3_br_bytes_, br_[0]);
        } else {
            kernels::native_mmvq(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        }
        adapt(il, {{At::Kv, kvraw_}}, x, R, 1, br_[0]);
        if (n_segs == 1) {
            kv_window(kvraw_, (const float*) kvn->ptr, dpos(0), nr[0], g_.rms_eps, freq_[kind], nullptr,
                      seg[0]->ring_[il], fmt_, br_[0]);
        } else {
            KvWindowBatch kb;
            for (int i = 0; i < n_segs; ++i) {
                kb.ring[i] = seg[i]->ring_[il];
                for (int t = 0; t < nr[i]; ++t) kb.row_seg[row0[i] + t] = (uint8_t) i;
            }
            kv_window_batch(kvraw_, (const float*) kvn->ptr, qpos, R, g_.rms_eps, freq_[kind], kb, fmt_, br_[0]);
        }

        // the compressor and the indexer's head weights read only x: beside the query path as well
        if (compressing || indexing) {
            if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        }
        if (compressing) {
            if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
                (ratio == 2 && !W("attn_compressor_gate.weight"))) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            for (int i = 0; i < n_segs; ++i) {
                const CompressArgs ca = seg[i]->compress_args(il);
                const float* xs = x + (size_t) row0[i] * kAttnEmbd;
                if (nr[i] > 1) compress_window(ca, xs, dpos(i), nr[i], seg[i]->cws_l_[il], br_[1]);
                else compress(ca, xs, dpos(i), 1, cws_, br_[1]);
            }
        }
        if (indexing) {
            const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
            if (!iqb || !ipj) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                return false;
            }
            ia.mode = index_mode(il);
            ia.ratio = ratio;
            ia.format = fmt_;
            ia.n_embd = kAttnEmbd;
            ia.n_comp = ctx_ / ratio + 1;   // the buffers' row capacity; only the visible rows are scored
            ia.w_q = (const uint16_t*) iqb->ptr;
            ia.w_proj = (const uint16_t*) ipj->ptr;
            ia.rope_freq = freq_[1];
            index_seg(0);
        }
    }

    // query path; its latent is also the indexer's input
    QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
    if (qa_dense) {   // dense EXL3: the product from float x, then the adapt and latent norm of the touched path
        kernels::dense_mul1_gemm(qa->ptr, x, qr_, kAttnEmbd, kAttnQRank, R, kernels::dense_exl3_k2(qa->type), exl3_,
                                 exl3_bytes_, stream);
        if (touched(il, At::Qa)) adapt(il, {{At::Qa, qr_}}, x, R, 0, stream);
        q_latent_norm(qw, R, qr_, xq2_, stream);
    } else if (touched(il, At::Qa)) {   // the step comes before the latent's norm
        kernels::native_mmvq(qa->type, qa->ptr, xq_, qr_, kAttnEmbd, kAttnQRank, R, stream);
        adapt(il, {{At::Qa, qr_}}, x, R, 0, stream);
        q_latent_norm(qw, R, qr_, xq2_, stream);
    } else {
        q_latent(xq_, qw, R, qr_, xq2_, stream);
    }
    if (indexing) {
        const kernels::PdlScope pdl_off(false);
        // the selection waits for the latent, the head weights and the layer's index keys; each later segment's
        // head weights follow the last selection on the same branch (one workspace)
        if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
        for (int i = 0; i < n_segs; ++i) {
            if (i > 0) index_seg(i);
            indexer_rank(ia, qr_ + (size_t) row0[i] * kAttnQRank, dpos(i), nr[i], iws_, br_[1]);
        }
    }
    if (qb_dense) {   // dense EXL3: the product from float qr, then the adapt and rotation of the touched path
        kernels::dense_mul1_gemm(qb->ptr, qr_, q_, kAttnQRank, kAttnHeads * kAttnHeadDim, R,
                                 kernels::dense_exl3_k2(qb->type), exl3_, exl3_bytes_, stream);
        if (touched(il, At::Qb)) adapt(il, {{At::Qb, q_}}, qr_, R, 0, stream);
        rope_rows(q_, R * kAttnHeads, kAttnHeadDim, kAttnHeads, qpos, rope_[kind], false, stream);
    } else if (touched(il, At::Qb)) {   // and before the heads' rotation
        kernels::native_mmvq(qb->type, qb->ptr, xq2_, q_, kAttnQRank, kAttnHeads * kAttnHeadDim, R, stream);
        adapt(il, {{At::Qb, q_}}, qr_, R, 0, stream);
        rope_rows(q_, R * kAttnHeads, kAttnHeadDim, kAttnHeads, qpos, rope_[kind], false, stream);
    } else {
        q_heads(qw, R, qpos, rope_[kind], xq2_, q_, stream);
    }
    if (!after(br_[0], ms, br_ev_[4]) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
        return failed("attention branch");
    const int sel = ratio ? kTopK : 0;
    if (n_segs == 1) {
        const int32_t* dp = dpos(0);
        MqaArgs a;
        a.n_tokens = nr[0];
        a.q = q_;
        a.win = seg[0]->ring_[il];
        a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = dp + kMaxT;
        a.win_n = dp + 2 * kMaxT;
        if (ratio) {
            a.comp = seg[0]->comp_kv_[kv_source(il)];
            a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = ids_;
            a.n_sel = sel;
            a.comp_limit = dp + 3 * kMaxT;
        }
        a.sinks = (const float*) sk->ptr;
        a.pos = dp;
        a.rope = rope_[kind];
        if (dense_out) a.out = attn_;   // dense EXL3 output reads the float attention rows
        else a.xq_out = xq_;
        sparse_mqa(a, mws_, stream);
    } else {
        MqaBatchArgs ba;
        ba.n_rows = R;
        ba.n_segs = n_segs;
        ba.pos_stride = kMaxT;
        ba.win_cap = kWindowSlots;
        ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
        ba.n_sel = sel;
        ba.q = q_;
        ba.sel = ratio ? ids_ : nullptr;
        ba.sinks = (const float*) sk->ptr;
        ba.qpos = qpos;
        ba.rope = rope_[kind];
        if (dense_out) ba.out = attn_;
        else ba.xq_out = xq_;
        const int kv_src = ratio ? kv_source(il) : -1;
        for (int i = 0; i < n_segs; ++i) {
            ba.seg[i].win = seg[i]->ring_[il];
            ba.seg[i].comp = ratio ? seg[i]->comp_kv_[kv_src] : nullptr;
            ba.seg[i].dpos = dpos(i);
            for (int t = 0; t < nr[i]; ++t) {
                ba.row_seg[row0[i] + t] = (uint8_t) i;
                ba.row_local[row0[i] + t] = (uint8_t) t;
            }
        }
        sparse_mqa_batch(ba, kMaxT, mws_, stream);
    }

    if (dense_out) {
        // dense EXL3 output projection: the eight grouped low-rank slices and attn_output_b on the tensor cores
        const int ld_o = kAttnGroups * kAttnOutRank;
        const int k2_a = kernels::dense_exl3_k2(oa_slice[0]->type);
        for (int g = 0; g < kAttnGroups; ++g)
            kernels::dense_mul1_gemm(oa_slice[g]->ptr, attn_ + g * kAttnGroupIn, oa_ + g * kAttnOutRank, kAttnGroupIn,
                                     kAttnOutRank, R, k2_a, exl3_, exl3_bytes_, stream, kAttnHeads * kAttnHeadDim, ld_o);
        kernels::dense_mul1_gemm(ob->ptr, oa_, out, ld_o, kAttnEmbd, R, kernels::dense_exl3_k2(ob->type), exl3_,
                                 exl3_bytes_, stream);
    } else {
        AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
        attn_out_q8(xq_, ow, R, xq_, oa_, out, stream);
    }
    adapt(il, {{At::Out, out}}, oa_, R, 0, stream);
    adapt(il, {{At::OutAfter, out}}, out, R, 0, stream);
    return true;
}

/// Small pinned expert staging buffers for this card, separated so split loads can allocate every card's staging
/// before any card's ExpertTier pins host RAM.
bool KernelOps::ensure_staging(std::string& err) {
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
    if (!sc_->experts) {   // the card's expert staging, once for every session
        CardScratch& c = *sc_;
        const Staging st = staging();
        c.has_exl3 = st.exl3;
        c.has_gguf = st.gguf;
        c.has_v8 = st.v8;
        c.share_g.assign((size_t) g_.n_layers * (kMaxK + 1), nullptr);
        if ((c.has_gguf && !c.alloc(&c.ex_xq, st.xq)) || !c.alloc(&c.ex_scr, st.scr) ||
            !c.alloc((void**) &c.ex_rows, st.rows) || !c.alloc(&c.ex_plan, st.plan) || !c.alloc(&c.ex_plan2, st.plan))
            return oom(err);
        // the hits plan of a token and the CPU's rows are mapped host memory read by kernels (a captured launch reads
        // the plan at replay): no copy-engine job queues behind the promotion copies, and the host sync at the top of
        // each layer orders their reuse; the other plans travel in a kernel's parameters
        if (!c.host((void**) &c.h_plan, sizeof(ExpertPlan), kMapped) || !c.host((void**) &c.h_ids, kLookupK * 4, kMapped) ||
            !c.host((void**) &c.h_join, 64, kMapped) || cudaHostGetDevicePointer((void**) &c.d_join, c.h_join, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&c.d_plan_host, c.h_plan, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &c.d_ids_host, c.h_ids, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        for (int k = 0; k < kLookupK; ++k) c.h_ids[k] = kIdPending;
        *c.h_join = 0;
        const size_t join_off = ((size_t) routed * g_.n_embd * 4 + 255) & ~(size_t) 255;
        c.d_peer_join = (uint32_t*) ((uint8_t*) c.ex_rows + join_off);
        if (cudaMemset(c.d_peer_join, 0, 64) != cudaSuccess) {
            err = "deepseek41: cannot zero peer join word";
            return false;
        }
        c.experts = true;
    }
    ex_xq_ = sc_->ex_xq;
    ex_scr_ = sc_->ex_scr;
    ex_rows_ = sc_->ex_rows;
    ex_plan_ = sc_->ex_plan;
    ex_plan2_ = sc_->ex_plan2;
    h_plan_ = sc_->h_plan;
    d_plan_host_ = sc_->d_plan_host;
    h_ids_ = sc_->h_ids;
    d_ids_host_ = sc_->d_ids_host;
    h_join_ = sc_->h_join;
    d_join_ = sc_->d_join;
    d_peer_join_ = sc_->d_peer_join;
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    if ((!shared.h_x && cudaHostAlloc((void**) &shared.h_x, (size_t) rows * g_.n_embd * 4, kMapped) != cudaSuccess) ||
        (!shared.h_rows && cudaHostAlloc((void**) &shared.h_rows, (size_t) routed * g_.n_embd * 4, kMapped) != cudaSuccess)) {
        (void) cudaGetLastError();
        err = "deepseek41: cannot allocate the pinned expert staging";
        return false;
    }
    h_x_ = shared.h_x;
    h_rows_ = shared.h_rows;
    if (cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "deepseek41: cannot map the expert rows";
        return false;
    }
    return true;
}

/// The expert staging and the card's tier, built on first use.
bool KernelOps::ensure_tier(std::string& err) {
    if (tier_) return true;
    if (!ensure_staging(err)) return false;
    core::OnDevice here(dev_);
    const int rows = m_.batch_rows();
    const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
    DsModel::SharedTier& shared = m_.shared_tier(card_);
    if (shared.tier) {   // another session opened this card's tier: the sessions run one at a time over the same rows
        tier_ = shared.tier;
        return true;
    }
    core::PeerExperts::set_capacity((int64_t) routed);   // a batch window's entries on a second card
    auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card_));
    const core::ExpertTier::Reserve r = tier_reserve();
    // the tier is opened once, in the start's plan, which reads its experts in the start's pass
    core::LoadPlan* reads = m_.planning();
    if (reads == nullptr) {
        err = "deepseek41: the expert tier opens only while the model starts";
        return false;
    }
    if (!t->open(r, h_rows_, *reads, err)) return false;
    for (const auto& peer : t->peers()) {
        if (peer && peer->enable_p2p_output(dev_, ex_rows_, d_peer_join_)) {
            basalt::log::info("basalt deepseek41", "peer GPU %d: direct P2P expert output scatter enabled", peer->device());
        }
    }
    tier_ = t;
    shared.tier = std::move(t);
    return true;
}

// GGUF packs write mapped host rows and Q8_1 activations with a kernel so no copy-engine job queues behind expert
// copies. STQ packs read the device input directly and copy host rows via D2H cudaMemcpyAsync (out_stream_ only runs
// when experts spill to the file tier).
bool KernelOps::stage_rows(int T, const float* x, void* stream, std::string& err) {
    if (ex_xq_ && !sc_->has_exl3) {
        stage_rows_q8_1(x, d_x_host_, ex_xq_, T, g_.n_embd, stream);
        return true;
    }
    staged_x_ = x;
    const size_t bytes = (size_t) T * (size_t) g_.n_embd * sizeof(float);
    if (bytes > 0) {
        const cudaError_t rc = cudaMemcpyAsync(h_x_, x, bytes, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
        if (rc != cudaSuccess) {
            err = std::string("deepseek41: stage expert rows: ") + cudaGetErrorString(rc);
            return false;
        }
    }
    if (ex_xq_) kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
    return true;
}

bool KernelOps::routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                    std::string& err) {
    if (!ensure_tier(err)) return false;
    if (!stage_rows(1, x, stream, err)) return false;
    stage_ids(1, ids, stream);
    return routed_experts_staged(il, x, ids, w, out, stream, err);
}

bool KernelOps::routed_experts_staged(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                           std::string& err) {
    if (ids) staged_ids_ = ids;
    return routed_run(il, w, out, nullptr, stream, err, x);
}

bool KernelOps::routed_and_shared_staged(int il, const float* x, const int32_t* ids, const float* w, float* out, float* shared_out,
                              void* stream, std::string& err) {
    if (ids) staged_ids_ = ids;
    return routed_run(il, w, out, shared_out, stream, err, x);
}

}  // namespace basalt::models::deepseek41
