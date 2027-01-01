// Dual-chunk layer-major prefill on layers 0..skip_layer()-1 for PrefillImpl in prefill.cpp.
#pragma once

bool PrefillImpl::try_enable_dual(uint64_t after_bytes, uint64_t min_free_bytes) {
    if (dual_ready_) return true;
    if (nc_ != 1 || !cd_[0].ffn || !dump_dir_.empty() || skip_layer() <= 0) return false;
    const prefillp::Dims d = m_.prompt_dims();
    const uint64_t need = prefillp::dual_extra_bytes(d, cap_);
    if (need == 0 || (int64_t) cap_ * g_.n_used < prefillp::kAheadPairs || !cd_[0].ffn->can_dual_ahead(cap_)) return false;
    // enable_dual() calls ahead_buffers(), allocating the read-ahead pool; reserve room for it plus the caller's margin.
    const uint64_t reserve = std::max<uint64_t>(after_bytes, prefillp::ahead_bytes(d) + min_free_bytes);
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(dev_[0], free_b, total_b, why)) return false;
    if (free_b < need + reserve) return false;
    core::OnDevice here(dev_[0]);
    Card& cd = cd_[0];
    // ahead_pool_ (budgeted by `reserve` and shared with single-chunk read-ahead) is left for PrefillFfn to reuse/free;
    // make_prefill_fit re-checks free VRAM and rebuilds a clean single-chunk Prefill if it falls short of `after`.
    auto rollback_dual = [&]() {
        cd.release_dual();
        op_[0]->disable_batch_dual();
        cd.ffn->disable_dual();
        cudaGetLastError();
    };
    std::string derr;
    if (!cd.ffn->enable_dual(derr) || !op_[0]->enable_batch_dual(derr)) {
        rollback_dual();
        return false;
    }
    const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
    auto dbuf = [&](auto*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        cd.dual_allocs.push_back(v);
        p = (std::remove_reference_t<decltype(p)>) v;
        return true;
    };
    const bool ok = dbuf(cd.x1, C * 4 * n) && dbuf(cd.sh1, C * n) && dbuf(cd.coef_a1, C * kHcCoef) &&
                    dbuf(cd.coef_f1[0], C * kHcCoef) && dbuf(cd.coef_f1[1], C * kHcCoef) &&
                    dbuf(cd.rw1, C * 8) && dbuf(cd.ids1, C * 8);
    if (!ok) {
        rollback_dual();
        return false;
    }
    // Re-verify remaining headroom above the requested floor/margin (ahead_pool_ is already allocated inside enable_dual).
    if (!core::device_memory(dev_[0], free_b, total_b, why) || free_b < min_free_bytes) {
        rollback_dual();
        return false;
    }
    dual_ready_ = true;
    basalt::log::info("basalt deepseek41", "dual-chunk layer-major prefill enabled (cap %d, +%.2f GiB VRAM, %.2f GiB free)",
                      cap_, (double) need / (double) (1ull << 30), (double) free_b / (double) (1ull << 30));
    return true;
}

void PrefillImpl::init_reads(EngramReads& r, const EngramReads& other, int T, int64_t pos0, uint64_t hash) {
    const EngramInfo& en = m_.pack().engram;
    finish_reads(r);
    r.pos0 = pos0;
    r.T = T;
    r.hash = hash;
    r.set = other.set == 0 ? 1 : 0;
    r.tickets.assign(en.layers.size(), {});
    r.open.assign(en.layers.size(), 0);
}

void PrefillImpl::issue_layer_read(EngramReads& r, size_t k, const int32_t* tokens, int T, int64_t pos0,
                                   const std::vector<int32_t>& hist) {
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    int32_t prev[8] = {0};
    const int np = en.hash.n_gram - 1;
    for (int j = 0; j < np; ++j) {
        const int64_t q = pos0 - np + j;
        prev[j] = q >= 0 ? hist[(size_t) q] : 0;
    }
    std::vector<int32_t> ids((size_t) T * n_cols);
    engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
    std::vector<uint32_t> rows(ids.begin(), ids.end());
    r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
    r.open[k] = 1;
}

bool PrefillImpl::chunk_pair(const int32_t* tok0, int T0, int64_t pos0, const int32_t* tok1, int T1, int64_t pos1,
                             int off0, std::vector<int32_t>& hist, const int32_t* next, int next_T,
                             const std::function<void(int)>& live) {
    const size_t n = (size_t) g_.n_embd;
    const int yl = skip_layer();
    const int cut1 = yl > 0 && cut_ > pos1 ? (int) std::min<int64_t>(cut_ - pos1, T1) : 0;
    const int n_run_1 = cut1 == T1 ? yl + 1 : g_.n_layers;
    const int n_ffn_1 = cut1 == T1 ? yl : g_.n_layers - 1;
    std::string err;

    const size_t hist_before = hist.size();
    struct HistRollback {
        std::vector<int32_t>& h;
        size_t before;
        bool commit = false;
        ~HistRollback() { if (!commit) h.resize(before); }
    } rollback{hist, hist_before, false};

    struct SlotReset {
        LayerOps* op;
        ~SlotReset() { if (op) op->set_batch_slot(0); }
    } slot_reset{op_[0]};

    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run_1, false);
    EngramReads cur0, cur1;
    struct Close {
        PrefillImpl* s;
        EngramReads *r0, *r1;
        ~Close() { s->finish_reads(*r0); s->finish_reads(*r1); }
    } close_reads{this, &cur0, &cur1};

    auto upload_embed = [&](const int32_t* toks, int T, float* dst_x) -> bool {
        core::OnDevice here(dev_[0]);
        const int rows = prefillp::kEmbedRows;
        float* const emb = host_->embed.data();
        for (int t0 = 0; t0 < T; t0 += rows) {
            const int nt = std::min(rows, T - t0);
            for (int i = 0; i < nt; ++i)
                if (!m_.embedding_row(toks[t0 + i], emb + (size_t) i * n, err)) return fail(err);
            DS_CUDA(cudaMemcpyAsync(cd_[0].cur, emb, (size_t) nt * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
            broadcast_streams(cd_[0].cur, dst_x + (size_t) t0 * kHcMult * n, nt, (int) n, st_[0]);
            DS_CUDA(cudaStreamSynchronize(st_[0]));
        }
        return true;
    };

    // Start chunk 0's first Engram read before uploading chunk 0 embeddings, then chunk 1's before chunk 1 embeddings.
    if (!en.layers.empty()) {
        const uint64_t h0 = prefill_detail::engram_window_hash(en.hash.n_gram, tok0, T0, pos0, hist);
        if (ahead_.pos0 == pos0 && ahead_.T == T0 && ahead_.hash == h0) {
            cur0 = std::move(ahead_);
            ahead_ = EngramReads{};
        } else {
            finish_reads(ahead_);
            ahead_ = EngramReads{};
            init_reads(cur0, ahead_, T0, pos0, h0);
            if (!eng_order.empty()) issue_layer_read(cur0, eng_order[0], tok0, T0, pos0, hist);
        }
    }
    if (!upload_embed(tok0, T0, cd_[0].x)) return false;
    hist.insert(hist.end(), tok0, tok0 + T0);

    if (!en.layers.empty()) {
        const uint64_t h1 = prefill_detail::engram_window_hash(en.hash.n_gram, tok1, T1, pos1, hist);
        init_reads(cur1, cur0, T1, pos1, h1);
        if (!eng_order.empty()) issue_layer_read(cur1, eng_order[0], tok1, T1, pos1, hist);
    }
    if (!upload_embed(tok1, T1, cd_[0].x1)) return false;
    hist.insert(hist.end(), tok1, tok1 + T1);

    {
        std::vector<int> layer_tokens((size_t) n_ffn_1);
        for (int il = 0; il < n_ffn_1; ++il) layer_tokens[(size_t) il] = il < yl ? T0 : (T1 - cut1);
        cd_[0].ffn->chunk_layers(layer_tokens);
    }

    Card& cd = cd_[0];
    cudaStream_t st = st_[0];
    core::OnDevice here(dev_[0]);
    EngramTiming timing;
    HcArgs hca;
    hca.n_embd = (int) n;
    hca.rms_eps = 1e-20f;
    hca.hc_eps = g_.hc_eps;
    hca.sinkhorn_iters = g_.sinkhorn_iters;
    RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = (int) n;
    ra.k = g_.n_used;
    ra.weight_scale = g_.weight_scale;

    auto apply_engram_slot = [&](int il, size_t k, int T, float* dst_x, EngramReads& cur, const int32_t* toks,
                                 int64_t pos) -> bool {
        if (!cur.open[k]) issue_layer_read(cur, k, toks, T, pos, hist);
        if (!stage_engram(k, 0, T, en, n_cols, cur, timing)) return false;
        DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));
        const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
        const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
        if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
        const int in = n_cols * 256;
        const int stripe = prefillp::engram_stripe(cap_);
        for (int t = 0; t < T; t += stripe) {
            const int count = std::min(stripe, T - t);
            float* input = cd.rows_all + (size_t) t * in;
            if (!cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, input, count, cd.kv_dev, st)) {
                for (int t0 = 0; t0 < count; t0 += 8) {
                    const int nc = std::min(8, count - t0);
                    dense_f32(*kvw, input + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                              (int) (5 * n), nc, st);
                }
            }
            op_[0]->adapt_chunk(il, At::Engram, input, cd.kv_dev, count, st);
            EngramArgs ea;
            ea.n_embd = (int) n;
            engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, count, ea, dst_x + (size_t) t * 4 * n, st);
        }
        DS_CUDA(cudaEventRecord(cd.stage_free, st));
        return true;
    };

    const int last_eng_layer = eng_order.empty() ? -1 : en.layers[eng_order.back()];
    bool ahead_issued = en.layers.empty() || !next || next_T <= 0;

    cudaEventRecord(ev_.back(), st);
    ticks_.resize((size_t) n_run_1);
    float *pre_prev0 = nullptr, *pre_prev1 = nullptr;

    // Layers 0..yl-1: run both chunks layer-major so routed MoE uploads each expert once for T0 + T1 tokens.
    for (int il = 0; il < yl; ++il) {
        core::progress_at("deepseek41 prefill: submitting dual layer", il, pos0);
        if (!ahead_issued && last_eng_layer >= 0 && il == last_eng_layer + 1) {
            DS_CUDA(cudaEventSynchronize(cd.stage_ready));
            issue_reads(ahead_, cur1, next, next_T, pos1 + T1, hist);
            ahead_issued = true;
        }
        for (size_t ord_i = 0; ord_i < eng_order.size(); ++ord_i) {
            const size_t k = eng_order[ord_i];
            if (en.layers[k] != il) continue;
            if (!apply_engram_slot(il, k, T0, cd.x, cur0, tok0, pos0)) return false;
            if (ord_i + 1 < eng_order.size() && !cur0.open[eng_order[ord_i + 1]])
                issue_layer_read(cur0, eng_order[ord_i + 1], tok0, T0, pos0, hist);
            if (!apply_engram_slot(il, k, T1, cd.x1, cur1, tok1, pos1)) return false;
            if (ord_i + 1 < eng_order.size() && !cur1.open[eng_order[ord_i + 1]])
                issue_layer_read(cur1, eng_order[ord_i + 1], tok1, T1, pos1, hist);
        }

        const float* bias = wf(il, "exp_probs_b.bias");
        float* const coef_f0 = cd.coef_f[il & 1];
        float* const coef_f1 = cd.coef_f1[il & 1];

        // Attention (chunk 0 then chunk 1 in causal order) + FFN pre-steps (shared + router + input quantization).
        cudaEventRecord(ev_[(size_t) il * 3], st);
        // Chunk 0 Attention
        op_[0]->set_batch_slot(0);
        hc_mixes_prompt(cd.x, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                        wf(il, "hc_attn_base.weight"), T0, hca, cd.hc_ws, cd.coef_a, st);
        if (pre_prev0) {
            hc_pre_rms_norm(cd.x, pre_prev0, kHcCoef, wf(il, "attn_norm.weight"), T0, (int) n, g_.rms_eps, nullptr,
                            cd.normed, st);
        } else {
            hc_pre_first(cd, T0, n, st, cd.x);
            rms_norm(cd.cur, wf(il, "attn_norm.weight"), T0, (int) n, g_.rms_eps, cd.normed, st);
        }
        if (!op_[0]->attention_batch(il, pos0, T0, tok0, cd.normed, cd.attn, (int) n, st, err)) return fail(err);
        hc_post(cd.attn, cd.x, cd.coef_a, kHcCoef, T0, (int) n, cd.x, st);

        // Chunk 0 FFN pre (shared -> cd.sh1, router -> cd.ids/rw, quantize -> xq_tok_[0])
        hc_mixes_prompt(cd.x, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"),
                        T0, hca, cd.hc_ws, coef_f0, st);
        hc_pre_rms_norm(cd.x, cd.coef_a, kHcCoef, wf(il, "ffn_norm.weight"), T0, (int) n, g_.rms_eps, nullptr,
                        cd.normed, st);
        route_tokens(m_, il, cd.normed, bias, T0, ra, cd.rlogits, cd.ids, cd.rw, st, T0 >= 256 && n % 32 == 0);
        if (!cd.ffn->prepare_routed_slot(il, T0, cd.ids, 0, st, err)) return fail(err);
        if (!cd.ffn->shared(il, T0, cd.normed, cd.sh1, st, err)) return fail(err);
        if (!cd.ffn->quantize_routed_input(il, T0, cd.normed, 0, st, err)) return fail(err);

        // Chunk 1 Attention (reads chunk 0's newly written window/compressed KV rows in causal order)
        if (layer_tap) layer_tap(il, cd.x1, T1, st);
        op_[0]->set_batch_slot(1);
        hc_mixes_prompt(cd.x1, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                        wf(il, "hc_attn_base.weight"), T1, hca, cd.hc_ws, cd.coef_a1, st);
        if (pre_prev1) {
            hc_pre_rms_norm(cd.x1, pre_prev1, kHcCoef, wf(il, "attn_norm.weight"), T1, (int) n, g_.rms_eps, nullptr,
                            cd.normed, st);
        } else {
            hc_pre_first(cd, T1, n, st, cd.x1);
            rms_norm(cd.cur, wf(il, "attn_norm.weight"), T1, (int) n, g_.rms_eps, cd.normed, st);
        }
        if (!op_[0]->attention_batch(il, pos1, T1, tok1, cd.normed, cd.attn, (int) n, st, err)) return fail(err);
        cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
        hc_post(cd.attn, cd.x1, cd.coef_a1, kHcCoef, T1, (int) n, cd.x1, st);

        // Chunk 1 FFN pre (shared -> cd.sh, router -> cd.ids1/rw1, quantize -> xq_tok_[1])
        hc_mixes_prompt(cd.x1, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"),
                        T1, hca, cd.hc_ws, coef_f1, st);
        hc_pre_rms_norm(cd.x1, cd.coef_a1, kHcCoef, wf(il, "ffn_norm.weight"), T1, (int) n, g_.rms_eps, nullptr,
                        cd.normed, st);
        route_tokens(m_, il, cd.normed, bias, T1, ra, cd.rlogits, cd.ids1, cd.rw1, st, T1 >= 256 && n % 32 == 0);
        if (!cd.ffn->prepare_routed_slot(il, T1, cd.ids1, 1, st, err)) return fail(err);
        if (!cd.ffn->shared(il, T1, cd.normed, cd.sh, st, err)) return fail(err);
        if (!cd.ffn->quantize_routed_input(il, T1, cd.normed, 1, st, err)) return fail(err);

        // Shared routed MoE FFN pass for both chunks (1 H2D upload per layer)
        if (!cd.ffn->routed_dual(il, T0, T1, st, err)) return fail(err);
        cd.ffn->finish_dual_slot(0, T0, cd.rw, cd.moe, st);
        add(cd.moe, cd.sh1, cd.sum, (int) (T0 * n), st);
        hc_post(cd.sum, cd.x, coef_f0, kHcCoef, T0, (int) n, cd.x, st);
        op_[0]->adapt_chunk(il, At::Stream, cd.x, cd.x, T0, st);

        cd.ffn->finish_dual_slot(1, T1, cd.rw1, cd.moe, st);
        add(cd.moe, cd.sh, cd.sum, (int) (T1 * n), st);
        hc_post(cd.sum, cd.x1, coef_f1, kHcCoef, T1, (int) n, cd.x1, st);
        op_[0]->adapt_chunk(il, At::Stream, cd.x1, cd.x1, T1, st);

        pre_prev0 = coef_f0;
        pre_prev1 = coef_f1;
        cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
        if (live) {
            ticks_[(size_t) il] = {&live, off0 + (int) ((int64_t) (T0 + T1) * (il + 1) / n_run_1)};
            DS_CUDA(cudaLaunchHostFunc(st, &prefill_detail::tick, &ticks_[(size_t) il]));
        }
    }

    if (!ahead_issued) {
        if (!eng_order.empty()) DS_CUDA(cudaEventSynchronize(cd.stage_ready));
        issue_reads(ahead_, cur1, next, next_T, pos1 + T1, hist);
        ahead_issued = true;
    }

    // Drafter feature equivalence without chunk 0's taps: draft_begin attends at most kDsparkWindow positions before
    // the read's end, and pair_ok guarantees T1 >= kDsparkWindow, so every position that draft can read ([end-W, end))
    // lies wholly inside chunk 1 (pos1 <= end - T1 <= end - W). Below, layer_tap visits every layer 0..n_run_1-1 in order
    // for chunk 1 with the same (r0, Ta) and after_staging point as single-chunk chunk(), and chunk_done(T1, pos1)
    // flushes exactly the rows single-chunk chunk() flushes at chunk 1's end. Chunk 0's intermediate flush would write
    // positions <= pos1 - 1, none of which draft_begin reads past the contiguous run ending at end.
    // Finish chunk 0's compressor first in causal order.
    op_[0]->set_batch_slot(0);
    hc_pre_rms_norm(cd.x, pre_prev0, kHcCoef, wf(yl, "attn_norm.weight"), T0, (int) n, g_.rms_eps, nullptr, cd.normed, st);
    if (!op_[0]->compress_batch(yl, pos0, T0, cd.normed, st, err)) return fail(err);

    // Layers yl..n_run_1-1 for chunk 1 (either compress_only at yl, or full tail layers 20..39 for tokens [cut1, T1)).
    op_[0]->set_batch_slot(1);
    float* pre_prev = pre_prev1;
    for (int il = yl; il < n_run_1; ++il) {
        core::progress_at("deepseek41 prefill: submitting tail layer", il, pos1);
        const int r0 = il > yl ? cut1 : 0;
        const int r1 = cut1;
        const int Ta = T1 - r0, Tf = T1 - r1;
        if (il < n_ffn_1 && !cd.ffn->prime_files(il, Tf, err)) return fail(err);
        if (layer_tap) layer_tap(il, cd.x1 + (size_t) r0 * 4 * n, Ta, st);
        hc_mixes_prompt(cd.x1 + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                        wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a1 + (size_t) r0 * kHcCoef, st);
        hc_pre_rms_norm(cd.x1 + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef,
                        wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps, nullptr, cd.normed + (size_t) r0 * n, st);
        cudaEventRecord(ev_[(size_t) il * 3], st);
        if (il == yl && cut1 > 0 && !op_[0]->compress_batch(il, pos1, cut1, cd.normed, st, err)) return fail(err);
        if (Tf > 0 && !op_[0]->attention_batch(il, pos1 + r1, Tf, tok1 + r1, cd.normed + (size_t) r1 * n,
                                               cd.attn + (size_t) r1 * n, (int) n, st, err))
            return fail(err);
        cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
        if (Tf > 0 && il < n_ffn_1) {
            hc_post(cd.attn + (size_t) r1 * n, cd.x1 + (size_t) r1 * 4 * n, cd.coef_a1 + (size_t) r1 * kHcCoef,
                    kHcCoef, Tf, (int) n, cd.x1 + (size_t) r1 * 4 * n, st);
            float* coef_f = cd.coef_f1[il & 1];
            hc_mixes_prompt(cd.x1 + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                            wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
            hc_pre_rms_norm(cd.x1 + (size_t) r1 * 4 * n, cd.coef_a1 + (size_t) r1 * kHcCoef, kHcCoef,
                            wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps, nullptr, cd.normed + (size_t) r1 * n, st);
            const float* bias = wf(il, "exp_probs_b.bias");
            const float* nx = cd.normed + (size_t) r1 * n;
            route_tokens(m_, il, nx, bias, Tf, ra, cd.rlogits, cd.ids, cd.rw, st, Tf >= 256 && n % 32 == 0);
            if (!cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx, err)) return fail(err);
            if (!cd.ffn->shared(il, Tf, nx, cd.sh, st, err)) return fail(err);
            if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err)) return fail(err);
            add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
            hc_post(cd.sum, cd.x1 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n,
                    cd.x1 + (size_t) r1 * 4 * n, st);
            op_[0]->adapt_chunk(il, At::Stream, cd.x1 + (size_t) r1 * 4 * n, cd.x1 + (size_t) r1 * 4 * n, Tf, st);
            pre_prev = coef_f;
        }
        cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
        if (live && il + 1 < n_run_1) {
            ticks_[(size_t) il] = {&live, off0 + (int) ((int64_t) (T0 + T1) * (il + 1) / n_run_1)};
            DS_CUDA(cudaLaunchHostFunc(st, &prefill_detail::tick, &ticks_[(size_t) il]));
        }
    }

    core::progress_at("deepseek41 prefill: waiting for CUDA device", dev_[0], pos0);
    DS_CUDA(cudaStreamSynchronize(st));
    if (chunk_done && !chunk_done(T1, pos1, err)) return fail(err);
    {
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) { (void) cudaGetLastError(); return 0.f; }
            return ms;
        };
        float attn_ms = 0, ffn_ms = 0;
        for (int il = 0; il < n_run_1; ++il) {
            attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
            ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
        }
        const float all_ms = elapsed_ms(ev_.back(), ev_[(size_t) (n_run_1 - 1) * 3 + 2]);
        basalt::log::info("basalt deepseek41", "prefill dual-chunk of %d+%d tokens (%d to layer %d): "
                          "attn+pre %.0f ms, ffn %.0f ms, engram %.0f ms (io %.0f, dequant %.0f, host %.0f), total %.0f ms\n",
                          T0, T1, T0 + cut1, yl, attn_ms, ffn_ms, timing.io + timing.dequant + timing.host,
                          timing.io, timing.dequant, timing.host, all_ms);
    }
    rollback.commit = true;
    return true;
}
