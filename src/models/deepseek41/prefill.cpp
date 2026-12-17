// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over one chunk of prompt tokens (PrefillImpl, in
// prefill_impl.hpp), and the prefill's construction.
#include "models/deepseek41/prefill_impl.hpp"

namespace basalt::models::deepseek41 {

bool PrefillImpl::chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
           const int32_t* next, int next_T) {
    const size_t n = (size_t) g_.n_embd;
    std::string err;
    const std::vector<int32_t> dead((size_t) (embd ? T : 0), -1);
    const int32_t* tokens = embd ? dead.data() : tokens_in;
    const size_t hist_before = hist.size();
    struct HistRollback {
        std::vector<int32_t>& h;
        size_t before;
        bool commit = false;
        ~HistRollback() {
            if (!commit) h.resize(before);
        }
    } rollback{hist, hist_before, false};

    // embeddings, repeated into the four streams, kEmbedRows tokens at a time (the first layer is card 0's)
    {
        core::OnDevice here(dev_[0]);
        const int rows = prefillp::kEmbedRows;
        float* const emb = host_->embed.data();
        for (int t0 = 0; t0 < T; t0 += rows) {
            const int nt = std::min(rows, T - t0);
            for (int i = 0; i < nt; ++i) {
                const int t = t0 + i;
                float* row = emb + (size_t) i * kHcMult * n;
                if (embd) std::copy(embd + (size_t) t * n, embd + (size_t) (t + 1) * n, row);
                else if (!m_.embedding_row(tokens[t], row, err)) return fail(err);
                for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
            }
            DS_CUDA(cudaMemcpyAsync(cd_[0].x + (size_t) t0 * kHcMult * n, emb,
                                    (size_t) nt * kHcMult * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
            DS_CUDA(cudaStreamSynchronize(st_[0]));
        }
    }
    hist.insert(hist.end(), tokens, tokens + T);

    // Engram rows for every Engram layer: this chunk's were requested a chunk ago, so their SSD reads overlapped it
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    EngramReads cur;
    struct Close {
        PrefillImpl* s;
        EngramReads* r;
        ~Close() { s->finish_reads(*r); }
    } close_reads{this, &cur};
    if (!en.layers.empty() && !embd) {
        const uint64_t cur_hash = engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        if (ahead_.pos0 == pos0 && ahead_.T == T && ahead_.hash == cur_hash) {
            cur = std::move(ahead_);
            ahead_ = EngramReads{};
        } else {
            finish_reads(ahead_);
            ahead_ = EngramReads{};
            issue_reads(cur, ahead_, tokens, T, pos0, hist);
        }
        if (next && next_T > 0) issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
    }

    // rows before `cut` stop at layer yl's compressor; with every row before it the chunk ends there
    const int yl = skip_layer();
    const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
    const int n_run = cut == T ? yl + 1 : g_.n_layers;
    {
        std::vector<int> layer_tokens((size_t) (cut == T ? yl : g_.n_layers));
        for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - (yl > 0 && (int) il >= yl ? cut : 0);
        // the FFNs take their card's layers in its order: card 0's entries are layer 0 up, card 1's the cut up
        const size_t n0 = std::min(layer_tokens.size(), nc_ > 1 ? (size_t) xcut_ : layer_tokens.size());
        if (cd_[0].ffn && n0 > 0)
            cd_[0].ffn->chunk_layers(std::vector<int>(layer_tokens.begin(), layer_tokens.begin() + (ptrdiff_t) n0));
        if (nc_ > 1 && cd_[1].ffn && layer_tokens.size() > (size_t) xcut_)
            cd_[1].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + xcut_, layer_tokens.end()));
    }

    piped_ = false;
    EngramTiming timing;   // the chunk's Engram staging: SSD wait, CPU dequant, and the GPU's wait at its layer
    // The Engram layers this run reaches, in layer order (the meta need not list them so), and the next one staged.
    // Picture rows (`embd != nullptr`) skip Engram completely, so none are staged or timed.
    const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, embd != nullptr);
    std::vector<uint8_t> staged(en.layers.size(), 0);
    const auto next_unstaged = [&]() {
        for (size_t i : eng_order)
            if (!staged[i]) return i;
        return en.layers.size();
    };
    const auto stage_do = [&](size_t k) -> bool {
        return stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing);
    };
    // In a pipelined chunk a layer staged ahead is staged on a thread of its own, so the CPU's expansion of a format
    // the card does not expand never holds back the queueing of the layers before it (the pipelined layers wait on
    // the routing every half layer, so the host runs barely ahead of the card). Joined before the rows are read.
    std::thread stage_th;
    bool stage_th_ok = true;
    struct StageJoin {
        std::thread& t;
        ~StageJoin() {
            if (t.joinable()) t.join();
        }
    } stage_join{stage_th};
    const auto stage_wait = [&]() -> bool {
        if (stage_th.joinable()) stage_th.join();
        return stage_th_ok;
    };
    const auto stage_one = [&](size_t k) -> bool {
        if (!stage_wait() || !stage_do(k)) return false;
        staged[k] = 1;
        return true;
    };
    // rows_all (and the raw staging beside it) holds one layer's rows per card: the next layer is staged ahead only
    // once the staged one has been used, or its copies would land under the layer still reading them.
    bool held[2] = {false, false};
    const auto stage_ahead = [&](int il) -> bool {
        const size_t nk = next_unstaged();
        if (nk >= en.layers.size() || en.layers[nk] == il) return true;
        const int c = m_.card_of(en.layers[nk]);
        if (held[c] || !m_.engram_reader().ready(cur.tickets[nk])) return true;
        if (piped_) {
            if (!stage_wait()) return false;
            staged[nk] = 1;
            held[c] = true;
            stage_th = std::thread([&, nk] { stage_th_ok = stage_do(nk); });
            return true;
        }
        if (!stage_one(nk)) return false;
        held[c] = true;
        return true;
    };
    float* pre_prev = nullptr;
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
    const int K = g_.n_used;

    // GPU-timeline marks around the attention and FFN of every layer, summed into the split line at the end; each
    // event belongs to the card whose layer it brackets, and card 1's span starts at the hand-off
    {
        core::OnDevice here(dev_[0]);
        cudaEventRecord(ev_.back(), st_[0]);
    }

    // a host function queued after each layer reports the layers done when the GPU gets there: no synchronization
    ticks_.resize((size_t) n_run);
    const int il0 = pipe_layers(T, pos0, off, n_run, yl, embd != nullptr, hca, ra, stage_ahead, stage_one, stage_wait,
                                staged, held, pre_prev);
    if (il0 < 0) return false;
    for (int il = il0; il < n_run; ++il) {
        const int card = m_.card_of(il);
        core::OnDevice here(dev_[(size_t) card]);
        Card& cd = cd_[(size_t) card];
        cudaStream_t st = st_[(size_t) card];
        if (nc_ > 1 && il == xcut_ && !hand_off(T, pre_prev)) return false;   // the layers from here run on card 1
        // A later Engram layer's rows are dequantized and copied as soon as their reads have landed, under the
        // layers before it: the CPU never waits on the SSD to start them, and the layer only waits for the rest.
        if (!embd && !stage_ahead(il)) return false;
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il || embd) continue;   // picture rows get no Engram contribution
            if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
            if (!stage_wait()) return false;
            cudaEventRecord(cd.wait_ev[2 * k], st);
            DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));   // the rows are whole before this layer reads them
            cudaEventRecord(cd.wait_ev[2 * k + 1], st);
            const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            const int in = n_cols * 256;
            if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, cd.rows_all, T, cd.kv_dev, st)))
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int nc = std::min(8, T - t0);
                dense_f32(*kvw, cd.rows_all + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                                         (int) (5 * n), nc, st);
            }
            EngramArgs ea;
            ea.n_embd = (int) n;
            engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, T, ea, cd.x, st);
            DS_CUDA(cudaEventRecord(cd.stage_free, st));   // rows_all is free once this layer's use runs
            held[card] = false;
            if (!stage_ahead(il)) return false;
        }

        // past layer yl only the rows from the cut on; at it every row reaches the attention sublayer's input
        const int r0 = yl > 0 && il > yl ? cut : 0;
        const int r1 = yl > 0 && il >= yl ? cut : 0;
        const int Ta = T - r0, Tf = T - r1;
        if (layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
        // attention sublayer
        hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                        wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
        if (pre_prev) {
            hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps,
                            cd.cur + (size_t) r0 * n, cd.normed + (size_t) r0 * n, st);
        } else {
            hc_pre_first(cd, T, n, st);
            rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
        }
        cudaEventRecord(ev_[(size_t) il * 3], st);
        if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return fail(err);
        if (Tf > 0 && !op_[card]->attention_batch(il, pos0 + r1, Tf, tokens + r1, cd.normed + (size_t) r1 * n, cd.attn + (size_t) r1 * n, (int) n, st, err))
            return fail(err);
        cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
        if (Tf > 0) {
            dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
            hc_post(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x2 + (size_t) r1 * 4 * n, st);

            // FFN sublayer
            float* coef_f = cd.coef_f[il & 1];   // consecutive layers alternate the card's two mixes
            hc_mixes_prompt(cd.x2 + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                            wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
            hc_pre_rms_norm(cd.x2 + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps,
                            cd.cur + (size_t) r1 * n, cd.normed + (size_t) r1 * n, st);
            // picture rows select experts with the image bias
            const float* bias = embd ? wf(il, "exp_probs_b_vl.bias") : nullptr;
            if (!bias) bias = wf(il, "exp_probs_b.bias");
            const float* nx = cd.normed + (size_t) r1 * n;
            if (Tf >= 256 && n % 32 == 0) {
                kernels::f32_rows_dot(nx, wf(il, "ffn_gate_inp.weight"), cd.rlogits, Tf, g_.n_expert, (int64_t) n, st);
                router_select(cd.rlogits, bias, Tf, ra, cd.ids, cd.rw, st);
            } else {
                router(nx, wf(il, "ffn_gate_inp.weight"), bias, Tf, ra, cd.rlogits, cd.ids, cd.rw, st);
            }
            if (cd.ffn) {
                cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx);
                if (!cd.ffn->shared(il, Tf, nx, cd.sh, st, err)) return fail(err);
                if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err)) return fail(err);
            } else {
                if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return fail(err);
                if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return fail(err);
            }
            dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
            dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
            add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
            hc_post(cd.sum, cd.x2 + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);
            dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
            pre_prev = coef_f;
        }
        cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
        if (live && il + 1 < n_run) {   // the chunk's end is reported by `progress`
            ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
            cudaLaunchHostFunc(st, &PrefillImpl::tick, &ticks_[(size_t) il]);
        }
    }
    if (!stage_wait()) return false;
    DS_CUDA(cudaStreamSynchronize(st_[0]));
    if (nc_ > 1) DS_CUDA(cudaStreamSynchronize(st_[1]));
    auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
            (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
            return 0.f;
        }
        return ms;
    };
    for (size_t i : eng_order) {   // the GPU's wait for each Engram layer's rows, from the marks at the layer
        const int c = m_.card_of(en.layers[i]);
        core::OnDevice there(dev_[(size_t) c]);
        timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
    }
    if (chunk_done && !chunk_done(T, pos0, err)) return fail(err);
    {
        float attn_ms = 0, ffn_ms = 0, all_ms = 0;
        for (int il = 0; il < n_run; ++il) {
            attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
            ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
        }
        // the whole is each card's span, end to end; events only time across one card's timeline
        const int last0 = std::min(n_run, nc_ > 1 ? xcut_ : n_run) - 1;
        all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
        // the first layer also carries the one-time tier load; the rest scale to a whole pass
        float rest_ms = all_ms;
        if (last0 > 0) rest_ms = elapsed_ms(ev_[2], ev_[(size_t) last0 * 3 + 2]);
        if (nc_ > 1 && n_run > xcut_) {
            const float t = elapsed_ms(ev_in_, ev_[(size_t) (n_run - 1) * 3 + 2]);
            all_ms += t;
            rest_ms += t;
        }
        const float pass_ms = n_run > 1 ? rest_ms * (float) n_run / (float) (n_run - 1) : all_ms;
        char far_note[48] = "";   // not `far`: a macro on Windows
        if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
        basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                     "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                     T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                     timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
    }
    rollback.commit = true;
    return true;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk, std::string& err) {
    LayerOps* op[2] = { &ops, &ops };
    void* st[2] = { stream, stream };
    auto p = std::make_unique<PrefillImpl>(model, op, st, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err) {
    auto p = std::make_unique<PrefillImpl>(model, ops, stream, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
