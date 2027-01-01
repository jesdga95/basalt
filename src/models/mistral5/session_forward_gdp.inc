// src/models/mistral5/session_forward_gdp.inc - stage, forward, projection, and GDP helpers extracted from session_forward.cpp.
#pragma once

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 3 * w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    adapted_ = adapter_ >= 0;
    if (adapted_) std::fill_n(io + 2 * w.R, rows, adapter_);
    cudaMemcpyAsync(w.io, io, (size_t) (adapted_ ? 3 : 2) * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead) {
    batch_logits_ = nullptr;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    window_cold_ = rows == kSoloRows;   // exclude the wide shape until its graph is cached
    const int64_t keys = keys_of(pos0 + rows - 1);
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
            const uint64_t key = single_window_graph_key(keys, ex->all_on_card(), head, rows, vhead, adapted_);
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                window_cold_ = false;
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
            } else {
                // Keep only the active keys bucket's captured graphs so dead past buckets never pin VRAM.
                bool stale_bucket = false;
                for (const auto& kv : graphs_)
                    if (single_window_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
                if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    using Priority = core::CapturedGraph::Priority;
                    ok = gr.end(stream_, err, Priority::Captured) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    (void) cudaStreamSynchronize(stream_);
                    evict_graphs();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    // A failed launch can leave a group's event pointing at the preceding window.
    // Do not release promotions or publish a choice log against that stale event.
    if (!ok || !check(err) || ex->failed(err)) {
        ex->abort_window(err, stream_);
        (void) cudaStreamSynchronize(side_);
        (void) cudaStreamSynchronize(stream_);
        return false;
    }
    ex->issue_copies(head > 0);
    ex->end_window(rows, stream_);
    // A window without scores can go straight to the next placement refresh.
    // Finish the worker reads and the host choice log before reusing either table.
    if (!head && ex->off_card() && core::window_sync::host_sync(stream_) != cudaSuccess) {
        err = "the unscored window failed";
        return false;
    }
    head_exact_ = head == 0 || !vhead;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_conv_inplace_ = false;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return check(err) && !ex->failed(err);
}

bool Session::touched(const Work& w, At at) const {
    if (layer_ < 0) return false;
    const int place = place_of(layer_, at);
    return w.prompt ? adapter_ >= 0 && m_.adapters()->host(place, adapter_) != nullptr : adapted_ && m_.adapters()->touches(place);
}

void Session::adapt(const Work& w, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x, int rows, float* z,
                    adapter::Num x_num) {
    if (layer_ < 0) return;
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(layer_, at), y, ld});
    const bool streams = to.begin()->first == At::Stream;   // each row's, one after another
    if (streams) rows *= kStreams;
    if (w.prompt) adapter::chunk(*m_.adapters(), m_.device(), adapter_, steps, x, x_num, adapter::Num::F32, rows, z, stream_);
    else if (adapted_)
        adapter::window(*m_.adapters(), m_.device(), steps, x, x_num, adapter::Num::F32, rows, w.io + 2 * w.R, z, stream_, streams ? kStreams : 1);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    // The concurrent routed experts own w.exq. Use the unoccupied tail of
    // w.xq on this stream. After glu has produced all the codes, the widest
    // down projection can reuse its now dead 32 x K float input instead.
    if (rows == 32 && m.K > 0 && m.K <= 12288 && m.rows > 0 && m.rows <= 262144) {
        const size_t n = (size_t) m.K * 36;
        void* spare = nullptr;
        if (2 * n <= w.xq_bytes) spare = static_cast<uint8_t*>(w.xq) + n;
        else if (!quantize && m.paired && x == w.ffh && y != w.ffh && n <= w.xq_bytes) spare = w.ffh;
        if (spare && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, spare, n, stream_))
            return;
    }
    if (m.paired) {
        if (rows > 32) throw std::runtime_error("mistral5 decode: paired MXFP8 weight exceeds 32 rows");
        bk::native_mxfp8_paired_mmvq(m.w, w.xq, y, (int) m.K, rows, stream_);
        return;
    }
    if (rows > kRows && w.xp) {   // a batch window of more than one tile of columns: one pass over the activations, then the product reads them packed
        bk::native_mxfp8_pack_act(w.xq, w.xp, (int) m.K, rows, stream_);
        bk::native_mxfp8_mmvq_packed(m.w, w.xp, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (work.prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. One row updates the kept state in place. Longer
// windows record their rows for settlement. A batch runs products over every row and recurrence per segment.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, SnapshotRows cuts, bool packed, float* parallel) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const float* gate = w.proj + cc;
    int64_t gate_ld = P;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool batch = !segs_.empty();
    const bool wide = window && !batch && rows > kRows;
    const int record = wide ? kSoloRows : kRows;
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * record * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    if (packed) {
        prompt_->gdp_planes(b.gdp.in, w.xa, rows, w.proj, b.gdp.ab.w, abw, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, w.xa, rows, w.proj, !xq);
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
          w.ad_z, packed ? adapter::Num::BF16 : adapter::Num::F32);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_, m_.batch().seg_of);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * record * cc;
            float* conv = wide ? w.conv : rec_conv_ + (size_t) b.state * kRows * cc;
            // A wide window retains the raw input and recomputes prepared rows only for a partial commit.
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else {
        const bool split = cuts.root || cuts.earlier || cuts.nearby || cuts.interior;
        const bool in_place = !split && rows < 2048 && rows >= s.conv - 1 &&
                              s.history_floats(rows) <= (int64_t) rows * cc;
        if (in_place) {
            gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        } else {
            gdp_prepare_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        }
        // Snapshot histories need the original projection. Store all of them before the
        // routed branch can reuse it. The scan still advances at exactly the same cuts.
        const size_t hist = (size_t) (s.conv - 1) * cc;
        struct Stop { int row; float* state; };
        Stop stops[4];
        int count = 0;
        const auto capture = [&](int end, float* h, float* dst) {
            gdp_conv_commit(w.proj, P, 0, h, 1, end, s, stream_);
            stops[count++] = {end, dst};
        };
        if (cuts.interior) {
            float* base = w_.scores + gs_floats_ + (size_t) g_.gdp_layers() * hist;
            float* h = base + gs_floats_ + (size_t) b.state * hist;
            capture(cuts.interior, h, base + (size_t) b.state * sf);
        }
        if (cuts.earlier) {
            float* h = rec_in_ + (size_t) (g_.gdp_layers() + b.state) * hist;
            capture(cuts.earlier, h, rec_conv_ + (size_t) b.state * sf);
        }
        if (cuts.nearby) {
            float* h = w_.scores + gs_floats_ + (size_t) b.state * hist;
            capture(cuts.nearby, h, w_.scores + (size_t) b.state * sf);
        }
        if (cuts.root) {
            float* h = rec_in_ + (size_t) b.state * hist;
            capture(cuts.root, h, gs_win_ + (size_t) b.state * sf);
        }
        if (parallel) {
            // The convolution history is committed. Only the gate is still read from proj.
            // xln (also the packed router input on joined passes) is now free until feed.
            gate_ld = s.out_cols();
            gate = w.xln;
            const size_t pitch = gate_ld * sizeof(float);
            if (cudaMemcpy2DAsync(w.xln, pitch, w.proj + cc, P * sizeof(float), pitch, rows,
                                  cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaEventRecord(fork_ev_, stream_) != cudaSuccess ||
                cudaStreamWaitEvent(side_, fork_ev_, 0) != cudaSuccess)
                throw std::runtime_error("mistral5: preparing the prompt scan");
        }
        // An interior checkpoint needs the FP32 state at each cut. Whole chunks can use the
        // tensor-core scan. While experts reuse proj, the prepared convolution stays in conv.
        void* scratch = !split && prompt_ ? prompt_->gdp_tc_scratch() : nullptr;
        const bool tc = scratch && gdp_scan_tc_prompt(in_place ? w.proj : w.conv, in_place ? P : cc,
                                                       ab, lab, st, st, rows, s, w.go, stream_, scratch, prompt_->gdp_tc_bytes());
        if (prompt_) prompt_->note_gdp_tc(tc);
        if (!tc && in_place) {
            gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
            gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
        } else if (!tc) {
            int done = 0;
            float* src = st;
            const auto advance = [&](int end, float* dst) {
                gdp_scan_prompt(w.conv + (size_t) done * cc, cc, ab + (size_t) done * lab, lab, src, dst,
                                end - done, s, w.go + (size_t) done * s.heads * kGdpV, stream_);
                src = dst;
                done = end;
            };
            for (int i = 0; i < count; ++i) advance(stops[i].row, stops[i].state);
            if (done < rows) advance(rows, st);
            else if (cudaMemcpyAsync(st, src, sf * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                throw std::runtime_error("mistral5: advancing the prefix state");
        }
        if (parallel) prompt_products(w, b.moe, rows, parallel, side_);
    }
    const bool chunk = w.prompt_rows(rows);
    gdp_gate_norm(w.go, gate, gate_ld, b.gdp.norm, g_.rms_eps, rows, s, touched(w, At::Out) ? w.go : nullptr,
                  chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    mx8(w, b.gdp.out, nullptr, rows, w.upd, false);
    // The next shared projection reuses the experts' scratch.
    if (parallel && (cudaEventRecord(join_ev_, side_) != cudaSuccess || cudaStreamWaitEvent(stream_, join_ev_, 0) != cudaSuccess))
        throw std::runtime_error("mistral5: joining the prompt paths");
    adapt(w, {{At::Out, w.upd}}, E, w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

