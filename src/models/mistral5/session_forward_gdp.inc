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
    const int64_t keys = keys_of(pos0 + rows - 1);
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            window_cold_ = true;
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
            const uint64_t key = single_window_graph_key(keys, ex->all_on_card(), head, rows, vhead, adapted_);
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                ok = it->second.launch(stream_, err);
            } else if (const bool first_direct = direct_.insert(key).second; first_direct || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                if (first_direct) window_cold_ = true;
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
            } else {
                // Keep only the active keys bucket's captured graphs so dead past buckets never pin VRAM.
                bool stale_bucket = false;
                for (const auto& kv : graphs_)
                    if (single_window_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
                if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
                const auto cap0 = std::chrono::steady_clock::now();
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    using Priority = core::CapturedGraph::Priority;
                    ok = gr.end(stream_, err, Priority::Captured);
                }
                if (ok) {
                    capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap0).count();
                    ok = gr.launch(stream_, err);
                    if (ok) graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    (void) cudaStreamSynchronize(stream_);
                    evict_graphs();
                    nocapture_.insert(key);
                    window_cold_ = true;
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
    ex->issue_copies();
    ex->end_window(rows, stream_);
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

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (m.parts.empty() && m.type == kTypeBF16) {
        bk::bf16_gemv_fp32_mmvf_multi(x, m.K, reinterpret_cast<const uint16_t*>(m.w), y, m.rows, m.K, m.rows, rows, stream_);
        return;
    }
    const bool need_q = m.parts.empty() || [&] {
        for (const MatPart& pt : m.parts)
            if (pt.type != kTypeBF16) return true;
        return false;
    }();
    if (x && need_q) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    if (!m.parts.empty()) {
        for (const MatPart& pt : m.parts) {
            if (pt.type == kTypeBF16) {
                bk::bf16_gemv_fp32_mmvf_multi(x, m.K, reinterpret_cast<const uint16_t*>(pt.w), y + pt.row0, m.rows,
                                              m.K, pt.rows, rows, stream_);
                continue;
            }
            if (rows == 1) {
                if (pt.type == kTypeMxfp8)
                    bk::native_mxfp8_mmvq(pt.w, w.xq, y + pt.row0, (int) m.K, (int) pt.rows, 1, stream_);
                else
                    bk::iq_mmvq(pt.type, pt.w, w.xq, y + pt.row0, (int) m.K, (int) pt.rows, 1, stream_);
            } else {
                // Multi-row mixed-type part: write contiguous to w.ffh (if large enough) or w.ad_z? Use a device temp.
                float* tmp = nullptr;
                const size_t tmp_b = (size_t) rows * (size_t) pt.rows * sizeof(float);
                if (cudaMallocAsync(&tmp, tmp_b, stream_) != cudaSuccess)
                    throw std::runtime_error("mistral5 decode: out of device memory for mixed-type part output");
                const int64_t qstride = m.K / 32 * 36;  // block_q8_1 = 36 bytes
                for (int c0 = 0; c0 < rows; c0 += 8) {
                    const int nc = std::min(8, rows - c0);
                    const void* xq_c = static_cast<const uint8_t*>(w.xq) + (size_t) c0 * (size_t) qstride;
                    float* y_c = tmp + (size_t) c0 * (size_t) pt.rows;
                    if (pt.type == kTypeMxfp8)
                        bk::native_mxfp8_mmvq(pt.w, xq_c, y_c, (int) m.K, (int) pt.rows, nc, stream_);
                    else
                        bk::iq_mmvq(pt.type, pt.w, xq_c, y_c, (int) m.K, (int) pt.rows, nc, stream_);
                }
                cudaMemcpy2DAsync(y + pt.row0, (size_t) m.rows * sizeof(float), tmp,
                                  (size_t) pt.rows * sizeof(float), (size_t) pt.rows * sizeof(float), (size_t) rows,
                                  cudaMemcpyDeviceToDevice, stream_);
                cudaFreeAsync(tmp, stream_);
            }
        }
        return;
    }
    if (m.type != kTypeMxfp8) {
        const int64_t qstride = m.K / 32 * 36;  // block_q8_1 = 36 bytes
        for (int c0 = 0; c0 < rows; c0 += 8) {
            const int nc = std::min(8, rows - c0);
            const void* xq_c = static_cast<const uint8_t*>(w.xq) + (size_t) c0 * (size_t) qstride;
            float* y_c = y + (size_t) c0 * (size_t) m.rows;
            bk::iq_mmvq(m.type, m.w, xq_c, y_c, (int) m.K, (int) m.rows, nc, stream_);
        }
        return;
    }
    if (rows == 32 && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), stream_))
        return;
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

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool batch = !segs_.empty();
    const int stride = rows > kRows ? kSoloRows : kRows;
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * stride * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    if (w.prompt_rows(rows)) {
        if (b.gdp.in.type == kTypeMxfp8 && b.gdp.in.parts.empty()) {
            prompt_->gdp_input(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows, w.proj, ab, lab, stream_);
        } else {
            prompt_->mx8(b.gdp.in, w.xa, rows, w.proj, stream_);
            prompt_->bf16(b.gdp.ab.w, abw, E, w.xa, rows, ab, lab, stream_);
        }
    } else {
        mx8(w, b.gdp.in, xq ? nullptr : w.xa, rows, w.proj);
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
          w.ad_z, w.prompt_rows(rows) ? adapter::Num::BF16 : adapter::Num::F32);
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
            float* in = rec_in_ + (size_t) b.state * stride * cc;
            float* conv = rec_conv_ + (size_t) b.state * stride * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else {
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        if (scan_fork_ >= 0) experts_beside(w, rows);   // the recurrence is narrow: the routed experts fill the rest of the card
        void* tc_scr = prompt_ ? prompt_->gdp_tc_scratch() : nullptr;
        const size_t tc_bytes = tc_scr ? prompt_->gdp_tc_bytes() : 0;
        const bool tc_used = tc_scr && gdp_scan_tc_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_, tc_scr, tc_bytes);
        if (prompt_) prompt_->note_gdp_tc(tc_used);
        if (!tc_used) {
            gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
            gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
        }
    }
    const bool chunk = w.prompt_rows(rows);
    const bool out_f32 = touched(w, At::Out) || b.gdp.out.type != kTypeMxfp8 || !b.gdp.out.parts.empty();
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, out_f32 ? w.go : nullptr,
                  chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    if (join_pending_) {
        cudaStreamWaitEvent(stream_, join_ev_, 0);
        join_pending_ = false;
    }
    mx8(w, b.gdp.out, out_f32 ? w.go : nullptr, rows, w.upd);
    adapt(w, {{At::Out, w.upd}}, E, w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

