// src/models/museglimmer/session_forward.cpp - a Muse Glimmer session's forward: a call's staging, the window's graph, the
// layers' body and the draw.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"

namespace basalt::models::museglimmer {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`).
void Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 2 * kBatchRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) 2 * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    staged_h_ = io;
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions,
                      bool tree) {
    stage(tokens, rows, pos0, positions);
    if (tree)
        cudaMemcpyAsync(x_->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    const uint64_t key = ((uint64_t) tree << 62) | ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) return split_window(rows, head, logits_, key, err) && check(err);
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second) {   // a shape's first window runs direct
        body(rows, head, logits_, tree);
        return check(err);
    }
    if (eager_.count(key)) {   // a shape whose capture failed runs direct from then on
        body(rows, head, logits_, tree);
        return check(err);
    }
    core::CapturedGraph gr;
    // A shape that does not capture runs eager (the visit list's loop kernels are capture-safe; a driver refusal must not
    // take the window down)
    if (!gr.begin(stream_, err)) {
        (void) cudaGetLastError();
        eager_.insert(key);
        body(rows, head, logits_, tree);
        return check(err);
    }
    body(rows, head, logits_, tree);
    if (!gr.end(stream_, err) || !gr.launch(stream_, err)) {
        (void) cudaGetLastError();
        eager_.insert(key);
        body(rows, head, logits_, tree);
        return check(err);
    }
    graphs_.emplace(key, std::move(gr));
    return check(err);
}

bool Session::check(std::string& err) {
    if (!loop_err_.empty()) {
        err = loop_err_;
        loop_err_.clear();
        return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of slot `slot` (a layer's own, or one of the loop adapter's extra core slots) for the rows of the call: the
// batch window's segments, or this session's own.
KvSegs Session::kv_segs(int slot) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) slot];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) slot];
    return s;
}

// A visit's LoRA delta on `target` (loop_hooks.hpp loop_decode_slice names its rows).
bool Session::loop_delta(const LoopStep& v, int target, const float* x, int64_t ldx, float* y, int64_t ldy, int rows,
                         cudaStream_t st) {
    const LoopAdapter* const lp = m_.loop();
    const bk::LoopLora* const w = lp != nullptr ? lp->lora(v, target) : nullptr;
    if (w == nullptr) return true;
    std::string ke;
    if (!bk::loop_lora_rows(*w, x, ldx, y, ldy, rows, lora_tmp_, st, ke)) {
        loop_err_ = std::string("museglimmer loop: the ") + kLoopTargetNames[target] + " delta: " + ke;
        return false;
    }
    return true;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    for (int r0 = 0; r0 < rows; r0 += kRows) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.gate = a.gate + (size_t) r0 * a.ld_gate;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.stq_suh) g.stq_r0 = a.stq_r0 + r0;
        if (a.tree) g.tree = a.tree + (size_t) r0 * kTreeSlots;
        if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
            g.kv.at.n = 0;
            for (int k = 0; k < a.kv.at.n; ++k) {
                const int b = std::max(a.kv.at.row0[k], r0), e = std::min(a.kv.at.row0[k + 1], r0 + n);
                if (b >= e) continue;
                g.kv.c[g.kv.at.n] = a.kv.c[k];
                g.kv.at.row0[g.kv.at.n++] = b - r0;
            }
            g.kv.at.row0[g.kv.at.n] = n;
        }
        attn_decode(g, n, st);
    }
}

// y [rows][m.rows], its rows `ld_y` apart, = m times the bf16 rows of `act` (window_gemm.hpp's). An 8-bit pack's matrix
// (`ld_y` is m.rows): the rows widened to fp32 (exact), rounded to Q8_1 and multiplied on the MXFP8 decode kernel, W8A8.
void Session::product(const Shared& x, const Mat& m, float* y, int64_t ld_y, int rows, const void* act, cudaStream_t st) {
    if (m_.pack().mx8) {
        bk::to_f32(static_cast<const uint16_t*>(act), x.mx_in, (int64_t) rows * m.K, st);
        bk::native_quantize_q8_1(x.mx_in, x.mx_q, (int) m.K, rows, st);
        bk::native_mxfp8_mmvq(m.w, x.mx_q, y, (int) m.K, (int) m.rows, rows, st);
        return;
    }
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = m.K;
    c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
    c.n = 1;
    wg::gemm(c, act, rows, x.ws, st);
}

// An 8-bit pack's MLP over the bf16 rows in x.act into x.mlp: gate and up (the two halves of ffn_gate_up) in one launch on
// one Q8_1 input, their SwiGLU rounded to Q8_1, then down.
void Session::mx8_mlp(const Shared& x, const LayerWeights& w, int rows, cudaStream_t st) {
    const int E = g_.n_embd, F = g_.n_ff;
    float *gate = x.mx_gu, *up = x.mx_gu + (size_t) x.R * F;
    bk::to_f32(static_cast<const uint16_t*>(x.act), x.mx_in, (int64_t) rows * E, st);
    bk::native_quantize_q8_1(x.mx_in, x.mx_q, E, rows, st);
    bk::native_mxfp8_mmvq_pair(w.gate_up.w, w.gate_up.w + mx8_bytes(F, E), x.mx_q, gate, up, E, F, rows, st);
    bk::native_swiglu_quantize_q8_1(gate, up, x.mx_q, F, rows, st);
    bk::native_mxfp8_mmvq(w.down.w, x.mx_q, x.mlp, F, E, rows, st);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn, the
// head over the last `head` rows into `logits` ([head][V], scaled and softcapped). Every product is the release's NVFP4
// weights against bf16 activations (A16); an 8-bit pack's are its MXFP8 weights against those rows rounded to Q8_1.
void Session::body(int rows, int head, float* logits, bool tree) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int32_t* tok = x.io;
    bk::PdlScope pdl(true, true);
    embed_tokens(m_, tok, rows, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    layers(x, 0, g_.n_layers, rows, stream_, tree);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// the keys a decode row's attention finds in L2 (attn_prep's warm_keys): every window layer's, the latest of a global
// layer's
constexpr int64_t kWarmKeys = 8192;

void Session::layers(Shared& x, int l0, int l1, int rows, cudaStream_t st, bool tree) {
    const int E = g_.n_embd, F = g_.n_ff;
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    const LoopAdapter* const lp = m_.loop();
    // the looped adapter's visit list (one visit per layer, nothing added, without an adapter)
    for (const LoopStep& v : steps_) {
        if (v.layer < l0 || v.layer >= l1) continue;
        const int l = (int) v.layer;
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        if (v.kv_slot < 0) {   // (a visit with no slot cannot happen; refuse rather than read cache 0)
            loop_err_ = "museglimmer loop: layer " + std::to_string(l) + " has no KV slot";
            return;
        }
        // ANCHOR: R entering core_lb on pass 0
        if (v.save_anchor && cudaMemcpyAsync(R_anchor_, x.x, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            loop_err_ = "museglimmer loop: copying the anchor failed";
            return;
        }
        // the adapter's workspace entry and cross-pass mixer on R (x.x, FP32 rows); R then needs the layer's norm again
        const bk::LoopEntry* const le = lp != nullptr && v.entry ? lp->entry(v) : nullptr;
        const bk::LoopMixer* const lm = lp != nullptr && v.mixer >= 0 ? lp->mixer(v) : nullptr;
        if (le != nullptr || lm != nullptr) {
            std::string ke;
            if ((le != nullptr && !bk::loop_entry_rows(*le, R_anchor_, R_mprev_, x.x, rows, 1, E, loop_sc_, st, ke)) ||
                (lm != nullptr && !bk::loop_mixer_rows(*lm, R_mprev_, x.x, rows, 1, E, loop_sc_, st, ke))) {
                loop_err_ = "museglimmer loop: layer " + std::to_string(l) + (le != nullptr ? " entry: " : " mixer: ") + ke;
                return;
            }
            wg::norm_pack(x.x, w.attn_norm, g_.rms_eps, E, rows, x.act, nullptr, st);
        }
        // a visit with a LoRA set (pass p >= 1 in the core, a coda set): the deltas add to the products' FP32 rows
        const bool looped = lp != nullptr && v.lora >= 0;
        if (w.stq_qgkv.blob) stq_dense_gemm(dense_of(w.stq_qgkv), x.act, true, x.qg, QG, rows, x.stq, st);
        else product(x, w.qgkv, x.qg, QG, rows, x.act, st);
        if (looped) {   // q, k, v (and the attention gate): the qgkv slices, before attn_prep
            bk::to_f32(static_cast<const uint16_t*>(x.act), loop_in_, (int64_t) rows * E, st);
            for (const int t : {kLoopQ, kLoopK, kLoopV, kLoopAttnGate}) {
                LoopSlice sl;
                if (!loop_decode_slice(g_, t, sl) || sl.product != LoopProduct::qgkv) {
                    loop_err_ = "museglimmer loop: no qgkv slice for target " + std::to_string(t);
                    return;
                }
                if (!loop_delta(v, t, loop_in_, E, x.qg + sl.offset, QG, rows, st)) return;
            }
        }
        Prep p;
        p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs((int) v.kv_slot);   // the visit's own cache
        p.tree = tree ? x.tree : nullptr;
        p.warm_keys = kWarmKeys;
        attn_prep(p, rows, st);
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        // chunk_bound already reaches its 64-block limit at 1024 keys. The grid can cover the whole context
        // on every replay. Each row still selects its own chunks from its staged position on the device.
        a.max_keys = s.window > 0 ? s.window : std::max<int64_t>(1024, m_.context());
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        if (w.stq_o.blob) {
            a.stq_suh = w.stq_o.suh();
            a.stq_hi = x.stq.act_hi;
            a.stq_inv = x.stq.act_inv;
            a.stq_r0 = 0;
            a.stq_T = rows;
        }
        attn_rows(a, qd, rows, st);
        if (w.stq_o.blob) stq_dense_gemm_prepped(dense_of(w.stq_o), x.tmp, E, rows, x.stq, st);
        else product(x, w.o, x.tmp, E, rows, x.act, st);
        if (looped) {   // the o rows, before add_norm_pack (the product's input is the attention's bf16 rows in x.act)
            bk::to_f32(static_cast<const uint16_t*>(x.act), loop_in_, (int64_t) rows * E, st);
            LoopSlice sl;
            if (!loop_decode_slice(g_, kLoopO, sl)) {
                loop_err_ = "museglimmer loop: no o slice";
                return;
            }
            if (!loop_delta(v, kLoopO, loop_in_, E, x.tmp + sl.offset, E, rows, st)) return;
        }
        // the post-attention norm and residual, then the MLP's input
        add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, st);
        // the MLP: gate and up in one call, their SwiGLU out fused into down (or bf16 rows for NVFP4 down). A LoRA visit
        // runs gate and up as two FP32 products, adds their deltas, SwiGLU and one bf16 round (design §3).
        if (m_.pack().mx8) {
            mx8_mlp(x, w, rows, st);
        } else if (looped) {
            float* const gate = loop_gu_;
            float* const up = loop_gu_ + (size_t) kBatchRows * F;
            product(x, w.gate, gate, F, rows, x.act, st);
            product(x, w.up, up, F, rows, x.act, st);
            bk::to_f32(static_cast<const uint16_t*>(x.act), loop_in_, (int64_t) rows * E, st);
            LoopSlice sg, su;
            if (!loop_decode_slice(g_, kLoopGate, sg) || !loop_decode_slice(g_, kLoopUp, su)) {
                loop_err_ = "museglimmer loop: no gate/up slice";
                return;
            }
            if (!loop_delta(v, kLoopGate, loop_in_, E, gate + sg.offset, F, rows, st) ||
                !loop_delta(v, kLoopUp, loop_in_, E, up + su.offset, F, rows, st))
                return;
            bk::swiglu_bf16(gate, up, x.act_h, rows, F, F, st);
            product(x, w.down, x.mlp, E, rows, x.act_h, st);
            // the down rows, before ffn_end (the product's input is the SwiGLU's bf16 rows)
            bk::to_f32(static_cast<const uint16_t*>(x.act_h), loop_in_, (int64_t) rows * F, st);
            LoopSlice sd;
            if (!loop_decode_slice(g_, kLoopDown, sd)) {
                loop_err_ = "museglimmer loop: no down slice";
                return;
            }
            if (!loop_delta(v, kLoopDown, loop_in_, F, x.mlp + sd.offset, E, rows, st)) return;
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_dense_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x.act, true, x.mlp, E, rows,
                          x.stq, st);
        } else if (w.stq_gate.blob && w.stq_up.blob) {
            stq_dense_swiglu(dense_of(w.stq_gate), dense_of(w.stq_up), x.act, true, static_cast<uint16_t*>(x.act_h),
                             nullptr, rows, x.stq, st);
            product(x, w.down, x.mlp, E, rows, x.act_h, st);
        } else {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, g_.n_ff};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, g_.n_ff};
            c.n = 2;
            c.epi = wg::Epilogue::SwiGLU;
            c.act_out = x.act_h;
            wg::gemm(c, x.act, rows, x.ws, st);
            if (w.stq_down.blob) stq_dense_gemm(dense_of(w.stq_down), x.act_h, true, x.mlp, E, rows, x.stq, st);
            else product(x, w.down, x.mlp, E, rows, x.act_h, st);
        }
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);
        // M: R after the core's last visit of every pass but the last (the entry and the mixers read it)
        if (v.save_mprev && cudaMemcpyAsync(R_mprev_, x.x, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
            loop_err_ = "museglimmer loop: copying M failed";
            return;
        }
        // Visit::materialize: the decode residual is FP32 rows throughout (x.x) and every kernel reads them whole, so
        // there is nothing to flush (the prompt path's chunk residual is a separate checkpoint, design §4)
        for (int j = 0; j < kTaps; ++j) {
            if (kTapLayers[j] != l || !v.final) continue;   // a tap inside the core is its layer's final visit
            if (m_.card_of(l) == 0) drafter_tap(j, x.x, rows);
            else if (sh_->split->tap[(size_t) j]) bk::copy_from_mapped(sh_->split->tap[(size_t) j], x.x, (int64_t) rows * E, st);   // [split]
        }
    }
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st,
                             const int32_t* offsets) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) m_.verify_rows() * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice, st);
    }
    sampling_ = sp;
    sp.row_offsets = offsets;
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::museglimmer
