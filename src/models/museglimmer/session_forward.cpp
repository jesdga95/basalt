// src/models/museglimmer/session_forward.cpp - a Muse Glimmer session's forward: a call's staging, the window's graph, the
// layers' body and the draw.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"

namespace basalt::models::museglimmer {

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

// A call's tokens and positions to the card (pos0.., or every row's own in `positions`).
void Session::stage(const int32_t* tokens, int rows, int64_t pos0, const int32_t* positions, const model::BatchView* v) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    const int R = x_->R;
    int32_t* io = io_h_ + (size_t) slot * 3 * kBatchRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[R + i] = positions ? positions[i] : (int32_t) (pos0 + i);
    }
    adapted_ = adapter_ >= 0;   // (a batch's rows are all the base model's or all adapters')
    if (adapted_) {
        std::fill_n(io + 2 * R, rows, adapter_);
        for (int i = 0; v != nullptr && i < v->n; ++i)
            std::fill_n(io + 2 * R + v->w.segs[(size_t) i].row0, v->w.segs[(size_t) i].rows, static_cast<const Session*>(v->ss[i])->adapter_);
    }
    cudaMemcpyAsync(x_->io, io, (size_t) (adapted_ ? 3 : 2) * R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
    staged_h_ = io;
}

bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err, const int32_t* positions,
                      bool tree, int64_t remaining) {
    stage(tokens, rows, pos0, positions);
    if (tree)
        cudaMemcpyAsync(x_->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, stream_);
    int64_t min_pos = pos0;
    if (positions)
        for (int i = 0; i < rows; ++i) min_pos = std::min<int64_t>(min_pos, positions[i]);
    const int64_t dma_prefix = m_.kv_host_vmm() ? host_dma_prefix(min_pos) : 0;
    const uint64_t key = ((uint64_t) adapted_ << 63) | ((uint64_t) tree << 62) | ((uint64_t) (dma_prefix >> 14) << 40) |
                         ((uint64_t) head << 8) | (uint64_t) rows;
    if (m_.cut().split()) {
        // A rejection can rewind the next window. Only trust the prefix before its first write.
        mirrored_ = std::min(mirrored_, min_pos);
        try {
            const bool share = !tree && !positions && !view_ && head > 0 &&
                               share_head_window(rows, pos0, mirrored_, remaining) && prepare_heads(pos0);
            if (!split_window(rows, head, logits_, key, err, tree, dma_prefix, share) || !check(err)) return false;
            if (share) mirrored_ = pos0 + rows;
            return true;
        } catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }
    auto it = graphs_.find(key);
    if (it != graphs_.end()) return it->second.launch(stream_, err) && check(err);
    if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
        body(rows, head, logits_, tree, dma_prefix);
        return check(err);
    }
    auto sync_before_eviction = [&] {
        const cudaError_t status = cudaStreamSynchronize(stream_);
        if (status == cudaSuccess) return true;
        err = std::string("museglimmer: graph eviction failed: ") + cudaGetErrorString(status);
        return false;
    };
    // Keep only the active 16K DMA bucket's graphs when global KV is spilled so past buckets never pin VRAM.
    if (m_.kv_host_vmm()) {
        const uint64_t bucket = (uint64_t) (dma_prefix >> 14) & 0x3fffffull;
        bool stale_bucket = false;
        for (const auto& kv : graphs_)
            if (((kv.first >> 40) & 0x3fffffull) != bucket) { stale_bucket = true; break; }
        if (stale_bucket) {
            if (!sync_before_eviction()) return false;
            evict_graphs(bucket);
        }
    }
    core::CapturedGraph gr;
    bool ok = gr.begin(stream_, err);
    if (ok) {
        body(rows, head, logits_, tree, dma_prefix);
        ok = gr.end(stream_, err) && gr.launch(stream_, err);
    }
    if (ok) {
        graphs_.emplace(key, std::move(gr));
        return check(err);
    }
    if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
        (void) cudaGetLastError();
        if (!sync_before_eviction()) return false;
        err.clear();
        // Only single-card graphs can be live here. Keep all failed shapes direct for this request.
        graphs_.clear();
        direct_.clear();
        nocapture_.insert(key);
        body(rows, head, logits_, tree, dma_prefix);
        return check(err);
    }
    return false;
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// The caches of layer l for the rows of the call: the batch window's segments, or this session's own.
KvSegs Session::kv_segs(int l) const {
    KvSegs s;
    if (!view_) {
        s.c[0] = caches_[(size_t) l];
        return s;
    }
    if (batch_dev_segs()) {
        const auto* base_d = static_cast<const uint8_t*>(sh_->batch_dev);
        s.dev_at = reinterpret_cast<const bk::WindowSegs*>(base_d);
        s.dev_c = reinterpret_cast<const SegKv*>(base_d + sh_->batch_dev_kv_off) + (size_t) l * (size_t) sh_->batch_dev_slots;
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->caches_[(size_t) l];
    return s;
}

// The attention of `rows` rows in groups of up to kRows (its split scratch holds kRows rows), each group's segments
// those of its rows: a row's arithmetic does not depend on the rows beside it.
void Session::attn_rows(const Attn& a, int64_t qd, int rows, cudaStream_t st) {
    const bool dev_batch = a.kv.dev_c != nullptr;
    const AttnGroupDev* grp_base = dev_batch
        ? reinterpret_cast<const AttnGroupDev*>(static_cast<const uint8_t*>(sh_->batch_dev) + sh_->batch_dev_grp_off) +
              (a.sh.window > 0 ? 0 : (kBatchRows / kRows))
        : nullptr;
    for (int r0 = 0, ci = 0; r0 < rows; r0 += kRows, ++ci) {
        const int n = std::min(kRows, rows - r0);
        Attn g = a;
        g.q = a.q + (size_t) r0 * qd;
        g.pos = a.pos + r0;
        g.gate = a.gate + (size_t) r0 * a.ld_gate;
        g.act = static_cast<uint16_t*>(a.act) + (size_t) r0 * qd;
        if (a.stq_suh) g.stq_r0 = a.stq_r0 + r0;
        if (a.tree) g.tree = a.tree + (size_t) r0 * kTreeSlots;
        if (dev_batch) {
            g.dev_grp = grp_base + ci;
            g.dev_rg = a.sh.window > 0 ? sh_->batch_rg_win : sh_->batch_rg_glob;
            g.dev_ngrp = std::min(n, a.sh.window > 0 ? sh_->batch_ngrp_win : sh_->batch_ngrp_glob);
        } else if (a.kv.at.n > 0) {   // the segments that hold rows r0 .. r0 + n - 1, their first rows from r0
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
    if (m.native) return native_product(m, act, y, ld_y, rows, st);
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

void Session::adapt(const Shared& x, int l, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const void* act, int rows,
                    cudaStream_t st) {
    if (!adapted_) return;
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(l, at), y, ld});
    adapter::window(*m_.adapters(), m_.device(), steps, act, adapter::Num::BF16, adapter::Num::F32, rows, x.io + 2 * x.R, x.ad_z, st);
}

// The layers and the head over `rows` rows (tokens and positions staged): every row's final normed state into x.xn, the
// head over the last `head` rows into `logits` ([head][V], scaled and softcapped). NVFP4 products use the release's
// weights against bf16 activations (A16); an 8-bit pack's are its MXFP8 weights against those rows rounded to Q8_1.
// Native GGUF products also consume Q8_1 activations.
void Session::body(int rows, int head, float* logits, bool tree, int64_t dma_prefix) {
    Shared& x = *x_;
    const int E = g_.n_embd;
    const int32_t* tok = x.io;
    bk::PdlScope pdl(true, true);
    if (adapted_ && m_.adapters()->touches(embed_place(g_))) {   // the step comes before the rows' norm
        const adapter::Bank& bank = *m_.adapters();
        embed_tokens(m_, tok, rows, x.tmp, stream_, false);
        bk::adapter::embed_window(tok, g_.n_vocab, {bank.slots(embed_place(g_), m_.device()), x.tmp, E, E}, rows,
                                  {x.io + 2 * x.R, 1, bank.stride()}, stream_);
        bk::rms_norm_rows(x.tmp, m_.ones(), x.x, rows, E, g_.rms_eps, stream_);
    } else {
        embed_tokens(m_, tok, rows, x.x, stream_);
    }
    wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    layers(x, 0, g_.n_layers, rows, stream_, tree, dma_prefix);
    if (head <= 0) return;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// Stage `[0..prefix-1]` via DMA (Prefix), `[prefix..last]` via SM kernel (Tail), or `[0..last]` (Full) into `x.kv_k[buf]`.
void stage_global_kv(Shared& x, const MuseGlimmerModel& m, const LayerShape& s, KvType kv_type, KvSegs& kv, const int32_t* pos,
                     int rows, const int32_t* tree, const model::BatchView* view, int64_t dma_prefix,
                     int buf, StageHostMode mode, bool update_kv, cudaStream_t st) {
    const int64_t cb = (int64_t) kv_cell_bytes(kv_type, s.n_kv, s.hd);
    void* base_k = x.kv_alias_prompt
        ? (x.prompt.stage_k() ? static_cast<uint8_t*>(x.prompt.stage_k()) + (buf ? x.kv_alias_stride : 0) : nullptr)
        : x.kv_k[buf];
    void* base_v = x.kv_alias_prompt
        ? (x.prompt.stage_v() ? static_cast<uint8_t*>(x.prompt.stage_v()) + (buf ? x.kv_alias_stride : 0) : nullptr)
        : x.kv_v[buf];
    if (cb <= 0 || !base_k || !base_v) return;
    const int64_t cap_cells = (int64_t) (x.kv_cap_bytes / (uint64_t) cb);
    if (cap_cells <= 0) return;
    const auto copy_one = [&](const void* k_src, const void* v_src, void* k_dst, void* v_dst, const int32_t* p_ptr,
                              int seg_rows, int64_t seg_cap, int64_t seg_prefix) {
        const int64_t p_cells = std::min(seg_prefix, seg_cap);
        if (mode == StageHostMode::Prefix) {
            if (p_cells > 0) {
                const size_t bytes = (size_t) p_cells * (size_t) cb;
                cudaMemcpyAsync(k_dst, k_src, bytes, cudaMemcpyDefault, st);
                cudaMemcpyAsync(v_dst, v_src, bytes, cudaMemcpyDefault, st);
            }
            return;
        }
        StageHostKv sk;
        sk.k_src = k_src;
        sk.v_src = v_src;
        sk.k_dst = k_dst;
        sk.v_dst = v_dst;
        sk.cell_bytes = cb;
        sk.pos = p_ptr;
        sk.rows = seg_rows;
        sk.tree = tree;
        sk.max_cells = seg_cap;
        sk.mode = mode;
        sk.from_cell = mode == StageHostMode::Tail ? p_cells : -1;
        stage_host_kv(sk, st);
    };
    if (kv.at.n == 0) {
        copy_one(kv.c[0].k, kv.c[0].v, base_k, base_v, pos, rows, std::min(cap_cells, m.context()), dma_prefix);
        if (update_kv) {
            kv.c[0].k = base_k;
            kv.c[0].v = base_v;
        }
        return;
    }
    int64_t used = 0;
    for (int k = 0; k < kv.at.n; ++k) {
        const int seg_rows = kv.at.row0[k + 1] - kv.at.row0[k];
        const int64_t seg_cells = view
            ? host_stage_bucket(view->reqs[k].pos + view->reqs[k].n_tokens, m.context())
            : m.context();
        if (used + seg_cells > cap_cells) continue;
        const int64_t seg_prefix = view ? host_dma_prefix(view->reqs[k].pos) : 0;
        uint8_t* k_dst = static_cast<uint8_t*>(base_k) + (size_t) used * (size_t) cb;
        uint8_t* v_dst = static_cast<uint8_t*>(base_v) + (size_t) used * (size_t) cb;
        copy_one(kv.c[k].k, kv.c[k].v, k_dst, v_dst, pos + kv.at.row0[k], seg_rows, seg_cells, seg_prefix);
        if (update_kv) {
            kv.c[k].k = k_dst;
            kv.c[k].v = v_dst;
        }
        used += seg_cells;
    }
}

// the keys a decode row's attention finds in L2 (attn_prep's warm_keys): every window layer's, the latest of a global
// layer's
constexpr int64_t kWarmKeys = 8192;

void Session::layers(Shared& x, int l0, int l1, int rows, cudaStream_t st, bool tree, int64_t dma_prefix, SplitGraph* share,
                     const int32_t* pos_override, float* dacc, float* const* tap_out, bool do_taps) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.hd, kd = (int64_t) g_.n_kv * g_.hd, QG = 2 * qd + 2 * kd;
    const int32_t* pos = pos_override ? pos_override : (x.io + x.R);
    const int32_t* tree_pos = tree ? x.tree : nullptr;
    const bool async_stage = m_.kv_host_vmm() && x.kv_copy != nullptr && x.kv_stage_slots >= 2;
    const auto next_global = [&](int from) {
        for (int k = from; k < l1; ++k)
            if (m_.layer_host_vmm(k)) return k;
        return l1;
    };
    int g_idx = 0;
    if (async_stage) {
        const int first_g = next_global(l0);
        if (first_g < l1) {
            cudaEventRecord(x.kv_copy_ready[0], st);
            if (next_global(first_g + 1) < l1) cudaEventRecord(x.kv_copy_ready[1], st);
            cudaStreamWaitEvent(x.kv_copy, x.kv_copy_ready[0], 0);
            KvSegs gk = kv_segs(first_g);
            stage_global_kv(x, m_, m_.layer(first_g).sh, m_.layer_kv_type(first_g), gk, pos, rows, tree_pos, view_,
                            dma_prefix, 0, StageHostMode::Prefix, false, x.kv_copy);
            cudaEventRecord(x.kv_copy_done[0], x.kv_copy);
        }
    }
    for (int l = l0; l < l1; ++l) {   // a layer starts with its attention's input in x.act
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        if (w.q.native) {
            product(x, w.q, x.qg, QG, rows, x.act, st);
            product(x, w.qgate, x.qg + qd, QG, rows, nullptr, st);
            product(x, w.k, x.qg + 2 * qd, QG, rows, nullptr, st);
            product(x, w.v, x.qg + 2 * qd + kd, QG, rows, nullptr, st);
        } else if (w.stq_qgkv.blob) stq_dense_gemm(dense_of(w.stq_qgkv), x.act, true, x.qg, QG, rows, x.stq, st);
        else product(x, w.qgkv, x.qg, QG, rows, x.act, st);
        adapt(x, l, {{At::Q, x.qg}, {At::Gate, x.qg + qd}, {At::K, x.qg + 2 * qd}, {At::V, x.qg + 2 * qd + kd}}, QG, x.act, rows, st);
        Prep p;
        p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.tree = tree_pos;
        const bool paired = share && heads_->mirror[(size_t) l].k;
        p.warm_keys = paired || (m_.layer_host_vmm(l) && s.window == 0) ? 0 : kWarmKeys;
        attn_prep(p, rows, st);
        int used_buf = -1;
        if (m_.layer_host_vmm(l) && s.window == 0) {
            if (async_stage) {
                used_buf = g_idx & 1;
                cudaStreamWaitEvent(st, x.kv_copy_done[used_buf], 0);
                stage_global_kv(x, m_, s, p.kv_type, p.kv, pos, rows, tree_pos, view_, dma_prefix, used_buf,
                                StageHostMode::Tail, true, st);
                const int ng = next_global(l + 1);
                if (ng < l1) {
                    const int nb = used_buf ^ 1;
                    cudaStreamWaitEvent(x.kv_copy, x.kv_copy_ready[nb], 0);
                    KvSegs nk = kv_segs(ng);
                    stage_global_kv(x, m_, m_.layer(ng).sh, m_.layer_kv_type(ng), nk, pos, rows, tree_pos, view_,
                                    dma_prefix, nb, StageHostMode::Prefix, false, x.kv_copy);
                    cudaEventRecord(x.kv_copy_done[nb], x.kv_copy);
                }
                ++g_idx;
            } else {
                stage_global_kv(x, m_, s, p.kv_type, p.kv, pos, rows, tree_pos, view_, dma_prefix, 0,
                                StageHostMode::Full, true, st);
            }
        }
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_chunks = attn_max_chunks(s, core::plan_sms());   // the planning card's, so a split computes one card's bits
        // chunk_bound already reaches its limit, at most 64 blocks, at 1024 keys. The grid can cover the whole context
        // on every replay. Each row still selects its own chunks from its staged position on the device.
        a.max_keys = s.window > 0 ? s.window : std::max<int64_t>(1024, m_.context());
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        // The fused STQ epilogue leaves only the product's transformed input, not the rows in x.act an adapter reads.
        const bool o_fused = w.stq_o.blob && !touched(l, At::O);
        if (o_fused) {
            a.stq_suh = w.stq_o.suh();
            a.stq_hi = x.stq.act_hi;
            a.stq_inv = x.stq.act_inv;
            a.stq_r0 = 0;
            a.stq_T = rows;
        }
        if (paired) capture_heads(*share, a, l, rows, st);
        else attn_rows(a, qd, rows, st);
        if (used_buf >= 0) cudaEventRecord(x.kv_copy_ready[used_buf], st);
        if (o_fused) stq_dense_gemm_prepped(dense_of(w.stq_o), x.tmp, E, rows, x.stq, st);
        else if (w.stq_o.blob) stq_dense_gemm(dense_of(w.stq_o), x.act, true, x.tmp, E, rows, x.stq, st);
        else product(x, w.o, x.tmp, E, rows, x.act, st);
        adapt(x, l, {{At::O, x.tmp}}, E, x.act, rows, st);
        // the post-attention norm and residual, then the MLP's input
        add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, st);
        // The native and NVFP4 paths feed BF16 SwiGLU rows to the down product.
        if (w.gate.native) {
            native_glu(w.gate, w.up, x.act, x.act_h, rows, st);
            product(x, w.down, x.mlp, E, rows, x.act_h, st);
        } else if (m_.pack().mx8) {
            mx8_mlp(x, w, rows, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob &&
                   (touched(l, At::MlpGate) || touched(l, At::MlpUp) || touched(l, At::Down))) {
            float* up = x.gu + (size_t) x.R * g_.n_ff;
            stq_dense_gemm(dense_of(w.stq_gate), x.act, true, x.gu, g_.n_ff, rows, x.stq, st);
            stq_dense_gemm(dense_of(w.stq_up), x.act, true, up, g_.n_ff, rows, x.stq, st);
            adapt(x, l, {{At::MlpGate, x.gu}, {At::MlpUp, up}}, g_.n_ff, x.act, rows, st);
            bk::swiglu_bf16(x.gu, up, x.act_h, rows, g_.n_ff, g_.n_ff, st);
            stq_dense_gemm(dense_of(w.stq_down), x.act_h, true, x.mlp, E, rows, x.stq, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_dense_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x.act, true, x.mlp, E, rows,
                          x.stq, st);
        } else if (w.stq_gate.blob && w.stq_up.blob) {
            stq_dense_swiglu(dense_of(w.stq_gate), dense_of(w.stq_up), x.act, true, static_cast<uint16_t*>(x.act_h),
                             nullptr, rows, x.stq, st);
            product(x, w.down, x.mlp, E, rows, x.act_h, st);
        } else if (touched(l, At::MlpGate) || touched(l, At::MlpUp)) {   // the fused call shows neither product
            float* up = x.gu + (size_t) x.R * g_.n_ff;
            product(x, w.gate, x.gu, g_.n_ff, rows, x.act, st);
            product(x, w.up, up, g_.n_ff, rows, x.act, st);
            adapt(x, l, {{At::MlpGate, x.gu}, {At::MlpUp, up}}, g_.n_ff, x.act, rows, st);
            bk::swiglu_bf16(x.gu, up, x.act_h, rows, g_.n_ff, g_.n_ff, st);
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
        adapt(x, l, {{At::Down, x.mlp}}, E, x.act_h, rows, st);
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        if (l + 1 < g_.n_layers) {   // the next layer's attention input, or the final norm
            fe.next_w = m_.layer(l + 1).attn_norm, fe.act = x.act;
        } else {
            fe.next_w = m_.output_norm(), fe.xn = x.xn;
        }
        ffn_end(fe, rows, E, st);
        if (touched(l, At::Stream)) {   // the residual itself moves, so what ffn_end made of it is made again
            const adapter::Step on{place_of(l, At::Stream), x.x, E};
            adapter::window(*m_.adapters(), m_.device(), {&on, 1}, x.x, adapter::Num::F32, adapter::Num::F32, rows, x.io + 2 * x.R, x.ad_z, st);
            if (fe.xn) bk::rms_norm_rows(x.x, fe.next_w, x.xn, rows, E, g_.rms_eps, st);
            else wg::norm_pack(x.x, fe.next_w, g_.rms_eps, E, rows, x.act, nullptr, st);
        }
        for (int j = 0; j < kTaps; ++j) {
            if (!do_taps || kTapLayers[j] != l) continue;
            if (m_.card_of(l) == 0) {
                if (dacc) drafter_tap_into(j, x.x, rows, x.draft.dact, dacc, x.draft.dtmp, x.ws, st);
                else drafter_tap(j, x.x, rows);
            } else {
                float* dst = tap_out ? tap_out[(size_t) j] : sh_->split->tap[(size_t) j];
                if (dst) bk::copy_from_mapped(dst, x.x, (int64_t) rows * E, st);   // [split]
            }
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
    const float* lg = active_logits();
    if (!lg) {
        err = "no active logits";
        return nullptr;
    }
    bk::sample_tokens(lg, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (const cudaError_t ce = cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st);
        ce != cudaSuccess) {
        err = std::string("pick copy: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::museglimmer
