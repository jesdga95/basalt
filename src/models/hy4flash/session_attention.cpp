// src/models/hy4flash/session_attention.cpp - Session attention, its single step and the indexer.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

// Row t's session and position.
const Session::Seg& Session::seg_of(int t) const {
    size_t i = 0;
    while (i + 1 < bsegs_.size() && bsegs_[i + 1].row0 <= t) ++i;
    return bsegs_[i];
}

int64_t Session::row_pos(int64_t pos0, int t) const {
    if (bsegs_.empty()) return pos0 + t;
    const Seg& sg = seg_of(t);
    return sg.pos0 + (t - sg.row0);
}

uint8_t* Session::ensure_kv_stage(size_t bytes) {
    CardState& cs = cs_[(size_t) card_];
    if (bytes == 0) return nullptr;
    if (cs.kv_stage && cs.kv_stage_cap >= bytes) return cs.kv_stage;
    if (cs.kv_stage) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return nullptr;
        cudaFree(cs.kv_stage);
        cs.kv_stage = nullptr;
        cs.kv_stage_cap = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return nullptr;
    const uint64_t keep = (tier_ ? tier_->free_floor() : (256ull << 20)) + (64ull << 20);
    if (free_b <= keep || bytes > free_b - keep) return nullptr;
    if (cudaMalloc(&cs.kv_stage, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        cs.kv_stage = nullptr;
        cs.kv_stage_cap = 0;
        return nullptr;
    }
    cs.kv_stage_cap = bytes;
    return cs.kv_stage;
}

void Session::release_kv_stage() {
    CardState& cs = cs_[(size_t) card_];
    if (!cs.kv_stage) return;
    cudaFree(cs.kv_stage);
    cs.kv_stage = nullptr;
    cs.kv_stage_cap = 0;
}

// Attention of layer `l` over R rows at pos0.. of the normed input xn_; the post-normed result goes to attn_. Steps of arows_ rows run
// one after the other (each writes its rows' cache cells before it attends, so a row sees the rows before it), over the streams
// offset to the step. With `fuse_hc`, each step fuses post_attention_norm + hc_post directly from attn_raw_ into Xn_.
bool Session::attention(int l, int64_t pos0, int R, std::string& err, bool fuse_hc) {
    q8_sc_reset();
    float *xn0 = xn_, *at0 = attn_;
    const int E = g_.n_embd;
    const int phases = fuse_hc ? (kAll | kRaw) : kAll;
    // Under --kv-resident host, stage this sparse layer's latent KV rows [0, pos0 + R) into a prompt-only VRAM
    // buffer so prefill mla_attend reads local VRAM instead of scattered PCIe host-VMM rows (freed in release_prompt_card).
    uint8_t* const saved_cache = cache_[(size_t) l];
    bool staged_kv = false;
    if (m_.kv_host_vmm() && !g_.swa[(size_t) l] && !win(R) && big_.rows > 0 && bsegs_.empty() && pos0 + R > 0) {
        const size_t rb = (size_t) sparse_row_bytes();
        const size_t need = (size_t) (pos0 + R) * rb;
        if (uint8_t* stage = ensure_kv_stage(need)) {
            if (pos0 == 0 ||
                cudaMemcpyAsync(stage, saved_cache, (size_t) pos0 * rb, cudaMemcpyDefault, stream_) == cudaSuccess) {
                cache_[(size_t) l] = stage;
                staged_kv = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    bool ok = true;
    for (int off = 0; ok && off < R; off += arows_) {
        const int nb = std::min(arows_, R - off);
        xn_ = xn0 + (size_t) off * E;
        attn_ = at0 + (size_t) off * E;
        ok = attention_step(l, pos0 + off, nb, off / arows_, err, phases);
        if (ok && fuse_hc)
            add_norm_hc_post(attn_raw_, nullptr, F(l, "post_attention_norm.weight"), g_.rms_eps,
                             X_ + (size_t) off * 4 * E, coef_ + (size_t) off * bk::kHcCoef, bk::kHcCoef,
                             nb, E, Xn_ + (size_t) off * 4 * E, stream_);
    }
    if (staged_kv) {
        const size_t rb = (size_t) sparse_row_bytes();
        if (ok && cudaMemcpyAsync(saved_cache + (size_t) pos0 * rb, cache_[(size_t) l] + (size_t) pos0 * rb,
                                  (size_t) R * rb, cudaMemcpyDefault, stream_) != cudaSuccess) {
            err = "copying staged latent KV rows to host failed";
            ok = false;
        }
        cache_[(size_t) l] = saved_cache;
    }
    xn_ = xn0;
    attn_ = at0;
    return ok;
}

bool Session::attention_step(int l, int64_t pos0, int R, int step, std::string& err, int phases) {
    const int H = g_.heads[(size_t) l];
    const bool swa = g_.swa[(size_t) l];
    const int E = g_.n_embd, rank = g_.kv_lora;
    MlaArgs a = mla_args(H, swa ? g_.rope_base_swa : g_.rope_base);
    a.row = m_.cache_format();
    bool gate_done = false;
    if (phases & kQuery) {
        quant_n(R);
        const DevTensor* wqa = T(l, "attn_q_a.weight");
        const DevTensor* wkv = T(l, "attn_kv_a_mqa.weight");
        const DevTensor* wgate = (phases & kOutput) ? T(l, "attn_gate.weight") : nullptr;
        if (win(R) && q8p_pair(wqa, wkv)) {
            // The gate reads the same quantized input. Use its prefetched rows before
            // the other attention projections can displace them from L2.
            if (wgate) {
                gemm_n(wgate, gate_, H * g_.v_dim, R);
                gate_done = true;
            }
            q8p_mmvq_pair(wqa, wkv, xq_n_, qa_, g_.q_lora, kvraw_, rank + g_.rope_dim, E, R);
            bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
            gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
        } else if (!win(R) && R <= arows_ && xq_xn_ && q8_ok(wqa, E, g_.q_lora, R) && q8_ok(wkv, E, rank + g_.rope_dim, R)) {
            namespace q8 = basalt::prefill::q8;
            q8::quantize(xn_, R, E, E, xq_xn_, stream_);
            xq_n_q8p_ = true;
            xq_n_type_ = -1;
            if (wgate && q8_ok(wgate, E, H * g_.v_dim, R)) {
                const q8::Segment segs[3] = {
                    {static_cast<const int8_t*>(wqa->ptr), g_.q_lora, q8_sc_get(wqa, E, g_.q_lora), qa_, g_.q_lora},
                    {static_cast<const int8_t*>(wkv->ptr), rank + g_.rope_dim, q8_sc_get(wkv, E, rank + g_.rope_dim), kvraw_, rank + g_.rope_dim},
                    {static_cast<const int8_t*>(wgate->ptr), H * g_.v_dim, q8_sc_get(wgate, E, H * g_.v_dim), gate_, H * g_.v_dim},
                };
                q8::gemm_segmented(segs, 3, E, xq_xn_, R, q8::Epilogue::Store, stream_);
                gate_done = true;
            } else {
                const q8::Segment segs[2] = {
                    {static_cast<const int8_t*>(wqa->ptr), g_.q_lora, q8_sc_get(wqa, E, g_.q_lora), qa_, g_.q_lora},
                    {static_cast<const int8_t*>(wkv->ptr), rank + g_.rope_dim, q8_sc_get(wkv, E, rank + g_.rope_dim), kvraw_, rank + g_.rope_dim},
                };
                q8::gemm_segmented(segs, 2, E, xq_xn_, R, q8::Epilogue::Store, stream_);
            }
            bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
            gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
        } else {
            gemm_n(wqa, qa_, g_.q_lora, R);
            bk::rms_norm_rows(qa_, F(l, "attn_q_a_norm.weight"), qan_, R, g_.q_lora, g_.rms_eps, stream_);
            gemm(T(l, "attn_q_b.weight"), qan_, q_, g_.q_lora, H * g_.qk_dim, R);
            gemm_n(wkv, kvraw_, rank + g_.rope_dim, R);
        }
    }
    if (!(phases & (kCells | kOutput | kAttend))) return true;
    // the cells each row attends
    int32_t* meta = meta_h_ + ((size_t) l * steps_ + step) * 4 * arows_;   // firsts, counts, fill, positions
    int32_t *firsts = meta, *counts = meta + arows_, *fill = meta + 2 * arows_, *posv = meta + 3 * arows_;
    bool selecting = false;
    std::vector<int> pools_of(R, 0);
    const int keep = g_.idx_top_k / g_.idx_pool - (g_.idx_select_tail ? 1 : 0);
    if ((phases & kCells) && (phases & kDevMeta) && swa) {
        swa_meta(pos_d_, R, g_.window, arows_, meta_d_, stream_);
    } else if (phases & kCells) {   // the cells and positions: a window replays only what comes before and after
        for (int t = 0; t < R; ++t) posv[t] = (int32_t) row_pos(pos0, t);
        if (swa) {
            for (int t = 0; t < R; ++t) {
                const int64_t pos = posv[t], first = std::max<int64_t>(0, pos + 1 - g_.window);
                firsts[t] = (int32_t) first;
                counts[t] = (int32_t) (pos + 1 - first);
                fill[t] = 0;
            }
        } else {
            for (int t = 0; t < R; ++t) {
                const int64_t pos = posv[t];
                pools_of[(size_t) t] = (int) (pos / g_.idx_pool);   // complete groups before the row's own
                firsts[t] = 0;
                if (pools_of[(size_t) t] > keep) {
                    selecting = true;
                    counts[t] = keep * g_.idx_pool + (int32_t) (pos - (int64_t) pools_of[(size_t) t] * g_.idx_pool + 1);
                    fill[t] = 0;
                } else {
                    counts[t] = (int32_t) (pos + 1);
                    fill[t] = counts[t];
                }
            }
        }
        put_i32(meta_d_, meta, (size_t) 4 * arows_);
    }
    const int ring = swa ? swa_ring() : 0;
    const bool packed = !swa && kv_packed(a.row);
    // a prompt step of a window layer: more rows than its ring has room for beside the window, so each kSwaStep rows are
    // written and attended before the next (a row's cells and their order are the same: the bits are)
    const bool swa_steps = swa && !win(R) && R > kSwaStep && (phases & kCells) && (phases & kOutput) && !(phases & kTail);
    const float* kvn = F(l, "attn_kv_a_norm.weight");
    if (phases & kCells) {
    if (win(R)) {   // a window: the k_b product goes straight into qcur for Q8_0, or by the actual-type heads product then prepare
        const DevTensor* wkb = T(l, "attn_k_b.weight");
        if (wkb->type == 8) {   // the fused k_b product and query/cache rows in one launch (a segment's): Q8_0 rows only
            each_seg(pos0, R, [&](const Seg& sg) {
                uint8_t* cache = sg.s->cache_[(size_t) l];
                const int32_t* pos_d = meta_d_ + 3 * arows_ + sg.row0;
                const float *q = q_ + (size_t) sg.row0 * H * g_.qk_dim, *kv = kvraw_ + (size_t) sg.row0 * kRowWidth;
                float* qc = qcur_ + (size_t) sg.row0 * H * kRowWidth;
                if (packed) mla_query(wkb->ptr, q, kv, kvn, a, pos_d, sg.rows, ring, qc, cache, stream_);
                else if (f32()) mla_query(wkb->ptr, q, kv, kvn, a, pos_d, sg.rows, ring, qc, (float*) cache, stream_);
                else mla_query(wkb->ptr, q, kv, kvn, a, pos_d, sg.rows, ring, qc, (uint16_t*) cache, stream_);
            });
        } else {   // Q5_1/Q6_K etc.: dtype-correct heads product, then the unfused prepare over sg.s's cache
            heads_product(wkb, q_, g_.qk_dim, H * g_.qk_dim, H, rank, a.nope, R, qabs_);
            each_seg(pos0, R, [&](const Seg& sg) {
                uint8_t* cache = sg.s->cache_[(size_t) l];
                const int32_t* pos_d = meta_d_ + 3 * arows_ + sg.row0;
                const float *q = q_ + (size_t) sg.row0 * H * g_.qk_dim, *qa = qabs_ + (size_t) sg.row0 * H * rank;
                const float* kv = kvraw_ + (size_t) sg.row0 * kRowWidth;
                float* qc = qcur_ + (size_t) sg.row0 * H * kRowWidth;
                if (packed) mla_prepare(q, qa, kv, kvn, a, pos_d, sg.rows, ring, qc, cache, stream_);
                else if (f32()) mla_prepare(q, qa, kv, kvn, a, pos_d, sg.rows, ring, qc, (float*) cache, stream_);
                else mla_prepare(q, qa, kv, kvn, a, pos_d, sg.rows, ring, qc, (uint16_t*) cache, stream_);
            });
        }
    } else {
        uint8_t* cache = cache_[(size_t) l];
        heads_product(T(l, "attn_k_b.weight"), q_, g_.qk_dim, H * g_.qk_dim, H, rank, a.nope, R, qabs_);
        if (swa_steps) {}   // the window layer's rows go into its ring a piece at a time, each attended at once (below)
        else if (packed) mla_prepare(q_, qabs_, kvraw_, kvn, a, (int) pos0, R, ring, qcur_, cache, stream_);
        else if (f32()) mla_prepare(q_, qabs_, kvraw_, kvn, a, (int) pos0, R, ring, qcur_, (float*) cache, stream_);
        else mla_prepare(q_, qabs_, kvraw_, kvn, a, (int) pos0, R, ring, qcur_, (uint16_t*) cache, stream_);
    }
    if (diag(l) && f32() && !swa) {   // the inputs of the attention, for the reference's tensors (fp32 caches only)
        const uint8_t* cache = cache_[(size_t) l];
        diag_sync();
        dump("q_resid-" + std::to_string(l), qan_, (int64_t) R * g_.q_lora);
        std::vector<float> rows((size_t) R * kRowWidth), lat((size_t) R * rank), pe((size_t) R * g_.rope_dim), qp((size_t) R * H * g_.rope_dim),
                           qc((size_t) R * H * kRowWidth);
        basalt::core::device_copy(rows.data(), (const float*) cache + (size_t) pos0 * kRowWidth, rows.size() * 4, cudaMemcpyDeviceToHost);
        basalt::core::device_copy(qc.data(), qcur_, qc.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < R; ++t) {
            for (int c = 0; c < rank; ++c) lat[(size_t) t * rank + c] = rows[(size_t) t * kRowWidth + c];
            for (int c = 0; c < g_.rope_dim; ++c) pe[(size_t) t * g_.rope_dim + c] = rows[(size_t) t * kRowWidth + rank + c];
            for (int h = 0; h < H; ++h)
                for (int c = 0; c < g_.rope_dim; ++c) qp[((size_t) t * H + h) * g_.rope_dim + c] = qc[((size_t) t * H + h) * kRowWidth + rank + c];
        }
        auto put = [&](const std::string& n, const std::vector<float>& v) {
            std::FILE* f = std::fopen((m_.diag_dump() + "/" + n + ".f32").c_str(), "ab");
            if (f) { std::fwrite(v.data(), 4, v.size(), f); std::fclose(f); }
        };
        put("kv_cmpr-" + std::to_string(l), lat);
        put("k_pe-" + std::to_string(l), pe);
        put("q_pe-" + std::to_string(l), qp);
    }
    if (!swa) {
        indexer(l, pos0, R, selecting, pools_of, err);
        each_seg(pos0, R, [&](const Seg& sg) {   // DFLY HOOK: each row's selection, for its conversation's drafter
            for (int t = sg.row0; t < sg.row0 + sg.rows; ++t) {
                const bool sel = pools_of[(size_t) t] > keep;
                sg.s->dfly_.selection(l, t - sg.row0, sel ? icells_ + (size_t) t * cells_stride_ : nullptr, sel ? counts[t] : -1, stream_);
            }
        });
    }
    }
    if (!(phases & (kOutput | kAttend))) return true;
    if (swa_steps) {
        const float* sinks = F(l, "attn_sinks.weight");
        uint8_t* cache = cache_[(size_t) l];
        for (int s0 = 0; s0 < R; s0 += kSwaStep) {
            const int n = std::min(kSwaStep, R - s0);
            const float *q = q_ + (size_t) s0 * H * g_.qk_dim, *qa = qabs_ + (size_t) s0 * H * rank, *kv = kvraw_ + (size_t) s0 * kRowWidth;
            float* qc = qcur_ + (size_t) s0 * H * kRowWidth;
            if (f32()) mla_prepare(q, qa, kv, kvn, a, (int) pos0 + s0, n, ring, qc, (float*) cache, stream_);
            else mla_prepare(q, qa, kv, kvn, a, (int) pos0 + s0, n, ring, qc, (uint16_t*) cache, stream_);
            RowSpans rs;
            rs.firsts = meta_d_ + s0;
            rs.counts = meta_d_ + arows_ + s0;
            float* ol = olat_ + (size_t) s0 * H * rank;
            if (f32()) mla_attend(qc, (const float*) cache, rs, n, sinks, a, ring, max_cells(l), attw_, ol, stream_);
            else mla_attend(qc, (const uint16_t*) cache, rs, n, sinks, a, ring, max_cells(l), attw_, ol, stream_);
        }
    } else if (!(phases & kTail)) {   // each segment over its own cache
        const float* sinks = F(l, "attn_sinks.weight");
        each_seg(pos0, R, [&](const Seg& sg) {
            const uint8_t* cache = sg.s->cache_[(size_t) l];
            RowSpans rs;
            rs.firsts = meta_d_ + sg.row0;
            rs.counts = meta_d_ + arows_ + sg.row0;
            if (!swa) {
                rs.cells = icells_ + (size_t) sg.row0 * cells_stride_;
                rs.cells_stride = cells_stride_;
                rs.fill = meta_d_ + 2 * arows_ + sg.row0;
            }
            const float* qc = qcur_ + (size_t) sg.row0 * H * kRowWidth;
            float* ol = olat_ + (size_t) sg.row0 * H * rank;
            if (packed) mla_attend(qc, cache, rs, sg.rows, sinks, a, ring, max_cells(l), attw_, ol, stream_);
            else if (f32()) mla_attend(qc, (const float*) cache, rs, sg.rows, sinks, a, ring, max_cells(l), attw_, ol, stream_);
            else mla_attend(qc, (const uint16_t*) cache, rs, sg.rows, sinks, a, ring, max_cells(l), attw_, ol, stream_);
        });
    }
    if (!(phases & kOutput)) return true;
    heads_product(T(l, "attn_v_b.weight"), olat_, rank, H * rank, H, g_.v_dim, rank, R, vout_);
    if (diag(l)) dump("attn_kqv-" + std::to_string(l), vout_, (int64_t) R * H * g_.v_dim);
    if (!gate_done) gemm_n(T(l, "attn_gate.weight"), gate_, H * g_.v_dim, R);   // xn_ as the query phase quantized it
    const DevTensor* wout = T(l, "attn_output.weight");
    if (!win(R) && !diag(l) && R <= arows_ && q8_ok(wout, H * g_.v_dim, E, R)) {
        namespace q8 = basalt::prefill::q8;
        mul_sigmoid_q8_planes(gate_, vout_, R, H * g_.v_dim, mmq_xq_, stream_);
        q8::gemm(static_cast<const int8_t*>(wout->ptr), q8_sc_get(wout, H * g_.v_dim, E),
                 E, H * g_.v_dim, mmq_xq_, R, attn_raw_, E, q8::Epilogue::Store, stream_);
    } else if (!(win(R) && !diag(l) && wout->q8_planes && !wout->q8_planes_total &&
                 try_output_q8(wout->ptr, gate_, vout_, q8_, attn_raw_, R, H * g_.v_dim, E, stream_))) {
        mul_sigmoid(gate_, vout_, R * H * g_.v_dim, stream_);
        if (diag(l)) dump("attn_gated-" + std::to_string(l), vout_, (int64_t) R * H * g_.v_dim);
        gemm(wout, vout_, attn_raw_, H * g_.v_dim, E, R);
    }
    if (phases & kRaw) return true;
    bk::rms_norm_rows(attn_raw_, F(l, "post_attention_norm.weight"), attn_, R, E, g_.rms_eps, stream_);
    if (diag(l)) dump("attn_out-" + std::to_string(l), attn_, (int64_t) R * E);
    return true;
}

void Session::indexer(int l, int64_t pos0, int R, bool selecting, const std::vector<int>& pools_of, std::string&) {
    const int D = g_.idx_dim, P = g_.idx_pool, E = g_.n_embd;
    IndexerArgs a;
    a.heads = g_.idx_heads;
    a.dim = D;
    a.pool = P;
    a.rope_base = g_.rope_base;
    a.eps = g_.rms_eps;
    a.cell_rope = rope_on_ ? rope_dev_ : nullptr;   // [vision]
    a.sec_h = kMropeH;
    a.sec_w = kMropeW;
    gemm_n(T(l, "indexer.attn_k.weight"), ik_, D, R);
    bk::rms_norm_rows(ik_, F(l, "indexer.k_norm.weight"), ikn_, R, D, g_.rms_eps, stream_);
    gemm(T(l, "indexer_compressor_value.weight"), ikn_, ivt_, D, D, R);
    gemm(T(l, "indexer_compressor_gate.weight"), ikn_, igt_, D, D, R);
    // each segment's rows into its ring of the last positions, at cell pos % kRawRing (one wrap at most), and the pooled keys
    // of the groups whose last position is among them; a prompt step's rows kSwaStep at a time (the ring's room)
    each_seg(pos0, R, [&](const Seg& sg) {
        Session& c = *sg.s;
        for (int k0 = 0; k0 < sg.rows; k0 += kSwaStep) {
            const int rows = std::min(kSwaStep, sg.rows - k0);
            const int64_t s0 = (sg.pos0 + k0) % kRawRing;
            const int n1 = (int) std::min<int64_t>(rows, kRawRing - s0);
            const size_t at = (size_t) (sg.row0 + k0) * D;
            for (auto [src, dst] : {std::pair<const float*, float*>{ivt_ + at, c.ival_[(size_t) l]}, {igt_ + at, c.igate_[(size_t) l]}}) {
                cudaMemcpyAsync(dst + (size_t) s0 * D, src, (size_t) n1 * D * 4, cudaMemcpyDeviceToDevice, stream_);
                if (n1 < rows) cudaMemcpyAsync(dst, src + (size_t) n1 * D, (size_t) (rows - n1) * D * 4, cudaMemcpyDeviceToDevice, stream_);
            }
            const int64_t p0 = sg.pos0 + k0, last = p0 + rows - 1;
            const int64_t g0 = p0 >= 3 ? (p0 - 3 + P - 1) / P : 0, g1 = last >= 3 ? (last - 3) / P : -1;
            if (g1 >= g0) idx_pool(c.ival_[(size_t) l], c.igate_[(size_t) l], F(l, "indexer_compressor_ape.weight"), F(l, "indexer_compressor_norm.weight"),
                                   a, kRawRing, (int) (g0 * P), (int) (g1 - g0 + 1), c.ipool_[(size_t) l], stream_);
        }
    });
    if (!selecting) return;
    const int keep = g_.idx_top_k / P - (g_.idx_select_tail ? 1 : 0);
    gemm(T(l, "indexer.attn_q_b.weight"), qan_, iq_, g_.q_lora, a.heads * D, R);
    each_seg(pos0, R, [&](const Seg& sg) { idx_rope_heads(iq_ + (size_t) sg.row0 * a.heads * D, a, (int) sg.pos0, sg.rows, stream_); });
    f32_gemm_rows(xn_, F(l, "indexer.proj.weight"), a.heads, E, 1.0f / std::sqrt((float) (D * a.heads)), R, iw_, stream_);
    // each segment's rows that select over its own pooled keys, kIdxRows at a time
    const int max_stride = (int) (m_.context() / P + 1);
    each_seg(pos0, R, [&](const Seg& sg) {
        for (int t0 = sg.row0; t0 < sg.row0 + sg.rows; t0 += kIdxRows) {
            const int n = std::min(kIdxRows, sg.row0 + sg.rows - t0);
            int32_t meta[kIdxRows * 3];
            int max_pool = 0;
            for (int i = 0; i < n; ++i) {
                const int pools = pools_of[(size_t) (t0 + i)], tail0 = pools * P;
                meta[i * 3] = pools;
                meta[i * 3 + 1] = tail0;
                meta[i * 3 + 2] = (int) (sg.pos0 + (t0 - sg.row0) + i - tail0 + 1);
                max_pool = std::max(max_pool, pools);
            }
            if (max_pool <= keep) continue;
            const int row_stride = std::min(max_stride, (max_pool + 3) & ~3);   // rows packed to this step's pools
            put_i32(iidx_meta_, meta, (size_t) n * 3);
            idx_scores_rows(iq_ + (size_t) t0 * a.heads * D, iw_ + (size_t) t0 * a.heads, sg.s->ipool_[(size_t) l], iidx_meta_, max_pool, n, a, iscore_, row_stride, stream_);
            idx_select_rows(iscore_, row_stride, iidx_meta_, n, keep, P, icells_ + (size_t) t0 * cells_stride_, cells_stride_, stream_);
        }
    });
}

}  // namespace basalt::models::hy4flash
