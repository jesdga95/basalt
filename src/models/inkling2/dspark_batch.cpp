// src/models/inkling2/dspark_batch.cpp - the DSpark drafter's multi-session batch and its flags.
#include "basalt/core/device_copy.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/dspark_internal.hpp"
#include "models/inkling2/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

}  // namespace

// ---- multi-session batched DSpark commit & draft --------------------------------------------------------------------------

DsparkBatch::DsparkBatch() = default;

DsparkBatch::~DsparkBatch() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkBatch::dev(size_t bytes, bool& ok) {
    void* p = nullptr;
    if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool DsparkBatch::init(const DsparkWeights* w, int max_sessions, int max_rows, int tap_rows, float* tap, int64_t context,
                       std::string& err) {
    if (!w || max_sessions <= 1) return true;
    if (w->df2) {
        df2_ = std::make_unique<Dflash2Batch>();
        return df2_->init(w->df2.get(), max_sessions, max_rows, tap_rows, tap, err);
    }
    const DsparkGeometry& d = w->geo;
    const size_t E = kE, V = (size_t) w->n_vocab, ff = (size_t) d.n_ff;
    const int S = std::min(max_sessions, kMaxDraftSessions);
    const int S_all = std::max(S, std::min(max_sessions, (int) bk::kWindowSegsMax));
    const int max_dr_rows = std::max(S * kDsDrafts, S_all * kBatchDrafts);
    const int CR = 64;
    bool ok = true;
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };
    max_sessions_ = S;
    max_all_sessions_ = S_all;
    max_dr_rows_ = max_dr_rows;
    max_rows_ = max_rows;
    tap_rows_ = std::max(tap_rows, kSlice);
    tap_ = tap;
    // commit_batch scratch
    c_mix_ = f((size_t) 3 * max_rows * E);
    c_kb_ = f((size_t) max_rows * kKV);
    c_vb_ = f((size_t) max_rows * kKV);
    c_act_ = dev(bk::native_q8_1_bytes(kE, max_rows), ok);
    // block chunk scratch
    x_ = f((size_t) CR * E);
    h_ = f((size_t) CR * E);
    q_ = f((size_t) CR * kQ);
    kb_ = f((size_t) CR * kKV);
    vb_ = f((size_t) CR * kKV);
    qr_ = f((size_t) CR * kQ);
    attn_ = f((size_t) CR * kQ);
    act_a_ = dev(bk::wgemm::act_bytes(kQ), ok);
    act_h_ = dev(bk::wgemm::act_bytes((int64_t) ff), ok);
    {
        size_t pf = 0, tk = 0;
        ws_need(d, pf, tk);
        ws_.partial = f(std::max<size_t>(pf, 1));
        ws_.tickets = (int32_t*) dev(std::max<size_t>(tk, 1) * 4, ok);
        ws_.partial_floats = pf;
        ws_.tickets_n = tk;
    }
    att_cells_ = std::max(ring_cells(d), full_cells(context));
    att_scr_ = f(bk::gqa_decode_scratch_floats(att_cells_, CR, kHeads, kHeadDim));
    // head batch scratch: per-draft-row buffers hold max_dr_rows rows (a pass of draft()); per-slot state holds S_all slots
    hd_ = f((size_t) max_dr_rows * E);
    hq_ = dev(bk::native_q8_1_bytes(kE, max_dr_rows), ok);
    head_cols_ = dev(dspark_head_base_cols_bytes(max_dr_rows), ok);
    approx_ = f((size_t) max_dr_rows * dspark_screen_rows((int64_t) V));
    ctx_h_ = f((size_t) max_dr_rows * kDsRnn);
    ctx_f_ = f((size_t) S_all * kDsRnn);
    state_ = f((size_t) S_all * 2 * kDsRank);
    latent_ = f((size_t) S_all * kDsRank);
    lat_q_ = dev(bk::native_q8_1_bytes(kDsRank, max_dr_rows), ok);
    h_eff_q_ = dev(bk::native_q8_1_bytes(kE, S_all), ok);
    head_scr_stride_ = (dspark_head_scratch_bytes((int64_t) V) + 255) & ~(size_t) 255;
    head_scr_ = dev((size_t) S_all * head_scr_stride_, ok);
    lat_cols_ = dev(dspark_head_step_cols_bytes(S_all), ok);
    prev_ = (int32_t*) dev((size_t) S_all * 4, ok);
    w1_row_ = (uint16_t*) dev((size_t) S_all * kDsRank * 2, ok);
    frc_ = f((size_t) S_all * E);
    ids_d_ = (int32_t*) dev((size_t) S_all * kDsBlock * 4, ok);
    conf_d_ = f((size_t) S_all * kDsBlock);
    meta_d_ = (int32_t*) dev((size_t) S_all * 2 * 4, ok);
    if (ok && cudaMallocHost((void**) &meta_h_, (size_t) S_all * 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &ids_h_, (size_t) S_all * kDsBlock * 4) != cudaSuccess) ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (ok && cudaMallocHost((void**) &conf_h_, (size_t) S_all * kDsBlock * 4) != cudaSuccess) ok = false;
    if (conf_h_) pinned_.push_back(conf_h_);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the batched drafter";
        return false;
    }
    w_ = w;
    return true;
}

void DsparkBatch::commit(DsparkHook* const* hooks, int n_seg, const bk::WindowSegs* at_d, const int32_t* pos_d, int rows,
                         void* stream) {
    if (df2_) {
        if (rows <= 0 || n_seg <= 0) return;
        Dflash2Hook* dh[bk::kWindowSegsMax] = {};
        for (int i = 0; i < n_seg; ++i) dh[i] = hooks[i]->df2_.get();
        df2_->commit(dh, n_seg, at_d, pos_d, rows, stream);
        return;
    }
    if (!w_ || rows <= 0 || n_seg <= 0) return;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    DsCommitSegs segs;
    segs.at_d = at_d;
    for (int i = 0; i < n_seg; ++i) segs.fr[i] = hooks[i]->fr_;
    dspark_mix_batch(tap_, (int64_t) tap_rows_ * kE, rows, ma, c_mix_, (int64_t) rows * kE, pos_d, segs, kFrRing, stream);
    for (int l = 0; l < d.n_layers; ++l) {
        const DsparkLayer& L = w_->layer[(size_t) l];
        const int64_t cap = hooks[0]->cache_[(size_t) l].cap;
        for (int i = 0; i < n_seg; ++i) DsparkHook::put_cache(hooks[i]->cache_[(size_t) l], i, segs.k, segs.v, segs.ks, segs.vs);
        bk::native_quantize_q8_1(c_mix_ + (size_t) l * rows * kE, c_act_, kE, rows, stream);
        bk::native_q8_planes_mmvq(L.k_ctx_p, c_act_, c_kb_, kE, kKV, rows, stream);
        bk::native_q8_planes_mmvq(L.v_ctx_p, c_act_, c_vb_, kE, kKV, rows, stream);
        dspark_kv_commit_batch(c_kb_, c_vb_, L.k_ctx_norm, d.rms_eps, d.rope_base, pos_d, rows, segs, cap, stream);
    }
}

model::Result DsparkBatch::draft(DsparkHook* const* hooks, const int32_t* anchors, const int64_t* pos, const int* n,
                                 int count, void* stream) {
    if (df2_) {
        if (count <= 0) return {};
        if (count > (int) bk::kWindowSegsMax) {
            for (int i = 0; i < count; ++i)
                if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
            return {};
        }
        Dflash2Hook* dh[bk::kWindowSegsMax] = {};
        for (int i = 0; i < count; ++i) dh[i] = hooks[i]->df2_.get();
        return df2_->draft(dh, anchors, pos, n, count, stream);
    }
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (count <= 0) return {};
    if (count > max_all_sessions_) {
        for (int i = 0; i < count; ++i)
            if (model::Result r = hooks[i]->draft_begin(anchors[i], pos[i], n[i], stream); !r.ok()) return r;
        return {};
    }
    DsparkHook* act[bk::kWindowSegsMax] = {};
    int act_n[bk::kWindowSegsMax] = {};
    int64_t act_pos[bk::kWindowSegsMax] = {};
    int B = 0, n_max = 0;
    for (int i = 0; i < count; ++i) {
        DsparkHook& hk = *hooks[i];
        hk.pending_ = 0;
        hk.drawn_active_ = false;
        hk.drawn_n_ = 0;
        hk.batch_owner_ = nullptr;
        hk.batch_slot_ = -1;
        hk.draft_stream_ = nullptr;
        const int ni = std::min(n[i], kDsDrafts);
        const int64_t pi = pos[i];
        if (ni < 1 || pi < 1 || pi - 1 >= hk.hi_ || pi - 1 < std::max(hk.lo_, hk.hi_ - kFrRing) ||
            pi + kDsBlock > hk.backed_cells_)
            continue;
        if (hk.dump_) {
            for (int j = 0; j < count; ++j)
                if (model::Result r = hooks[j]->draft_begin(anchors[j], pos[j], n[j], stream); !r.ok()) return r;
            return {};
        }
        meta_h_[2 * B] = anchors[i];
        meta_h_[2 * B + 1] = (int32_t) pi;
        act[B] = &hk;
        act_n[B] = ni;
        act_pos[B] = pi;
        n_max = std::max(n_max, ni);
        ++B;
    }
    if (B == 0) return {};
    if (B == 1) return act[0]->draft_begin(meta_h_[0], act_pos[0], act_n[0], stream);
    const DsparkWeights& w = *w_;
    const DsparkGeometry& d = w.geo;
    const cudaStream_t st = (cudaStream_t) stream;
    cudaMemcpyAsync(meta_d_, meta_h_, (size_t) B * 2 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    try {
        bk::PdlScope pdl(true);
        const int step_B = (B * n_max <= max_dr_rows_) ? B : max_sessions_;
        for (int b0 = 0; b0 < B; b0 += step_B) {
            const int cb = std::min(step_B, B - b0);
            int sub_nmax = 1;
            for (int i = 0; i < cb; ++i) sub_nmax = std::max(sub_nmax, act_n[b0 + i]);
            // a block of the anchor and as many masks as drafts are wanted: its attention sees only these rows (the drafts
            // then differ from a whole block's), and a chunk holds as many blocks as its rows take
            const int blk = sub_nmax + 1;
            const int chunk_slots = std::min(cb, kChunkSlots * kDsBlock / blk);
            for (int s0 = 0; s0 < cb; s0 += chunk_slots) {
                const int cn = std::min(chunk_slots, cb - s0);
                const int R = cn * blk;
                DsBatchFr frs;
                for (int c = 0; c < cn; ++c) frs.fr[c] = act[b0 + s0 + c]->fr_;
                dspark_block_inputs_batch(w.embedding, meta_d_ + 2 * (b0 + s0), w.embed_norm, d.rms_eps, w.mask, blk, cn, x_,
                                          prev_ + (b0 + s0), state_ + (size_t) (b0 + s0) * 2 * kDsRank, frs, kFrRing,
                                          frc_ + (size_t) (b0 + s0) * kE, w.w1, w1_row_ + (size_t) (b0 + s0) * kDsRank, st);
                for (int l = 0; l < d.n_layers; ++l) {
                    const DsparkLayer& L = w.layer[(size_t) l];
                    const float* sc = L.fp4_scale;
                    wg::norm_pack(x_, L.attn_norm, d.rms_eps, kE, R, act_a_, nullptr, st);
                    wg::Call qkv;
                    qkv.fmt = wg::Format::Nvfp4;
                    qkv.K = kE;
                    qkv.n = 3;
                    qkv.m[0] = mat(L.wq, kQ, sc + 0, q_, kQ);
                    qkv.m[1] = mat(L.wk, kKV, sc + 1, kb_, kKV);
                    qkv.m[2] = mat(L.wv, kKV, sc + 2, vb_, kKV);
                    wg::gemm(qkv, act_a_, R, ws_, st);
                    DsBatchKv kv;
                    bk::GqaWindowSeg gsegs[bk::kWindowSegsMax] = {};
                    int64_t max_cells = 0;
                    const int64_t cap = act[b0 + s0]->cache_[(size_t) l].cap;
                    const bool ring = act[b0 + s0]->cache_[(size_t) l].ring;
                    for (int c = 0; c < cn; ++c) {
                        const DsparkHook::Cache& cc = act[b0 + s0 + c]->cache_[(size_t) l];
                        DsparkHook::put_cache(cc, c, kv.k, kv.v, kv.ks, kv.vs);
                        const int64_t p0 = act_pos[b0 + s0 + c];
                        const int64_t win = ring ? (int64_t) d.window + 1 : p0 + blk;
                        const int64_t cells = p0 + blk - std::max<int64_t>(0, p0 - win + 1) + 64;
                        max_cells = std::max(max_cells, std::min(att_cells_, cells));
                        gsegs[c] = {cc.k, cc.v, p0, blk, p0 + blk, win, cc.cap, true, cc.q8};
                    }
                    dspark_block_qk_prep_batch(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, d.rope_base, meta_d_ + 2 * (b0 + s0),
                                               blk, cn, qr_, kv, cap, st);
                    bk::gqa_window_attn_segs(qr_, kHeads, kKvHeads, kHeadDim, gsegs, cn, att_scr_, max_cells, attn_, st);
                    wg::pack(attn_, kQ, kQ, R, act_a_, st);
                    wg::Call o;
                    o.fmt = wg::Format::Nvfp4;
                    o.K = kQ;
                    o.epi = wg::Epilogue::Add;
                    o.m[0] = mat(L.wo, kE, sc + 3, x_, kE);
                    wg::gemm(o, act_a_, R, ws_, st);
                    wg::norm_pack(x_, L.post_norm, d.rms_eps, kE, R, act_a_, nullptr, st);
                    wg::Call gu;
                    gu.fmt = wg::Format::Nvfp4;
                    gu.K = kE;
                    gu.n = 2;
                    gu.epi = wg::Epilogue::SwiGLU;
                    gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
                    gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
                    gu.act_out = act_h_;
                    wg::gemm(gu, act_a_, R, ws_, st);
                    wg::Call dn;
                    dn.fmt = wg::Format::Nvfp4;
                    dn.K = d.n_ff;
                    dn.epi = wg::Epilogue::Add;
                    dn.m[0] = mat(L.down, kE, sc + 6, x_, kE);
                    wg::gemm(dn, act_h_, R, ws_, st);
                }
                bk::rms_norm_rows(x_, w.norm, R, kE, d.rms_eps, h_, st);
                dspark_pack_draft_rows(h_, blk, cn, s0, sub_nmax, hd_, st);
            }
            const DsHead head = w.head_args();
            const size_t lq_row_b = bk::native_q8_1_bytes(kDsRank, 1);
            bk::native_quantize_q8_1(hd_, hq_, kE, cb * sub_nmax, st);
            dspark_head_base_batch(head, hq_, cb, sub_nmax, head_cols_, approx_, st);
            bk::bf16_gemv_fp32_mmvf_cols(hd_, w.w_h, ctx_h_, kE, kDsRnn, cb * sub_nmax, st);
            bk::bf16_gemv_fp32_mmvf_cols(frc_ + (size_t) b0 * kE, w.w_f, ctx_f_ + (size_t) b0 * kDsRnn, kE, kDsRnn, cb, st);
            for (int i = 0; i < sub_nmax; ++i) {
                void* lq_step = static_cast<char*>(lat_q_) + (size_t) i * cb * lq_row_b;
                float* lat_step = latent_ + (size_t) b0 * kDsRank;
                dspark_markov_step_batch(ctx_h_, ctx_f_ + (size_t) b0 * kDsRnn, w.rnn_b, w.w_sp,
                                         w1_row_ + (size_t) b0 * kDsRank, state_ + (size_t) b0 * 2 * kDsRank,
                                         i, sub_nmax, cb, lat_step, st, lq_step);
                dspark_combine_h_batch(hd_, lat_step, w.out_w, w.out_b, i, sub_nmax, cb, h_eff_q_, st);
                dspark_head_pick_batch(head, hq_, lq_step, approx_, i, sub_nmax, cb, lat_cols_, head_scr_, head_scr_stride_, prev_ + b0,
                                       ids_d_ + (size_t) b0 * kDsBlock, conf_d_ + (size_t) b0 * kDsBlock, w.w1,
                                       w1_row_ + (size_t) b0 * kDsRank, st, h_eff_q_);
            }
        }
        cudaMemcpyAsync(ids_h_, ids_d_, (size_t) B * kDsBlock * 4, cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(conf_h_, conf_d_, (size_t) B * kDsBlock * 4, cudaMemcpyDeviceToHost, st);
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    sync_stream_ = stream;
    synced_ = false;
    for (int b = 0; b < B; ++b) {
        act[b]->pending_ = act_n[b];
        act[b]->batch_owner_ = this;
        act[b]->batch_slot_ = b;
    }
    return {};
}

model::Result DsparkBatch::take(int slot, int pending, int32_t* ids, float* conf, int max_n, int& n) {
    if (df2_) return df2_->take(slot, pending, ids, conf, max_n, n);
    n = 0;
    if (!synced_) {
        if (cudaStreamSynchronize((cudaStream_t) sync_stream_) != cudaSuccess)
            return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
        synced_ = true;
    }
    n = std::min(pending, max_n);
    const int32_t* si = ids_h_ + (size_t) slot * kDsBlock;
    const float* sc = conf_h_ + (size_t) slot * kDsBlock;
    for (int i = 0; i < n; ++i) {
        ids[i] = si[i];
        conf[i] = sc[i];
    }
    return {};
}

// ---- flags ----------------------------------------------------------------------------------------------------------------

bool dspark_parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o) {
    if (a == "--spec") {
        o.spec = std::atoi(args.next("--spec"));
        o.spec_given = true;
    } else if (a == "--suffix-draft") {
        o.suffix_draft = std::atoi(args.next("--suffix-draft"));
    } else if (a == "--draft-log") {
        core::diagnostics().draft_log = args.next("--draft-log");
    } else if (a == "--draft-vocab") {
        dflash2_vocab_file() = args.next("--draft-vocab");
    } else {
        return false;
    }
    return true;
}

void dspark_finish_flags(program::CommonOptions& o) {
    core::ModelFile file;
    std::string err;
    const core::Json* kv = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
    const bool present = kv != nullptr &&
                         (kv->get("inkling2.dspark.block_count") != nullptr || kv->get("inkling2.dflash2.block_count") != nullptr);
    // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it
    if (!o.spec_given) o.spec = present ? (o.suffix_draft > 0 ? kDecodeRows : kDsBlock) : 0;
    if (o.spec >= 2 && !present) {
        basalt::log::warn("basalt inkling2", "--spec %d off: the pack has no drafter", o.spec);
        o.spec = 0;
    }
}

}  // namespace basalt::models::inkling2
