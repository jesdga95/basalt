// src/models/inkling2/dspark_hook.cpp - the DSpark drafter's per-session hook.
#include "basalt/core/device_copy.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/dspark_internal.hpp"
#include "models/inkling2/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/pooled_kv.hpp"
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

constexpr int kDumpBlocks = 24;            // blocks --diag-dump writes

// a full layer's cell, K and V: fp16, or the int8 codes and their scales
uint64_t full_cell_bytes(bool int8) { return int8 ? 2 * ((uint64_t) kKV + kKvScaleBytes) : 2ull * kKV * 2; }

bk::RopeSpec rope_of(const DsparkGeometry& d) {
    bk::RopeSpec r;
    r.rot = kHeadDim;
    r.theta = d.rope_base;
    r.scaling.freq_base = d.rope_base;
    return r;
}

}  // namespace

// ---- the session's hook ---------------------------------------------------------------------------------------------------

DsparkHook::DsparkHook() = default;

DsparkHook::~DsparkHook() {
    for (cudaGraphExec_t g : g_stage_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_)
        if (g) cudaGraphExecDestroy(g);
    for (cudaGraphExec_t g : g_head_tail_)
        if (g) cudaGraphExecDestroy(g);
    if (dump_) {
        basalt::log::info("basalt inkling2", "--diag-dump: %lld drafts, %lld screened picks differ from the exact head's",
                          (long long) dump_drafts_, (long long) dump_differ_);
        std::fclose(dump_);
    }
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkHook::dev(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    const size_t aligned = (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
    if (slab_rem_ >= aligned) {
        void* p = slab_ptr_;
        slab_ptr_ += aligned;
        slab_rem_ -= aligned;
        return p;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    cudaMemset(p, 0, std::max<size_t>(bytes, 16));
    allocs_.push_back(p);
    return p;
}

bool DsparkHook::init(const DsparkWeights* w, const Geometry& g, int64_t context, int tap_rows, float* tap, const std::string& dump,
                      bool int8, std::string& err) {
    if (!w) return true;
    if (w->df2) {
        tap_rows_ = std::max(tap_rows, kSlice);
        context_ = context;
        tap_ = tap;
        df2_ = std::make_unique<Dflash2Hook>();
        return df2_->init(w->df2.get(), g, context, tap_rows, tap, err);
    }
    const DsparkGeometry& d = w->geo;
    const size_t E = kE;
    const auto* scr = w->ensure_shared_scratch(context, err);
    if (!scr) return false;
    bool ok = true;
    {
        auto align256 = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
        size_t need = align256(kFrRing * E * 4) + align256(2 * kDsRank * 4) + align256(kDsRank * 4) +
                      align256(4) + align256(kDsRank * 2) + align256(kDsBlock * 4) + align256(kDsBlock * 4) +
                      align256(E * 4) + align256(2 * 4) + align256(sizeof(DsDrawMeta)) +
                      2 * align256((size_t) kDsDrafts * kDsQMax * 4);
        for (int l = 0; l < d.n_layers; ++l) {
            const bool ring = d.swa[(size_t) l];
            if (ring) need += 2 * align256((size_t) ring_cells(d) * kKV * 2);
        }
        if (!dump.empty()) need += align256((size_t) kDsDrafts * (size_t) w->n_vocab * 4);
        void* slab = nullptr;
        if (cudaMalloc(&slab, need) != cudaSuccess) ok = false;
        else {
            cudaMemset(slab, 0, need);
            allocs_.push_back(slab);
            slab_ptr_ = static_cast<uint8_t*>(slab);
            slab_rem_ = need;
        }
    }
    auto f = [&](size_t n) { return (float*) dev(n * 4, ok); };
    tap_rows_ = std::max(tap_rows, kSlice);
    context_ = context;
    slot_.assign(g.visits.size(), -1);
    for (int k = 0; k + 1 < kDsTargets; ++k) slot_[(size_t) d.targets[(size_t) k]] = k;
    tap_ = tap;
    mix_ = scr->mix;
    fr_ = f(kFrRing * E);
    pos3_ = scr->pos3;
    ring_bounds_ = scr->ring_bounds;
    kb_ = scr->kb;
    vb_ = scr->vb;
    act_ = scr->act;
    int8_ = int8;
    cache_.assign((size_t) d.n_layers, Cache{});
    for (int l = 0; l < d.n_layers; ++l) {
        Cache& c = cache_[(size_t) l];
        c.ring = d.swa[(size_t) l];
        c.cap = c.ring ? ring_cells(d) : full_cells(context);
        const bool q8 = int8 && !c.ring;
        // K and V, or the int8 codes and their scales; a full layer's range reserved, backed as the target's caches grow
        const uint64_t cell[4] = {q8 ? (uint64_t) kKV : 2ull * kKV, q8 ? (uint64_t) kKV : 2ull * kKV, kKvScaleBytes, kKvScaleBytes};
        void* buf[4] = {};
        for (int j = 0; j < (q8 ? 4 : 2); ++j) {
            if (c.ring) {
                buf[j] = dev((size_t) c.cap * cell[j], ok);
                continue;
            }
            auto a = std::make_unique<core::ElasticArray>();
            if (ok && !a->open((uint64_t) c.cap * cell[j], err, 1)) ok = false;
            buf[j] = a->data();
            full_.push_back(std::move(a));
            full_cell_.push_back(cell[j]);
        }
        if (q8) {
            c.q8.k = (int8_t*) buf[0];
            c.q8.v = (int8_t*) buf[1];
            c.q8.ks = (uint16_t*) buf[2];
            c.q8.vs = (uint16_t*) buf[3];
        } else {
            c.k = (uint16_t*) buf[0];
            c.v = (uint16_t*) buf[1];
        }
    }
    count_backed();
    x_ = scr->x;
    h_ = scr->h;
    q_ = scr->q;
    qr_ = scr->qr;
    attn_ = scr->attn;
    act_a_ = scr->act_a;
    act_h_ = scr->act_h;
    ws_ = scr->ws;
    pos3b_ = scr->pos3b;
    att_cells_ = scr->att_cells;
    att_scr_ = scr->att_scr;
    approx_ = scr->approx;
    hq_ = scr->hq;
    ctx_h_ = scr->ctx_h;
    ctx_f_ = scr->ctx_f;
    state_ = f(2 * kDsRank);
    latent_ = f(kDsRank);
    lat_q_ = scr->lat_q;
    h_eff_q_ = scr->h_eff_q;
    head_scr_ = scr->head_scr;
    prev_ = (int32_t*) dev(4, ok);
    w1_row_ = (uint16_t*) dev(kDsRank * 2, ok);
    ids_d_ = (int32_t*) dev(kDsBlock * 4, ok);
    conf_d_ = f(kDsBlock);
    frc_ = f(E);
    meta_d_ = (int32_t*) dev(2 * 4, ok);
    draw_meta_d_ = (DsDrawMeta*) dev(sizeof(DsDrawMeta), ok);
    q_ids_d_ = (int32_t*) dev((size_t) kDsDrafts * kDsQMax * 4, ok);
    q_p_d_ = f((size_t) kDsDrafts * kDsQMax);
    if (ok && cudaMallocHost((void**) &meta_h_, 2 * 4) != cudaSuccess) ok = false;
    if (meta_h_) pinned_.push_back(meta_h_);
    if (ok && cudaMallocHost((void**) &draw_meta_h_, sizeof(DsDrawMeta)) != cudaSuccess) ok = false;
    if (draw_meta_h_) pinned_.push_back(draw_meta_h_);
    if (ok && (cudaMallocHost((void**) &ids_h_, kDsBlock * 4) != cudaSuccess ||
               cudaMallocHost((void**) &conf_h_, kDsBlock * 4) != cudaSuccess))
        ok = false;
    if (ids_h_) pinned_.push_back(ids_h_);
    if (conf_h_) pinned_.push_back(conf_h_);
    if (!dump.empty()) {
        dump_logits_ = f((size_t) kDsDrafts * (size_t) w->n_vocab);
        const std::string path = dump + "/dspark.bin";
        dump_ = std::fopen(path.c_str(), "wb");
        if (!dump_) basalt::log::warn("basalt inkling2", "--diag-dump: cannot write %s", path.c_str());
    }
    if (!ok) {
        err = "out of device memory for the drafter";
        return false;
    }
    w_ = w;
    return true;
}

void DsparkHook::put_cache(const Cache& c, int i, uint16_t** k, uint16_t** v, uint16_t** ks, uint16_t** vs) {
    k[i] = c.q8.k ? (uint16_t*) c.q8.k : c.k;
    v[i] = c.q8.k ? (uint16_t*) c.q8.v : c.v;
    ks[i] = c.q8.ks;
    vs[i] = c.q8.vs;
}

void DsparkHook::use_tap(float* tap, int rows) {
    tap_ = tap;
    tap_rows_ = rows;
    if (df2_) df2_->use_tap(tap, rows);
}

int DsparkHook::slot_of_visit(int visit) const {
    if (df2_) return df2_->slot_of_visit(visit);
    return w_ && visit >= 0 && visit < (int) slot_.size() ? slot_[(size_t) visit] : -1;
}

void DsparkHook::commit(const int32_t* pos_d, int rows, void* stream, int row0) {
    if (df2_) {
        df2_->commit(pos_d, rows, stream, row0);
        return;
    }
    if (!w_ || rows <= 0) return;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    for (int r0 = 0; r0 < rows; r0 += kSlice) {
        const int n = std::min(kSlice, rows - r0);
        dspark_mix(tap_ + (size_t) (row0 + r0) * kE, (int64_t) tap_rows_ * kE, n, ma, mix_, (int64_t) kSlice * kE, pos_d + r0, fr_, kFrRing,
                   pos3_, stream);
        for (int l = 0; l < d.n_layers; ++l) {
            const DsparkLayer& L = w_->layer[(size_t) l];
            const Cache& c = cache_[(size_t) l];
            DsCommitSegs segs;
            put_cache(c, 0, segs.k, segs.v, segs.ks, segs.vs);
            bk::native_quantize_q8_1(mix_ + (size_t) l * kSlice * kE, act_, kE, n, stream);
            bk::native_q8_planes_mmvq(L.k_ctx_p, act_, kb_, kE, kKV, n, stream);
            bk::native_q8_planes_mmvq(L.v_ctx_p, act_, vb_, kE, kKV, n, stream);
            dspark_kv_commit_batch(kb_, vb_, L.k_ctx_norm, d.rms_eps, d.rope_base, pos_d + r0, n, segs, c.cap, stream);
        }
    }
}

void DsparkHook::commit_prompt(const int32_t* pos_d, int rows, basalt::prefill::mmq::Context& mmq, const PromptScratch& s,
                               void* stream) {
    if (df2_) {
        df2_->commit_prompt(pos_d, rows, mmq, s, stream);
        return;
    }
    if (!w_ || rows <= 0) return;
    if (rows <= kSlice) {
        commit(pos_d, rows, stream);
        return;
    }
    (void) mmq;
    namespace pq8 = basalt::prefill::q8;
    const DsparkGeometry& d = w_->geo;
    DsMixArgs ma;
    ma.alpha = w_->alpha;
    for (int l = 0; l < d.n_layers; ++l) ma.norm[l] = w_->layer[(size_t) l].dflare_norm;
    ma.norm[kDsMixes - 1] = w_->markov_norm;
    ma.eps = d.rms_eps;
    const bk::RopeSpec rope = rope_of(d);
    dspark_mix(tap_, (int64_t) tap_rows_ * kE, rows, ma, s.mix, (int64_t) rows * kE, pos_d, fr_, kFrRing, s.pos3, stream);
    for (int l = 0; l < d.n_layers; ++l) {
        const DsparkLayer& L = w_->layer[(size_t) l];
        const Cache& c = cache_[(size_t) l];
        // A sliding-window layer only keeps its last c.cap cells; older rows of the chunk would be overwritten.
        const int keep = c.ring ? (int) std::min<int64_t>(rows, c.cap) : rows;
        const int r0 = rows - keep;
        const float* mix_l = s.mix + ((size_t) l * rows + r0) * kE;
        pq8::quantize(mix_l, keep, kE, kE, s.xq, stream);
        const pq8::Segment seg[2] = {
            {static_cast<const int8_t*>(L.k_ctx_p), kKV, L.k_ctx_sc_t, s.kb, kKV},
            {static_cast<const int8_t*>(L.v_ctx_p), kKV, L.v_ctx_sc_t, s.vb, kKV},
        };
        pq8::gemm_segmented(seg, 2, kE, s.xq, keep, pq8::Epilogue::Store, stream);
        bk::attn_qk_prepare(nullptr, s.kb, s.vb, nullptr, L.k_ctx_norm, d.rms_eps, rope, s.pos3 + (size_t) r0 * 3, keep, 0,
                            kKvHeads, nullptr, c.k, c.v, 0, stream, kHeadDim, false, c.cap, pos_d + r0, c.q8);
    }
}

void DsparkHook::note(int64_t pos0, int rows) {
    if (df2_) {
        df2_->note(pos0, rows);
        return;
    }
    if (!w_ || rows <= 0) return;
    if (pos0 > hi_ || pos0 + rows < lo_) lo_ = pos0;   // a gap or a jump back: the record starts again at this run
    else lo_ = std::min(lo_, pos0);
    hi_ = pos0 + rows;
    if (dump_) {   // 'C', pos0, rows, then each row's four features
        std::vector<float> h((size_t) kDsTargets * rows * kE), row((size_t) kDsTargets * kE);
        cudaDeviceSynchronize();
        for (int k = 0; k < kDsTargets; ++k)
            basalt::core::device_copy(h.data() + (size_t) k * rows * kE, tap(k), (size_t) rows * kE * 4, cudaMemcpyDeviceToHost);
        const int32_t n = rows;
        std::fputc('C', dump_);
        std::fwrite(&pos0, 8, 1, dump_);
        std::fwrite(&n, 4, 1, dump_);
        for (int r = 0; r < rows; ++r) {
            for (int k = 0; k < kDsTargets; ++k) std::memcpy(&row[(size_t) k * kE], &h[((size_t) k * rows + r) * kE], kE * 4);
            std::fwrite(row.data(), 4, row.size(), dump_);
        }
    }
}

// The block's stage k (0 .. layers): the post-attention half of layer k - 1 (k > 0), then the pre-attention half of layer k
// (k < layers) or the final norm and the head's `n` drafts (k = layers). Everything a stage reads of the block's anchor and
// position is on the device (meta_d_), so a stage is captured once and replayed.
void DsparkHook::stage(int k, int n, void* stream) {
    bk::PdlScope pdl(true);   // each kernel may start while the one before it finishes: a product stages its first weights
    const DsparkWeights& w = *w_;
    const DsparkGeometry& d = w.geo;
    if (k == 0) dspark_block_inputs(w.embedding, meta_d_, w.embed_norm, d.rms_eps, w.mask, kDsBlock, x_, pos3b_, prev_, state_, fr_,
                                    kFrRing, frc_, w.w1, w1_row_, stream);
    namespace wg = bk::wgemm;
    const auto mat = [](const void* p, int64_t rows, const float* scale, float* y, int64_t ld_y) {
        return wg::Matrix{(const uint8_t*) p, rows, scale, y, ld_y};
    };
    if (k > 0) {   // x += o attn; x += down(silu(gate z) * up z), z = post_norm(x)
        const DsparkLayer& L = w.layer[(size_t) k - 1];
        const float* sc = L.fp4_scale;
        wg::pack(attn_, kQ, kQ, kDsBlock, act_a_, stream);
        wg::Call o;
        o.fmt = wg::Format::Nvfp4;
        o.K = kQ;
        o.epi = wg::Epilogue::Add;
        o.m[0] = mat(L.wo, kE, sc + 3, x_, kE);
        wg::gemm(o, act_a_, kDsBlock, ws_, stream);
        wg::norm_pack(x_, L.post_norm, d.rms_eps, kE, kDsBlock, act_a_, nullptr, stream);
        wg::Call gu;
        gu.fmt = wg::Format::Nvfp4;
        gu.K = kE;
        gu.n = 2;
        gu.epi = wg::Epilogue::SwiGLU;
        gu.m[0] = mat(L.gate, d.n_ff, sc + 4, nullptr, d.n_ff);
        gu.m[1] = mat(L.up, d.n_ff, sc + 5, nullptr, d.n_ff);
        gu.act_out = act_h_;
        wg::gemm(gu, act_a_, kDsBlock, ws_, stream);
        wg::Call dn;
        dn.fmt = wg::Format::Nvfp4;
        dn.K = d.n_ff;
        dn.epi = wg::Epilogue::Add;
        dn.m[0] = mat(L.down, kE, sc + 6, x_, kE);
        wg::gemm(dn, act_h_, kDsBlock, ws_, stream);
    }
    if (k < d.n_layers) {
        const DsparkLayer& L = w.layer[(size_t) k];
        const Cache& c = cache_[(size_t) k];
        const float* sc = L.fp4_scale;
        wg::norm_pack(x_, L.attn_norm, d.rms_eps, kE, kDsBlock, act_a_, nullptr, stream);
        wg::Call qkv;
        qkv.fmt = wg::Format::Nvfp4;
        qkv.K = kE;
        qkv.n = 3;
        qkv.m[0] = mat(L.wq, kQ, sc + 0, q_, kQ);
        qkv.m[1] = mat(L.wk, kKV, sc + 1, kb_, kKV);
        qkv.m[2] = mat(L.wv, kKV, sc + 2, vb_, kKV);
        wg::gemm(qkv, act_a_, kDsBlock, ws_, stream);
        bk::attn_qk_prepare(q_, kb_, vb_, L.q_norm, L.k_norm, d.rms_eps, rope_of(d), pos3b_, kDsBlock, kHeads, kKvHeads, qr_, c.k, c.v,
                            0, stream, kHeadDim, false, c.cap, meta_d_ + 1, c.q8);
        return;
    }
    bk::rms_norm_rows(x_, w.norm, kDsBlock, kE, d.rms_eps, h_, stream);
    // the head: the screen's head term of the draft rows (block rows 1..n), the recurrence's hidden and context terms
    const float* hd = h_ + kE;
    const DsHead head = w.head_args();
    bk::native_quantize_q8_1(hd, hq_, kE, n, stream);
    dspark_head_base(head, hq_, n, approx_, stream);
    bk::bf16_gemv_fp32_mmvf_multi(hd, kE, w.w_h, ctx_h_, kDsRnn, kE, kDsRnn, n, stream);
    bk::bf16_gemv_fp32_mmvf_multi(frc_, kE, w.w_f, ctx_f_, kDsRnn, kE, kDsRnn, 1, stream);
    for (int i = 0; i < n; ++i) {
        void* lq = static_cast<char*>(lat_q_) + (size_t) i * bk::native_q8_1_bytes(kDsRank, 1);
        dspark_markov_step(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_, state_ + (i & 1) * kDsRank,
                           state_ + ((i + 1) & 1) * kDsRank, latent_, stream, lq);
        dspark_combine_h(hd + (size_t) i * kE, latent_, w.out_w, w.out_b, h_eff_q_, stream);
        if (dump_ && dumped_ < kDumpBlocks) dspark_head_exact(head, h_eff_q_, lq, 0, dump_logits_ + (size_t) i * w.n_vocab, stream);
        dspark_head_pick(head, hq_, lq, approx_, i, head_scr_, prev_, ids_d_, conf_d_, w.w1, w1_row_, stream, h_eff_q_,
                         draw_meta_d_, q_ids_d_ + (size_t) i * kDsQMax, q_p_d_ + (size_t) i * kDsQMax);
    }
    cudaMemcpyAsync(ids_h_, ids_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaMemcpyAsync(conf_h_, conf_d_, (size_t) n * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

// Stage k as a graph: captured the first time, then launched. False when the stream cannot capture (the stage then ran
// directly, and every later block runs its stages directly).
bool DsparkHook::stage_graph(int k, int n, void* stream) {
    cudaGraphExec_t& g = k < w_->geo.n_layers ? g_stage_[k] : g_head_[n];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        try {
            stage(k, n, stream);
        } catch (...) {
            cudaStreamEndCapture(st, &graph);
            if (graph) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            throw;
        }
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            basalt::log::warn("basalt inkling2", "drafter: a graph of its block failed (%s); it runs without graphs", cudaGetErrorString(ci));
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

// Tail head stage: finishes drafts i0..n_end-1 from the already-computed 8-row block (h_, ctx_f_, state_, w1_row_).
void DsparkHook::stage_tail(int i0, int n_end, void* stream) {
    bk::PdlScope pdl(true);
    const DsparkWeights& w = *w_;
    const int rem = n_end - i0;
    const float* hd_rem = h_ + (size_t) (1 + i0) * kE;
    const DsHead head = w.head_args();
    const size_t hq_row_b = bk::native_q8_1_bytes(kE, 1);
    const int64_t n_pad = dspark_screen_rows((int64_t) w.n_vocab);
    void* hq_rem = static_cast<char*>(hq_) + (size_t) i0 * hq_row_b;
    float* approx_rem = approx_ + (size_t) i0 * n_pad;
    bk::native_quantize_q8_1(hd_rem, hq_rem, kE, rem, stream);
    dspark_head_base(head, hq_rem, rem, approx_rem, stream);
    bk::bf16_gemv_fp32_mmvf_multi(hd_rem, kE, w.w_h, ctx_h_ + (size_t) i0 * kDsRnn, kDsRnn, kE, kDsRnn, rem, stream);
    for (int i = i0; i < n_end; ++i) {
        void* lq = static_cast<char*>(lat_q_) + (size_t) i * bk::native_q8_1_bytes(kDsRank, 1);
        dspark_markov_step(ctx_h_ + (size_t) i * kDsRnn, ctx_f_, w.rnn_b, w.w_sp, w1_row_, state_ + (i & 1) * kDsRank,
                           state_ + ((i + 1) & 1) * kDsRank, latent_, stream, lq);
        dspark_combine_h(h_ + kE + (size_t) i * kE, latent_, w.out_w, w.out_b, h_eff_q_, stream);
        dspark_head_pick(head, hq_, lq, approx_, i, head_scr_, prev_, ids_d_, conf_d_, w.w1, w1_row_, stream, h_eff_q_,
                         draw_meta_d_, q_ids_d_ + (size_t) i * kDsQMax, q_p_d_ + (size_t) i * kDsQMax);
    }
    cudaMemcpyAsync(ids_h_ + i0, ids_d_ + i0, (size_t) rem * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaMemcpyAsync(conf_h_ + i0, conf_d_ + i0, (size_t) rem * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
}

bool DsparkHook::stage_tail_graph(int i0, int n_end, void* stream) {
    if (n_end != kDsDrafts || i0 < 1 || i0 >= kDsDrafts) return false;
    cudaGraphExec_t& g = g_head_tail_[i0];
    const cudaStream_t st = (cudaStream_t) stream;
    if (!g) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        stage_tail(i0, n_end, stream);
        const cudaError_t ce = cudaStreamEndCapture(st, &graph);
        const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&g, graph, 0) : ce;
        if (graph) cudaGraphDestroy(graph);
        if (ci != cudaSuccess) {
            (void) cudaGetLastError();
            g = nullptr;
            return false;
        }
    }
    return cudaGraphLaunch(g, st) == cudaSuccess;
}

model::Result DsparkHook::draft_begin(int32_t anchor, int64_t pos, int n, void* stream, const DsDrawMeta* draw) {
    if (df2_) return df2_->draft_begin(anchor, pos, n, stream);
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    pending_ = 0;
    drawn_active_ = false;
    drawn_n_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    draft_stream_ = nullptr;
    // Two-stage dynamic head: when the previous window was short (<= 3 drafts), run 3 fast drafts first and
    // extend to all 7 in draft_end only when DraftPolicy::may_verify says drafts 3..6 can pay; when the
    // previous window was already wide (>= 4 drafts), run all 7 in one graph pass.
    if (n < 1) return {};
    n = n <= 3 ? 3 : kDsDrafts;
    // the Markov head's context is the row before the anchor's: kept for the last kFrRing positions run
    if (n < 1 || pos < 1 || pos - 1 >= hi_ || pos - 1 < std::max(lo_, hi_ - kFrRing) || pos + kDsBlock > backed_cells_)
        return {};
    const DsparkGeometry& d = w_->geo;
    meta_h_[0] = anchor;
    meta_h_[1] = (int32_t) pos;
    cudaMemcpyAsync(meta_d_, meta_h_, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    if (draw && draw->temperature > 0.0f) {
        *draw_meta_h_ = *draw;
        draw_meta_h_->anchor = anchor;
        draw_meta_h_->pos = (int32_t) pos;
    } else {
        *draw_meta_h_ = DsDrawMeta{};
        draw_meta_h_->anchor = anchor;
        draw_meta_h_->pos = (int32_t) pos;
    }
    cudaMemcpyAsync(draw_meta_d_, draw_meta_h_, sizeof(DsDrawMeta), cudaMemcpyHostToDevice, (cudaStream_t) stream);
    // the stages captured as graphs (not with --diag-dump, whose head writes more); the attention between them runs
    // directly: its window follows the position
    if (dump_ || !stream) graphs_ = false;
    try {
        for (int k = 0; k <= d.n_layers; ++k) {
            if (k > 0) {
                const Cache& c = cache_[(size_t) k - 1];
                // a sliding-window layer sees its window before the block, the full one every position, and both the block
                const int64_t window = c.ring ? (int64_t) d.window + 1 : pos + kDsBlock;
                // the splits from the cells the block reads, not from the scratch's capacity (this call is not captured): a
                // short context runs few splits; the drafts only shape the speed
                const int64_t cells = pos + kDsBlock - std::max<int64_t>(0, pos - window + 1) + 64;
                bk::gqa_window_attn(qr_, c.k, c.v, kHeads, kKvHeads, kHeadDim, pos, kDsBlock, pos + kDsBlock, window, c.cap, att_scr_,
                                    std::min(att_cells_, cells), attn_, stream, true, c.q8);
            }
            if (!graphs_ || !stage_graph(k, n, stream)) {
                graphs_ = false;
                stage(k, n, stream);
            }
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    pending_ = n;
    draft_stream_ = stream;
    drawn_active_ = draw_meta_h_->temperature > 0.0f;
    drawn_n_ = drawn_active_ ? n : 0;
    block_pos_ = pos;
    block_anchor_ = anchor;
    return {};
}

model::Result DsparkHook::draft_end(int32_t* ids, float* conf, int max_n, int& n, const model::ModelSession::DraftNeed& need,
                                    void* stream) {
    if (df2_) return df2_->draft_end(ids, conf, max_n, n, stream);
    n = 0;
    if (!w_) return {model::Status::NotImplemented, "inkling2: the pack has no drafter"};
    if (pending_ == 0) return {};
    if (batch_owner_ != nullptr) {
        DsparkBatch* owner = batch_owner_;
        const int slot = batch_slot_, pend = pending_;
        batch_owner_ = nullptr;
        batch_slot_ = -1;
        draft_stream_ = nullptr;
        pending_ = 0;
        return owner->take(slot, pend, ids, conf, max_n, n);
    }
    void* sync_st = draft_stream_ ? draft_stream_ : stream;
    const int pend = pending_;
    draft_stream_ = nullptr;
    pending_ = 0;
    if (cudaStreamSynchronize((cudaStream_t) sync_st) != cudaSuccess)
        return {model::Status::Error, std::string("inkling2: the drafter: ") + cudaGetErrorString(cudaGetLastError())};
    int got = pend;
    const int target_n = std::min(kDsDrafts, max_n);
    bool want_tail = false;
    if (!dump_ && pend < target_n && need) {
        float probe[kDsBlock];
        for (int i = 0; i < pend; ++i) probe[i] = conf_h_[i];
        probe[pend] = 1.0f;
        want_tail = need(probe, pend, target_n);
    }
    if (want_tail) {
        try {
            if (!graphs_ || !stage_tail_graph(pend, target_n, sync_st)) stage_tail(pend, target_n, sync_st);
        } catch (const std::exception& e) {
            return {model::Status::Error, std::string("inkling2: the drafter tail: ") + e.what()};
        }
        if (cudaStreamSynchronize((cudaStream_t) sync_st) != cudaSuccess)
            return {model::Status::Error, std::string("inkling2: the drafter tail: ") + cudaGetErrorString(cudaGetLastError())};
        got = target_n;
        if (drawn_active_) drawn_n_ = target_n;
    }
    n = std::min(got, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ids_h_[i];
        conf[i] = conf_h_[i];
    }
    if (dump_ && dumped_ < kDumpBlocks) {   // 'B', pos, anchor, drafts, the block's final rows, each draft's logits, the drafts and chances
        const size_t V = (size_t) w_->n_vocab;
        const int32_t m = got;
        std::vector<float> hf((size_t) kDsBlock * kE), base((size_t) m * V);
        basalt::core::device_copy(hf.data(), h_, hf.size() * 4, cudaMemcpyDeviceToHost);
        basalt::core::device_copy(base.data(), dump_logits_, base.size() * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < m; ++i) {   // the screened pick against the exact head's first argmax
            const float* l = base.data() + (size_t) i * V;
            const size_t best = (size_t) (std::max_element(l, l + V) - l);
            ++dump_drafts_;
            if ((int32_t) best == ids_h_[i]) continue;
            ++dump_differ_;
            double z = 0;
            for (size_t v = 0; v < V; ++v) z += std::exp((double) l[v] - l[best]);
            basalt::log::info("basalt inkling2", "--diag-dump: block at %lld draft %d: screened %d (logit %.4f), exact %zu (logit %.4f, p %.3f)",
                              (long long) block_pos_, i, ids_h_[i], l[ids_h_[i]], best, l[best], 1.0 / z);
        }
        std::fputc('B', dump_);
        std::fwrite(&block_pos_, 8, 1, dump_);
        std::fwrite(&block_anchor_, 4, 1, dump_);
        std::fwrite(&m, 4, 1, dump_);
        std::fwrite(hf.data(), 4, hf.size(), dump_);
        std::fwrite(base.data(), 4, base.size(), dump_);
        std::fwrite(ids_h_, 4, (size_t) m, dump_);
        std::fwrite(conf_h_, 4, (size_t) m, dump_);
        std::fflush(dump_);
        ++dumped_;
    }
    return {};
}

size_t DsparkHook::running_bytes() const {
    if (df2_) return df2_->running_bytes();
    size_t n = fr_ ? (size_t) kFrRing * kE * sizeof(float) : 0;
    for (const Cache& c : cache_)
        if (c.ring) n += 2 * (size_t) c.cap * kKV * 2;
    return n;
}

void DsparkHook::running_state(int64_t pos, bool save, core::RunningState& st) const {
    if (df2_) {
        df2_->running_state(pos, save, st);
        return;
    }
    if (fr_) st.regions.push_back({fr_, (size_t) kFrRing * kE * sizeof(float)});
    for (const Cache& c : cache_) {
        if (!c.ring) continue;
        st.regions.push_back({c.k, (size_t) c.cap * kKV * 2});
        st.regions.push_back({c.v, (size_t) c.cap * kKV * 2});
    }
}

bool DsparkHook::running_restored(int64_t pos, const uint8_t* head) {
    if (df2_) return df2_->running_restored(pos, head);
    if (!w_) return true;
    static_assert(kFrRing > kDecodeRows, "fr_ ring must hold a full decode window rewind margin");
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    draft_stream_ = nullptr;
    const int64_t p = std::max<int64_t>(0, pos);
    lo_ = std::max<int64_t>(0, p - (kFrRing - kDecodeRows));
    hi_ = p;
    return true;
}

size_t DsparkHook::cells_bytes(int64_t positions) const {
    if (df2_) return 0;
    size_t n = 0;
    for (const Cache& c : cache_)
        if (!c.ring) n += (size_t) positions * full_cell_bytes(int8_);
    return n;
}

int64_t DsparkHook::backed_cells() const {
    return df2_ ? df2_->backed_cells() : backed_cells_;
}

void DsparkHook::count_backed() {
    backed_cells_ = full_cells(context_);
    for (size_t i = 0; i < full_.size(); ++i)
        backed_cells_ = std::min<int64_t>(backed_cells_, (int64_t) (full_[i]->backed() / full_cell_[i]));
}

uint64_t DsparkHook::grow_bytes(int64_t target, int64_t positions) const {
    if (df2_) return df2_->grow_bytes(positions);
    positions = target;
    uint64_t n = 0;
    const uint64_t cells = (uint64_t) std::min(full_cells(context_), full_cells(positions));
    for (size_t i = 0; i < full_.size(); ++i) n += full_[i]->growth(cells * full_cell_[i]);
    return n;
}

bool DsparkHook::ensure(int64_t target, int64_t positions, std::string& err) {
    if (df2_) return df2_->ensure(positions, err);
    positions = target;
    if (full_.empty() || full_cells(positions) <= backed_cells_) return true;
    const uint64_t cells = (uint64_t) std::min(full_cells(context_), full_cells(positions));
    for (size_t i = 0; i < full_.size(); ++i)
        if (!full_[i]->ensure(cells * full_cell_[i], 0, err)) {
            err = "the drafter's caches cannot grow to " + std::to_string(positions) + " positions: " + err;
            return false;
        }
    count_backed();
    return true;
}

bool DsparkHook::usable() const {
    if (df2_ && !df2_->usable()) return false;
    for (const auto& a : full_)
        if (!a->usable()) return false;
    return true;
}
bool DsparkHook::out_of_memory() const {
    if (df2_ && df2_->out_of_memory()) return true;
    for (const auto& a : full_)
        if (a->out_of_memory()) return true;
    return false;
}
uint64_t DsparkHook::backing_bytes() const {
    uint64_t n = df2_ ? df2_->backing_bytes() : 0;
    for (const auto& a : full_) n += a->backed();
    return n;
}

bool DsparkHook::detach_cells(core::VramCells& out, core::SharedKvPool& shared, std::string& err) {
    if (df2_) return df2_->detach_cells(out, err);
    (void) shared;
    const size_t first = out.arrays.size();
    for (size_t i = 0; i < full_.size(); ++i) {
        core::VramArray a;
        if (!full_[i]->detach_backing(a, err)) {
            size_t k = first;
            for (size_t j = 0; j < i && k < out.arrays.size(); ++j) {
                full_[j]->attach_backing(out.arrays[k], nullptr, err);
                out.bytes -= out.arrays[k].backed;
                ++k;
            }
            out.arrays.resize(first);
            return false;
        }
        a.per_cell = full_cell_[i];
        out.bytes += a.backed;
        out.arrays.push_back(std::move(a));
    }
    count_backed();
    return true;
}

bool DsparkHook::attach_cells(core::VramCells& in, size_t& at, int64_t positions, core::SharedKvPool& shared, std::string& err) {
    if (df2_) return df2_->attach_cells(in, at, positions, err);
    (void) shared;
    (void) positions;
    const size_t start = at;
    size_t attached = 0;
    for (size_t i = 0; i < full_.size(); ++i) {
        if (at >= in.arrays.size() || in.arrays[at].per_cell != full_cell_[i]) {
            err = "the parked cells do not hold the drafter's caches";
            break;
        }
        if (!full_[i]->attach_backing(in.arrays[at], nullptr, err)) break;
        ++at;
        ++attached;
    }
    if (attached != full_.size()) {
        size_t k = 0;
        for (size_t j = 0; j < full_.size() && k < attached; ++j, ++k) {
            core::VramArray tmp;
            std::string ignored;
            if (full_[j]->detach_backing(tmp, ignored)) {
                tmp.per_cell = full_cell_[j];
                in.arrays[start + k] = std::move(tmp);
            }
        }
        at = start;
        count_backed();
        return false;
    }
    count_backed();
    return true;
}

uint64_t DsparkHook::release_cells(core::VramCells& in, size_t& at, core::SharedKvPool& shared) {
    if (df2_) {
        const uint64_t freed = df2_->release_cells(in, at);
        const std::lock_guard<std::mutex> lk(shared.mu);
        shared.pool.give(freed);
        return freed;
    }
    uint64_t freed = 0;
    for (size_t i = 0; i < full_.size() && at < in.arrays.size(); ++i) {
        core::VramArray& a = in.arrays[at];
        const uint64_t bytes = a.backed;
        full_[i]->release_backing(a, nullptr);
        freed += bytes;
        ++at;
    }
    {
        const std::lock_guard<std::mutex> lk(shared.mu);
        shared.pool.give(freed);
    }
    return freed;
}

void DsparkHook::trim(int64_t positions) {
    if (df2_) {
        df2_->trim(positions);
        return;
    }
    const uint64_t cells = positions > 0 ? (uint64_t) full_cells(positions) : 0;   // none once the conversation left
    for (size_t i = 0; i < full_.size(); ++i) full_[i]->trim(cells * full_cell_[i]);
    count_backed();
}

bool DsparkHook::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions, void* stream) const {
    if (df2_) return df2_->save_cells(positions, stream);
    if (!w_) return true;
    if (positions < 0 || positions > backed_cells_) return false;
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) return false;
    const auto down = [&](const void* dev, core::ConversationBuffer& to) {
        return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
            return basalt::core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        core::ConversationKv k;
        // cell-major rows [cell][kv head][head width]: fp16 (3), or int8 codes with fp16 scales per 64 values (2)
        k.format = c.q8.k ? 2 : 3;
        k.page_size = 1;
        k.cells = positions;
        k.heads = kKvHeads;
        k.head_dim = kHeadDim;
        const size_t row = c.q8.k ? (size_t) kKV : (size_t) kKV * 2;
        k.k.resize_for_overwrite((size_t) positions * row);
        k.v.resize_for_overwrite((size_t) positions * row);
        if (c.q8.k) {
            k.k_scale.resize_for_overwrite((size_t) positions * kKvScaleBytes);
            k.v_scale.resize_for_overwrite((size_t) positions * kKvScaleBytes);
            if (!down(c.q8.k, k.k) || !down(c.q8.v, k.v) || !down(c.q8.ks, k.k_scale) || !down(c.q8.vs, k.v_scale)) return false;
        } else if (!down(c.k, k.k) || !down(c.v, k.v)) {
            return false;
        }
        kv.push_back(std::move(k));
    }
    return true;
}

bool DsparkHook::restore_cells(const std::vector<core::ConversationKv>& kv, size_t& at, int64_t positions, void* stream) {
    if (df2_) return df2_->restore_cells(kv.size(), at, positions, stream);
    if (!w_) return at == kv.size();
    lo_ = 0;
    hi_ = 0;
    pending_ = 0;
    batch_owner_ = nullptr;
    batch_slot_ = -1;
    draft_stream_ = nullptr;
    if (positions < 0 || positions > backed_cells_) return false;
    if (cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) return false;
    const auto up = [&](void* dev, const core::ConversationBuffer& from, size_t run) {
        return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t off) {
            return basalt::core::device_copy((uint8_t*) dev + off, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    for (const Cache& c : cache_) {
        if (c.ring) continue;
        if (at >= kv.size()) return false;
        const core::ConversationKv& k = kv[at];
        const size_t run = (size_t) positions * (c.q8.k ? (size_t) kKV : (size_t) kKV * 2);
        const size_t scales = c.q8.k ? (size_t) positions * kKvScaleBytes : 0;
        if (k.format != (c.q8.k ? 2 : 3) || k.cells != positions || k.heads != kKvHeads || k.head_dim != kHeadDim ||
            k.k.size() != run || k.v.size() != run || k.k_scale.size() != scales || k.v_scale.size() != scales || positions > c.cap)
            return false;
        if (c.q8.k) {
            if (!up(c.q8.k, k.k, run) || !up(c.q8.v, k.v, run) || !up(c.q8.ks, k.k_scale, scales) || !up(c.q8.vs, k.v_scale, scales))
                return false;
        } else if (!up(c.k, k.k, run) || !up(c.v, k.v, run)) {
            return false;
        }
        ++at;
    }
    return true;
}

}  // namespace basalt::models::inkling2
