// src/dense/forward.cpp - the layer loop of a decode window and of a prompt chunk, and the drafter's passes.
#include "internal.hpp"

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/elementwise.hpp"

#include <algorithm>
#include <atomic>
#include <initializer_list>
#include <cstddef>
#include <vector>

namespace basalt::dense {
namespace {


bool cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

namespace wg = kernels::wgemm;

// A decode window's products: F8 and NVFP4-plane matrices on window_gemm, whose rows' arithmetic never depends on the
// window's rows (up to Model::rows) and which applies the tensor scale; others (the drafters' Q8_0) on MMQ with the tile of
// kNarrow or Model::rows rows whatever the window's rows (activations quantized for the whole tile, the bounds {0, T} saying
// which rows are written), the scale applied after.  The window gemm's activations go to m.ws.xq, MMQ's to m.ws.x8.
bool on_wg(int type) { return type == kTypeF8 || type == kTypeNvfp4Planes || type == kTypeQ8P; }
// the scale the step after a prompt chunk product applies: an NVFP4 matrix's on MMQ (its product leaves it out), none after
// F8 and NVFP4 planes (their products apply it)
const float* post_scale(const Linear& l) { return l.type == kTypeF8 || l.type == kTypeNvfp4Planes ? nullptr : l.scale; }
int mmq_tile(const Model& m, int T) { return T <= kNarrow ? kNarrow : m.rows; }
// the vocabulary rows the block drafter's head scores: the first kDraftVocab when the head is in planes or F8, else all
int64_t draft_vocab(const Model& m) {
    const Linear& hd = m.w.head;
    return (hd.type == kTypeNvfp4Planes || hd.type == kTypeF8) && hd.rows > kDraftVocab ? kDraftVocab : m.g.n_vocab;
}

// rows 0..T-1 of x readied for products of `type`
const void* wact(Model& m, const float* x, int type, int64_t cols, int T, cudaStream_t s) {
    if (on_wg(type)) {
        wg::pack(x, cols, cols, T, m.ws.xq, s);
        return m.ws.xq;
    }
    prefill::mmq::quantize(x, nullptr, m.ws.x8, type, cols, cols, mmq_tile(m, T), s);
    return m.ws.x8;
}
// the RMS norm of x's rows into xn, readied for products of `type` (one kernel on the window gemm)
const void* wnorm(Model& m, const float* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the same for BF16 rows (the residual)
const void* wnorm(Model& m, const uint16_t* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the window's first rows: the embedding (BF16 in the pack) into the BF16 residual, exactly
void embed_rows(Model& m, const int32_t* tok, int T, cudaStream_t s) {
    const int H = m.g.n_embd;
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, T, H, m.ws.tmp, s);
    kernels::to_bf16(m.ws.tmp, m.ws.x, (int64_t) T * H, s);
}
void mmq_run(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = m.ws.bounds;
    p.ids = m.ws.iota;
    p.total_rows = mmq_tile(m, T);
    p.max_rows = mmq_tile(m, T);
    p.opt_rows = mmq_tile(m, T);
    p.dst = y;
    p.ld_dst = l.rows;
    m.mmq->run(p, s);
}
wg::Call wcall(const Linear& l, wg::Epilogue epi = wg::Epilogue::Store) {
    wg::Call c;
    c.fmt = l.type == kTypeF8 ? wg::Format::F8 : l.type == kTypeQ8P ? wg::Format::Q8 : wg::Format::Nvfp4;
    c.K = l.cols;
    c.epi = epi;
    return c;
}
wg::Matrix wmat(const Linear& l, float* y) {
    wg::Matrix w{(const uint8_t*) l.w, l.rows, l.scale, y, l.rows};
    w.row_scales = l.row_scales;
    return w;
}

// y [T][rows] = scale W x
void prod(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::Call c = wcall(l);
        c.m[0] = wmat(l, y);
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    mmq_run(m, l, xq, y, T, s);
    if (l.scale) kernels::scale_values(y, l.scale, (int64_t) T * l.rows, s);
}
// Several matrices of one input (x, readied in xq for `type`): one window gemm call when they all run there alike.
struct Out {
    const Linear* l;
    float* y;
};
void prod_group(Model& m, const float* x, const void* xq, int type, std::initializer_list<Out> outs, int T, cudaStream_t s) {
    bool one = on_wg(type) && outs.size() <= (size_t) wg::kMaxMatrices;
    for (const Out& o : outs) one = one && o.l->type == type && o.l->cols == outs.begin()->l->cols;
    if (one) {
        wg::Call c = wcall(*outs.begin()->l);
        c.n = 0;
        for (const Out& o : outs) c.m[c.n++] = wmat(*o.l, o.y);
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    for (const Out& o : outs) {
        if (o.l->type != type) xq = wact(m, x, type = o.l->type, o.l->cols, T, s);
        prod(m, *o.l, xq, o.y, T, s);
    }
}
// x [T][rows] += scale W y into the BF16 residual (the add in fp32, rounded once; in the window gemm's epilogue)
void prod_add(Model& m, const Linear& l, const void* yq, uint16_t* x, int T, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::Call c = wcall(l, wg::Epilogue::AddBf16);
        c.m[0] = wmat(l, nullptr);
        c.m[0].y16 = x;
        wg::gemm(c, yq, T, m.ws.w8, s);
        return;
    }
    mmq_run(m, l, yq, m.ws.tmp, T, s);
    kernels::add_scaled(x, m.ws.tmp, l.scale, (int64_t) T * l.rows, s);
}
// h [T][rows] = silu(s_g gate x) (s_u up x): one window gemm call with the SwiGLU epilogue, which can also leave h as the
// next product's bf16 rows (`h16`; h may then be null)
void prod_swiglu(Model& m, const Linear& gate, const Linear& up, const float* x, const void* xq, float* h, int T,
                 cudaStream_t s, void* h16 = nullptr) {
    if (gate.type == kTypeNvfp4Planes && up.type == gate.type) {
        wg::Call c = wcall(gate, wg::Epilogue::SwiGLU);
        c.n = 2;
        c.m[0] = wmat(gate, h);
        c.m[1] = wmat(up, nullptr);
        c.act_out = h16;
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    WindowScratch& b = m.ws;
    float* out = h ? h : b.h;
    if (on_wg(gate.type) || on_wg(up.type)) {   // products (their scales applied), then SwiGLU
        prod_group(m, x, xq, gate.type, {{&gate, b.g}, {&up, b.u}}, T, s);
        kernels::swiglu_scaled(b.g, b.u, nullptr, nullptr, out, T, gate.rows, gate.rows, s);
    } else {
        mmq_run(m, gate, xq, b.g, T, s);
        if (up.type != gate.type) xq = wact(m, x, up.type, up.cols, T, s);
        mmq_run(m, up, xq, b.u, T, s);
        kernels::swiglu_scaled(b.g, b.u, gate.scale, up.scale, out, T, gate.rows, gate.rows, s);
    }
    if (h16) wg::pack(out, gate.rows, gate.rows, T, h16, s);
}

// y [T][rows] = W . x from chunk_act's activations: on MMQ, or for F8 and NVFP4 planes on the FP8 / FP4 tensor cores with
// the tensor scale applied
void gemm(Model& m, const Linear& l, float* y, int T, cudaStream_t s) {
    const void* xq = m.cs.xq;
    if (l.type == kTypeF8) {
        prefill::fp8::gemm((const uint8_t*) l.w, l.rows, l.cols, l.scale, xq, T, y, l.rows, prefill::fp8::Epilogue::Store, s);
        return;
    }
    if (l.type == kTypeNvfp4Planes) {
        prefill::fp4_dense::product(l.w, l.scale, l.rows, l.cols, m.cs.a4, m.cs.gs, T, y, l.rows, false, s);
        return;
    }
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = m.cs.bounds;
    p.ids = m.cs.iota;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = l.rows;
    m.mmq_chunk->run(p, s);
}

// a prompt chunk's FP32 rows x readied for products of `type`: E4M3 (a scale per row) or MMQ's blocks in cs.xq; for NVFP4
// planes W4A4, E2M1 with a UE4M3 scale per 16 values against a per-row FP32 scale, in cs.a4 and cs.gs
void chunk_act(Model& m, const float* x, int type, int64_t cols, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    if (type == kTypeF8) prefill::fp8::quantize(x, T, cols, cols, b.xq, s);
    else if (type == kTypeNvfp4Planes) prefill::fp4_dense::quantize(x, T, cols, cols, b.a4, b.gs, s);
    else prefill::mmq::quantize(x, nullptr, b.xq, type, cols, cols, T, s);
}

// rope positions [T][3] of cells pos.. for text rows
void text_positions(std::vector<int32_t>& p3, int T, int64_t pos, int64_t delta) {
    p3.resize((size_t) T * 3);
    for (int t = 0; t < T; ++t) p3[(size_t) t * 3] = p3[(size_t) t * 3 + 1] = p3[(size_t) t * 3 + 2] = (int32_t) (pos + t + delta);
}

// ---- decode window layers: the residual rows are m.ws.x

// the gated attention output's product: gate, ready and add into the residual rows (on the window gemm the attention
// merge left the gated bf16 rows in m.ws.xq)
void win_attn_out(Model& m, const Layer& L, int T, cudaStream_t s, bool k8v5 = false) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const void* yq;
    if (on_wg(L.o.type) && !k8v5) {   // K8V5's merge cannot gate (the rows are rotated): the gate runs below
        yq = b.xq;
    } else {
        kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s);
        yq = wact(m, b.ag, L.o.type, (int64_t) g.n_head * g.head_dim, T, s);
    }
    prod_add(m, L.o, yq, b.x, T, s);
}

// a GDN layer's recurrence arguments but its rows and state (the window's: the qkv rows, b.xn, b.z in, b.y out)
kernels::DecRecArgs gdn_args(Model& m, const Layer& L) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    kernels::DecRecArgs a;
    a.conv_w = L.conv;
    a.x = b.xn;
    a.w_alpha = L.w_ab;
    a.w_beta = L.w_ab + (size_t) g.gdn_v_heads * H;
    a.dt = L.dt;
    a.ssm_a = L.ssm_a;
    a.z = b.z;
    a.gamma = L.gamma;
    a.yq = b.x8;   // its q8_1 rows go unread
    a.y = b.y;
    a.C = g.conv_channels();
    a.n_embd = H;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.eps = g.eps;
    a.early_trigger = true;   // the out projection stages its weights while the recurrence runs
    a.gate_act = g.gdn_gate;
    return a;
}

// the next window waits for every GDN commit since the last one (they read the window scratch's GDN rows it writes)
void rec_wait(Model& m, cudaStream_t s) {
    for (size_t i = 0; i < m.commit_n; ++i) cudaStreamWaitEvent(s, m.commit_ev[i], 0);
    m.commit_n = 0;
}

// the drafter's fp16 cache: its cells' stride (a pooled session's range)
kernels::KvInt8 mtp_cells(const SessionState& st) {
    kernels::KvInt8 q;
    q.cs = st.pooled.stride();
    return q;
}

void win_attn(Model& m, const Layer& L, uint16_t* kc, uint16_t* vc, int T, int64_t pos, cudaStream_t s,
              kernels::KvInt8 q8 = {}, kernels::KvFar far_kv = {}, const uint32_t* tree_mask = nullptr) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, T, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, T, s);
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, T, g.n_head, g.n_kv, b.qo, kc, vc,
                             pos, s, 256, true, 0, b.pos0, q8, far_kv);
    // K8V5 stores V rotated: the merge cannot gate, so the output is rotated back here and the gate runs in the epilogue.
    // The MTP drafter's own cache is fp16 and takes no part in this.
    const bool k5 = q8.k8v5;
    const bool gated = on_wg(L.o.type) && !k5;
    kernels::gqa_decode_attn(b.qo, kc, vc, g.n_head, g.n_kv, pos, T, b.attn, m.o.max_context, gated ? nullptr : b.ao, s, b.pos0, q8,
                             gated ? b.qfull : nullptr, gated ? (uint16_t*) b.xq : nullptr, far_kv, tree_mask);
    if (k5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
    win_attn_out(m, L, T, s, k5);
}

void win_gdn(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s, const int32_t* tree_parent = nullptr) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, T, g.eps, s);
    float* qkv = b.rec_qkv + (size_t) gi * m.rows * C;   // a lone window's rows from row 0 (rec_row)
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, qkv}, {&L.z, b.z}}, T, s);
    kernels::DecRecArgs a = gdn_args(m, L);
    a.state = st.gdn + (size_t) gi * st.gdn_floats;
    a.qkv = qkv;
    a.h = b.rec_h + (size_t) gi * m.rows * C;
    a.gate = b.rec_gate + (size_t) gi * m.rows * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) gi * m.rows * g.gdn_v_heads;
    a.tree_parent = tree_parent;
    if (on_wg(L.out.type)) a.y16 = (uint16_t*) b.xq;   // the out product's rows
    if (T == 1 && st.gdn_alt) a.state_out = st.gdn_alt + (size_t) gi * st.gdn_floats;   // the state after the row
    kernels::dec_gdn_rec(a, T, s);
    prod_add(m, L.out, on_wg(L.out.type) ? b.xq : wact(m, b.y, L.out.type, g.value_width(), T, s), b.x, T, s);
}

// The routed-expert FFN's second half for T rows whose normed FP32 rows are xn and whose shared expert's output is `shared`
// [T][hidden]: the router picks the experts, which run in tiles of kMoeTile rows, and their sum and the gated shared expert
// join the BF16 residual.  `chunk`: the rows are a prompt chunk's (grouped FP4 products on m.moe), else a decode window's
// (W4A16 tensor-core products on m.wmoe, a pair's bits the same at any count), whatever their count.
// `shared_ready`: the event the shared expert's output is complete at (made on another stream).
void moe_apply(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T, bool chunk, cudaStream_t s,
               cudaEvent_t shared_ready = nullptr) {
    namespace mmq = prefill::mmq;
    const Geometry& g = m.g;
    MoeScratch& ms = chunk ? m.moe : m.wmoe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{L.experts, kernels::moe::blob_bytes(H, F), E, H, F};
    for (int t0 = 0; t0 < T; t0 += kMoeTile) {
        const int n = std::min(kMoeTile, T - t0);
        const float* x = xn + (size_t) t0 * H;
        if (chunk) kernels::bf16_rows_dot(x, L.router, ms.logits, n, ld, H, s);   // a chunk: the tensor-core projection
        else kernels::moe::router(x, L.router, n, H, ld, ms.logits, ld, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);
        if (chunk) {   // a chunk: the pairs by expert through two FP4 block-scaled products (or MMQ on sm_110)
            const int pairs = n * K;
            kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
            static const bool thor_mmq_nvfp4 = [] {
                const char* env = std::getenv("BASALT_THOR_DENSE_MMQ");
                return env && env[0] == '1';
            }();
            if (thor_mmq_nvfp4 && m.mmq_chunk && ms.xq && prefill::mmq::fits(40, (int64_t) (2 * F)) && prefill::mmq::fits(40, (int64_t) H)) {
                namespace mmq = prefill::mmq;
                mmq::quantize(x, ms.tok, ms.xq, 40, H, H, pairs, s);
                mmq::Product p;
                p.w = L.experts;
                p.type = 40;
                p.w_rows = 2 * F;
                p.w_cols = H;
                p.expert_bytes = ex.blob;
                p.n = E;
                p.xq = ms.xq;
                p.bounds = ms.bounds;
                p.ids = ms.ident;
                p.total_rows = pairs;
                p.max_rows = n;
                p.opt_rows = (pairs + E - 1) / E;
                p.dst = ms.gu;
                p.ld_dst = 2 * F;
                m.mmq_chunk->run(p, s);
                mmq::SwigluForm form;
                form.row_expert = ms.exp;
                form.tail_stride = ex.blob;
                mmq::swiglu(ms.gu, ms.h, pairs, F, false, s,
                            reinterpret_cast<const float*>(L.experts + kernels::moe::tail_offset(H, F)), nullptr, 0, form);
                mmq::quantize(ms.h, nullptr, ms.xq, 40, F, F, pairs, s);
                mmq::Product d = p;
                d.w = L.experts + 2 * (size_t) F * ((size_t) H / 64 * 36);
                d.w_rows = H;
                d.w_cols = F;
                d.ids = ms.dst;
                d.dst = ms.y;
                d.ld_dst = H;
                m.mmq_chunk->run(d, s);
                if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
                kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
                continue;
            }
            namespace fp4 = prefill::fp4;
            fp4::plan_blocks(ms.bounds, E, ms.tile_off, ms.blk_off, s);
            fp4::quantize_tokens(x, n, H, H, ms.a4x, ms.gsx, s, true);
            fp4::Product p;
            p.base = L.experts;
            p.stride = ex.blob;
            p.blk_off = ms.blk_off;
            p.blocks = fp4::max_blocks(pairs, E);
            p.n = E;
            p.w_rows = 2 * F;
            p.w_cols = H;
            p.a4 = ms.a4x;
            p.gs = ms.gsx;
            p.bounds = ms.bounds;
            p.ids = ms.tok;
            p.tokens = n;
            p.swiglu = true;   // each NVFP4 blob ends in its {s_gate, s_up, s_down, 0}: the SwiGLU applies them
            p.tail_off = kernels::moe::tail_offset(H, F);
            uint16_t* h16 = reinterpret_cast<uint16_t*>(ms.gu);
            p.dst_f16 = h16;
            p.ld_dst = F;
            p.two = true;
            fp4::run(p, s);
            fp4::quantize_f16(h16, ms.bounds, ms.tile_off, E, ms.a4h, ms.gsh, F, F, pairs, s);
            fp4::Product d = p;
            d.swiglu = false;
            d.ids = nullptr;
            d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36);
            d.w_rows = H;
            d.w_cols = F;
            d.a4 = ms.a4h;
            d.gs = ms.gsh;
            d.tile_off = ms.tile_off;
            d.dst_f16 = reinterpret_cast<uint16_t*>(ms.y);   // the pairs' rows as FP16, half the traffic of the combine's reads
            d.dst = nullptr;
            d.dst_ids = ms.dst;
            d.ld_dst = H;
            fp4::run(d, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine_f16(resid + (size_t) t0 * H, d.dst_f16, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        } else {
            kernels::moe_plan(ms.idx, n, K, E, L.expert_blobs, ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, s);
            const kernels::moe::TilePlan tp{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, n * K};
            kernels::moe::gate_up_tile(ex, tp, x, n, ms.xh, ms.h16, s);
            kernels::moe::down_tile(ex, tp, ms.h16, ms.y, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        }
    }
}

void win_ffn(Model& m, const Layer& L, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    if (g.moe_experts > 0) {   // the shared expert's product into tmp beside the router and the routed experts, then the gated sum
        const void* xq = wnorm(m, b.x, L.ffn_norm, b.xn, L.gate.type, H, T, g.eps, s);
        cudaEventRecord(m.ffn_fork, s);
        cudaStreamWaitEvent(m.ffn_side, m.ffn_fork, 0);
        {
            kernels::PdlScope p(kernels::pdl_state().on, true);   // its first kernel follows the wait
            prod_swiglu(m, L.gate, L.up, b.xn, xq, b.h, T, m.ffn_side);
            prod(m, L.down, wact(m, b.h, L.down.type, g.n_ff, T, m.ffn_side), b.tmp, T, m.ffn_side);
        }
        cudaEventRecord(m.ffn_join, m.ffn_side);
        moe_apply(m, L, b.x, b.xn, b.tmp, T, false, s, m.ffn_join);
        return;
    }
    const bool all_wg = on_wg(L.gate.type) && L.up.type == L.gate.type;
    const void* xq = wnorm(m, b.x, L.ffn_norm, all_wg ? nullptr : b.xn, L.gate.type, H, T, g.eps, s);
    if (on_wg(L.down.type)) {   // h straight into the down product's bf16 rows
        prod_swiglu(m, L.gate, L.up, all_wg ? nullptr : b.xn, xq, nullptr, T, s, b.hq);
        prod_add(m, L.down, b.hq, b.x, T, s);
        return;
    }
    prod_swiglu(m, L.gate, L.up, all_wg ? nullptr : b.xn, xq, b.h, T, s);
    prod_add(m, L.down, wact(m, b.h, L.down.type, g.n_ff, T, s), b.x, T, s);
}

// ---- prompt chunk layers: the residual rows are m.cs.x

bool all_of(int type, std::initializer_list<const Linear*> ls) {
    for (const Linear* l : ls)
        if (l->type != type) return false;
    return true;
}
bool all_f8(std::initializer_list<const Linear*> ls) { return all_of(kTypeF8, ls); }
bool all_nvfp4(std::initializer_list<const Linear*> ls) { return all_of(kTypeNvfp4Planes, ls); }
prefill::fp8::Segment f8_seg(const Linear& l, void* dst) { return {(const uint8_t*) l.w, l.rows, l.scale, dst, l.rows}; }

// The prompt chunk's residual stream: BF16 rows in ChunkScratch::x's buffer; its activations between the F8 / NVFP4
// products and the GDN and attention kernels are BF16 too (a model on other matrix types keeps FP32 activations).
uint16_t* residual(ChunkScratch& b) { return reinterpret_cast<uint16_t*>(b.x); }
uint16_t* bf(float* p) { return reinterpret_cast<uint16_t*>(p); }

// x += W . a for an F8 output projection whose input rows its producer already rounded into b.xq
void chunk_residual_f8(Model& m, const Linear& l, int T, cudaStream_t s) {
    prefill::fp8::gemm((const uint8_t*) l.w, l.rows, l.cols, l.scale, m.cs.xq, T, residual(m.cs), l.rows,
                       prefill::fp8::Epilogue::AddBf16, s);
}
// x += W . a for a chunk's output projection on other matrix types (FP32 a): F8 and NVFP4 planes add into the BF16
// residual in their epilogue (in fp32, rounded once), others through tmp
void chunk_residual(Model& m, const Linear& l, const float* a, int64_t cols, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    chunk_act(m, a, l.type, cols, T, s);
    if (l.type == kTypeF8) {
        chunk_residual_f8(m, l, T, s);
        return;
    }
    if (l.type == kTypeNvfp4Planes) {
        prefill::fp4_dense::product_add_bf16(l.w, l.scale, l.rows, cols, b.a4, b.gs, T, residual(b), l.rows, s);
        return;
    }
    gemm(m, l, b.tmp, T, s);
    kernels::add_scaled(residual(b), b.tmp, post_scale(l), (int64_t) T * l.rows, s);
}
// x += W . a for an NVFP4 planes output projection of BF16 rows a whose producer gave each row's largest |value| (rowmax)
void chunk_residual_fp4(Model& m, const Linear& l, const uint16_t* a, const float* rowmax, int64_t cols, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    prefill::fp4_dense::quantize_amax(a, rowmax, T, cols, cols, b.a4, b.gs, s);
    prefill::fp4_dense::product_add_bf16(l.w, l.scale, l.rows, cols, b.a4, b.gs, T, residual(b), l.rows, s);
}

// K/V streaming, a prompt chunk: an attention layer reads its far cells from the model's VRAM stage instead of host
// memory, one bus copy per layer and chunk rather than one per query tile.  The cells earlier chunks wrote go there on
// the stage stream while the layers before it run (stage_prefetch, once the previous attention layer is done with the
// stage); the chunk's own far cells follow its cache write (stage_far).

// rows [r0, r1) of a far region, host to stage, on s
void stage_rows(Model& m, const kernels::KvFar& far_kv, int64_t r0, int64_t r1, cudaStream_t s) {
    if (r1 <= r0) return;
    const kernels::KvFar& st = m.stage;
    const size_t row = (size_t) m.g.n_kv * m.g.head_dim, o = (size_t) r0 * row, n = (size_t) (r1 - r0) * row;
    if (far_kv.q8.k) {
        cudaMemcpyAsync(st.q8.k + o, far_kv.q8.k + o, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.q8.v + o, far_kv.q8.v + o, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.q8.ks + o / 64, far_kv.q8.ks + o / 64, n / 64 * 2, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.q8.vs + o / 64, far_kv.q8.vs + o / 64, n / 64 * 2, cudaMemcpyHostToDevice, s);
    } else {
        cudaMemcpyAsync(st.k + o, far_kv.k + o, n * 2, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.v + o, far_kv.v + o, n * 2, cudaMemcpyHostToDevice, s);
    }
}

// the far cells below `pos` (earlier chunks') to the stage on the stage stream, after what s has queued
void stage_prefetch(Model& m, const kernels::KvFar& far_kv, int64_t pos, cudaStream_t s) {
    if (pos <= far_kv.at) return;
    cudaEventRecord(m.stage_free, s);
    cudaStreamWaitEvent(m.stage_side, m.stage_free, 0);
    stage_rows(m, far_kv, 0, pos - far_kv.at, m.stage_side);
    cudaEventRecord(m.stage_ready, m.stage_side);
}

// the cells a chunk at pos.. of T rows reads: `far` itself when they are all on the card, else the stage, completed with
// the chunk's own far cells (after its cache write) once the prefetch is in
kernels::KvFar stage_far(Model& m, const kernels::KvFar& far_kv, int64_t pos, int T, cudaStream_t s) {
    if (pos + T <= far_kv.at) return far_kv;
    if (pos > far_kv.at) cudaStreamWaitEvent(s, m.stage_ready, 0);
    stage_rows(m, far_kv, std::max<int64_t>(0, pos - far_kv.at), pos + T - far_kv.at, s);
    return m.stage;
}

// An NVFP4 cache's prompt chunk reads through the int8 kernel: the layer's cells so far rounded to int8 in the model's
// copy (an int8 cache or an fp16 one as it is).
kernels::KvInt8 prompt_cells(Model& m, const kernels::KvInt8& q8, int64_t cells, cudaStream_t s) {
    if (!q8.fp4) return q8;
    kernels::kv4_to_int8(q8, m.kv8, cells, m.g.n_kv, s);
    return m.kv8;
}

// `cells_only`: nothing reads the layer's rows (a chunk's last layer), so only its K and V cells are made: the same k
// and v products and the same cache write, without the queries, the attention and the output projection.  `far`: a
// streamed cache's far cells (the chunk's rows are written there and read from the stage; stage_prefetch has run).
void chunk_attn(Model& m, const Layer& L, uint16_t* kc, uint16_t* vc, int T, int64_t pos, cudaStream_t s,
                kernels::KvInt8 q8 = {}, bool cells_only = false, kernels::KvFar far_kv = {}) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd, AQ = g.n_head * g.head_dim;
    const bool f8 = all_f8({&L.q, &L.k, &L.v, &L.o}), nvfp4 = all_nvfp4({&L.q, &L.k, &L.v, &L.o});
    if (f8 || nvfp4) {
        // the norm in the quantizer, the q, k and v products BF16 out (F8: one product), the gate's rows straight to E4M3 for
        // an F8 o, else to BF16 rows with each row's amax, read once by o's FP4 quantizer
        const auto product = [&](const Linear& l, float* dst) {
            prefill::fp4_dense::product_bf16(l.w, l.scale, l.rows, H, b.a4, b.gs, T, bf(dst), l.rows, s);
        };
        if (f8) prefill::fp8::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.xq, nullptr, s);
        else prefill::fp4_dense::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.a4, b.gs, nullptr, s);
        if (cells_only) {
            if (f8) {
                const prefill::fp8::Segment seg[2] = {f8_seg(L.k, b.k), f8_seg(L.v, b.v)};
                prefill::fp8::gemm_segmented(seg, 2, H, b.xq, T, prefill::fp8::Epilogue::StoreBf16, s);
            } else {
                product(L.k, b.k);
                product(L.v, b.v);
            }
            kernels::attn_qk_prepare_bf16(nullptr, bf(b.k), bf(b.v), nullptr, L.k_norm, g.eps, g.rope, b.pos, T, 0, g.n_kv, nullptr,
                                          pos, s, q8, kc, vc, far_kv);
            return;
        }
        if (f8) {
            const prefill::fp8::Segment seg[3] = {f8_seg(L.q, b.qfull), f8_seg(L.k, b.k), f8_seg(L.v, b.v)};
            prefill::fp8::gemm_segmented(seg, 3, H, b.xq, T, prefill::fp8::Epilogue::StoreBf16, s);
        } else {
            product(L.q, b.qfull);
            product(L.k, b.k);
            product(L.v, b.v);
        }
        kernels::attn_qk_prepare_bf16(bf(b.qfull), bf(b.k), bf(b.v), L.q_norm, L.k_norm, g.eps, g.rope, b.pos, T, g.n_head, g.n_kv,
                                      bf(b.qo), pos, s, q8, kc, vc, far_kv);
        const kernels::KvFar read = stage_far(m, far_kv, pos, T, s);
        const size_t split = kernels::gqa_prompt_split_floats(m.chunk, g.n_head, kAttnSplits);
        uint8_t* e4 = (uint8_t*) b.xq;
        float* e4s = prefill::fp8::act_scales(b.xq, T, AQ);
        if (q8.k) {   // BF16 queries and output rows
            const kernels::KvInt8 r8 = prompt_cells(m, q8, pos + T, s);
            kernels::gqa_prompt_attn_bf16(bf(b.qo), g.n_head, g.n_kv, pos, T, bf(b.ao), s, r8, b.attn_split, split, read);
            if (q8.k8v5) kernels::kv8_rotate_rows(bf(b.ao), (int64_t) T * g.n_head, s);
            if (f8) kernels::attn_gate_e4m3(bf(b.ao), bf(b.qfull), T, g.n_head, e4, e4s, s);
            else kernels::attn_gate_bf16(bf(b.ao), bf(b.qfull), T, g.n_head, bf(b.ag), b.hmax, s);
        } else {      // an fp16 cache's prompt kernel reads FP32 queries (the gate's BF16 rows reuse their buffer)
            kernels::to_f32(bf(b.qo), b.ag, (int64_t) T * AQ, s);
            kernels::gqa_prompt_attn(b.ag, kc, vc, g.n_head, g.n_kv, pos, T, b.ao, s, q8, b.attn_split, split, read);
            if (q8.k8v5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
            if (f8) kernels::attn_gate_e4m3(b.ao, bf(b.qfull), T, g.n_head, e4, e4s, s);
            else kernels::attn_gate_bf16(b.ao, bf(b.qfull), T, g.n_head, bf(b.ag), b.hmax, s);
        }
        if (f8) chunk_residual_f8(m, L.o, T, s);
        else chunk_residual_fp4(m, L.o, bf(b.ag), b.hmax, AQ, T, s);
        return;
    }
    kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    if (cells_only) {
        chunk_act(m, b.xn, L.k.type, H, T, s);
        gemm(m, L.k, b.k, T, s);
        if (L.v.type != L.k.type) chunk_act(m, b.xn, L.v.type, H, T, s);
        gemm(m, L.v, b.v, T, s);
        kernels::attn_qk_prepare(nullptr, b.k, b.v, nullptr, L.k_norm, g.eps, g.rope, b.pos, T, 0, g.n_kv, nullptr, kc, vc, pos, s,
                                 256, true, 0, nullptr, q8, far_kv);
        return;
    }
    chunk_act(m, b.xn, L.q.type, H, T, s);
    gemm(m, L.q, b.qfull, T, s);
    if (L.k.type != L.q.type) chunk_act(m, b.xn, L.k.type, H, T, s);
    gemm(m, L.k, b.k, T, s);
    if (L.v.type != L.k.type) chunk_act(m, b.xn, L.v.type, H, T, s);
    gemm(m, L.v, b.v, T, s);
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, T, g.n_head, g.n_kv, b.qo, kc, vc,
                             pos, s, 256, true, 0, nullptr, q8, far_kv);
    kernels::gqa_prompt_attn(b.qo, kc, vc, g.n_head, g.n_kv, pos, T, b.ao, s, prompt_cells(m, q8, pos + T, s), b.attn_split,
                             kernels::gqa_prompt_split_floats(m.chunk, g.n_head, kAttnSplits), stage_far(m, far_kv, pos, T, s));
    if (q8.k8v5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
    kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s);
    chunk_residual(m, L.o, b.ag, AQ, T, s);
}

void chunk_gdn(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd, VD = g.value_width(), HV = g.gdn_v_heads;
    float* state = st.gdn + (size_t) gi * st.gdn_floats;
    float* hist = state + (size_t) g.gdn_state * HV * g.gdn_state;
    const bool f8 = all_f8({&L.qkv, &L.z, &L.out}), nvfp4 = all_nvfp4({&L.qkv, &L.z, &L.out});
    if (f8 || nvfp4) {
        // the norm in the quantizer (the normed rows kept for a/b, BF16), the qkv and z products BF16 out (F8: one product),
        // the conv and the recurrence on BF16 rows, the closing norm straight to E4M3 for an F8 out, else to BF16 rows with
        // each row's amax, read once by out's FP4 quantizer
        if (f8) {
            prefill::fp8::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.xq, bf(b.xn), s);
            const prefill::fp8::Segment seg[2] = {f8_seg(L.qkv, b.qkv), f8_seg(L.z, b.z)};
            prefill::fp8::gemm_segmented(seg, 2, H, b.xq, T, prefill::fp8::Epilogue::StoreBf16, s);
        } else {
            prefill::fp4_dense::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.a4, b.gs, bf(b.xn), s);
            prefill::fp4_dense::product_bf16(L.qkv.w, L.qkv.scale, L.qkv.rows, H, b.a4, b.gs, T, bf(b.qkv), L.qkv.rows, s);
            prefill::fp4_dense::product_bf16(L.z.w, L.z.scale, L.z.rows, H, b.a4, b.gs, T, bf(b.z), L.z.rows, s);
        }
        kernels::gdn_gating_proj(bf(b.xn), L.w_ab, L.dt, L.ssm_a, b.gate, b.beta, T, HV, H, s);
        if (f8) {
            kernels::gdn_recurrence_bf16(state, hist, bf(b.qkv), L.conv, b.gate, b.beta, bf(b.z), L.gamma, g.eps, b.work, b.y, T, s, g.gdn_gate,
                                         (uint8_t*) b.xq, prefill::fp8::act_scales(b.xq, T, VD), nullptr, nullptr, HV);
            chunk_residual_f8(m, L.out, T, s);
            return;
        }
        kernels::gdn_recurrence_bf16(state, hist, bf(b.qkv), L.conv, b.gate, b.beta, bf(b.z), L.gamma, g.eps, b.work, b.y, T, s, g.gdn_gate,
                                     nullptr, nullptr, bf(b.yn), b.hmax, HV);
        chunk_residual_fp4(m, L.out, bf(b.yn), b.hmax, VD, T, s);
        return;
    }
    {
        kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
        chunk_act(m, b.xn, L.qkv.type, H, T, s);
        gemm(m, L.qkv, b.qkv, T, s);
        if (L.z.type != L.qkv.type) chunk_act(m, b.xn, L.z.type, H, T, s);
        gemm(m, L.z, b.z, T, s);
    }
    kernels::gdn_gating_proj(b.xn, L.w_ab, L.dt, L.ssm_a, b.gate, b.beta, T, HV, H, s);
    kernels::gdn_recurrence(state, hist, b.qkv, L.conv, b.gate, b.beta, b.z, L.gamma, g.eps, b.work, b.y, nullptr, T, s, g.gdn_gate, b.yn, nullptr, nullptr, HV);
    chunk_residual(m, L.out, b.yn, VD, T, s);
}


void chunk_ffn(Model& m, const Layer& L, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd;
    if (g.moe_experts > 0) {   // the shared expert's product into tmp, then the routed experts and the gated sum
        kernels::rms_norm_rows(residual(b), L.ffn_norm, b.xn, T, H, g.eps, s);
        chunk_act(m, b.xn, L.gate.type, H, T, s);
        gemm(m, L.gate, b.g, T, s);
        if (L.up.type != L.gate.type) chunk_act(m, b.xn, L.up.type, H, T, s);
        gemm(m, L.up, b.u, T, s);
        kernels::swiglu_scaled(b.g, b.u, L.gate.scale, L.up.scale, b.h, T, g.n_ff, g.n_ff, s);
        chunk_act(m, b.h, L.down.type, g.n_ff, T, s);
        gemm(m, L.down, b.tmp, T, s);
        if (L.down.scale) kernels::scale_values(b.tmp, L.down.scale, (int64_t) T * H, s);
        moe_apply(m, L, residual(b), b.xn, b.tmp, T, true, s);
        return;
    }
    if (all_nvfp4({&L.gate, &L.up, &L.down})) {
        // NVFP4 planes: the norm in the quantizer, W4A4 on the TMA products, gate and up as one SwiGLU product, the residual
        // added by down's; H is BF16 (in b.h's buffer), read once by its quantizer
        uint16_t* h16 = reinterpret_cast<uint16_t*>(b.h);
        prefill::fp4_dense::rms_norm_quantize(residual(b), L.ffn_norm, g.eps, T, H, b.a4, b.gs, nullptr, s);
        prefill::fp4_dense::swiglu(L.gate.w, L.up.w, L.gate.scale, L.up.scale, L.gate.rows, H, b.a4, b.gs, T, h16, g.n_ff, s,
                                   b.hmax);
        prefill::fp4_dense::quantize_amax(h16, b.hmax, T, g.n_ff, g.n_ff, b.a4, b.gs, s);
        prefill::fp4_dense::product_add_bf16(L.down.w, L.down.scale, L.down.rows, g.n_ff, b.a4, b.gs, T, residual(b), H, s);
        return;
    }
    if (all_f8({&L.gate, &L.up, &L.down})) {
        // FP8: the norm in the quantizer, gate and up as one segmented product (scales applied), down added directly into residual
        prefill::fp8::rms_norm_quantize(residual(b), L.ffn_norm, g.eps, T, H, b.xq, nullptr, s);
        const prefill::fp8::Segment seg[2] = {f8_seg(L.gate, b.g), f8_seg(L.up, b.u)};
        prefill::fp8::gemm_segmented(seg, 2, H, b.xq, T, prefill::fp8::Epilogue::Store, s);
        kernels::swiglu_scaled(b.g, b.u, nullptr, nullptr, b.h, T, g.n_ff, g.n_ff, s);
        prefill::fp8::quantize(b.h, T, g.n_ff, g.n_ff, b.xq, s);
        chunk_residual_f8(m, L.down, T, s);
        return;
    }
    kernels::rms_norm_rows(residual(b), L.ffn_norm, b.xn, T, H, g.eps, s);
    chunk_act(m, b.xn, L.gate.type, H, T, s);
    gemm(m, L.gate, b.g, T, s);
    if (L.up.type != L.gate.type) chunk_act(m, b.xn, L.up.type, H, T, s);
    gemm(m, L.up, b.u, T, s);
    kernels::swiglu_scaled(b.g, b.u, post_scale(L.gate), post_scale(L.up), b.h, T, g.n_ff, g.n_ff, s);
    chunk_residual(m, L.down, b.h, g.n_ff, T, s);
}

// The block drafter's rope: plain positions over the whole head.
kernels::RopeSpec block_rope(const BlockDrafter& bd) {
    kernels::RopeSpec r;
    r.rot = bd.head_dim;
    r.theta = bd.theta;
    return r;
}

// The drafter's input rows: cat[t] = [norm_e(embedding) | norm_h(hidden)] into x via fc (window or chunk scratch).
void mtp_input(Model& m, const float* emb, const float* hid, float* cat, int n, cudaStream_t s) {
    const Geometry& g = m.g;
    const Mtp& d = m.w.mtp;
    const int H = g.n_embd;
    kernels::rms_norm_rows(emb, d.norm_e, cat, n, H, g.eps, s, 2 * H);
    kernels::rms_norm_rows(hid, d.norm_h, cat + H, n, H, g.eps, s, 2 * H);
}

}  // namespace

void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    const Geometry& g = m.g;
    const int C = g.conv_channels();
    if (m.n_gdn == 0 || n <= 0) return;
    cudaMemcpyAsync(st.n_keep, &n, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a;
    a.state = st.gdn;
    const WindowScratch& b = m.ws;
    a.h = b.rec_h + (size_t) st.rec_row * C;
    a.qkv = b.rec_qkv + (size_t) st.rec_row * C;
    a.gate = b.rec_gate + (size_t) st.rec_row * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) st.rec_row * g.gdn_v_heads;
    a.state_stride = st.gdn_floats;
    a.h_stride = (size_t) m.rows * C;
    a.gb_stride = (size_t) m.rows * g.gdn_v_heads;
    a.C = C;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = m.n_gdn;
    a.n_keep = st.n_keep;
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers(a, s, 64, n);
    if (m.commit_n < m.commit_ev.size()) cudaEventRecord(m.commit_ev[m.commit_n++], s);
    else cudaStreamSynchronize(s);   // (more commits than events between two windows: this one lands before the next)
}

namespace {

// The block drafter's features of target layer j: its rows (`rows16`, the BF16 residual after it) through its block of the
// projection into `dacc` (j == 0 writes it, later ones add).
void win_tap(Model& m, size_t j, const uint16_t* rows16, float* dacc, int T, cudaStream_t s) {
    const Linear& fc = m.bd_dec.fc[j];
    const void* xq = rows16;
    if (!on_wg(fc.type)) {
        kernels::to_f32(rows16, m.ws.tmp, (int64_t) T * fc.cols, s);
        xq = wact(m, m.ws.tmp, fc.type, fc.cols, T, s);
    }
    prod(m, fc, xq, j == 0 ? dacc : m.ws.tmp, T, s);
    if (j > 0) kernels::add_scaled(dacc, m.ws.tmp, nullptr, (int64_t) T * m.g.n_embd, s);
}

// A window's layers [m.lb, m.le) of `rows` rows in m.ws.x, the drafter's features of its target layers into `dacc`; on a layer
// split, each card takes the residual from the card before it and hands its own to the next (SplitHand).  A middle card
// waits for the card after it and splices that card's rows into the hand the card before it is waiting on.  `layer` runs
// one layer.
template <class LayerFn>
void window_layers(Model& m, int rows, float* dacc, LayerFn layer, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const SplitHand* h = m.hand;
    const int64_t half = (int64_t) rows * g.n_embd / 2;   // the rows' BF16 values, as floats for the mapped copies
    const size_t slot = (size_t) m.rows * g.n_embd;
    const BlockDrafter& bd = m.bd_dec;
    const bool block = m.o.drafter == Drafter::Block;
    if (m.lb > 0) {
        kernels::wait_flag_ge(h->flag, 1, s);
        kernels::copy_from_mapped((float*) b.x, (const float*) h->fwd, half, s);
    }
    size_t next_target = 0, next_tap = 0;
    for (int il = m.lb; il < m.le; ++il) {
        layer(il);
        if (block && next_target < bd.target_layers.size() && bd.target_layers[next_target] == il) win_tap(m, next_target++, b.x, dacc, rows, s);
        if (m.lb > 0 && next_tap < h->taps.size() && h->taps[next_tap] == il)
            kernels::copy_from_mapped((float*) (h->ret + (1 + next_tap++) * slot), (const float*) b.x, half, s);
    }
    if (m.lb > 0 && m.split) {   // a middle card: the next card's rows, then its taps into the remaining slots of this hand
        const SplitHand* down = m.split_model->hand;
        kernels::copy_from_mapped((float*) down->fwd, (const float*) b.x, half, s);
        kernels::signal_flag(down->flag, 1, s);
        kernels::wait_flag_ge(down->flag + 1, 1, s);
        kernels::copy_from_mapped((float*) b.x, (const float*) down->ret, half, s);
        for (size_t q = 0; q < down->taps.size(); ++q)
            kernels::copy_from_mapped((float*) (h->ret + (1 + next_tap + q) * slot), (const float*) (down->ret + (1 + q) * slot), half, s);
    }
    if (m.lb > 0) {   // the card after the main one: its last rows back
        kernels::copy_from_mapped((float*) h->ret, (const float*) b.x, half, s);
        kernels::signal_flag(h->flag + 1, 1, s);
    } else if (h) {   // the main card: on to the second card, then its rows back and the features of its target layers
        kernels::copy_from_mapped((float*) h->fwd, (const float*) b.x, half, s);
        kernels::signal_flag(h->flag, 1, s);
        kernels::wait_flag_ge(h->flag + 1, 1, s);
        kernels::copy_from_mapped((float*) b.x, (const float*) h->ret, half, s);
        for (size_t q = 0; block && q < h->taps.size(); ++q) {
            kernels::copy_from_mapped((float*) b.hq, (const float*) (h->ret + (1 + q) * slot), half, s);
            win_tap(m, h->first_tap + q, (const uint16_t*) b.hq, dacc, rows, s);
        }
    }
}

// The window's work on the device, all of it from device inputs (tokens, positions, rows, first cell), so it can be
// captured once per row count and replayed at any position.
void window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree = nullptr) {
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true);   // the window gemm and its packs start early: their weights are read meanwhile
    if (m.lb == 0) embed_rows(m, b.tok, T, s);
    window_layers(m, T, st.dacc, [&](int il) {
        const Layer& L = w.layers[(size_t) il];
        if (L.kind == Mixer::Gdn) {
            win_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, tree ? tree->parent : nullptr);
        } else {
            const int ai = m.attn_index[(size_t) il];
            win_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], st.far_kv[(size_t) ai],
                     tree ? tree->mask : nullptr);
        }
        win_ffn(m, L, T, s);
    }, s);
    if (m.lb > 0) return;   // the second card of a split has no head
    const bool need_xn = st.hid != nullptr || !on_wg(w.head.type);
    prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, T, g.eps, s), st.logits, T, s);
    if (st.hid) cudaMemcpyAsync(st.hid, b.xn, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the drafter's
}

}  // namespace

namespace {

// One card's window: its inputs uploaded, then its graph for T rows (the first window of T rows runs as launched, then is
// captured for the next ones).  `tokens` null: the card takes its rows from the other (a split's second card).
bool launch_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                   std::string& err, const kernels::DraftTree* tree = nullptr) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    auto cuda_fail = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    const int32_t bounds[2] = {0, T}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    // a one-row window writes the other state buffer (st.alt_ready); the graph is the one of the buffer in use
    st.alt_ready = T == 1 && st.gdn_alt != nullptr;
    st.rec_row = 0;   // a lone window's GDN rows from the window scratch's first row
    cudaGraphExec_t& wg = (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][T];
    if (wg) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
        return cuda_ok("dense window", err);
    }
    // The first window of T rows runs as launched, then is captured for the next ones.  A layer split's window waits on the
    // other card's inside its graph: it is captured first and only its graph runs, so no kernel loads lazily (which waits for
    // the card to idle) while a wait holds the card.
    const bool split = m.hand != nullptr;
    if (!split) {
        window_body(m, st, T, pos, tree);
        if (!cuda_ok("dense window", err)) return false;
    }
    cudaGraph_t graph = nullptr;
    if (const cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed); e != cudaSuccess)
        return cuda_fail("dense window capture", e);
    window_body(m, st, T, pos, tree);
    const cudaError_t ec = cudaStreamEndCapture(s, &graph);
    const cudaError_t ei = ec == cudaSuccess ? cudaGraphInstantiate(&wg, graph, 0) : ec;
    if (ei != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        wg = nullptr;
        return cuda_fail("dense window capture", ei);
    }
    cudaGraphDestroy(graph);
    if (split) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
    }
    return cuda_ok("dense window", err);
}

// The split's flags lowered for the next window: both cards are past the last one's (the main card's stream has met the
// second card's flag, and the second card met the main card's before raising it).
void lower_flags(SplitHand& h) {
    volatile uint32_t* f = h.flag;
    f[0] = 0;
    f[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

}  // namespace

bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree) {
    if (m.split) {   // the later cards' graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        const core::OnDevice on(m.split_dev);
        if (!forward_window(*m.split_model, *st.peer, nullptr, T, pos, pos3, err, tree)) return false;
    }
    return launch_window(m, st, tokens, T, pos, pos3, err, tree);
}

namespace {

// ---- a batch window: the rows of several sessions packed (m.ws.x), the sequence-bound steps reading segment geometry
// and per-layer KV pointers from device memory (b.btab, b.attn_kv) so captured graphs depend on shape alone.

const kernels::AttnBatchMeta* batch_ameta(const Model& m) {
    return reinterpret_cast<const kernels::AttnBatchMeta*>(reinterpret_cast<const char*>(m.ws.btab) + offsetof(BatchTable, ameta));
}

int batch_total_tiles(const Geometry& g, const BatchSeg* segs, int S, int ntl) {
    if (g.n_kv <= 0) return 0;
    const int G = g.n_head / g.n_kv, R = 16 * ntl;
    int tiles = 0;
    for (int k = 0; k < S; ++k) tiles += (segs[k].T * G + R - 1) / R;
    return tiles;
}

int batch_attn_ntl(const Model& m, const BatchSeg* segs, int S, bool mtp) {
    if (m.g.n_kv <= 0) return 1;
    const int t1 = batch_total_tiles(m.g, segs, S, 1);
    const int t2 = batch_total_tiles(m.g, segs, S, 2);
    const bool i8 = !mtp && m.o.kv_quantized();
    const bool f4 = i8 && m.o.kv_fp4;
    return kernels::gqa_decode_segs_dev_ntl(t1, t2, m.o.max_context, i8, f4);
}

int batch_max_n_bucket(int max_n) {
    if (max_n <= 2) return 2;
    if (max_n <= 4) return 4;
    if (max_n <= 8) return 8;
    return 16;
}

void batch_attn(Model& m, const Layer& L, int ai, int rows, int total_tiles, int ntl, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, rows, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, rows, s);
    // every segment's queries and cache cells in one launch, then every segment's attention in one launch
    const kernels::AttnBatchMeta* meta = batch_ameta(m);
    const bool mtp = ai < 0;
    const kernels::AttnSegKv* kv = mtp ? b.attn_kv : (b.attn_kv + ai);
    const int kv_stride = mtp ? 1 : m.n_attn;
    kernels::attn_qk_prepare_segs_dev(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, rows, g.n_head, g.n_kv,
                                      b.qo, meta, kv, kv_stride, s);
    const bool k5 = !mtp && m.o.kv_k8v5;   // the MTP drafter's own cache is fp16
    const bool i8 = !mtp && m.o.kv_quantized();
    const bool f4 = i8 && m.o.kv_fp4;
    const bool gated = on_wg(L.o.type) && !k5;
    kernels::gqa_decode_attn_segs_dev(b.qo, g.n_head, g.n_kv, rows, total_tiles, meta, kv, kv_stride, i8, f4, b.attn,
                                      m.o.max_context, gated ? nullptr : b.ao, s, gated ? b.qfull : nullptr,
                                      gated ? (uint16_t*) b.xq : nullptr, ntl);
    if (k5) kernels::kv8_rotate_rows(b.ao, (int64_t) rows * g.n_head, s);
    win_attn_out(m, L, rows, s, k5);
}

void batch_gdn(Model& m, const Layer& L, int gi, size_t gdn_floats, int S, int rows, int max_n, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, rows, g.eps, s);
    kernels::DecRecArgs a = gdn_args(m, L);
    a.qkv = b.rq;
    a.single_in_place = true;   // a one-row segment's state goes straight back (stage_batch marks its session)
    // the gates once per row and head (they read b.xn only), beside the qkv/z product
    cudaEventRecord(m.gate_fork, s);
    cudaStreamWaitEvent(m.gate_side, m.gate_fork, 0);
    {
        kernels::PdlScope p(true, true);
        kernels::dec_gdn_gates(a, rows, b.gab, m.gate_side);
    }
    cudaEventRecord(m.gate_join, m.gate_side);
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, b.rq}, {&L.z, b.z}}, rows, s);
    cudaStreamWaitEvent(s, m.gate_join, 0);
    // the raw output in b.y, normed there in place when the out product reads fp32 rows
    a.o = b.y;
    if (on_wg(L.out.type)) { a.y16 = (uint16_t*) b.xq; a.y = nullptr; }
    // a block row a segment, its GDN rows straight into its session's store (the commit's)
    // in a graph the recurrence still starts early behind the product (its edge from the gates is programmatic too,
    // and it reads them after its wait); launched directly it follows the join the plain way
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    {
        kernels::PdlScope p(true, cap != cudaStreamCaptureStatusActive);
        kernels::dec_gdn_rec_seg_split(a, b.btab->first, (size_t) gi * gdn_floats, S, max_n, rows, s,
                                       b.btab->sdst, (size_t) gi * m.rows * C, (size_t) gi * m.rows * g.gdn_v_heads, b.gab);
    }
    prod_add(m, L.out, on_wg(L.out.type) ? b.xq : wact(m, b.y, L.out.type, g.value_width(), rows, s), b.x, rows, s);
}

}  // namespace

model::GraphLru<core::CapturedGraph>::Key batch_graph_key(const Model& m, const BatchSeg* segs, int S) {
    int max_n = 1;
    for (int k = 0; k < S; ++k) max_n = std::max(max_n, segs[k].T);
    uint64_t need_xn = 0;
    if (m.lb == 0) {
        bool xn = !on_wg(m.wd.head.type);
        for (int k = 0; k < S && !xn; ++k) xn = segs[k].st->hid != nullptr;
        need_xn = xn ? 1u : 0u;
    }
    const int ntl = m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1;
    const uint64_t attn_key =
        m.n_attn > 0 ? (((uint64_t) batch_total_tiles(m.g, segs, S, ntl) << 1) | (ntl == 2 ? 1u : 0u)) : 0u;
    return {
        m.n_gdn > 0 ? (uint64_t) S : 0u,
        m.n_gdn > 0 ? (uint64_t) batch_max_n_bucket(max_n) : 0u,
        attn_key,
        need_xn,
    };
}

// The batch window's work on the device, all of it from device inputs (tokens, positions, segment table and per-layer KV
// addresses), so it can be captured once per launch shape and replayed for any combination of sessions and positions.
// Per-session output copies (dacc, hid, logits) run outside the graph in Session::batch_take.
void batch_body(Model& m, const BatchSeg* segs, int S) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    const int H = g.n_embd;
    int rows = 0, max_n = 1;
    for (int k = 0; k < S; ++k) {
        rows += segs[k].T;
        max_n = std::max(max_n, segs[k].T);
    }
    const int ntl = m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1;
    const int total_tiles = m.n_attn > 0 ? batch_total_tiles(g, segs, S, ntl) : 0;
    const size_t gdn_floats = segs[0].st->gdn_floats;
    const Weights& w = m.wd;
    {
        kernels::PdlScope pdl(true);
        if (m.lb == 0) embed_rows(m, b.tok, rows, s);
        // the block drafter's features packed in b.dacc until Session::batch_take copies each session's rows
        window_layers(m, rows, b.dacc, [&](int il) {
            const Layer& L = w.layers[(size_t) il];
            if (L.kind == Mixer::Gdn) batch_gdn(m, L, m.gdn_index[(size_t) il], gdn_floats, S, rows, max_n, s);
            else batch_attn(m, L, m.attn_index[(size_t) il], rows, total_tiles, ntl, s);
            win_ffn(m, L, rows, s);
        }, s);
        if (m.lb > 0) return;   // the second card of a split has no head
        bool need_xn = !on_wg(w.head.type);
        for (int k = 0; k < S && !need_xn; ++k) need_xn = segs[k].st->hid != nullptr;
        prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, rows, g.eps, s), b.hl, rows, s);
    }
}

void stage_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3) {
    if (S < 1 || S > kernels::kWindowSegsMax) return;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    int rows = 0;
    BatchTable tab{};
    tab.ameta.n = S;
    const int G = m.g.n_kv > 0 ? m.g.n_head / m.g.n_kv : 0;
    const int R = 16 * (m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1);
    std::vector<kernels::AttnSegKv> host_kv;
    if (m.n_attn > 0) host_kv.resize((size_t) S * (size_t) m.n_attn);
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        st.alt_ready = false;   // the batch recurrence leaves its state to the commit, but a one-row segment's
        st.state_written = T == 1 && m.n_gdn > 0;   // state, which it writes in place (the commit keeps the conv history)
        tab.ameta.row0[k + 1] = rows + T;
        if (G > 0) tab.ameta.tile0[k + 1] = tab.ameta.tile0[k] + (T * G + R - 1) / R;
        tab.ameta.pos0[k] = (int32_t) segs[k].pos;
        tab.ameta.tree_mask[k] = segs[k].tree ? segs[k].tree->mask : nullptr;
        for (int ai = 0; ai < m.n_attn; ++ai)
            host_kv[(size_t) k * (size_t) m.n_attn + (size_t) ai] = {
                st.kc[(size_t) ai], st.vc[(size_t) ai], st.kq[(size_t) ai], st.far_kv[(size_t) ai]};
        tab.first[k] = {st.gdn, rows, 0, T, T, k, (int32_t) segs[k].pos, segs[k].tree ? segs[k].tree->parent : nullptr};
        const size_t C = (size_t) m.g.conv_channels(), HV = (size_t) m.g.gdn_v_heads;
        if (m.n_gdn > 0) tab.sdst[k] = {b.rec_qkv + rows * C, b.rec_h + rows * C, b.rec_gate + rows * HV, b.rec_beta + rows * HV};
        st.rec_row = rows;
        rows += T;
    }
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.btab, &tab, sizeof tab, cudaMemcpyHostToDevice, s);
    if (!host_kv.empty())
        cudaMemcpyAsync(b.attn_kv, host_kv.data(), host_kv.size() * sizeof(kernels::AttnSegKv), cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) rows * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

namespace {

// One card of a layer split's batch window (forward_batch); `tokens` null on the second card. Only captured, as
// launch_window's: each card's graph keyed by launch shape alone in its model's batch.
bool launch_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    const cudaStream_t s = segs[0].st->stream;
    stage_batch(m, segs, S, tokens, pos3);
    int rows = 0;
    for (int k = 0; k < S; ++k) rows += segs[k].T;
    model::GraphLru<core::CapturedGraph>::Key key = batch_graph_key(m, segs, S);
    key.push_back((uint64_t) rows);
    if (core::CapturedGraph* g = m.batch.graphs.find(key)) {
        if (!g->launch(s, err)) return false;
        return cuda_ok("dense batch window", err);
    }
    core::CapturedGraph g;
    if (!g.begin(s, err)) return false;
    batch_body(m, segs, S);
    if (!g.end(s, err)) return false;
    if (!m.batch.graphs.insert(std::move(key), std::move(g)).launch(s, err)) return false;
    return cuda_ok("dense batch window", err);
}

}  // namespace

bool forward_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    if (S < 1 || S > kernels::kWindowSegsMax) {
        err = "dense batch window of " + std::to_string(S) + " segments exceeds kWindowSegsMax (" +
              std::to_string(kernels::kWindowSegsMax) + ")";
        return false;
    }
    if (m.split) {   // the later cards' sessions, their graphs first: each waits for the residual from the card before it
        lower_flags(*m.hand);
        if (m.split_model->hand != nullptr && m.split_model->hand != m.hand) lower_flags(*m.split_model->hand);
        std::vector<BatchSeg> ps((size_t) S);
        for (int k = 0; k < S; ++k) ps[(size_t) k] = {segs[k].st->peer.get(), segs[k].T, segs[k].pos};
        const core::OnDevice on(m.split_dev);
        if (!forward_batch(*m.split_model, ps.data(), S, nullptr, pos3, err)) return false;
    }
    return launch_batch(m, segs, S, tokens, pos3, err);
}

void chunk_start(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, const int32_t* pos3,
                 const int32_t* bounds) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    const int32_t own[2] = {0, T};
    cudaMemcpyAsync(b.bounds, bounds ? bounds : own, sizeof own, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    if (tokens == nullptr && rows == nullptr) return;   // the residual is placed by the caller
    // the chunk's input rows in FP32 (tmp), then the BF16 residual (the BF16 embedding rows exactly)
    if (rows != nullptr) {
        cudaMemcpyAsync(b.tmp, rows, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, s);
    } else {
        cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, T, H, b.tmp, s);
    }
    kernels::to_bf16(b.tmp, residual(b), (int64_t) T * H, s);
    // the drafter's history needs the chunk's inputs: its next-token embeddings are the chunk's own rows 1..T-1
    if (st.mtp_kc != nullptr) cudaMemcpyAsync(b.cat, b.tmp, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}

void chunk_layers(Model& m, SessionState& st, int T, int64_t pos, int l0, int l1, const BlockDrafter* taps, bool read_last) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    const cudaStream_t s = st.stream;
    // A chunk gives no logits (a prompt's last token runs as a decode window), so the last layer's rows are read only by
    // a drafter: the MTP history takes every row's final hidden state, a block drafter the rows of its target layers.
    // When neither reads them, the last layer leaves only what the session keeps: an attention layer its cells; its FFN
    // is not run.
    const bool last_read = read_last || st.mtp_kc != nullptr ||
                           (taps && std::find(taps->target_layers.begin(), taps->target_layers.end(), g.n_layers - 1) !=
                                        taps->target_layers.end());
    // K/V streaming: the next attention layer that attends gets its earlier far cells staged meanwhile
    const auto prefetch_from = [&](int il0) {
        if (m.stage.at >= pos) return;
        for (int j = il0; j < l1; ++j)
            if (w.layers[(size_t) j].kind == Mixer::Attention) {
                if (j < g.n_layers - 1 || last_read) stage_prefetch(m, st.far_kv[(size_t) m.attn_index[(size_t) j]], pos, s);
                return;
            }
    };
    prefetch_from(l0);
    size_t next_target = 0;
    if (taps)
        while (next_target < taps->target_layers.size() && taps->target_layers[next_target] < l0) ++next_target;
    for (int il = l0; il < l1; ++il) {
        const Layer& L = w.layers[(size_t) il];
        const bool unread = il == g.n_layers - 1 && !last_read;
        if (L.kind == Mixer::Gdn) {
            chunk_gdn(m, st, L, m.gdn_index[(size_t) il], T, s);
        } else {
            const int ai = m.attn_index[(size_t) il];
            chunk_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], unread, st.far_kv[(size_t) ai]);
            if (!unread) prefetch_from(il + 1);
        }
        if (unread) break;
        chunk_ffn(m, L, T, s);
        if (taps && next_target < taps->target_layers.size() && taps->target_layers[next_target] == il)
            chunk_tap(m, st, T, *taps, next_target++);
    }
}

void chunk_tap(Model& m, SessionState& st, int T, const BlockDrafter& taps, size_t j) {
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    const Linear& fc = taps.fc[j];
    kernels::to_f32(residual(b), b.xn, (int64_t) T * H, s);   // the target layer's rows for the drafter's fc
    chunk_act(m, b.xn, fc.type, H, T, s);
    gemm(m, fc, j == 0 ? b.dacc : b.tmp, T, s);
    if (j > 0) kernels::add_scaled(b.dacc, b.tmp, nullptr, (int64_t) T * H, s);
}

void block_ctx_chunk(Model& m, SessionState& st, const float* dacc, int n, int64_t pos) {
    const BlockDrafter& bd = m.w.dflash;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    kernels::rms_norm_rows(dacc, bd.hidden_norm, b.xn, n, H, bd.eps, s);
    chunk_act(m, b.xn, bd.layers[0].k.type, H, n, s);
    std::vector<int32_t> p3;
    text_positions(p3, n, pos, 0);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::RopeSpec rope = block_rope(bd);
    for (size_t l = 0; l < bd.layers.size(); ++l) {
        const BlockDrafter::Layer& D = bd.layers[l];
        gemm(m, D.k, b.k, n, s);
        gemm(m, D.v, b.v, n, s);
        kernels::attn_qk_prepare(nullptr, b.k, b.v, nullptr, D.k_norm, bd.eps, rope, b.pos, n, 0, bd.n_kv, nullptr,
                                 st.dk[l], st.dv[l], pos, s, bd.head_dim, false, st.dctx_cap);
    }
}

bool chunk_finish(Model& m, SessionState& st, int T, int64_t pos, std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Weights& w = m.w;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    if (m.o.drafter == Drafter::Block) block_ctx_chunk(m, st, b.dacc, T, pos);   // the chunk's rows become its context
    if (!cuda_ok("dense chunk", err)) return false;
    if (st.mtp_kc == nullptr) return true;
    // the drafter's pairs (main's normed row at cell c, the input row at c + 1): the waiting tail first
    kernels::rms_norm_rows(residual(b), w.out_norm, b.hn + H, T, H, g.eps, s);
    const bool tail = st.tail_cell == pos - 1 && pos > 0;
    const int32_t prev_tail[3] = {st.tail_pos3[0], st.tail_pos3[1], st.tail_pos3[2]};
    if (tail) cudaMemcpyAsync(b.hn, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(st.tail, b.hn + (size_t) T * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
    st.tail_cell = pos + T - 1;
    if (pos3 != nullptr) {
        const int32_t* last = pos3 + (size_t) (T - 1) * 3;
        st.tail_pos3[0] = last[0];
        st.tail_pos3[1] = last[1];
        st.tail_pos3[2] = last[2];
    } else {
        st.tail_pos3[0] = st.tail_pos3[1] = st.tail_pos3[2] = (int32_t) (pos + T - 1 + st.rope_delta);
    }
    // the embeddings moved past the normed rows: emb rows [T][H] at b.cat, normed rows at b.hn (+H when no tail)
    const int n = tail ? T : T - 1;
    if (n <= 0) return true;
    std::vector<int32_t> mtp_pos3;
    if (pos3 != nullptr) {
        mtp_pos3.resize((size_t) n * 3);
        size_t dst = 0;
        if (tail) {
            mtp_pos3[0] = prev_tail[0];
            mtp_pos3[1] = prev_tail[1];
            mtp_pos3[2] = prev_tail[2];
            dst = 3;
        }
        if (T > 1) std::copy(pos3, pos3 + (size_t) (T - 1) * 3, mtp_pos3.data() + dst);
    }
    return mtp_chunk(m, st, tail ? b.hn : b.hn + H, nullptr, tail ? b.cat : b.cat + H, n, tail ? pos - 1 : pos, err,
                     pos3 != nullptr ? mtp_pos3.data() : nullptr);
}

bool forward_chunk(Model& m, SessionState& st, const int32_t* tokens, const float* rows, int T, int64_t pos,
                   const int32_t* pos3, std::string& err, bool paced) {
    if (m.split) return split_chunk(m, st, tokens, rows, T, pos, pos3, err);
    if (!m.ensure_chunk(err)) return false;
    chunk_start(m, st, tokens, rows, T, pos3);
    const BlockDrafter* taps = m.o.drafter == Drafter::Block ? &m.w.dflash : nullptr;
    if (!paced) {
        chunk_layers(m, st, T, pos, 0, m.g.n_layers, taps);
    } else {
        constexpr int kSlice = 2;   // layers a slice launches
        for (int l0 = 0, i = 0; l0 < m.g.n_layers; l0 += kSlice, ++i) {
            if (i >= 2) cudaEventSynchronize(m.pace[i % 2]);   // the slice before the last has run
            // the slice's share of the step budget: its rows times its part of the layers
            const int64_t cost = ((int64_t) T * std::min(kSlice, m.g.n_layers - l0) + m.g.n_layers - 1) / m.g.n_layers;
            model::beside_take(cost);
            chunk_layers(m, st, T, pos, l0, std::min(m.g.n_layers, l0 + kSlice), taps);
            cudaEventRecord(m.pace[i % 2], st.stream);
        }
    }
    return chunk_finish(m, st, T, pos, err, pos3);
}

bool block_ctx_window(Model& m, SessionState& st, int n, int64_t pos, std::string& err) {
    if (n <= 0 || n > kWindow) {
        err = "block drafter context: invalid row count";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = m.g.n_embd;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    int32_t p3[kWindow * 3];
    for (int t = 0; t < n; ++t) p3[t * 3] = p3[t * 3 + 1] = p3[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(b.bpos, p3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    bool all_wg = on_wg(bd.layers[0].k.type);
    for (const BlockDrafter::Layer& D : bd.layers)
        all_wg = all_wg && D.k.type == bd.layers[0].k.type && D.v.type == bd.layers[0].k.type;
    const kernels::RopeSpec rope = block_rope(bd);
    auto run_body = [&]() {
        kernels::PdlScope pdl(true, true);
        const void* xq = wnorm(m, st.dacc, bd.hidden_norm, all_wg ? nullptr : b.xn, bd.layers[0].k.type, H, n, bd.eps, s);
        for (size_t l = 0; l < bd.layers.size(); ++l) {
            const BlockDrafter::Layer& D = bd.layers[l];
            prod_group(m, all_wg ? nullptr : b.xn, xq, D.k.type, {{&D.k, b.bk}, {&D.v, b.bv}}, n, s);
            kernels::attn_qk_prepare(nullptr, b.bk, b.bv, nullptr, D.k_norm, bd.eps, rope, b.bpos, n, 0, bd.n_kv, nullptr,
                                     st.dk[l], st.dv[l], pos, s, bd.head_dim, false, st.dctx_cap, b.pos0);
        }
    };
    cudaGraphExec_t& ge = st.bctx_wg[n];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter context graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("block drafter context", err);
    }
    run_body();
    if (!cuda_ok("block drafter context", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
        run_body();
        if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
            cudaGraphDestroy(graph);
        } else {
            if (graph) cudaGraphDestroy(graph);
            ge = nullptr;
        }
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter context", err);
}

bool block_draft(Model& m, SessionState& st, int32_t anchor, int64_t pos, int width, std::string& err) {
    SessionState* sts[1] = {&st};
    return block_draft_batch(m, sts, &anchor, &pos, &width, 1, err);
}

bool block_draft_batch(Model& m, SessionState* const* sts, const int32_t* anchors, const int64_t* pos, const int* widths, int S,
                       std::string& err, cudaStream_t stream) {
    if (S < 1 || S > m.rows) {
        err = "block drafter: a batch of " + std::to_string(S) + " sessions";
        return false;
    }
    const BlockDrafter& bd = m.bd_dec;
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = stream ? stream : sts[0]->stream;
    const int H = g.n_embd, AQ = bd.n_head * bd.head_dim, KV = bd.n_kv * bd.head_dim;
    const bool has_conv = bd.conv_group > 0;
    const int groups = has_conv ? H / bd.conv_group : 0;
    // session k's rows: r0[k] .. r0[k] + widths[k] - 1
    int r0[kBatch + 1] = {};
    for (int k = 0; k < S; ++k) {
        if (widths[k] < bd.block || widths[k] > kWindow) {
            err = "block drafter: a block of " + std::to_string(widths[k]) + " rows";
            return false;
        }
        r0[k + 1] = r0[k] + widths[k];
    }
    const int R = r0[S];
    if (R > m.rows) {
        err = "block drafter: a batch of " + std::to_string(R) + " rows";
        return false;
    }
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    // each block: its anchor, then mask tokens, at positions pos ..
    int32_t tok[kBatch];
    int32_t p3[kBatch * 3];
    for (int k = 0; k < S; ++k) {
        tok[r0[k]] = anchors[k];
        for (int i = 1; i < widths[k]; ++i) tok[r0[k] + i] = bd.mask_id;
        for (int i = 0; i < widths[k]; ++i) {
            int32_t* q = &p3[(r0[k] + i) * 3];
            q[0] = q[1] = q[2] = (int32_t) (pos[k] + i);
        }
        cudaMemcpyAsync(sts[k]->win_tok, &tok[r0[k]], sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    const int32_t bounds[2] = {0, R};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.tok, tok, (size_t) R * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.bpos, p3, (size_t) R * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const bool use_tree0 = S == 1 && bd.sel_u_scale != nullptr && sts[0]->dtree != nullptr && sts[0]->dgreedy;
    const bool can_capture = S == 1 && on_wg(m.w.head.type) && bd.window >= m.o.max_context && sts[0]->dctx_from == 0 &&
                             widths[0] == bd.block && sts[0]->dtemp == 0.0f;
    if (can_capture) {
        const int32_t first[2] = {(int32_t) pos[0], 0};
        cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    }
    auto run_body = [&](bool captured) {
    kernels::PdlScope pdl(true, true);   // after the uploads: each product stages its weights during the kernel before
    embed_rows(m, b.tok, R, s);
    const kernels::RopeSpec rope = block_rope(bd);
    // the dynamic convolution runs along each block's own rows into b.bh
    kernels::WindowSegs wsegs;
    wsegs.n = S;
    for (int k = 0; k <= S; ++k) wsegs.row0[k] = r0[k];
    const auto conv = [&](const float* x, const float* dyn, int64_t ld_dyn, const float* base) {
        kernels::dyn_conv2(x, dyn, ld_dyn, base, b.bh, R, H, bd.conv_group, s, &wsegs);
    };
    for (size_t l = 0; l < bd.layers.size(); ++l) {
        const BlockDrafter::Layer& D = bd.layers[l];
        // attention, optionally through the dynamic convolution (DFlash 2)
        if (has_conv) {
            prod(m, D.conv_a, wnorm(m, b.x, D.attn_norm, b.xn, D.conv_a.type, H, R, bd.eps, s), b.dyn, R, s);
            conv(b.xn, b.dyn, D.conv_a.rows, D.base_a);
            prod_group(m, b.bh, wact(m, b.bh, D.q.type, H, R, s), D.q.type, {{&D.q, b.bq}, {&D.k, b.bk}, {&D.v, b.bv}}, R, s);
        } else {
            const void* aq = wnorm(m, b.x, D.attn_norm, b.xn, D.q.type, H, R, bd.eps, s);
            prod_group(m, b.xn, aq, D.q.type, {{&D.q, b.bq}, {&D.k, b.bk}, {&D.v, b.bv}}, R, s);
        }
        kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
        int64_t cells = 0;
        for (int k = 0; k < S; ++k) {
            SessionState& st = *sts[k];
            const size_t q0 = (size_t) r0[k];
            const int B = widths[k];
            kernels::attn_qk_prepare(b.bq + q0 * AQ, b.bk + q0 * KV, b.bv + q0 * KV, D.q_norm, D.k_norm, bd.eps, rope,
                                     b.bpos + q0 * 3, B, bd.n_head, bd.n_kv, b.bqo + q0 * AQ, st.dk[l], st.dv[l], pos[k], s,
                                     bd.head_dim, false, st.dctx_cap, captured ? b.pos0 : nullptr);
            gs[k].k_cache = st.dk[l];
            gs[k].v_cache = st.dv[l];
            gs[k].pos0 = pos[k];
            gs[k].T = B;
            gs[k].hi = pos[k] + B;
            gs[k].window = bd.window;
            gs[k].cap = st.dctx_cap;
            gs[k].min_pos = std::clamp<int64_t>(st.dctx_from, 0, pos[k]);   // context below dctx_from is gone
            gs[k].pos_dev = captured ? b.pos0 : nullptr;
            cells = std::max<int64_t>(cells, st.dctx_cap);
        }
        // every block's attention in one launch (a drafter's rows: the launch shape may differ from a lone block's)
        kernels::gqa_window_attn_segs(b.bqo, bd.n_head, bd.n_kv, bd.head_dim, gs, S, b.battn, cells, b.bao, s, true);
        prod(m, D.o, wact(m, b.bao, D.o.type, AQ, R, s), b.tmp, R, s);
        if (has_conv) {
            conv(b.tmp, b.dyn + 2 * groups, D.conv_a.rows, D.base_a + 2 * H);
            kernels::add_scaled(b.x, b.bh, nullptr, (int64_t) R * H, s);
        } else {
            kernels::add_scaled(b.x, b.tmp, nullptr, (int64_t) R * H, s);
        }
        // the FFN, likewise
        if (has_conv) {
            prod(m, D.conv_f, wnorm(m, b.x, D.ffn_norm, b.xn, D.conv_f.type, H, R, bd.eps, s), b.dyn, R, s);
            conv(b.xn, b.dyn, D.conv_f.rows, D.base_f);
            prod_swiglu(m, D.gate, D.up, b.bh, wact(m, b.bh, D.gate.type, H, R, s), b.h, R, s);
        } else {
            const void* fq = wnorm(m, b.x, D.ffn_norm, b.xn, D.gate.type, H, R, bd.eps, s);
            prod_swiglu(m, D.gate, D.up, b.xn, fq, b.h, R, s);
        }
        prod(m, D.down, wact(m, b.h, D.down.type, D.gate.rows, R, s), b.tmp, R, s);
        if (has_conv) {
            conv(b.tmp, b.dyn + 2 * groups, D.conv_f.rows, D.base_f + 2 * H);
            kernels::add_scaled(b.x, b.bh, nullptr, (int64_t) R * H, s);
        } else {
            kernels::add_scaled(b.x, b.tmp, nullptr, (int64_t) R * H, s);
        }
    }
    // slots 1 .. B-1 of each block: the head's candidates, then one path through them
    // the head over the vocabulary's first rows only (a BPE vocabulary's ids run roughly by frequency): its picks there
    // for a lone block, skip its unused anchor row 0 through the head and selector
    const bool skip0 = S == 1;
    const int Rh = skip0 ? R - 1 : R;
    const bool head_wg = on_wg(m.w.head.type);
    if (!head_wg && skip0) {
        const int32_t hb[2] = {0, Rh};
        cudaMemcpyAsync(b.bounds, hb, sizeof hb, cudaMemcpyHostToDevice, s);
    }
    const int64_t nv = draft_vocab(m);
    const void* hq = wnorm(m, skip0 ? b.x + (size_t) H : b.x, bd.norm, head_wg ? nullptr : b.xn, m.w.head.type, H, Rh, bd.eps, s);
    if (nv < g.n_vocab) {
        const Linear& hd = m.w.head;   // its first nv rows: F8 rows (and their scales) lead; planes keep the whole scale plane
        wg::Call c = wcall(hd);
        c.m[0] = wmat(hd, b.hl);
        c.m[0].rows = c.m[0].ld_y = nv;
        if (hd.type == kTypeNvfp4Planes) c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
        wg::gemm(c, hq, Rh, m.ws.w8, s);
    } else {
        prod(m, m.w.head, hq, b.hl, Rh, s);
    }
    {   // the selector's projection of every row (BF16 weights) on the window gemm; wnorm already packed b.xq when head_wg
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.m[0] = {(const uint8_t*) bd.sel_h, bd.rank, nullptr, b.bsel, bd.rank};
        if (!head_wg) wg::pack(b.xn, H, H, Rh, b.xq, s);
        wg::gemm(c, b.xq, Rh, m.ws.w8, s);
    }
    for (int k = 0; k < S; ++k) {
        const size_t q0 = (size_t) r0[k];
        const size_t h0 = skip0 ? 0 : q0 + 1;
        const int B = widths[k];
        kernels::row_logprobs(b.hl + h0 * (size_t) nv, B - 1, nv, b.tok + q0 + 1, bd.top_k, b.blp, b.lp_scratch, s);
        if (bd.sel_u_scale != nullptr && sts[k]->dtree != nullptr && sts[k]->dgreedy) {
            kernels::candidate_tree(b.blp, kernels::kLogprobStride, bd.top_k, b.bsel + h0 * (size_t) bd.rank, bd.pred,
                                    bd.succ, bd.rank, sts[k]->win_tok, B - 1, std::clamp(m.o.spec, 2, kWindow), sts[k]->dtree, s, bd.sel_u_scale,
                                    bd.sel_c_scale);
        } else {
            kernels::CandidateDraw draw;
            draw.temperature = sts[k]->dtemp;
            draw.seed = sts[k]->dseed;
            draw.pos0 = pos[k] + 1;
            draw.q_ids = sts[k]->dq_ids;
            draw.q_p = sts[k]->dq_p;
            kernels::candidate_path(b.blp, kernels::kLogprobStride, bd.top_k, b.bsel + h0 * (size_t) bd.rank, bd.pred, bd.succ, bd.rank,
                                    sts[k]->win_tok, B - 1, sts[k]->dids, sts[k]->dconf, draw, s, bd.sel_u_scale, bd.sel_c_scale);
        }
    }
    };
    if (can_capture) {
        cudaGraphExec_t& ge = sts[0]->bd_wg[use_tree0 ? 1 : 0];
        if (ge) {
            if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("block drafter graph", err) && false;
            if (m.ws_done) cudaEventRecord(m.ws_done, s);
            return cuda_ok("block drafter", err);
        }
        run_body(true);
        if (!cuda_ok("block drafter", err)) return false;
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            run_body(true);
            if (cudaStreamEndCapture(s, &graph) == cudaSuccess && cudaGraphInstantiate(&ge, graph, 0) == cudaSuccess) {
                cudaGraphDestroy(graph);
            } else {
                if (graph) cudaGraphDestroy(graph);
                ge = nullptr;
            }
        }
    } else {
        run_body(false);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("block drafter", err);
}

bool mtp_chunk(Model& m, SessionState& st, const float* hid, const int32_t* tok, const float* emb, int n, int64_t c0,
               std::string& err, const int32_t* pos3) {
    const Geometry& g = m.g;
    const Mtp& d = m.w.mtp;
    ChunkScratch& b = m.cs;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    (void) tok;
    // the input [n][2H] goes to b.qkv-sized phase memory: b.g holds n_ff >= 2H floats per row
    float* cat = b.g;
    mtp_input(m, emb, hid, cat, n, s);
    const int32_t bounds[2] = {0, n};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    if (pos3 != nullptr) {
        cudaMemcpyAsync(b.pos, pos3, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    } else {
        std::vector<int32_t> p3;
        text_positions(p3, n, c0, st.rope_delta);
        cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    }
    chunk_act(m, cat, d.fc.type, 2 * H, n, s);
    gemm(m, d.fc, b.tmp, n, s);
    kernels::to_bf16(b.tmp, residual(b), (int64_t) n * H, s);   // the chunk path's residual is BF16
    chunk_attn(m, d.layer, st.mtp_kc, st.mtp_vc, n, c0, s, mtp_cells(st), true);
    return cuda_ok("drafter history", err);
}

namespace {
// the drafter window's row bounds, first cell and positions to the device (`pos3`, [n][3]: explicit M-RoPE positions)
void mtp_upload(Model& m, SessionState& st, int n, int64_t c0, const int32_t* pos3, cudaStream_t s) {
    WindowScratch& b = m.ws;
    std::vector<int32_t> p3;
    if (pos3 == nullptr) text_positions(p3, n, c0, st.rope_delta);
    const int32_t bounds[2] = {0, n}, first[2] = {(int32_t) c0, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3 ? pos3 : p3.data(), (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

// the drafter window's kernels, from device inputs only (the uploads above, `hid` and `tok`)
void mtp_body(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out, float* lp_row,
              cudaStream_t s) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true, true);   // as a decode window's (its first launch follows the uploads)
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, n, H, b.tmp, s);
    mtp_input(m, b.tmp, hid, b.cat, n, s);
    prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, n, s), b.tmp, n, s);
    kernels::to_bf16(b.tmp, b.x, (int64_t) n * H, s);
    win_attn(m, d.layer, st.mtp_kc, st.mtp_vc, n, c0, s, mtp_cells(st));
    if (out) {
        win_ffn(m, d.layer, n, s);
        // the head's first rows (scaled), of which the last is read: the drafter's pick is a proposal, so it scores fewer rows
        const int64_t nv = mtp_vocab(m);
        const Linear& hd = m.mtp_head.w ? m.mtp_head : m.w.head;   // (its NVFP4 copy has the nv rows alone)
        const void* hq = wnorm(m, b.x, d.norm, b.xn, hd.type, H, n, g.eps, s);
        if (hd.type == kTypeNvfp4Planes && nv < hd.rows) {   // NVFP4 planes keep one scale plane behind all the rows
            wg::Call c = wcall(hd);
            c.m[0] = wmat(hd, b.hl);
            c.m[0].rows = c.m[0].ld_y = nv;
            c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
            wg::gemm(c, hq, n, m.ws.w8, s);
        } else {
            Linear head = hd;
            head.rows = nv;
            prod(m, head, hq, b.hl, n, s);
        }
        cudaMemcpyAsync(out, b.xn, (size_t) n * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        kernels::row_logprobs(b.hl + (size_t) (n - 1) * nv, 1, (int) nv, tok + n - 1, 1, lp_row, b.lp_scratch, s);
    }
}
}  // namespace

bool mtp_window(Model& m, SessionState& st, const float* hid, const int32_t* tok, int n, int64_t c0, float* out,
                float* lp_row, std::string& err, const int32_t* pos3, cudaStream_t stream) {
    if (n <= 0 || n > kWindow) {
        err = "drafter: invalid row count";
        return false;
    }
    const cudaStream_t s = stream ? stream : st.stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    mtp_upload(m, st, n, c0, pos3, s);
    mtp_body(m, st, hid, tok, n, c0, out, lp_row, s);
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("drafter", err);
}

namespace {
int stage_mtp_attn(Model& m, const BatchSeg* segs, int S, int ntl, cudaStream_t s) {
    kernels::AttnBatchMeta ameta{};
    ameta.n = S;
    const int G = m.g.n_head / m.g.n_kv, R = 16 * ntl;
    std::vector<kernels::AttnSegKv> kv((size_t) S);
    int row = 0;
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        ameta.row0[k + 1] = row + T;
        ameta.tile0[k + 1] = ameta.tile0[k] + (T * G + R - 1) / R;
        ameta.pos0[k] = (int32_t) segs[k].pos;
        kv[(size_t) k] = {st.mtp_kc, st.mtp_vc, mtp_cells(st), {}};
        row += T;
    }
    cudaMemcpyAsync(const_cast<kernels::AttnBatchMeta*>(batch_ameta(m)), &ameta, sizeof ameta, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(m.ws.attn_kv, kv.data(), kv.size() * sizeof(kernels::AttnSegKv), cudaMemcpyHostToDevice, s);
    return ameta.tile0[S];
}
}  // namespace

bool mtp_batch(Model& m, const MtpRow* rows, int S, cudaStream_t s, std::string& err) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    if (S < 1 || S > kernels::kWindowSegsMax) {
        err = "a batched drafter step of " + std::to_string(S) + " rows";
        return false;
    }
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    // each row's hidden input (b.y holds S rows of n_embd) and token, its rope position and its cell
    std::vector<int32_t> p3((size_t) S * 3);
    std::vector<BatchSeg> segs((size_t) S);
    for (int i = 0; i < S; ++i) {
        const MtpRow& r = rows[i];
        cudaMemcpyAsync(b.y + (size_t) i * H, r.hid, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(b.tok + i, r.tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        for (int a = 0; a < 3; ++a) p3[(size_t) i * 3 + a] = r.pos3 ? r.pos3[a] : (int32_t) (r.c0 + r.st->rope_delta);
        segs[(size_t) i] = {r.st, 1, r.c0};
    }
    const int32_t bounds[2] = {0, S};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int ntl = batch_attn_ntl(m, segs.data(), S, true);
    const int total_tiles = stage_mtp_attn(m, segs.data(), S, ntl, s);
    {   // the rows through the drafter as mtp_body takes one, each row's attention over its own session's cache
        kernels::PdlScope pdl(true, true);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, S, H, b.tmp, s);
        mtp_input(m, b.tmp, b.y, b.cat, S, s);
        prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, S, s), b.tmp, S, s);
        kernels::to_bf16(b.tmp, b.x, (int64_t) S * H, s);
        batch_attn(m, d.layer, -1, S, total_tiles, ntl, s);
        win_ffn(m, d.layer, S, s);
        const int64_t nv = mtp_vocab(m);
        const Linear& hd = m.mtp_head.w ? m.mtp_head : m.w.head;
        const void* hq = wnorm(m, b.x, d.norm, b.xn, hd.type, H, S, g.eps, s);
        if (hd.type == kTypeNvfp4Planes && nv < hd.rows) {
            wg::Call c = wcall(hd);
            c.m[0] = wmat(hd, b.hl);
            c.m[0].rows = c.m[0].ld_y = nv;
            c.m[0].scales = (const uint8_t*) hd.w + kernels::nvfp4p::scale_offset(hd.rows, hd.cols);
            wg::gemm(c, hq, S, m.ws.w8, s);
        } else {
            Linear head = hd;
            head.rows = nv;
            prod(m, head, hq, b.hl, S, s);
        }
        kernels::row_logprobs(b.hl, S, (int) nv, b.tok, 1, b.lp, b.lp_scratch, s);
    }
    for (int i = 0; i < S; ++i) {   // each row's output and pick into its session's chain
        cudaMemcpyAsync(rows[i].out, b.xn + (size_t) i * H, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(rows[i].lp, b.lp + (size_t) i * kernels::kLogprobStride, kernels::kLogprobStride * sizeof(float),
                        cudaMemcpyDeviceToDevice, s);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("batched drafter", err);
}

bool mtp_history_batch(Model& m, const MtpHist* hs, int S, cudaStream_t s, std::string& err) {
    const Geometry& g = m.g;
    const Mtp& d = m.wd.mtp;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    std::vector<int32_t> p3;
    std::vector<BatchSeg> segs;
    int rows = 0;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    for (int i = 0; i < S; ++i) {
        const MtpHist& h = hs[i];
        SessionState& st = *h.st;
        const int T = h.n - 1 + (h.tail ? 1 : 0);
        if (T <= 0) continue;
        if (rows + T > m.rows || (int) segs.size() >= kernels::kWindowSegsMax) {
            err = "a batched drafter history exceeds batch limits";
            return false;
        }
        const int64_t c0 = h.tail ? h.pos - 1 : h.pos;
        int r = rows;
        if (h.tail) {   // the waiting row with the window's first token
            cudaMemcpyAsync(b.y + (size_t) r * H, st.tail, (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, s);
            ++r;
        }
        if (h.n > 1)   // each kept row with the token after it
            cudaMemcpyAsync(b.y + (size_t) r * H, st.hid, (size_t) (h.n - 1) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(b.tok + rows, st.win_tok + (h.tail ? 0 : 1), (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
        for (int t = 0; t < T; ++t)
            for (int a = 0; a < 3; ++a) p3.push_back(h.tail && t == 0 ? st.tail_pos3[a] : (int32_t) (c0 + t + st.rope_delta));
        segs.push_back({&st, T, c0});
        rows += T;
    }
    if (rows == 0) return true;
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, p3.data(), p3.size() * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const int ntl = batch_attn_ntl(m, segs.data(), (int) segs.size(), true);
    const int total_tiles = stage_mtp_attn(m, segs.data(), (int) segs.size(), ntl, s);
    {   // as mtp_body without an output: the drafter's cells of every row, each segment in its own session's cache
        kernels::PdlScope pdl(true, true);
        kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, b.tok, rows, H, b.tmp, s);
        mtp_input(m, b.tmp, b.y, b.cat, rows, s);
        prod(m, d.fc, wact(m, b.cat, d.fc.type, 2 * H, rows, s), b.tmp, rows, s);
        kernels::to_bf16(b.tmp, b.x, (int64_t) rows * H, s);
        batch_attn(m, d.layer, -1, rows, total_tiles, ntl, s);
    }
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("batched drafter history", err);
}

bool mtp_step(Model& m, SessionState& st, int k, const float* hid, const int32_t* tok, int64_t c0, float* out, float* lp_row,
              std::string& err, const int32_t* pos3, cudaStream_t stream) {
    const cudaStream_t s = stream ? stream : st.stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    mtp_upload(m, st, 1, c0, pos3, s);
    cudaGraphExec_t& ge = st.mtp_wg[k];
    if (ge) {
        if (cudaGraphLaunch(ge, s) != cudaSuccess) return cuda_ok("drafter graph", err) && false;
        if (m.ws_done) cudaEventRecord(m.ws_done, s);
        return cuda_ok("drafter", err);
    }
    // the first run goes as launched (kernels load lazily), then the step is captured for the next ones
    mtp_body(m, st, hid, tok, 1, c0, out, lp_row, s);
    if (!cuda_ok("drafter", err)) return false;
    cudaGraph_t graph = nullptr;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) return cuda_ok("drafter capture", err);
    mtp_body(m, st, hid, tok, 1, c0, out, lp_row, s);
    if (cudaStreamEndCapture(s, &graph) != cudaSuccess || cudaGraphInstantiate(&ge, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        ge = nullptr;
        return cuda_ok("drafter capture", err);
    }
    cudaGraphDestroy(graph);
    if (m.ws_done) cudaEventRecord(m.ws_done, s);
    return cuda_ok("drafter", err);
}

}  // namespace basalt::dense
