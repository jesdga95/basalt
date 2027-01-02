// src/dense/forward_ops_helpers.hpp - low-level norm/projection helpers extracted from forward_ops.hpp.
#pragma once

static inline bool cuda_ok(const char* what, std::string& err) {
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
static inline bool on_wg(int type) { return type == kTypeF8 || type == kTypeNvfp4Planes || type == kTypeQ8P; }
// the scale the step after a prompt chunk product applies: an NVFP4 matrix's on MMQ (its product leaves it out), none after
// F8 and NVFP4 planes (their products apply it)
static inline const float* post_scale(const Linear& l) { return l.type == kTypeF8 || l.type == kTypeNvfp4Planes ? nullptr : l.scale; }
static inline int mmq_tile(const Model& m, int T) { return T <= kNarrow ? kNarrow : m.rows; }
// the vocabulary rows the block drafter's head scores: the first kDraftVocab when the head is in planes or F8, else all
static inline int64_t draft_vocab(const Model& m) {
    const Linear& hd = m.w.head;
    return (hd.type == kTypeNvfp4Planes || hd.type == kTypeF8) && hd.rows > kDraftVocab ? kDraftVocab : m.g.n_vocab;
}

// rows 0..T-1 of x readied for products of `type`
static inline const void* wact(Model& m, const float* x, int type, int64_t cols, int T, cudaStream_t s) {
    if (on_wg(type)) {
        wg::pack(x, cols, cols, T, m.ws.xq, s);
        return m.ws.xq;
    }
    prefill::mmq::quantize(x, nullptr, m.ws.x8, type, cols, cols, mmq_tile(m, T), s);
    return m.ws.x8;
}
// the RMS norm of x's rows into xn, readied for products of `type` (one kernel on the window gemm)
static inline const void* wnorm(Model& m, const float* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the same for BF16 rows (the residual)
static inline const void* wnorm(Model& m, const uint16_t* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the window's first rows: the embedding (BF16 in the pack) into the BF16 residual, exactly
static inline void embed_rows(Model& m, const int32_t* tok, int T, cudaStream_t s) {
    const int H = m.g.n_embd;
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, T, H, m.ws.tmp, s);
    kernels::to_bf16(m.ws.tmp, m.ws.x, (int64_t) T * H, s);
}
static inline void mmq_run(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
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
static inline wg::Call wcall(const Linear& l, wg::Epilogue epi = wg::Epilogue::Store) {
    wg::Call c;
    c.fmt = l.type == kTypeF8 ? wg::Format::F8 : l.type == kTypeQ8P ? wg::Format::Q8 : wg::Format::Nvfp4;
    c.K = l.cols;
    c.epi = epi;
    return c;
}
static inline wg::Matrix wmat(const Linear& l, float* y) {
    wg::Matrix w{(const uint8_t*) l.w, l.rows, l.scale, y, l.rows};
    w.row_scales = l.row_scales;
    return w;
}

// y [T][rows] = scale W x
static inline void prod(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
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
static inline void prod_group(Model& m, const float* x, const void* xq, int type, std::initializer_list<Out> outs, int T, cudaStream_t s) {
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
static inline void prod_add(Model& m, const Linear& l, const void* yq, uint16_t* x, int T, cudaStream_t s) {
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
static inline void prod_swiglu(Model& m, const Linear& gate, const Linear& up, const float* x, const void* xq, float* h, int T,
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

