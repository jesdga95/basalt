// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/model/beside.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "models/museglimmer/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::models::museglimmer {

namespace fp4d = basalt::prefill::fp4_dense;
namespace wg = basalt::kernels::wgemm;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E);
    qg_ = c.take<float>(C * (2 * qd + 2 * kd)), qp_ = c.take<float>(C * qd), att_ = c.take<float>(C * qd);
    g_ = c.take<float>(C * F), u_ = c.take<float>(C * F);
    a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max({E, qd, F})));
    gs_ = c.take<float>(C);
    act_ = c.take<uint16_t>(C * std::max(E, qd)), act_h_ = c.take<uint16_t>(C * F);
    size_t part = 0, tick = 0;
    window_workspace(g, part, tick);
    const size_t groups = (C + wg::kRows - 1) / wg::kRows;
    wpart_n_ = part * groups, wtick_n_ = tick * groups;
    wpart_ = c.take<float>(wpart_n_), wtick_ = c.take<int32_t>(wtick_n_);
}

uint64_t PromptPath::bytes(const Geometry& g) {
    PromptPath p;
    Carve c;
    p.layout(c, g);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    Carve c;
    layout(c, m.geo());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo());
    cudaMemset(wtick_, 0, wtick_n_ * sizeof(int32_t));
    return true;
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    const Mat& em = m.embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, E, g.rms_eps, x_, st);
    const int32_t* pos = io_ + kChunk;
    static const bool a4 = std::getenv("BASALT_GLIMMER_PROMPT_A4") != nullptr;   // MEASURE ONLY
    if (!a4) {
        chunk_a16(rows, pos0, pos, caches, st, paced);
        return;
    }
    constexpr int kSlice = 4;   // layers a paced slice launches
    for (int l = 0; l < g.n_layers; ++l) {
        if (paced && l % kSlice == 0) {   // the slice's share of the step budget: its rows times its part of the layers
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);   // the slice before the last has run
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        // attention: the stacked projections in one product, the gate's rows beside the queries'
        fp4d::rms_norm_quantize(x_, w.attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
        fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.kv_type(), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
        fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        // the MLP: gate and up in fp32, their SwiGLU rounded to FP4 once for the down product
        fp4d::rms_norm_quantize(x_, w.ffn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
        fp4d::product(w.gate.w, w.gate.scale, F, E, a4_, gs_, rows, g_, F, false, st);
        fp4d::product(w.up.w, w.up.scale, F, E, a4_, gs_, rows, u_, F, false, st);
        swiglu_mul(g_, u_, rows, (int) F, F, st);
        fp4d::quantize(g_, rows, F, F, a4_, gs_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4_, gs_, rows, mlp_, E, false, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == g.n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

// The A16 chunk: the decode forward's products (window_gemm, the release's NVFP4 weights against bf16 rows), every row's
// bits those decode gives it, over all the chunk's rows in one call a product.
void PromptPath::chunk_a16(int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches, cudaStream_t st,
                           bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd;
    wg::Workspace ws;
    ws.partial = wpart_, ws.tickets = wtick_, ws.partial_floats = wpart_n_, ws.tickets_n = wtick_n_;
    auto product = [&](const Mat& w, float* y, int64_t ld, const void* act) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = w.K;
        c.m[0] = {w.w, w.rows, w.scale, y, ld};
        wg::gemm(c, act, rows, ws, st);
    };
    wg::norm_pack(x_, m.layer(0).attn_norm, g.rms_eps, E, rows, act_, nullptr, st);
    constexpr int kSlice = 4;
    for (int l = 0; l < g.n_layers; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        product(w.qgkv, qg_, QG, act_);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.kv_type(), a.kv = caches[(size_t) l];
        a.out = att_;
        attn_prompt(a, rows, st);
        wg::pack(att_, qd, qd, rows, act_, st);
        product(w.o, tmp_, E, act_);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        wg::norm_pack(x_, w.ffn_norm, g.rms_eps, E, rows, act_, nullptr, st);
        {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, g.n_ff};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, g.n_ff};
            c.n = 2;
            c.epi = wg::Epilogue::SwiGLU;
            c.act_out = act_h_;
            wg::gemm(c, act_, rows, ws, st);
        }
        product(w.down, mlp_, E, act_h_);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        if (l + 1 < g.n_layers) fe.next_w = m.layer(l + 1).attn_norm, fe.act = act_;
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == g.n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
