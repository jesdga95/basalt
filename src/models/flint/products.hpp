// src/models/flint/products.hpp - the weight products the decode window and the prompt path share, all of NVFP4 planes
// against bf16 rows (the checkpoint's activations are 16-bit), and the router's settings.
#pragma once

#include "basalt/kernels/router.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "models/flint/model.hpp"

#include <initializer_list>

namespace basalt::models::flint {

struct Out {
    const Mat* m;
    float* y;
    int64_t ld;
};

/// Up to three matrices of one K against the same rows, in one launch.
inline void products(std::initializer_list<Out> outs, kernels::wgemm::Epilogue epi, const void* act, int rows,
                     const kernels::wgemm::Workspace& ws, void* stream) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Nvfp4;
    c.K = outs.begin()->m->K;
    c.n = 0;
    for (const Out& o : outs) c.m[c.n++] = {o.m->w, o.m->rows, o.m->scale, o.y, o.ld};
    c.epi = epi;
    kernels::wgemm::gemm(c, act, rows, ws, stream);
}

/// x += down(silu(gate(act)) * up(act)): a dense layer's MLP or an expert layer's shared expert; `inner` holds the inner rows.
inline void mlp(const LayerWeights& w, float* x, int64_t ld, const void* act, void* inner, int rows,
                const kernels::wgemm::Workspace& ws, void* stream) {
    kernels::wgemm::Call c;
    c.fmt = kernels::wgemm::Format::Nvfp4;
    c.K = w.gate.K;
    c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, w.gate.rows};
    c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, w.up.rows};
    c.n = 2;
    c.epi = kernels::wgemm::Epilogue::SwiGLU;
    c.act_out = inner;
    kernels::wgemm::gemm(c, act, rows, ws, stream);
    products({{&w.down, x, ld}}, kernels::wgemm::Epilogue::Add, inner, rows, ws, stream);
}

inline kernels::RouterArgs router_args(const Geometry& g) {
    kernels::RouterArgs a;
    a.n_expert = g.n_expert, a.n_embd = g.n_embd, a.k = g.n_used, a.weight_scale = 1.f, a.gate = kernels::RouterGate::Sigmoid;
    return a;
}

}  // namespace basalt::models::flint
