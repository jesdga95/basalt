// src/models/dory2/weights.cpp - the instance order and the state sizes of a run, from the geometry. No CUDA.
#include "models/dory2/weights.hpp"

namespace basalt::models::dory2 {

std::vector<Instance> instances(const Geometry& g, int loops) {
    std::vector<Instance> out;
    if (loops < 1 || g.n_in < 1 || g.n_rec < 1 || g.n_out < 1 || g.n_layers() != g.n_in + g.n_rec + g.n_out) return out;
    int gdp = 0, attn = 0;
    // Loops are 1-based here: 0 marks an instance outside the recurrent block.
    auto push = [&](int layer, int loop) {
        Instance in;
        in.layer = layer;
        in.loop = loop;
        const Kind kind = g.kinds[(size_t) layer];
        if (kind == Kind::Gdp) in.state = gdp++;
        else if (kind == Kind::Attention) in.state = attn++;
        out.push_back(in);
    };
    for (int l = 0; l < g.n_in; ++l) push(l, 0);
    for (int k = 1; k <= loops; ++k)
        for (int l = g.n_in; l < g.n_in + g.n_rec; ++l) push(l, k);
    for (int l = g.n_in + g.n_rec; l < g.n_layers(); ++l) push(l, 0);
    return out;
}

GdpShape gdp_shape(const Geometry& g) {
    GdpShape s;
    s.hv = g.gdp_hv;
    s.hk = g.gdp_hk;
    s.k = g.gdp_k;
    s.v = g.gdp_v;
    s.m = g.gdp_m;
    s.bf16 = g.gdp_bf16;
    return s;
}

StateSize state_size(const Geometry& g, int loops) {
    StateSize s;
    for (const Instance& in : instances(g, loops)) {
        const Kind kind = g.kinds[(size_t) in.layer];
        if (kind == Kind::Gdp) ++s.gdp;
        else if (kind == Kind::Attention) ++s.attn;
    }
    const GdpShape sh = gdp_shape(g);
    s.gdp_floats = (uint64_t) sh.state_floats() + (uint64_t) sh.channels() * 3;
    s.kv_cell_bytes = 2ull * (uint64_t) g.n_kv_head * (uint64_t) g.head_dim * sizeof(uint16_t);
    return s;
}

}  // namespace basalt::models::dory2
