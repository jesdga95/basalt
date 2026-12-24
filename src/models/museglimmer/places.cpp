// src/models/museglimmer/places.cpp - see places.hpp.
#include "models/museglimmer/places.hpp"

#include "models/museglimmer/pack.hpp"

namespace basalt::models::museglimmer {

int embed_place(const Geometry& g) { return place_of(g.n_layers, At::Q); }

adapter::Places adapter_places(const Geometry& g) {
    using adapter::Place;
    adapter::Places p;
    p.archs = {"muse-glimmer", "museglimmer"};
    p.list.resize((size_t) embed_place(g) + 1);
    const int E = g.n_embd, qd = g.n_head * g.hd, kd = g.n_kv * g.hd, F = g.n_ff;
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".", h = "layers." + std::to_string(l) + ".";
        const auto put = [&](At at, int in, int out, const char* gguf, const char* peft) {
            Place& q = p.list[(size_t) place_of(l, at)];
            q.layer = l;
            q.in = in;
            q.out = out;
            q.gguf = {{b + gguf + ".weight", 0, 0, 0, 0, {}, {}}};
            q.peft = {{h + peft, 0, 0, 0, 0, {}, {}}};
        };
        put(At::Q, E, qd, "attn_q", "self_attn.q_proj");
        put(At::Gate, E, qd, "attn_gate", "self_attn.gate_proj");
        put(At::K, E, kd, "attn_k", "self_attn.k_proj");
        put(At::V, E, kd, "attn_v", "self_attn.v_proj");
        put(At::O, qd, E, "attn_output", "self_attn.o_proj");
        put(At::MlpGate, E, F, "ffn_gate", "mlp.gate_proj");
        put(At::MlpUp, E, F, "ffn_up", "mlp.up_proj");
        put(At::Down, F, E, "ffn_down", "mlp.down_proj");
        Place& s = p.list[(size_t) place_of(l, At::Stream)];
        s.kind = Place::Kind::Residual;
        s.layer = l;
        s.in = s.out = E;
    }
    Place& e = p.list[(size_t) embed_place(g)];
    e.kind = Place::Kind::Embedding;
    e.in = g.n_vocab;
    e.out = E;
    e.gguf = {{"token_embd.weight", 0, 0, 0, 0, {}, {}}};
    e.peft = {{"embed_tokens", 0, 0, 0, 0, {}, {}}};
    return p;
}

}  // namespace basalt::models::museglimmer
