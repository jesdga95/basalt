// src/models/glm5next/places.cpp - see places.hpp.
#include "models/glm5next/places.hpp"

#include "models/glm5next/meta.hpp"
#include "models/glm5next/pack.hpp"

#include <string>
#include <vector>

namespace basalt::models::glm5next {

int head_place(const Geometry& g) { return place_of(g.n_model_layers(), At::Q); }
int embed_place(const Geometry& g) { return head_place(g) + 1; }

adapter::Places adapter_places(const Geometry& g) {
    using adapter::Place;
    adapter::Places p;
    p.archs = {kGgufArch, kArch};
    const int nl = g.n_model_layers();
    p.list.resize((size_t) embed_place(g) + 1);
    const int E = g.n_embd, nH = g.n_head, HD = g.kda_head_dim, D = nH * HD;
    const int QL = g.q_lora, KV = g.kv_lora, QK = g.qk_dim, V = g.v_dim;
    const int SH = g.shared_ffn() * g.n_shared;
    for (int l = 0; l < nl; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".", h = "layers." + std::to_string(l) + ".";
        const auto put = [&](At at, int in, int out, const std::string& gguf, const std::vector<std::string>& peft) {
            Place& q = p.list[(size_t) place_of(l, at)];
            q.layer = l;
            q.in = in;
            q.out = out;
            q.gguf = {{b + gguf, 0, 0, 0, 0, {}, {}}};
            for (const std::string& m : peft) q.peft.push_back({h + m, 0, 0, 0, 0, {}, {}});
        };
        if (g.is_mla(l)) {
            put(At::Qa, E, QL, "attn_q_a.weight", {"self_attn.q_a_proj"});
            put(At::Kv, E, KV, "attn_kv_a_mqa.weight", {"self_attn.kv_a_proj_with_mqa"});
            put(At::Qb, QL, nH * QK, "attn_q_b.weight", {"self_attn.q_b_proj"});
            put(At::Out, nH * V, E, "attn_output.weight", {"self_attn.o_proj"});
        } else {
            put(At::Q, E, D, "attn_q.weight", {"self_attn.q_proj", "linear_attn.q_proj"});
            put(At::K, E, D, "attn_k.weight", {"self_attn.k_proj", "linear_attn.k_proj"});
            put(At::V, E, D, "attn_v.weight", {"self_attn.v_proj", "linear_attn.v_proj"});
            put(At::Fa, E, HD, "ssm_f_a.weight",
                {"self_attn.f_a_proj", "self_attn.forget_gate.f_a_proj",
                 "linear_attn.f_a_proj", "linear_attn.forget_gate.f_a_proj"});
            put(At::Ga, E, HD, "ssm_g_a.weight", {"self_attn.g_a_proj", "linear_attn.g_a_proj"});
            put(At::Beta, E, nH, "ssm_beta.weight", {"self_attn.b_proj", "linear_attn.b_proj"});
            put(At::Fb, HD, D, "ssm_f_b.weight",
                {"self_attn.f_b_proj", "self_attn.forget_gate.f_b_proj",
                 "linear_attn.f_b_proj", "linear_attn.forget_gate.f_b_proj"});
            put(At::Gb, HD, D, "ssm_g_b.weight", {"self_attn.g_b_proj", "linear_attn.g_b_proj"});
            put(At::Out, D, E, "attn_output.weight", {"self_attn.o_proj", "linear_attn.o_proj"});
        }
        put(At::OutAfter, E, E, "attn_output.output", {});
        if (l < g.leading_dense) {
            put(At::Gate, E, g.n_ff, "ffn_gate.weight", {"mlp.gate_proj"});
            put(At::Up, E, g.n_ff, "ffn_up.weight", {"mlp.up_proj"});
            put(At::Down, g.n_ff, E, "ffn_down.weight", {"mlp.down_proj"});
            put(At::DownAfter, E, E, "ffn_down.output", {});
        } else if (SH > 0) {
            put(At::Gate, E, SH, "ffn_gate_shexp.weight",
                {"mlp.shared_experts.gate_proj", "mlp.shared_expert.gate_proj"});
            put(At::Up, E, SH, "ffn_up_shexp.weight",
                {"mlp.shared_experts.up_proj", "mlp.shared_expert.up_proj"});
            put(At::Down, SH, E, "ffn_down_shexp.weight",
                {"mlp.shared_experts.down_proj", "mlp.shared_expert.down_proj"});
            put(At::DownAfter, E, E, "ffn_down_shexp.output", {});
        }
        Place& s = p.list[(size_t) place_of(l, At::Stream)];
        s.kind = Place::Kind::Residual;
        s.layer = l;
        s.in = s.out = E;
    }
    Place& head = p.list[(size_t) head_place(g)];
    head.in = E;
    head.out = g.n_vocab;
    head.gguf = {{"output.weight", 0, 0, 0, 0, {}, {}}};
    head.peft = {{"lm_head", 0, 0, 0, 0, {}, {}}, {"unembed_tokens", 0, 0, 0, 0, {}, {}}};

    Place& emb = p.list[(size_t) embed_place(g)];
    emb.kind = Place::Kind::Embedding;
    emb.in = g.n_vocab;
    emb.out = E;
    emb.gguf = {{"token_embd.weight", 0, 0, 0, 0, {}, {}}};
    emb.peft = {{"embed_tokens", 0, 0, 0, 0, {}, {}}};
    return p;
}

}  // namespace basalt::models::glm5next
