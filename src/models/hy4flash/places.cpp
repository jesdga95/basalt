// src/models/hy4flash/places.cpp - see places.hpp.
#include "models/hy4flash/places.hpp"

#include "models/hy4flash/pack.hpp"

#include <algorithm>

namespace basalt::models::hy4flash {

adapter::Places adapter_places(const Geometry& g, const std::vector<int>& engram, int engram_in) {
    using adapter::Place;
    adapter::Places p;
    p.archs = {"hy4flash", "hy_v4_flash"};
    p.list.resize((size_t) place_of(g.n_layers, At::Kv));
    const int E = g.n_embd;
    for (int l = 0; l < g.n_layers; ++l) {
        const int H = (size_t) l < g.heads.size() ? g.heads[(size_t) l] : 0;
        const std::string b = "blk." + std::to_string(l) + ".";
        const std::string h = "layers." + std::to_string(l) + ".";
        const auto put = [&](At at, int in, int out, const std::string& gguf, const std::vector<std::string>& peft) {
            Place& q = p.list[(size_t) place_of(l, at)];
            q.in = in;
            q.out = out;
            q.gguf = {{b + gguf, 0, 0, 0, 0, {}, {}}};
            for (const std::string& m : peft) q.peft.push_back({h + m, 0, 0, 0, 0, {}, {}});
        };
        put(At::Kv, E, g.kv_lora + g.rope_dim, "attn_kv_a_mqa.weight", {"self_attn.kv_a_proj_with_mqa", "attn.wkv_a"});
        put(At::Qa, E, g.q_lora, "attn_q_a.weight", {"self_attn.q_a_proj", "attn.wq_a"});
        put(At::Qb, g.q_lora, H * g.qk_dim, "attn_q_b.weight", {"self_attn.q_b_proj", "attn.wq_b"});
        put(At::Gate, E, H * g.v_dim, "attn_gate.weight", {"self_attn.gate_proj", "attn.wo_gate"});
        put(At::Out, H * g.v_dim, E, "attn_output.weight", {"self_attn.o_proj", "attn.wo"});
        put(At::OutAfter, E, E, "attn_output.output", {});
        if (l < g.n_dense) {
            put(At::MlpGate, E, g.n_ff, "ffn_gate.weight", {"mlp.gate_proj", "ffn.w1"});
            put(At::MlpUp, E, g.n_ff, "ffn_up.weight", {"mlp.up_proj", "ffn.w3"});
            put(At::MlpDown, g.n_ff, E, "ffn_down.weight", {"mlp.down_proj", "ffn.w2"});
            put(At::DownAfter, E, E, "ffn_down.output", {});
        } else {
            put(At::MlpGate, E, g.n_ff_exp, "ffn_gate_shexp.weight",
                {"mlp.shared_experts.gate_proj", "mlp.shared_mlp.gate_proj", "ffn.shared_experts.w1"});
            put(At::MlpUp, E, g.n_ff_exp, "ffn_up_shexp.weight",
                {"mlp.shared_experts.up_proj", "mlp.shared_mlp.up_proj", "ffn.shared_experts.w3"});
            put(At::MlpDown, g.n_ff_exp, E, "ffn_down_shexp.weight",
                {"mlp.shared_experts.down_proj", "mlp.shared_mlp.down_proj", "ffn.shared_experts.w2"});
            put(At::LatDown, E, g.n_latent, "ffn_routed_down.weight",
                {"mlp.routed_down_proj", "mlp.fc1_latent_proj", "ffn.routed_expert_down_proj"});
            put(At::LatUp, g.n_latent, E, "ffn_routed_up.weight",
                {"mlp.routed_up_proj", "mlp.fc2_latent_proj", "ffn.routed_expert_up_proj"});
            put(At::DownAfter, E, E, "ffn_down_shexp.output", {});
            put(At::LatUpAfter, E, E, "ffn_routed_up.output", {});
        }
        if (engram_in > 0 && std::find(engram.begin(), engram.end(), l) != engram.end())
            put(At::Engram, engram_in, 5 * E, "engram_kv.weight", {"engram.wkv"});
        Place& s = p.list[(size_t) place_of(l, At::Stream)];
        s.kind = Place::Kind::Residual;
        s.in = s.out = E;
    }
    for (size_t i = 0; i < p.list.size(); ++i) p.list[i].layer = (int) i / (int) At::kCount;
    return p;
}

}  // namespace basalt::models::hy4flash
