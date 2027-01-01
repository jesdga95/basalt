// src/models/mistral5/places.cpp - see places.hpp.
#include "models/mistral5/places.hpp"

#include "models/mistral5/pack.hpp"

namespace basalt::models::mistral5 {
namespace {

// A GGUF file orders a DeltaProduct's keys and values by step, then head; the pack and the other files by head, then step.
adapter::Blocks by_step(const GdpShape& s, int width) {
    adapter::Blocks b;
    b.width = width;
    for (int i = 0; i < s.heads * s.n; ++i) b.from.push_back(i % s.n * s.heads + i / s.n);
    return b;
}

}  // namespace

adapter::Places adapter_places(const Geometry& g) {
    using adapter::Place;
    using adapter::Source;
    adapter::Places p;
    p.archs = {"nemochonk", "mistral5"};
    const GdpShape& s = g.gdp;
    const int E = g.n_embd, qd = g.n_head * g.head_dim, fused = s.conv_cols();
    for (const Block& b : g.blocks) {
        // GGUF files and the ports count the mixers, the release every sublayer of its pattern
        const std::string n = std::to_string(b.mixer), gguf = "blk." + n + ".", port = "layers." + n + ".";
        const std::string release = "layers." + std::to_string(b.layer) + ".";
        p.list.resize((size_t) place_of(b.mixer + 1, At::Q));
        const auto after = [&](At at, const char* tensor) {
            Place& q = p.list[(size_t) place_of(b.mixer, at)];
            q.in = q.out = E;
            q.gguf = {{gguf + tensor + ".output", 0, 0, 0, 0, {}, {}}};
        };
        const auto put = [&](At at, int in, int out, const char* tensor, std::vector<std::string> modules) -> Place& {
            Place& q = p.list[(size_t) place_of(b.mixer, at)];
            q.in = in;
            q.out = out;
            q.gguf = {{gguf + tensor + ".weight", 0, 0, 0, 0, {}, {}}};
            for (std::string& m : modules) q.peft.push_back({std::move(m), 0, 0, 0, 0, {}, {}});
            return q;
        };
        if (b.kind == Kind::Mlp) {
            put(At::Up, E, g.n_ff, "ffn_up", {release + "ffn.ffn.w1", port + "ffn.w1", port + "mlp.up_proj"});
            put(At::Down, g.n_ff, E, "ffn_down", {release + "ffn.ffn.w2", port + "ffn.w2", port + "mlp.down_proj"});
            after(At::DownAfter, "ffn_down");
            continue;
        }
        const bool gdp = b.kind == Kind::Gdp;
        const auto mixer = [&](At at, int in, int out, const char* tensor, const char* w, const char* proj) -> Place& {
            return put(at, in, out, tensor, {release + "attention." + w, port + "mixer." + proj, port + "self_attn." + proj});
        };
        mixer(At::Q, E, gdp ? s.q_cols() : qd, "attn_q", "wq", "q_proj");
        Place& k = mixer(At::K, E, gdp ? s.k_cols() : g.head_dim, "attn_k", "wk", "k_proj");
        Place& v = mixer(At::V, E, gdp ? s.v_cols() : g.head_dim, "attn_v", "wv", "v_proj");
        Place& out = mixer(At::Out, gdp ? s.out_cols() : qd, E, "attn_output", "wo", "o_proj");
        after(At::OutAfter, "attn_output");
        if (gdp) {
            k.gguf[0].out = by_step(s, kGdpK);
            v.gguf[0].out = by_step(s, kGdpV);
            put(At::Gate, E, s.out_cols(), "attn_gate", {release + "attention.wo_gate", port + "mixer.o_gate_proj", port + "self_attn.in_proj_z"});
            out.peft.push_back({port + "self_attn.out_proj", 0, 0, 0, 0, {}, {}});
            int row = 0;
            for (const At at : {At::Q, At::K, At::V}) {
                Place& q = p.list[(size_t) place_of(b.mixer, at)];
                q.peft.push_back({port + "self_attn.in_proj_qkv", fused, row, q.out, 0, {}, {}});
                row += q.out;
            }
        }
        if (b.moe >= 0) {
            put(At::Up, E, g.n_ff_exp, "ffn_up_shexp", {release + "shared_experts.w1", port + "ffn.shared_w1", port + "mlp.shared_experts.up_proj"});
            put(At::Down, g.n_ff_exp, E, "ffn_down_shexp", {release + "shared_experts.w2", port + "ffn.shared_w2", port + "mlp.shared_experts.down_proj"});
            put(At::LatDown, E, g.n_latent, "ffn_latent_down",
                {release + "routed_expert_down_proj", port + "ffn.routed_expert_down_proj", port + "mlp.fc1_latent_proj"});
            put(At::LatUp, g.n_latent, E, "ffn_latent_up",
                {release + "routed_expert_up_proj", port + "ffn.routed_expert_up_proj", port + "mlp.fc2_latent_proj"});
            after(At::DownAfter, "ffn_down_shexp");
            after(At::LatUpAfter, "ffn_latent_up");
        }
        Place& stream = p.list[(size_t) place_of(b.mixer, At::Stream)];
        stream.kind = Place::Kind::Residual;
        stream.in = stream.out = E;
    }
    for (size_t i = 0; i < p.list.size(); ++i) p.list[i].layer = (int) i / (int) At::kCount;
    return p;
}

}  // namespace basalt::models::mistral5
