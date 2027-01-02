// src/models/deepseek41/places.cpp - see places.hpp.
#include "models/deepseek41/places.hpp"

#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/pack.hpp"

#include <algorithm>

namespace basalt::models::deepseek41 {

adapter::Places adapter_places(const Geometry& g, const std::vector<int>& engram, int engram_in) {
    using adapter::Place;
    adapter::Places p;
    p.archs = {"deepseek41"};
    p.list.resize((size_t) place_of(g.n_layers, At::Kv));
    const int E = g.n_embd, F = g.n_ff_exp * std::max(g.n_shared, 1);
    for (int l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".", h = "layers." + std::to_string(l) + ".";
        const auto put = [&](At at, int in, int out, const std::string& gguf, const std::vector<std::string>& peft) {
            Place& q = p.list[(size_t) place_of(l, at)];
            q.in = in;
            q.out = out;
            q.gguf = {{b + gguf, 0, 0, 0, 0, {}, {}}};
            for (const std::string& m : peft) q.peft.push_back({h + m, 0, 0, 0, 0, {}, {}});
        };
        put(At::Kv, E, kLatent, "attn_kv.weight", {"attn.wkv"});
        put(At::Qa, E, kAttnQRank, "attn_q_a.weight", {"attn.wq_a"});
        put(At::Qb, kAttnQRank, kAttnHeads * kAttnHeadDim, "attn_q_b.weight", {"attn.wq_b"});
        put(At::Out, kAttnGroups * kAttnOutRank, E, "attn_output_b.weight", {"attn.wo_b"});
        put(At::Gate, E, F, "ffn_gate_shexp.weight", {"ffn.shared_experts.w1", "mlp.shared_experts.gate_proj"});
        put(At::Up, E, F, "ffn_up_shexp.weight", {"ffn.shared_experts.w3", "mlp.shared_experts.up_proj"});
        put(At::Down, F, E, "ffn_down_shexp.weight", {"ffn.shared_experts.w2", "mlp.shared_experts.down_proj"});
        put(At::ExpertDown, g.n_ff_exp, E, "ffn_down_exps.weight", {"mlp.experts.down_proj", "ffn.experts.w2"});
        p.list[(size_t) place_of(l, At::ExpertDown)].experts = g.n_expert;
        if (std::find(engram.begin(), engram.end(), l) != engram.end()) put(At::Engram, engram_in, 5 * E, "engram_kv.weight", {"engram.wkv"});
        put(At::OutAfter, E, E, "attn_output_b.output", {});
        put(At::DownAfter, E, E, "ffn_down_shexp.output", {});
        Place& s = p.list[(size_t) place_of(l, At::Stream)];
        s.kind = Place::Kind::Residual;
        s.in = s.out = E;
        Place& sj = p.list[(size_t) place_of(l, At::StreamJoint)];
        sj.kind = Place::Kind::Residual;
        sj.in = sj.out = kHcMult * E;
    }
    for (size_t i = 0; i < p.list.size(); ++i) p.list[i].layer = (int) i / (int) At::kCount;
    return p;
}

}  // namespace basalt::models::deepseek41
