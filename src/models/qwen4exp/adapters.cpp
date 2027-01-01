// src/models/qwen4exp/adapters.cpp - see include/basalt/models/qwen4exp/adapters.hpp.
#include "basalt/models/qwen4exp/adapters.hpp"

namespace basalt::models::qwen4exp {

using basalt::adapter::Blocks;
using basalt::adapter::Place;
using basalt::adapter::Places;
using basalt::adapter::Source;

bool touches_peer(const basalt::adapter::Bank& bank, int64_t layers) {
    for (int64_t l = 0; l < layers; ++l)
        for (int p = 0; p < (int) Proj::kCount; ++p)
            if (on_peer((Proj) p) && bank.touches(adapter_place(l, (Proj) p))) return true;
    return false;
}

Places adapter_places(const core::ModelGeometry& g) {
    Places p;
    p.archs = {"qwen4exp"};
    p.list.resize((size_t) g.n_layers * (size_t) Proj::kCount + 2);
    const int N = (int) g.n_embd, AQ = (int) (g.n_head * g.head_dim), KV = (int) (g.n_head_kv * g.head_dim), F = (int) g.ffn_width();
    const int S = (int) g.ssm_state_size, HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels, ZV = S * HV;
    // a pack and a GGUF file hold the value heads of one key head apart: head v belongs to key head v % HK; the checkpoint
    // and a PEFT file hold them together
    std::vector<int> heads((size_t) HV);
    for (int v = 0; v < HV; ++v) heads[(size_t) v] = v % HK * (HV / HK) + v / HK;
    const Blocks values{0, S, heads}, after_qk{C - ZV, S, heads}, one{0, 1, heads};
    const auto whole = [](std::string name) { return Source{std::move(name), 0, 0, 0, 0, {}, {}}; };
    const auto part = [](std::string name, int rows, int row, int take) { return Source{std::move(name), rows, row, take, 0, {}, {}}; };
    const auto moved = [](std::string name, Blocks in, Blocks out) { return Source{std::move(name), 0, 0, 0, 0, std::move(in), std::move(out)}; };
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".", h = "layers." + std::to_string(l) + ".";
        const auto put = [&](Proj at, int in, int out, std::vector<Source> gguf, std::vector<Source> peft) {
            Place& q = p.list[(size_t) adapter_place(l, at)];
            q.layer = (int) l;
            q.in = in;
            q.out = out;
            q.gguf = std::move(gguf);
            q.peft = std::move(peft);
        };
        if (core::is_qsa_layer(g, l)) {
            put(Proj::Q, N, 2 * AQ, {whole(b + "attn_q.weight")}, {whole(h + "self_attn.q_proj")});
            put(Proj::K, N, KV, {whole(b + "attn_k.weight")}, {whole(h + "self_attn.k_proj")});
            put(Proj::V, N, KV, {whole(b + "attn_v.weight")}, {whole(h + "self_attn.v_proj")});
            put(Proj::O, AQ, N, {whole(b + "attn_output.weight")}, {whole(h + "self_attn.o_proj")});
        } else {
            const std::string d = h + "linear_attn.", fused = b + "attn_qkv_gate.weight", gates = b + "ssm_beta_alpha.weight";
            put(Proj::Qkv, N, C, {part(fused, C + ZV, 0, C), whole(b + "attn_qkv.weight")}, {moved(d + "in_proj_qkv", {}, after_qk)});
            put(Proj::Z, N, ZV, {part(fused, C + ZV, C, ZV), whole(b + "attn_gate.weight")}, {moved(d + "in_proj_z", {}, values)});
            put(Proj::Beta, N, HV, {part(gates, 2 * HV, 0, HV), whole(b + "ssm_beta.weight")}, {moved(d + "in_proj_b", {}, one)});
            put(Proj::Alpha, N, HV, {part(gates, 2 * HV, HV, HV), whole(b + "ssm_alpha.weight")}, {moved(d + "in_proj_a", {}, one)});
            put(Proj::Out, ZV, N, {whole(b + "ssm_out.weight")}, {moved(d + "out_proj", values, {})});
        }
        const std::string gs = g.dense() ? ".weight" : "_shexp.weight", m = h + (g.dense() ? "mlp." : "mlp.shared_expert.");
        put(Proj::Gate, N, F, {whole(b + "ffn_gate" + gs)}, {whole(m + "gate_proj")});
        put(Proj::Up, N, F, {whole(b + "ffn_up" + gs)}, {whole(m + "up_proj")});
        put(Proj::Down, F, N, {whole(b + "ffn_down" + gs)}, {whole(m + "down_proj")});
        if (!g.dense()) {
            put(Proj::ExpertDown, (int) g.n_ff, N, {whole(b + "ffn_down_exps.weight")}, {whole(h + "mlp.experts.down_proj")});
            p.list[(size_t) adapter_place(l, Proj::ExpertDown)].experts = (int) g.n_expert;
        }
        put(Proj::Stream, N, N, {}, {});
        p.list[(size_t) adapter_place(l, Proj::Stream)].kind = Place::Kind::Residual;
    }
    Place& head = p.list[(size_t) head_place(g)];
    head.layer = -1;
    head.in = N;
    head.out = kVocabRows;
    head.gguf = {whole("output.weight")};
    head.peft = {whole("lm_head"), whole("unembed_tokens")};
    Place& embed = p.list[(size_t) embed_place(g)];
    embed.kind = Place::Kind::Embedding;
    embed.layer = -1;
    embed.in = kVocabRows;
    embed.out = N;
    embed.gguf = {whole("token_embd.weight")};
    embed.peft = {whole("embed_tokens")};
    return p;
}

}  // namespace basalt::models::qwen4exp
