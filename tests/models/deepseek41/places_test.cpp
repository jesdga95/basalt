// tests/models/deepseek41/places_test.cpp - the places an adapter may change in a DeepSeek 4.1 model: each at the index the engine
// looks it up by, under the names files use; and what a prompt without one takes. No device.
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/pack.hpp"
#include "models/deepseek41/places.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>

using namespace basalt::models::deepseek41;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    Geometry g;
    g.n_layers = 3, g.n_embd = 5120, g.n_ff_exp = 2304, g.n_shared = 1, g.n_expert = 384, g.n_used = 6;
    const basalt::adapter::Places p = adapter_places(g, {1}, 6144);
    check((int) p.list.size() == place_of(3, At::Kv), "every layer has its places");
    std::multiset<std::string> names;
    for (const auto& q : p.list)
        for (const auto* from : {&q.gguf, &q.peft})
            for (const auto& s : *from) names.insert(s.name);
    check(std::adjacent_find(names.begin(), names.end()) == names.end(), "no name stands for two places");
    const auto at = [&](int l, At a) -> const basalt::adapter::Place& { return p.list[(size_t) place_of(l, a)]; };
    const auto is = [&](int l, At a, int in, int out, const std::string& gguf, const std::string& peft) {
        const auto& q = at(l, a);
        return q.layer == l && q.in == in && q.out == out && q.gguf.size() == 1 && q.gguf[0].name == "blk." + std::to_string(l) + "." + gguf &&
               (peft.empty() ? q.peft.empty() : q.peft.at(0).name == "layers." + std::to_string(l) + "." + peft);
    };
    check(is(0, At::Kv, 5120, 512, "attn_kv.weight", "attn.wkv") && is(1, At::Qa, 5120, 1280, "attn_q_a.weight", "attn.wq_a") &&
              is(2, At::Qb, 1280, 32768, "attn_q_b.weight", "attn.wq_b") && is(2, At::Out, 8192, 5120, "attn_output_b.weight", "attn.wo_b"),
          "the attention's four products");
    check(is(0, At::Gate, 5120, 2304, "ffn_gate_shexp.weight", "ffn.shared_experts.w1") && is(0, At::Up, 5120, 2304, "ffn_up_shexp.weight", "ffn.shared_experts.w3") &&
              is(1, At::Down, 2304, 5120, "ffn_down_shexp.weight", "ffn.shared_experts.w2"), "the shared expert, gate w1, up w3, down w2");
    check(is(1, At::Engram, 6144, 25600, "engram_kv.weight", "engram.wkv") && at(0, At::Engram).gguf.empty(), "the Engram projection, on its layers only");
    check(is(2, At::OutAfter, 5120, 5120, "attn_output_b.output", "") && is(2, At::DownAfter, 5120, 5120, "ffn_down_shexp.output", ""), "the steps on outputs");
    check(at(1, At::Stream).kind == basalt::adapter::Place::Kind::Residual && at(1, At::Stream).in == 5120, "the residual streams");
    check(at(1, At::StreamJoint).kind == basalt::adapter::Place::Kind::Residual && at(1, At::StreamJoint).in == 4 * 5120 && at(1, At::StreamJoint).out == 4 * 5120, "the joint 4-stream residual");
    check(is(0, At::ExpertDown, 2304, 5120, "ffn_down_exps.weight", "mlp.experts.down_proj") &&
              at(0, At::ExpertDown).experts == 384 && names.count("layers.0.ffn.experts.w2") == 1 &&
              names.count("blk.0.ffn_gate_exps.weight") == 0 && names.count("blk.0.ffn_up_exps.weight") == 0,
          "the routed experts' down projection only");
    check(attn_batch_fixed_bytes(CacheFormat::Fp8, 16) > attn_batch_fixed_bytes(CacheFormat::Fp8, 0), "only an adapter adds to a prompt's scratch");
    check(ctxp::graph_use_node_priority(true, 1, false), "single-token non-reproducible head graph keeps node priority");
    check(!ctxp::graph_use_node_priority(true, 2, false) && !ctxp::graph_use_node_priority(true, 8, false),
          "multi-token verify head graphs use uniform launch priority");
    check(!ctxp::graph_use_node_priority(true, 1, true) && !ctxp::graph_use_node_priority(true, 8, true),
          "reproducible mode disables graph node priority");
    check(!ctxp::graph_use_node_priority(false, 1, false) && !ctxp::graph_use_node_priority(false, 8, false),
          "tail graphs always use uniform launch priority");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
