// tests/models/qwen4exp/adapters_test.cpp - the places an adapter may change: each at the index the engine looks it up by, a
// layer's own projections only, the value heads in the pack's order; and the windows' memory without an adapter. No device.
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::qwen4exp;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    };
    basalt::core::ModelGeometry g;
    const basalt::adapter::Places p = adapter_places(g);
    check(p.list.size() == (size_t) g.n_layers * (size_t) Proj::kCount, "every layer has a place for every projection");
    bool layers = true, sets = true;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int k = 0; k < (int) Proj::kCount; ++k) {
            const basalt::adapter::Place& q = p.list[(size_t) adapter_place(l, (Proj) k)];
            const bool attn = basalt::core::is_qsa_layer(g, l), has = (k > (int) Proj::Out && (k != (int) Proj::ExpertDown || !g.dense())) || (k <= (int) Proj::Out && (k <= (int) Proj::O) == attn);
            sets = sets && q.gguf.empty() == !has && q.peft.empty() == !has;
            if (has) layers = layers && q.layer == l && q.in > 0 && q.out > 0 && q.gguf[0].name.rfind("blk." + std::to_string(l) + ".", 0) == 0;
        }
    check(sets, "attention and DeltaNet layers have their own projections");
    check(layers, "a place's layer, sizes and name are its index's");
    int64_t gdn = 0;
    while (basalt::core::is_qsa_layer(g, gdn)) ++gdn;
    const basalt::adapter::Blocks& z = p.list[(size_t) adapter_place(gdn, Proj::Z)].peft[0].out;
    const int S = (int) g.ssm_state_size, HK = (int) g.ssm_k_heads, R = (int) (g.ssm_v_heads / g.ssm_k_heads);
    check(z.source(0) == 0 && z.source(S) == R * S && z.source(HK * S) == S && z.source((HK + 1) * S + 5) == (R + 1) * S + 5,
          "a key head's value heads stand together in a PEFT file and apart in the pack");
    const uint64_t base = basalt::core::Verifier::arena_bytes(g, nullptr, 1000, 10, 4096, 16);
    g.adapter_rank = 16;
    check(basalt::core::Verifier::arena_bytes(g, nullptr, 1000, 10, 4096, 16) > base, "only an adapter adds to the windows' memory");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
