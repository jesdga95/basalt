// tests/models/museglimmer/places_test.cpp - the places an adapter may change in a Muse Glimmer model: each at the index the
// engine looks it up by, under the names files use; and what a start without one takes. No device.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/places.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

using namespace basalt::models::museglimmer;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    Pack pack;
    Geometry& g = pack.geo;
    g.n_layers = 3, g.n_embd = 6656, g.n_vocab = 202048, g.n_ff = 19968, g.n_head = 32, g.n_kv = 2, g.hd = 128, g.window = 2048;
    g.swa = std::vector<bool>(3, true);
    const basalt::adapter::Places p = adapter_places(g);
    check((int) p.list.size() == g.n_layers * (int) At::kCount + 1, "every layer has its places, the embedding stands after them");
    std::set<std::string> names;
    size_t named = 0;
    for (const auto& q : p.list)
        for (const auto* from : {&q.gguf, &q.peft})
            for (const auto& s : *from) names.insert(s.name), ++named;
    check(names.size() == named, "no name stands for two places");
    const auto& gate = p.list[(size_t) place_of(1, At::Gate)];
    const auto& down = p.list[(size_t) place_of(2, At::Down)];
    check(gate.layer == 1 && gate.in == 6656 && gate.out == 4096 && gate.gguf[0].name == "blk.1.attn_gate.weight" &&
              gate.peft[0].name == "layers.1.self_attn.gate_proj", "the attention's gate");
    check(down.layer == 2 && down.in == 19968 && down.out == 6656 && down.peft[0].name == "layers.2.mlp.down_proj", "the MLP's down");
    const auto& stream = p.list[(size_t) place_of(0, At::Stream)];
    const auto& embed = p.list[(size_t) embed_place(g)];
    check(stream.kind == basalt::adapter::Place::Kind::Residual && stream.in == stream.out && embed.layer == -1 && embed.in == g.n_vocab,
          "the residual stream and the embedding");
    const uint64_t without = PromptPath::bytes(g, false, false, false, 0);
    g.adapter_rank = 16;
    check(PromptPath::bytes(g, false, false, false, 0) > without, "only an adapter adds to the scratch");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
