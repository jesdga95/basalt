// tests/models/museglimmer/loop_spec_test.cpp - what Muse Glimmer tells the shared looped adapter's checkpoint reader
// (basalt/models/museglimmer/loop_hooks.hpp): the model's geometry, the core's bounds, the 7+1 LoRA targets and where
// they exist.  Host only: no pack and no device (a Geometry of the model's shape, design §2).
#include "basalt/models/museglimmer/loop_hooks.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

// Muse Glimmer 1.5 30B (Amuse-Glummer's shape, design §2): 52 layers, every 4th layer (l % 4 == 3) global, the rest
// sliding-window.
basalt::models::museglimmer::Geometry geometry() {
    basalt::models::museglimmer::Geometry g;
    g.n_layers = 52;
    g.n_embd = 6656;
    g.n_ff = 19968;
    g.n_head = 32;
    g.n_kv = 2;
    g.hd = 128;
    g.window = 2048;
    g.n_vocab = 202048;
    g.softcap = 20.f;
    g.swa.assign((size_t) g.n_layers, true);
    for (int l = 0; l < g.n_layers; ++l) g.swa[(size_t) l] = l % 4 != 3;
    return g;
}

}  // namespace

int main() {
    using namespace basalt;
    using namespace basalt::models::museglimmer;
    const Geometry g = geometry();
    check(g.swa.size() == 52, "the geometry names every layer's kind");
    int n_window = 0;
    for (int l = 0; l < 52; ++l) n_window += g.swa[(size_t) l] ? 1 : 0;
    check(n_window == 39, "39 sliding-window layers and 13 global ones");

    const model::loop::ModelSpec s = loop_model_spec(g);
    check(s.n_layers == 52 && s.n_embd == 6656 && s.hc == 1, "52 layers, width 6656, one residual stream");
    check(s.min_core_lb == 4 && s.max_core_le == 48, "the core may start at layer 4 and end at layer 48");
    // the bounds keep the DFlash taps at layers 1 and 49 outside any core the checkpoint may name (layer 25's tap reads
    // its final visit, design §2.1, §6.3), and the 4-layer global period puts a global layer beside each bound
    check(1 < s.min_core_lb, "the tap at layer 1 stays out of the core");
    check(49 >= s.max_core_le, "the tap at layer 49 stays out of the core");
    check(!g.swa[3] && g.swa[4], "layers 3 and 4: a global layer then a window layer at the lower bound");
    check(!g.swa[47] && g.swa[48], "layers 47 and 48: a global layer then a window layer at the upper bound");

    // the 7 required targets and the optional attention gate, in design §3's order
    struct Target { const char* name; int64_t in, out; };
    const Target want[8] = {
        {"self_attn.q_proj", 6656, 4096},  {"self_attn.k_proj", 6656, 256},    {"self_attn.v_proj", 6656, 256},
        {"self_attn.o_proj", 4096, 6656},  {"mlp.gate_proj", 6656, 19968},     {"mlp.up_proj", 6656, 19968},
        {"mlp.down_proj", 19968, 6656},    {"self_attn.gate", 6656, 4096},
    };
    check(kLoopTargets == 8 && kLoopRequiredTargets == 7, "7 required targets and 1 optional");
    check(s.targets.size() == 8, "the spec lists 7+1 targets");
    for (int k = 0; k < 8 && k < (int) s.targets.size(); ++k) {
        const std::string at = " (target " + std::to_string(k) + " " + want[k].name + ")";
        check(std::strcmp(kLoopTargetNames[k], want[k].name) == 0, "the target name" + at);
        check(s.targets[(size_t) k].name == want[k].name, "the spec's target name" + at);
        check(s.targets[(size_t) k].in == want[k].in && s.targets[(size_t) k].out == want[k].out, "the target's widths" + at);
    }
    // the widths are the geometry's: query width n_head * hd, key/value width n_kv * hd, MLP width n_ff
    check(s.targets[0].out == (int64_t) g.n_head * g.hd && s.targets[1].out == (int64_t) g.n_kv * g.hd &&
              s.targets[3].in == (int64_t) g.n_head * g.hd && s.targets[4].out == g.n_ff && s.targets[6].in == g.n_ff &&
              s.targets[7].out == (int64_t) g.n_head * g.hd,
          "the target widths follow the geometry");

    // target availability: every target on every layer, both layer kinds (no layer-type-specific projections)
    int wrong = 0;
    for (int l = 0; l < 52; ++l)
        for (int t = 0; t < 8; ++t)
            if (!s.target_at || !s.target_at(l, t)) ++wrong;
    check(wrong == 0, "every target exists on every layer");
    check(s.target_at && s.target_at(18, kLoopQ) && s.target_at(18, kLoopAttnGate) && s.target_at(19, kLoopDown),
          "a window core layer and a global core layer carry the targets");
    for (int l = 18; l < 34; ++l)
        for (int t = 0; t < 8; ++t)
            check(s.target_at && s.target_at(l, t), "core layer " + std::to_string(l) + " has target " + std::to_string(t));
    check(s.target_at && !s.target_at(-1, 0) && !s.target_at(52, 0), "no layer outside the model has a target");
    check(s.target_at && !s.target_at(20, -1) && !s.target_at(20, 8), "no target outside the spec exists");
    check(s.nonzero_lora, "the model's hooks apply non-zero LoRAs");

    // the design's core [18, 34) fits the bounds: 16 layers, 4 global and 12 window
    int core_global = 0;
    for (int l = 18; l < 34; ++l) core_global += g.swa[(size_t) l] ? 0 : 1;
    check(s.min_core_lb <= 18 && 34 <= s.max_core_le, "core [18, 34) is inside the bounds");
    check(core_global == 4 && 16 - core_global == 12, "core [18, 34) holds 4 global and 12 window layers");

    // the spec is the geometry's, not the model's constants: a different shape gives different widths
    Geometry g2 = g;
    g2.n_layers = 40;
    g2.n_embd = 4096;
    g2.n_ff = 11008;
    g2.n_head = 16;
    g2.n_kv = 4;
    g2.swa.assign((size_t) g2.n_layers, true);
    const model::loop::ModelSpec s2 = loop_model_spec(g2);
    check(s2.n_layers == 40 && s2.n_embd == 4096 && s2.hc == 1, "another geometry's spec follows it");
    check(s2.targets.size() == 8 && s2.targets[kLoopQ].out == 16 * 128 && s2.targets[kLoopK].out == 4 * 128 &&
              s2.targets[kLoopGate].out == 11008 && s2.targets[kLoopDown].in == 11008 && s2.targets[kLoopO].in == 16 * 128,
          "another geometry's target widths follow it");
    check(s2.target_at && s2.target_at(39, kLoopDown) && !s2.target_at(40, kLoopDown),
          "another geometry's layers are its own");

    std::printf("%s\n", failures == 0 ? "loop_spec_test: ok" : "loop_spec_test: FAILED");
    return failures == 0 ? 0 : 1;
}
