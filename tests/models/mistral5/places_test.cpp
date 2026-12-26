// tests/models/mistral5/places_test.cpp - the places an adapter may change in a Mistral 5 model: each at the index the engine looks
// it up by, under the names and layer numbers of the three kinds of file, a GGUF's keys and values in its own order; and the
// words that tell its conversations on disk apart. No device.
#include "models/mistral5/pack.hpp"
#include "models/mistral5/places.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <string>

using namespace basalt::models::mistral5;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    Geometry g;
    std::string err;
    check(parse_pattern("M-M-M*EME", g.blocks, g.n_moe, err), "a pattern");
    g.n_embd = 3072, g.n_ff = 12288, g.n_ff_exp = 4096, g.n_latent = 768, g.n_vocab = 131072, g.n_expert = 512, g.n_used = 10;
    const basalt::adapter::Places p = adapter_places(g);
    check((int) p.list.size() == place_of(5, At::Q), "five mixers, five layers");
    const auto at = [&](int mixer, At a) -> const basalt::adapter::Place& { return p.list[(size_t) place_of(mixer, a)]; };
    const auto called = [](const basalt::adapter::Place& q, const std::string& name) {
        return std::any_of(q.peft.begin(), q.peft.end(), [&](const auto& s) { return s.name == name; });
    };
    std::multiset<std::string> names;
    for (const auto& q : p.list)
        for (const auto* from : {&q.gguf, &q.peft})
            for (const auto& s : *from)
                if (s.rows == 0) names.insert(s.name);
    check(std::adjacent_find(names.begin(), names.end()) == names.end(), "no name stands for two places");
    // the fourth mixer is the sixth sublayer; its experts stand at its own number in the release
    check(at(3, At::Q).out == 4096 && at(3, At::Q).gguf[0].name == "blk.3.attn_q.weight" && called(at(3, At::Q), "layers.5.attention.wq") &&
              called(at(3, At::Q), "layers.3.mixer.q_proj") && called(at(3, At::Q), "layers.3.self_attn.q_proj"), "the sparse attention's names");
    check(at(3, At::Down).in == 4096 && called(at(3, At::Down), "layers.5.shared_experts.w2") && called(at(3, At::Down), "layers.3.ffn.shared_w2") &&
              at(3, At::LatUp).in == 768 && at(3, At::LatUp).gguf[0].name == "blk.3.ffn_latent_up.weight", "the shared expert and the latent projections");
    check(at(1, At::Up).out == 12288 && at(1, At::Up).layer == 1 && called(at(1, At::Up), "layers.3.ffn.ffn.w1") && called(at(1, At::Up), "layers.1.ffn.w1"),
          "a dense MLP belongs to the mixer before it");
    check(at(2, At::Up).out == 0 && at(2, At::Up).gguf.empty() && at(2, At::Stream).kind == basalt::adapter::Place::Kind::Residual,
          "a mixer alone has no MLP, and a residual");
    check(at(3, At::DownAfter).in == 3072 && at(3, At::DownAfter).gguf[0].name == "blk.3.ffn_down_shexp.output" &&
              at(1, At::DownAfter).gguf[0].name == "blk.1.ffn_down.output" && at(0, At::OutAfter).gguf[0].name == "blk.0.attn_output.output" &&
              at(2, At::DownAfter).gguf.empty(), "the steps on the outputs that write the residual");
    int fused = 0;
    for (const At a : {At::Q, At::K, At::V}) {
        const auto& s = at(4, a).peft.back();
        check(s.name == "layers.4.self_attn.in_proj_qkv" && s.rows == g.gdp.conv_cols() && s.row == fused && s.take == at(4, a).out, "a part of the fused projection");
        fused += s.take;
    }
    check(fused == g.gdp.conv_cols(), "the parts are all of it");
    const auto& k = at(4, At::K).gguf[0].out;
    std::set<int> seen;
    for (int i = 0; i < at(4, At::K).out; ++i) seen.insert(k.source(i));
    check((int) seen.size() == at(4, At::K).out && *seen.rbegin() == at(4, At::K).out - 1, "a GGUF's key rows are the same rows");
    // head 5's second step: block 5 * 3 + 1 here, 24 + 5 there
    check(k.source(16 * kGdpK + 7) == 29 * kGdpK + 7 && at(4, At::V).gguf[0].out.source(16 * kGdpV) == 29 * kGdpV && at(4, At::K).peft[0].out.from.empty(),
          "in the order of steps");
    const uint64_t without = prompt_work_bytes(g, 512, 4096, true);
    g.adapter_rank = 16;
    check(prompt_work_bytes(g, 512, 4096, true) > without, "only an adapter adds to the scratch");
    // the bytes of a saved conversation are the same in both K/V formats: the words of its file tell them apart
    Mistral5Model model;
    std::string words;
    check(Session(model).disk_identity_extra(words) && words == std::string("kv ") + kv_name(model.kv_fmt()) &&
              kv_row_bytes(KvFmt::Fp8) == kv_row_bytes(KvFmt::Int8) && kv_row_bytes(KvFmt::Nvfp4) == 288 &&
              std::string(kv_name(KvFmt::Fp8)) != kv_name(KvFmt::Int8) &&
              std::string(kv_name(KvFmt::Nvfp4)) == "nvfp4",
          "a conversation on disk names its K/V format");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
