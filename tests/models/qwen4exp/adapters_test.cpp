// tests/models/qwen4exp/adapters_test.cpp - the places an adapter may change: each at the index the engine looks it up by, a
// layer's own projections only, the value heads in the pack's order; and the windows' memory without an adapter. No device.
//
//     build/qwen4exp_adapters_test [MODEL.basalt ADAPTER...]
//
// With arguments: reads each adapter for that model as a start would, and prints what it takes or why it is refused.
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "models/qwen4exp/meta.hpp"

#include <cstdio>
#include <limits>
#include <string>

using namespace basalt::models::qwen4exp;

static int read_files(int argc, char** argv) {
    basalt::core::ModelGeometry g;
    basalt::core::ModelFile pack;
    std::string why;
    if (!pack.open(argv[1], why) || !pack.load_meta(why) || !pack.register_gguf_view(why)) { std::printf("%s\n", why.c_str()); return 1; }
    const basalt::GgufFile file(argv[1]);
    if (const std::string refused = geometry_from_meta(file, g); !refused.empty()) { std::printf("%s\n", refused.c_str()); return 1; }
    const basalt::adapter::Places p = adapter_places(g);
    int refused = 0;
    for (int i = 2; i < argc; ++i) {
        std::vector<basalt::adapter::Named> named;
        basalt::adapter::Adapter a;
        basalt::adapter::Cost c;
        std::string err;
        if (!basalt::adapter::parse(argv[i], named, err) || !basalt::adapter::cost(p, named, c, err) ||
            !basalt::adapter::read(named[0].files, p, std::numeric_limits<uint64_t>::max(), a, err)) {
            std::printf("REFUSED %s\n", err.c_str());
            ++refused;
            continue;
        }
        std::printf("READ %s: %zu places, highest dense rank %d, %.1f MiB dense, %.1f MiB experts\n", argv[i], a.at.size(), c.rank,
                    (double) c.dense / 1048576.0, (double) c.experts / 1048576.0);
    }
    std::printf("%d of %d refused\n", refused, argc - 2);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 2) return read_files(argc, argv);
    int failures = 0;
    const auto check = [&](bool ok, const std::string& what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    };
    basalt::core::ModelGeometry g;
    const basalt::adapter::Places p = adapter_places(g);
    check(p.list.size() == (size_t) g.n_layers * (size_t) Proj::kCount + 2, "every layer has a place for every projection");
    bool layers = true, sets = true;
    for (int64_t l = 0; l < g.n_layers; ++l)
        for (int k = 0; k < (int) Proj::Stream; ++k) {
            const basalt::adapter::Place& q = p.list[(size_t) adapter_place(l, (Proj) k)];
            const bool attn = basalt::core::is_qsa_layer(g, l), has = (k > (int) Proj::Out && (k != (int) Proj::ExpertDown || !g.dense())) || (k <= (int) Proj::Out && (k <= (int) Proj::O) == attn);
            sets = sets && q.gguf.empty() == !has && q.peft.empty() == !has;
            if (has) layers = layers && q.layer == l && q.in > 0 && q.out > 0 && q.gguf[0].name.rfind("blk." + std::to_string(l) + ".", 0) == 0;
        }
    using Kind = basalt::adapter::Place::Kind;
    const basalt::adapter::Place &head = p.list[(size_t) head_place(g)], &embed = p.list[(size_t) embed_place(g)],
                                 &stream = p.list[(size_t) adapter_place(3, Proj::Stream)];
    check(head.layer == -1 && head.out == kVocabRows && head.gguf[0].name == "output.weight" && embed.kind == Kind::Embedding && embed.in == kVocabRows &&
              stream.kind == Kind::Residual && stream.layer == 3 && stream.in == stream.out,
          "the head, the embedding and the streams after a layer");
    check(sets, "attention and DeltaNet layers have their own projections");
    check(layers, "a place's layer, sizes and name are its index's");
    int64_t gdn = 0;
    while (basalt::core::is_qsa_layer(g, gdn)) ++gdn;
    const basalt::adapter::Blocks& z = p.list[(size_t) adapter_place(gdn, Proj::Z)].peft[0].out;
    const int S = (int) g.ssm_state_size, HK = (int) g.ssm_k_heads, R = (int) (g.ssm_v_heads / g.ssm_k_heads);
    check(z.source(0) == 0 && z.source(S) == R * S && z.source(HK * S) == S && z.source((HK + 1) * S + 5) == (R + 1) * S + 5,
          "a key head's value heads stand together in a PEFT file and apart in the pack");
    bool peer = true;
    for (int k = 0; k < (int) Proj::kCount; ++k) {
        const Proj q = (Proj) k;
        peer = peer && on_peer(q) == (q == Proj::Qkv || q == Proj::Z || q == Proj::Alpha || q == Proj::Beta || q == Proj::Out || q == Proj::ExpertDown);
    }
    check(peer && !on_peer(Proj::Stream), "a peer card's share: the DeltaNet mixer and the routed experts, not a control vector's streams");
    const uint64_t base = basalt::core::Verifier::arena_bytes(g, nullptr, 1000, 10, 4096, 16);
    g.adapter_rank = 16;
    check(basalt::core::Verifier::arena_bytes(g, nullptr, 1000, 10, 4096, 16) > base, "only an adapter adds to the windows' memory");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
