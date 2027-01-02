// tests/models/mistral5/dflash_parse_test.cpp - what the block drafter's loader accepts of a pack's meta.dflash2: the
// settings, the readouts against the layer pattern, the shapes the shared kernels run and every tensor's place, type and
// size in the section; and the device bytes it plans for the weights. No device.
#include "dflash_fixture.hpp"

#include "basalt/core/alloc_granule.hpp"

#include <cstdio>
#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::models::mistral5;
using basalt::core::Json;
namespace fx = dflash_fixture;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

Json json(const std::string& text) {
    Json j;
    std::string err;
    if (!basalt::core::parse_json(text.data(), text.size(), j, err)) check(false, "the fixture's meta parses: " + err);
    return j;
}

// parse() of the drafter's meta against the fixture's model.
bool parses(const fx::Drafter& d, DflashGeometry& out, std::string& err) {
    return Dflash::parse(json(d.meta()), fx::geometry(), d.section_bytes, out, err);
}

// The drafter is refused with an error that holds `why`.
void refused(const fx::Drafter& d, const std::string& why, const std::string& what) {
    DflashGeometry out;
    std::string err;
    const bool ok = parses(d, out, err);
    check(!ok && err.find(why) != std::string::npos, what + (ok ? " (accepted)" : " (" + err + ")"));
}

// The fixture with one change, refused for `why`.
void refused_after(const std::function<void(fx::Drafter&)>& change, const std::string& why, const std::string& what) {
    fx::Drafter d = fx::drafter();
    change(d);
    refused(d, why, what);
}

void refused_setting(const std::string& key, const std::string& value, const std::string& why, const std::string& what) {
    refused_after([&](fx::Drafter& d) { d.set[key] = value; }, why, what);
}

void accepted() {
    DflashGeometry g;
    std::string err;
    check(parses(fx::drafter(), g, err), "a BF16 drafter " + err);
    check(g.layers == 2 && g.block == 4 && g.mask_id == 7 && g.window == 64 && g.n_head == 4 && g.n_kv == 2 && g.hd == 128 &&
              g.ff == 512 && g.conv_group == 16 && g.rank == 32 && g.top_k == 8 && g.theta == 10000.f && g.eps == 1e-6f,
          "its settings");
    check(g.readouts == std::vector<int>({1, 3, 6}) && g.tap_slot(3) == 1 && g.tap_slot(6) == 2 && g.tap_slot(0) == -1,
          "two mixers' sublayers and the final readout, in the fc's order");
    check(parses(fx::drafter(fx::mixed), g, err), "projections in BF16, Q8_0 and NVFP4 planes " + err);
    fx::Shape one;
    one.targets = "[6]", one.taps = 1, one.block = kRows;
    check(parses(fx::drafter({}, one), g, err) && g.readouts == std::vector<int>({6}) && g.block == kRows,
          "the final readout alone, a block of a verify window's rows " + err);
    fx::Shape two;
    two.targets = "[0,1]", two.taps = 2;
    check(parses(fx::drafter({}, two), g, err) && g.readouts == std::vector<int>({0, 1}), "mixers without the final readout " + err);
}

// The released drafter's widths over the released model's pattern, as the converter stores them and all in BF16.
void released() {
    fx::Shape s;
    s.pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-", s.targets = "[5,21,39,57,72]";
    s.E = 3072, s.vocab = 262144, s.layers = 5, s.block = 16, s.mask = 999, s.window = 2048, s.heads = 16, s.ff = 6144, s.rank = 256;
    s.top_k = 32, s.taps = 5, s.filled = false;
    const auto planes = [](const std::string& n) {
        return std::string(n == "fc.weight" || n.find("_proj.weight") != std::string::npos ? "NVFP4_PLANES" : "");
    };
    const Geometry model = fx::geometry(s);
    for (const auto& [d, bytes] : {std::pair{fx::drafter(planes, s), 543123968ull}, std::pair{fx::drafter({}, s), 1119676928ull}}) {
        DflashGeometry g;
        std::string err;
        check(d.section_bytes == bytes, "the released section's " + std::to_string(bytes) + " bytes");
        check(Dflash::parse(json(d.meta()), model, d.section_bytes, g, err) && g.readouts == std::vector<int>({5, 21, 39, 57, 72}),
              "the released drafter " + err);
    }
}
void refused_settings() {
    DflashGeometry g;
    std::string err;
    check(!Dflash::parse(json("{\"arch\":\"mistral5\"}"), fx::geometry(), 1 << 20, g, err) && err == "dflash2: the pack has no meta.dflash2",
          "a pack without the record");
    check(!Dflash::parse(json("{\"dflash2\":3}"), fx::geometry(), 1 << 20, g, err) && err == "dflash2: the pack has no meta.dflash2",
          "a record that is no object");
    for (const auto& [key, value] : fx::drafter().set) {
        const std::string why = "meta.dflash2 lacks " + key;
        refused_after([&](fx::Drafter& d) { d.set.erase(key); }, why, "no " + key);
    }
    refused_after([](fx::Drafter& d) { d.set.erase("top_k"), d.set.erase("block"); }, "lacks block", "two settings missing: the first the loader reads");
    refused_setting("block", "4.0", "lacks block", "a fractional block");
    refused_setting("rank", "4294967328", "lacks rank", "a rank past int's range");
    refused_setting("rope_theta", "\"10000\"", "lacks rope_theta", "a base that is no number");
    refused_setting("causal", "1", "lacks causal", "a causal flag that is no boolean");
    refused_setting("causal", "false", "not causal", "a block that is not causal");
    for (const std::string table : {"", ",\"tensors\":[]"})
        check(!Dflash::parse(json(fx::drafter().meta(table)), fx::geometry(), 1 << 24, g, err) && err == "dflash2: meta.dflash2 has no tensor table",
              table.empty() ? "no tensor table" : "a tensor table that is no object");
}

void refused_readouts() {
    const std::string no_tap = "is no mixer's sublayer of M*EME- nor its length";
    refused_setting("target_layers", "3", "lacks target_layers", "target layers that are no array");
    refused_setting("target_layers", "[]", "lacks target_layers", "no target layer");
    refused_setting("target_layers", "[1,2,6]", "target_layers[1] " + no_tap, "an expert sublayer has no mixer to tap");
    refused_setting("target_layers", "[1,3,5]", "target_layers[2] " + no_tap, "a dense MLP's sublayer has no mixer to tap");
    refused_setting("target_layers", "[1,3,7]", "target_layers[2] " + no_tap, "a sublayer past the final readout");
    refused_setting("target_layers", "[-1,3,6]", "target_layers[0] " + no_tap, "a negative sublayer");
    refused_setting("target_layers", "[1.0,3,6]", "target_layers[0] " + no_tap, "a fractional sublayer");
    refused_setting("target_layers", "[1,\"3\",6]", "target_layers[1] " + no_tap, "a sublayer that is no number");
    refused_setting("target_layers", "[3,1,6]", "target_layers[1] does not come after", "readouts out of order");
    refused_setting("target_layers", "[1,1,6]", "target_layers[1] does not come after", "a readout twice");
    std::string many = "[0";
    for (int i = 1; i < 65; ++i) many += ",0";
    refused_setting("target_layers", many + "]", "more target layers than the engine reads", "more target layers than the record keeps");
}

void refused_shapes() {
    const std::string limits = "past the engine's limits", attention = "an attention the engine does not run",
                      selector = "a selector the engine does not run";
    refused_setting("layers", "0", limits, "no layers");
    refused_setting("window", "0", limits, "no window");
    refused_setting("kv_heads", "0", limits, "no KV heads");
    refused_setting("conv_group", "3", limits, "convolution groups that do not divide the width");
    refused_setting("ff", "1048577", limits, "an MLP past the row limit");
    refused_setting("block", "1", "a block of 1 rows", "a block without a draft");
    refused_setting("block", std::to_string(kRows + 1), "a block of 17 rows", "a block past the verify window");
    refused_setting("mask_token_id", "-1", "mask token -1", "a negative mask token");
    refused_setting("mask_token_id", "512", "mask token 512", "a mask token past the vocabulary");
    refused_setting("head_dim", "256", attention, "heads of 256");
    refused_setting("heads", "3", attention, "query heads the KV heads do not divide");
    refused_setting("heads", "34", attention, "more query heads to a KV head than the attention groups");
    refused_setting("rope_theta", "0", attention, "a zero RoPE base");
    refused_setting("eps", "0.0", attention, "a zero epsilon");
    refused_setting("top_k", "0", selector, "no candidates");
    refused_setting("top_k", "65", selector, "more candidates than a row's log probabilities hold");
    refused_setting("rank", "48", selector, "a rank that is no multiple of 32");
    refused_setting("rank", "2048", selector, "a rank past the selector's");
    DflashGeometry g;
    std::string err;
    const fx::Drafter d = fx::drafter();
    check(!Dflash::parse(json(d.meta()), fx::geometry(), 1 << 19, g, err) && err == "dflash2: the drafter's shapes do not fit its section",
          "a section too small for the shapes");
}

void refused_tensors() {
    const std::string wrong = "is missing or has the wrong size or type", product = "has a shape or an offset the engine's products do not take";
    const std::string q = "layers.1.self_attn.q_proj.weight", gate = "layers.0.mlp.gate_proj.weight";
    const fx::Drafter whole = fx::drafter();
    for (size_t i = 0; i < whole.tensors.size(); ++i)
        refused_after([&](fx::Drafter& d) { d.tensors.erase(d.tensors.begin() + (int64_t) i); }, "tensor " + whole.tensors[i].name + " " + wrong,
                      "no " + whole.tensors[i].name);
    refused_after([&](fx::Drafter& d) { d.at("norm.weight").bytes -= 2; }, "tensor norm.weight " + wrong, "a vector of other bytes");
    refused_after([&](fx::Drafter& d) { d.at(q).offset = d.section_bytes; }, "tensor " + q + " " + wrong, "a projection past the section's end");
    refused_after([&](fx::Drafter& d) { d.at(q).offset += 1; }, "tensor " + q + " " + wrong, "a projection at an odd offset");
    refused_after([&](fx::Drafter& d) { d.at(q).type = "F32"; }, "tensor " + q + " " + wrong, "a type no pack stores");
    refused_after([&](fx::Drafter& d) { d.at(q).offset -= 8; }, "tensor " + q + " " + product, "a projection off the products' 16-byte alignment");
    refused_after(
        [&](fx::Drafter& d) {
            fx::Tensor& t = d.at("layers.0.self_attn.q_norm.weight");
            t.type = "Q8_0";
            t.bytes = fx::stored_bytes("Q8_0", t.values());
        },
        "tensor layers.0.self_attn.q_norm.weight is not BF16", "a vector that is not BF16");
    refused_after(
        [&](fx::Drafter& d) {
            fx::Tensor& t = d.at("candidate_selector.successor_codebook");
            t.type = "NVFP4_PLANES";
            t.bytes = fx::stored_bytes("NVFP4_PLANES", t.values());
        },
        "tensor candidate_selector.successor_codebook is not BF16", "a codebook that is not BF16");
    // NVFP4 planes come in tiles of 128 rows; the convolutions' kernel projections have 64
    refused(fx::drafter([](const std::string& n) { return std::string(n.ends_with("attention_conv.kernel_projection.weight") ? "NVFP4_PLANES" : ""); }),
            "layers.0.attention_conv.kernel_projection.weight " + product, "NVFP4 planes of rows outside whole tiles");
    // the down projection's K is ff: 320 is no whole chunk of any format, 384 one of BF16's and Q8's but not NVFP4's
    const auto down = [](const std::string& n) { return std::string(n.ends_with("down_proj.weight") ? "NVFP4_PLANES" : ""); };
    fx::Shape narrow;
    narrow.ff = 320;
    refused(fx::drafter({}, narrow), "layers.0.mlp.down_proj.weight " + product, "a BF16 projection whose K is no whole chunk");
    narrow.ff = 384;
    DflashGeometry g;
    std::string err;
    check(parses(fx::drafter({}, narrow), g, err), "a BF16 projection whose K is whole chunks of 128 " + err);
    refused(fx::drafter(down, narrow), "layers.0.mlp.down_proj.weight " + product, "an NVFP4 projection whose K is no whole chunk of 256");
    for (const char* scale : {"", "\"1.0\""}) {
        fx::Drafter d = fx::drafter(fx::mixed);
        d.at("fc.weight").scale = scale;
        refused(d, "NVFP4 tensor fc.weight lacks its scale", *scale ? "NVFP4 planes with a scale that is no number" : "NVFP4 planes without their scale");
    }
    for (const std::string odd : {"k_proj", "v_proj", "up_proj"})
        refused(fx::drafter([&](const std::string& n) { return std::string(n.ends_with(odd + ".weight") ? "Q8_0" : ""); }),
                "layer 0's projections of one product are stored in different types", odd + " in a type of its own");
}

// The plan, from the pack's file: the section and the fp32 values (6144 of norms and base kernels, a scale per NVFP4 matrix),
// an allocation each.
void planned_bytes() {
    using basalt::core::cuda_malloc_bytes;
    const fx::TempDir dir("basalt-mistral5-dflash-parse");
    std::string err;
    const fx::Drafter bf16 = fx::drafter(), mix = fx::drafter(fx::mixed);
    Pack a, b, none;
    check(fx::open_pack(dir, "bf16.basalt", bf16, a, err) && Dflash::weight_bytes(a) == cuda_malloc_bytes(bf16.section_bytes) + cuda_malloc_bytes(6144 * 4),
          "a BF16 drafter's device bytes " + err);
    check(fx::open_pack(dir, "mixed.basalt", mix, b, err) && Dflash::weight_bytes(b) == cuda_malloc_bytes(mix.section_bytes) + cuda_malloc_bytes((6144 + 7) * 4),
          "a mixed drafter's device bytes " + err);
    none.geo = fx::geometry();
    check(none.file.open(fx::write_model(dir.path / "none.basalt", {{"meta", "{\"arch\":\"mistral5\"}"}}), err) && none.file.load_meta(err) &&
              Dflash::weight_bytes(none) == 0,
          "a pack without a drafter takes none " + err);
}

}  // namespace
int main() {
    accepted();
    released();
    refused_settings();
    refused_readouts();
    refused_shapes();
    refused_tensors();
    planned_bytes();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
