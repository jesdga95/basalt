// tests/program/model_registry_test.cpp - the model registry: every table entry is found by its shape and no other, an unknown shape is
// "Unknown", and the quant rules read the experts' and the dense weights' formats. CPU only.
//   model_registry_test            the built-in cases
//   model_registry_test PACK...    prints "<file>: <model> <quant>" for each pack (tools/test_model_registry.py compares with the real packs)
#include "basalt/core/model_file.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/model_registry.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

using namespace basalt::program;

namespace {
int failures = 0;
void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("model_registry %-60s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) std::printf("  got: [%s]\n", got.c_str());
    failures |= !ok;
}

basalt::core::Json parse(const std::string& text) {
    basalt::core::Json j;
    std::string err;
    if (!basalt::core::parse_json(text.data(), text.size(), j, err)) std::printf("bad json in the test: %s\n", err.c_str());
    return j;
}

// A meta section with this architecture, key prefix and shape (experts < 0: no expert_count key), these tensors ({"type", bytes})
// and this pack name (empty: no name key).
std::string meta_text(const std::string& arch, const std::string& prefix, int layers, int width, int experts, const std::string& tensors = "{}",
                      const std::string& name = "") {
    std::string kv = "{\"general.architecture\":\"" + arch + "\",\"" + prefix + ".block_count\":" + std::to_string(layers) + ",\"" + prefix +
                     ".embedding_length\":" + std::to_string(width);
    if (experts >= 0) kv += ",\"" + prefix + ".expert_count\":" + std::to_string(experts);
    std::string out = "{\"gguf_kv\":" + kv + "}";
    if (!name.empty()) out += ",\"name\":\"" + name + "\"";
    return out + ",\"tensors\":" + tensors + "}";
}
PackIdentity identify(const std::string& arch, const std::string& prefix, int layers, int width, int experts, const std::string& layout = "",
                      const std::string& tensors = "{}", const std::string& name = "") {
    return identify_pack_meta(parse(meta_text(arch, prefix, layers, width, experts, tensors, name)), layout);
}
const std::string kNvfp4Layout = "# experts v6: layer gu_type d_type offset blob_bytes\n0 40 40 0 100\n1 40 40 100 100\n";
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        basalt::models::register_model_table();
        for (int i = 1; i < argc; ++i) {
            basalt::core::ModelFile f;
            std::string err;
            if (!f.open(argv[i], err) || !f.load_meta(err)) {
                std::printf("%s: %s\n", argv[i], err.c_str());
                return 1;
            }
            const PackIdentity id = identify_pack(f);
            std::printf("%s: %s %s\n", argv[i], id.model.c_str(), id.quant.c_str());
        }
        return 0;
    }

    // the shape of each model, by name
    struct Shape { const char* model; const char* arch; const char* prefix; int layers, width, experts; const char* kv; const char* extra = ""; };
    const Shape shapes[] = {
        {"Qwen4-35B-A3B", "qwen4exp", "qwen4exp", 40, 2048, 256, ""},      {"Qwen3.8-Flash-Next", "qwen4exp", "qwen4exp", 48, 2560, 512, ""},
        {"Qwen3.6-35B-A3B", "qwen35moe", "qwen35moe", 40, 2048, 256, ""},   {"Qwen3.8-27B", "qwen35", "qwen35", 64, 5120, -1, ""},
        {"Gemma-4-26B-A4B", "gemma4", "gemma4", 30, 2816, 128, ""},         {"Gemma-4-31B", "gemma4", "gemma4", 60, 5376, -1, ""},
        {"Gemma-4-12B", "gemma4", "gemma4", 48, 3840, -1, ""},              {"Inkling-2-Mini", "inkling2", "inkling2", 24, 2304, 128, ""},
        {"DeepSeek-V4.1-Flash", "deepseek41", "deepseek41", 40, 5120, 384, "fp8"},
        {"Hy4.1-flash", "hy4flash", "hy_v4_flash", 42, 3072, 512, "int8", R"(,"hf_config":{"dfly_logit_correction_rank":128})"},
        {"Hy4-flash", "hy4flash", "hy_v4_flash", 42, 3072, 512, ""},
        {"ERNIE-5.5-Flash", "ernie55", "ernie55", 43, 4096, 512, "fp8"},       {"GLM-5.3-Flash", "glm5next", "glm5-next", 46, 4096, 288, ""},
        {"Mistral-5-Nano", "mistral5", "mistral5", 72, 3072, 512, ""},       {"Muse-Glimmer-1.5-30B", "museglimmer", "museglimmer", 52, 6656, -1, ""},
    };
    basalt::models::register_model_table();
    size_t n = 0;
    const ModelShape* table = model_shapes(n);
    const size_t n_shapes = sizeof(shapes) / sizeof(shapes[0]);
    check(n == n_shapes, "one test shape per table entry", std::to_string(n));
    for (size_t i = 0; i < std::min(n, n_shapes); ++i) {
        const Shape& s = shapes[i];
        auto text = meta_text(s.arch, s.prefix, s.layers, s.width, s.experts);
        text.insert(text.size() - 1, s.extra);
        const PackIdentity id = identify_pack_meta(parse(text), "");
        check(id.known && id.model == s.model && id.model == table[i].model && id.community_kv == s.kv, std::string("identifies ") + s.model, id.model);
    }

    // no guessing: a shape no entry has, an architecture without one, and a pack without metadata
    check(!identify("qwen4exp", "qwen4exp", 40, 2048, 512).known, "Qwen4 shape with another expert count is Unknown");
    check(identify("qwen4exp", "qwen4exp", 41, 2048, 256).model == "Unknown", "Qwen4 with another layer count is Unknown");
    check(identify("gemma4", "gemma4", 48, 3840, 128).model == "Unknown", "Gemma 4 12B with experts is Unknown");
    check(identify("glm5-next", "glm5-next", 46, 4096, 288).model == "GLM-5.3-Flash" && identify("glm5next", "glm5-next", 46, 4096, 288).known,
          "GLM-5.3-Flash under both architecture names");
    check(identify("nonesuch", "nonesuch", 1, 1, 1).model == "Unknown" && identify_pack_meta(parse("{}"), "").model == "Unknown", "unknown architecture and empty meta");
    check(identify("qwen4exp", "qwen4exp", 41, 2048, 256).quant == "Unknown", "no format recorded is Unknown");

    // the quant: experts first, from the gate/up type holding the majority of the bytes
    const std::string dense_q6 = "{\"a.weight\":{\"type\":\"Q6_K\",\"bytes\":900},\"b\":{\"type\":\"F32\",\"bytes\":9000},\"c\":{\"type\":\"BF16\",\"bytes\":5000}}";
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, kNvfp4Layout, dense_q6).quant == "NVFP4", "NVFP4 experts with Q6_K dense are NVFP4");
    check(identify("qwen4exp", "qwen4exp", 48, 2560, 512, "# experts v6\n0 8 8 0 100\n1 8 8 100 100\n", dense_q6).quant == "Q8_0", "Q8_0 experts are Q8_0");
    check(identify("ernie55", "ernie55", 43, 4096, 512, "0 39 39 0 100\n").quant == "MXFP4", "MXFP4 experts");
    check(identify("deepseek41", "deepseek41", 40, 5120, 384, "0 29 29 0 10\n1 23 23 10 90\n2 23 23 100 90\n").quant == "IQ4_XS", "the majority expert type names a mixed pack");
    check(identify("deepseek41", "deepseek41", 40, 5120, 384, "0 29 29 0 500\n1 23 23 10 90\n").quant == "IQ1_M", "by bytes, not by layer count");
    check(identify("qwen4exp", "qwen4exp", 48, 2560, 512, "0 165 165 0 5\n").quant == "EXL3-2.5", "EXL3 carries its bits");
    check(identify("qwen4exp", "qwen4exp", 48, 2560, 512, "0 999 999 0 5\n", dense_q6).quant == "Unknown", "an unreadable experts type is Unknown, not the dense format");
    // a UD pack quantizes its blocks by difficulty: several gate/up types share the experts and no one type names it,
    // so its quant is the UD tag in its name (the three Qwen3.8-FN UD packs and the GLM UD pack)
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 22 42 0 5174400\n1 16 42 5174400 5174401\n", "{}", "Qwen3.8-Flash-Next UD-IQ2_XS").quant == "IQ2_XS",
          "a UD pack takes its quant from the UD tag in its name");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 18 20 0 45696000\n1 22 20 45696000 45337600\n2 23 20 91033600 2662400\n", "{}", "Qwen3.8-Flash-Next UD-IQ3_XXS").quant == "IQ3_XXS",
          "the UD tag names a mix no block type holds a majority of");
    check(identify("glm5-next", "glm5-next", 46, 4096, 288, "0 19 19 0 100\n1 16 19 100 100\n", "{}", "GLM-5.3-Flash UD-IQ1_S").quant == "IQ1_S",
          "the UD tag names GLM's IQ1_S and IQ2_XXS mix");
    // a mix whose name carries no UD tag falls back to the majority type; a mix with no majority stays unnamed
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 18 20 0 45696000\n1 22 20 45696000 45337600\n2 23 20 91033600 2662400\n", "{}", "Some Pack").quant == "Unknown",
          "a UD mix with no UD tag and no majority is Unknown");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 22 42 0 5174400\n1 22 20 5174400 5174401\n").quant == "IQ2_S", "a bare majority names the pack");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 23 20 0 5174400\n1 22 42 5174400 5174400\n").quant == "Unknown", "an exact tie has no majority");
    check(identify("qwen4exp", "qwen4exp", 40, 2048, 256, "0 22 42 0 0\n1 23 20 0 0\n").quant == "Unknown", "zero-byte rows still vote");
    // a mix chosen by layer at conversion: the main type the meta records and then the others, whichever holds more bytes
    const auto recorded = [](const std::string& from, const std::string& layout, const std::string& name = "") {
        std::string text = meta_text("hy4flash", "hy_v4_flash", 42, 3072, 512, "{}", name);
        text.insert(text.size() - 1, ",\"quantized_from\":" + from);
        return identify_pack_meta(parse(text), layout).quant;
    };
    const std::string mixed = "1 13 13 0 600\n17 14 14 600 500\n";
    check(recorded("{\"expert_variant\":\"Q6_K\"}", mixed) == "Q6_K-Q5_K", "a recorded mix is named by its types, the main one first",
          recorded("{\"expert_variant\":\"Q6_K\"}", mixed));
    check(recorded("{\"expert_variant\":\"Q5_K\"}", "1 13 13 0 600\n17 13 13 600 600\n") == "Q5_K", "a pack of one recorded type is that type");
    check(recorded("{\"expert_variant\":\"NVFP4\"}", mixed) == "Q5_K" && recorded("{}", mixed) == "Q5_K" && recorded("\"BF16\"", mixed) == "Q5_K",
          "a mix that records none of its types takes the majority");
    check(recorded("{\"expert_variant\":\"Q6_K\"}", mixed, "Some Pack UD-Q5_K_XL") == "Q5_K_XL", "the UD tag comes before a recorded mix");
    // no experts: the dense weights' format, the quantized type with the most bytes
    check(identify("qwen35", "qwen35", 64, 5120, -1, "", "{\"a\":{\"type\":\"NVFP4_PLANES\",\"bytes\":900},\"b\":{\"type\":\"Q8_0\",\"bytes\":50},\"c\":{\"type\":\"BF16\",\"bytes\":9999}}").quant == "NVFP4",
          "NVFP4_PLANES dense is NVFP4, full precision tensors do not vote");
    check(identify("gemma4", "gemma4", 48, 3840, -1, "", "{\"a\":{\"type\":\"F8_E4M3\",\"bytes\":900},\"b\":{\"type\":\"F32\",\"bytes\":50}}").quant == "FP8", "F8_E4M3 is FP8");
    check(identify("gemma4", "gemma4", 48, 3840, -1, "", "{\"a\":{\"type\":\"MXFP8\",\"bytes\":900}}").quant == "MXFP8", "MXFP8");
    check(identify("gemma4", "gemma4", 48, 3840, -1, "", "{\"a\":{\"type\":\"BF16\",\"bytes\":900},\"b\":{\"type\":\"F32\",\"bytes\":50}}").quant == "BF16", "an unquantized pack is BF16");
    check(identify("museglimmer", "museglimmer", 52, 6656, -1, "",
                   "{\"a\":{\"type\":\"IQ3_S\",\"bytes\":900},\"b\":{\"type\":\"IQ3_XXS\",\"bytes\":800},\"c\":{\"type\":\"IQ2_XXS\",\"bytes\":100}}",
                   "Muse-Glimmer-1.5-30B-UD-IQ2_XXS").quant == "IQ2_XXS",
          "a dense UD pack takes its quant from the UD tag in its name");
    check(identify("museglimmer", "museglimmer", 52, 6656, -1, "",
                   "{\"a\":{\"type\":\"IQ3_S\",\"bytes\":900},\"b\":{\"type\":\"IQ3_XXS\",\"bytes\":800}}",
                   "Muse-Glimmer-1.5-30B").quant == "IQ3_S",
          "a mixed dense pack without a UD tag keeps its heaviest type");
    check(identify("museglimmer", "museglimmer", 52, 6656, -1, "",
                   "{\"a\":{\"type\":\"IQ3_S\",\"bytes\":900}}",
                   "Muse-Glimmer-1.5-30B-UD-IQ2_XXS").quant == "IQ3_S",
          "a single-type dense pack keeps its tensor type");
    check(std::string(kUnknownLabel) == "Unknown", "the unknown label is capitalised");
    return failures != 0;
}
