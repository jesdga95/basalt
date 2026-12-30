// Build small Basalt containers from the catalog and the registered shapes.
// Only the sections used for identity are present. No weights are required.
#include "../common/model_fixture.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/model_registry.hpp"

#include <algorithm>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using basalt::core::Json;
using basalt::program::ModelShape;

struct Format {
    std::string quant;
    int expert_type;
    std::string dense_type;
    bool mixed = false;
};

Format ud_format(const std::string& tag) {
    const auto base = tag.ends_with("_XL") ? tag.substr(0, tag.size() - 3) : tag;
    for (const int type : {12, 13, 14, 16, 17, 18, 19, 23, 29})
        if (base == basalt::ggml_type_name(type)) return {tag, type, "Q8_0", true};
    throw std::runtime_error("unknown UD pack type " + tag);
}

// These tags select the fixture to generate. The reader gets a neutral filename.
Format catalog_format(const std::string& file) {
    if (!file.ends_with(".basalt")) throw std::runtime_error("unexpected catalog entry " + file);
    const auto stem = file.substr(0, file.size() - std::string_view(".basalt").size());
    const auto tag = stem.find("-UD-");
    if (tag != std::string::npos) return ud_format(stem.substr(tag + 4));
    if (stem.ends_with("-NVFP4-DQ6_K")) return {"NVFP4", 40, "Q6_K"};
    if (stem.ends_with("-NVFP4-MX8")) return {"NVFP4", 40, "MXFP8"};
    if (stem.ends_with("-NVFP4-F8")) return {"NVFP4", 40, "F8_E4M3"};
    if (stem.ends_with("-NVFP4") || stem.ends_with("-NVFP4-DQ8")) return {"NVFP4", 40, "Q8_0"};
    if (file.ends_with("-MXFP4.basalt")) return {"MXFP4", 39, "Q8_0"};
    if (file.ends_with("-MXFP8.basalt")) return {"MXFP8", 46, "Q8_0"};
    if (file.ends_with("-Q8_0.basalt")) return {"Q8_0", 8, "Q8_0"};
    if (file.ends_with("-F8.basalt")) return {"FP8", 0, "F8_E4M3"};
    throw std::runtime_error("no fixture for " + file);
}

void exercise(const std::filesystem::path& path, const ModelShape& shape, const char* arch,
              const Format& format, const std::string& label) {
    const std::string prefix = std::string(shape.prefix) + ".";
    const auto key = [&](const char* suffix, int64_t value) {
        return ",\"" + prefix + suffix + "\":" + std::to_string(value);
    };
    std::string meta = "{\"gguf_kv\":{\"general.architecture\":\"" + std::string(arch) + "\"" +
                       key("block_count", shape.layers) + key("embedding_length", shape.width);
    if (shape.experts) meta += key("expert_count", shape.experts);
    meta += "}";
    if (shape.config_key) {
        meta += ",\"hf_config\":{\"" + std::string(shape.config_key) + "\":" + std::to_string(shape.config_value) + "}";
    }
    if (format.mixed) meta += ",\"name\":\"fixture UD-" + format.quant + "\"";
    const std::string dense = !shape.experts && format.quant == "NVFP4" ? "NVFP4_PLANES" : format.dense_type;
    meta += ",\"tensors\":{\"blk.0.attn_q.weight\":{\"type\":\"" + dense + "\",\"bytes\":256}}}";
    std::vector<model_fixture::Sec> sections{{"meta", meta}};
    if (shape.experts) {
        // A mixed pack gets its quant from its UD tag. A uniform pack gets it from the layout.
        const auto type = std::to_string(format.expert_type);
        std::string layout = "0 " + type + " " + type + " 0 256\n";
        if (format.mixed) layout += "1 8 8 256 256\n";
        sections.push_back({"experts.layout", "# experts v6: layer gu_type d_type offset blob_bytes\n" + layout});
    }
    const auto file = model_fixture::write_model(path, sections);
    basalt::core::ModelFile pack;
    std::string err;
    if (!pack.open(file, err) || !pack.load_meta(err)) throw std::runtime_error(label + " " + err);
    const auto id = basalt::program::identify_pack(pack);
    if (!id.known || id.model != shape.model || id.quant != format.quant)
        throw std::runtime_error(label + " identified as " + id.model + " " + id.quant);
    try {
        (void) basalt::GgufModel::open(file);
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("not a GGUF") == std::string::npos) throw;
        std::printf("%s -> %s %s, GGUF refused (%s)\n", label.c_str(), id.model.c_str(), id.quant.c_str(), e.what());
        return;
    }
    throw std::runtime_error("GGUF loader accepted a Basalt container " + label);
}

const std::vector<Json>& array(const Json& parent, const char* name) {
    const auto& value = parent.members.at(name);
    if (!value.is_array() || !value.count || value.count != value.items.size())
        throw std::runtime_error(std::string("missing or truncated array ") + name);
    return value.items;
}

void run(const char* catalog) {
    std::vector<uint8_t> data;
    std::string err;
    Json root;
    if (!basalt::core::read_range(basalt::core::FileRange(catalog), data, err) ||
        !basalt::core::parse_json(reinterpret_cast<const char*>(data.data()), data.size(), root, err))
        throw std::runtime_error(err);
    basalt::models::register_model_table();
    size_t count = 0;
    const auto* table = basalt::program::model_shapes(count);
    model_fixture::TempDir tmp;
    const auto path = tmp.path / "fixture.basalt";
    std::set<std::string> tested;
    size_t published = 0;
    for (const auto& model : array(root, "models")) {
        const auto& name = model.members.at("id").s;
        const auto* s = std::find_if(table, table + count, [&](const auto& item) { return name == item.model; });
        if (s == table + count || !tested.insert(name).second) throw std::runtime_error("invalid catalog id " + name);
        if (model.get("packs")) {
            for (const auto& pack : array(model, "packs")) {
                exercise(path, *s, s->arch, catalog_format(pack.s), pack.s);
                ++published;
            }
        } else if (name == "GLM-5.3-Flash" && s->alt_arch) {
            exercise(path, *s, s->arch, ud_format("IQ1_S"), "GLM local UD-IQ1_S");
            exercise(path, *s, s->alt_arch, ud_format("IQ2_XXS"), "GLM local UD-IQ2_XXS");
        } else {
            throw std::runtime_error("missing pack fixtures for " + name);
        }
        if (std::string(s->arch) == "qwen4exp")
            exercise(path, *s, s->arch, {"EXL3-2.5", 165, "Q8_0"}, name + " EXL3");
        if (name == "Qwen4-35B-A3B")
            exercise(path, *s, s->arch, {"STQ_P1_N36", 198, "Q8_0"}, name + " STQ");
        if (name == "Muse-Glimmer-1.5-30B")
            exercise(path, *s, s->arch, {"STQ_P1_N36", 0, "STQ_P1_N36"}, name + " STQ");
    }
    if (tested.size() != count) throw std::runtime_error("catalog misses a registered shape");
    std::printf("%zu registered shapes, %zu catalog packs plus local formats\n", count, published);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    try {
        run(argv[1]);
        return 0;
    } catch (const std::exception& e) {
        std::printf("AMD pack test failed: %s\n", e.what());
        return 1;
    }
}
