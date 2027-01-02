// tests/models/mistral5/dflash_fixture.hpp - a small block drafter for the loader's tests: meta.dflash2 as
// tools/convert/dflash2_attach.py writes it and the section it maps, over a six-sublayer model.
#pragma once

#include "models/mistral5/dflash.hpp"

#include "basalt/core/model_format.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace dflash_fixture {

namespace m5 = basalt::models::mistral5;

/// A model and its drafter's widths: by default small ones, mixers at sublayers 0, 1 and 3, their experts at 2 and 4, a
/// dense MLP at 5.
struct Shape {
    std::string pattern = "M*EME-", targets = "[1,3,6]";
    int E = 256, vocab = 512, layers = 2, block = 4, mask = 7, window = 64, heads = 4, kv = 2, ff = 512, rank = 32, top_k = 8;
    int taps = 3;
    uint64_t last_at = 0;   ///< where the last tensor starts at least
    bool filled = true;     ///< the section's bytes are made, not only laid out
};

inline m5::Geometry geometry(const Shape& s = {}) {
    m5::Geometry g;
    std::string err;
    g.pattern = s.pattern;
    m5::parse_pattern(g.pattern, g.blocks, g.n_moe, err);
    g.n_embd = s.E;
    g.n_vocab = s.vocab;
    return g;
}

/// One tensor of the section: `K` 0 for a vector or a table of `rows` values.
struct Tensor {
    std::string name, type = "BF16";
    int64_t rows = 0, K = 0;
    uint64_t offset = 0, bytes = 0;
    std::string scale;   ///< the record's scale as JSON text; empty: none
    int64_t values() const { return K ? rows * K : rows; }
};

/// The drafter's record and section.
struct Drafter {
    std::map<std::string, std::string> set;   ///< the settings as JSON text by key
    std::vector<Tensor> tensors;
    uint64_t section_bytes = 0;
    std::vector<uint8_t> section;

    Tensor& at(const std::string& name) {
        for (Tensor& t : tensors)
            if (t.name == name) return t;
        std::printf("FAIL  no tensor %s in the fixture\n", name.c_str());
        std::exit(1);
    }
    std::string table() const {
        std::string s;
        for (const Tensor& t : tensors)
            s += (s.empty() ? "\"" : ",\"") + t.name + "\":{\"type\":\"" + t.type + "\",\"offset\":" + std::to_string(t.offset) +
                 ",\"bytes\":" + std::to_string(t.bytes) + (t.scale.empty() ? "" : ",\"scale\":" + t.scale) + "}";
        return "{" + s + "}";
    }
    /// The pack's meta, `tensors` the tensor table's member (as JSON text; empty: none).
    std::string meta(const std::string& tensors) const {
        std::string s = "{\"arch\":\"mistral5\",\"dflash2\":{\"section\":\"dflash2\"";
        for (const auto& [k, v] : set) s += ",\"" + k + "\":" + v;
        return s + tensors + "}}";
    }
    std::string meta() const { return meta(",\"tensors\":" + table()); }
};

inline uint64_t stored_bytes(const std::string& type, int64_t values) {
    return type == "BF16" ? (uint64_t) values * 2 : type == "Q8_0" ? (uint64_t) values / 32 * 34 : (uint64_t) values / 64 * 36;
}

/// The drafter with each projection stored as `type_of` says (BF16 for a name it leaves empty), every tensor at a 256-byte
/// boundary as the converter lays them, the bytes a fixed pseudo-random run.
inline Drafter drafter(const std::function<std::string(const std::string&)>& type_of = {}, const Shape& s = {}) {
    constexpr int hd = 128, group = 16;
    Drafter d;
    const auto n = [](int v) { return std::to_string(v); };
    d.set = {{"layers", n(s.layers)}, {"block", n(s.block)}, {"mask_token_id", n(s.mask)}, {"window", n(s.window)},
             {"heads", n(s.heads)}, {"kv_heads", n(s.kv)}, {"head_dim", n(hd)}, {"ff", n(s.ff)}, {"conv_group", n(group)},
             {"rank", n(s.rank)}, {"top_k", n(s.top_k)}, {"rope_theta", "10000.0"}, {"eps", "1e-06"}, {"causal", "true"},
             {"target_layers", s.targets}};
    const int64_t E = s.E, qd = s.heads * hd, kd = s.kv * hd, dyn = 4 * E / group;
    const auto add = [&](const std::string& name, int64_t rows, int64_t K) {
        Tensor t;
        t.name = name;
        t.rows = rows, t.K = K;
        if (const std::string ty = K && type_of ? type_of(name) : ""; !ty.empty()) t.type = ty;
        if (t.type == "NVFP4_PLANES") t.scale = std::to_string(d.tensors.size() + 1) + ".5";   // each matrix its own
        d.tensors.push_back(t);
    };
    add("fc.weight", E, E * s.taps);
    add("hidden_norm.weight", E, 0);
    add("norm.weight", E, 0);
    add("candidate_selector.hidden_projection.weight", s.rank, E);
    add("candidate_selector.predecessor_codebook", (int64_t) s.vocab * s.rank, 0);
    add("candidate_selector.successor_codebook", (int64_t) s.vocab * s.rank, 0);
    for (int l = 0; l < s.layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", E, 0);
        add(p + "post_attention_layernorm.weight", E, 0);
        add(p + "self_attn.q_proj.weight", qd, E);
        add(p + "self_attn.k_proj.weight", kd, E);
        add(p + "self_attn.v_proj.weight", kd, E);
        add(p + "self_attn.o_proj.weight", E, qd);
        add(p + "self_attn.q_norm.weight", hd, 0);
        add(p + "self_attn.k_norm.weight", hd, 0);
        add(p + "mlp.gate_proj.weight", s.ff, E);
        add(p + "mlp.up_proj.weight", s.ff, E);
        add(p + "mlp.down_proj.weight", E, s.ff);
        add(p + "attention_conv.base_kernel", 4 * E, 0);
        add(p + "attention_conv.kernel_projection.weight", dyn, E);
        add(p + "mlp_conv.base_kernel", 4 * E, 0);
        add(p + "mlp_conv.kernel_projection.weight", dyn, E);
    }
    for (Tensor& t : d.tensors) {
        t.offset = (d.section_bytes + 255) / 256 * 256;
        if (&t == &d.tensors.back()) t.offset = std::max(t.offset, s.last_at);
        t.bytes = stored_bytes(t.type, t.values());
        d.section_bytes = t.offset + t.bytes;
    }
    if (!s.filled) return d;
    d.section.resize((size_t) d.section_bytes);
    uint32_t seed = 0x2545f491u;
    for (uint8_t& b : d.section) b = (uint8_t) ((seed = seed * 1664525u + 1013904223u) >> 24);
    return d;
}

/// Types that store every format, a layer's q, k and v in one and its gate and up in one.
inline std::string mixed(const std::string& name) {
    const bool first = name.starts_with("layers.0.");
    const auto any = [&](std::initializer_list<const char*> ends) {
        return std::any_of(ends.begin(), ends.end(), [&](const char* e) { return name.ends_with(e); });
    };
    if (any({"q_proj.weight", "k_proj.weight", "v_proj.weight"})) return first ? "Q8_0" : "NVFP4_PLANES";
    if (any({"gate_proj.weight", "up_proj.weight", "o_proj.weight"})) return first ? "NVFP4_PLANES" : "Q8_0";
    if (any({"down_proj.weight", "hidden_projection.weight"})) return "Q8_0";
    return name == "fc.weight" ? "NVFP4_PLANES" : "";
}
/// Writes a model file with the given sections, each at a multiple of kSectionAlign (as tests/core/model_file_test.cpp).
inline std::string write_model(const std::filesystem::path& path, const std::vector<std::pair<std::string, std::string>>& secs) {
    namespace core = basalt::core;
    std::vector<char> file((size_t) core::kHeaderBytes, 0);
    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, 8);
    h.version = core::kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + core::kSectionAlign - 1) / core::kSectionAlign * core::kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].second.begin(), secs[i].second.end());
        core::SectionEntry e{};
        std::memcpy(e.name, secs[i].first.data(), secs[i].first.size());
        e.offset = off;
        e.bytes = secs[i].second.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

/// A directory of the test's own, removed with it.
struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& name) {
        path = std::filesystem::temp_directory_path() /
               (name + "-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

/// The drafter as a pack: its file in `dir`, opened, with the fixture's geometry.
inline bool open_pack(const TempDir& dir, const std::string& name, const Drafter& d, m5::Pack& pack, std::string& err) {
    const std::string path = write_model(dir.path / name, {{"meta", d.meta()}, {"dflash2", std::string(d.section.begin(), d.section.end())}});
    pack.geo = geometry();
    return pack.file.open(path, err) && pack.file.load_meta(err);
}

}  // namespace dflash_fixture
