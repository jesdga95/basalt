// src/adapter/read_gguf.cpp - llama.cpp's LoRA adapters and control vectors.
#include "steps.hpp"

#include "basalt/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace basalt::adapter::detail {
namespace {

struct Tensor {
    std::string name;
    std::vector<uint64_t> dims;   // dim 0 varies fastest
    Mat mat;                      // offset, count and type
};

struct Header {
    std::map<std::string, MetaValue> meta;
    std::set<std::string> arrays;   // the keys whose values are arrays, which are not read
    std::vector<Tensor> tensors;
    std::string text(const char* key) const {
        const auto it = meta.find(key);
        return it == meta.end() ? "" : it->second.s;
    }
};

Header header(const Reader& f) {
    std::vector<uint8_t> head((size_t) std::min(f.size, kMaxHeader));
    f.bytes(head.data(), head.size(), 0);
    Cursor c(head.data(), head.size());
    require(c.read<uint32_t>() == 0x46554747u, "not a GGUF file");
    const uint32_t version = c.read<uint32_t>();
    require(version == 2 || version == 3, "GGUF version " + std::to_string(version));
    const uint64_t n_tensors = c.read<uint64_t>(), n_meta = c.read<uint64_t>();
    require(n_tensors > 0 && n_tensors <= kMaxTensors, "a header of " + std::to_string(n_tensors) + " tensors");
    require(n_meta <= kMaxTensors, "a header of " + std::to_string(n_meta) + " metadata entries");
    Header h;
    for (uint64_t i = 0; i < n_meta; ++i) {
        const std::string key = c.str();
        const auto type = (MetaType) c.read<uint32_t>();
        if (type == MetaType::ARRAY) { skip_value(c, type); h.arrays.insert(key); }
        else require(h.meta.emplace(key, read_value(c, type)).second, "the key " + shown(key) + " twice");
    }
    std::set<std::string> seen;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Tensor t;
        t.name = c.str();
        require(seen.insert(t.name).second, "the tensor " + shown(t.name) + " twice");
        const uint32_t nd = c.read<uint32_t>();
        require(nd >= 1 && nd <= 4, shown(t.name) + ": " + std::to_string(nd) + " dimensions");
        t.mat.count = 1;
        for (uint32_t d = 0; d < nd; ++d) {
            t.dims.push_back(c.read<uint64_t>());
            require(t.dims.back() > 0 && t.dims.back() <= f.size && t.mat.count <= f.size / t.dims.back(),
                    shown(t.name) + ": larger than the file");
            t.mat.count *= t.dims.back();
        }
        const uint32_t type = c.read<uint32_t>();
        require(type == 0 || type == 1 || type == 30 || type == 8,
                shown(t.name) + ": type " + ggml_type_name(type) + ", expected F32, F16, BF16 or Q8_0");
        t.mat.type = type == 1 ? Num::F16 : type == 30 ? Num::BF16 : Num::F32;
        t.mat.q8 = type == 8;
        require(!t.mat.q8 || t.dims[0] % 32 == 0, shown(t.name) + ": rows of " + std::to_string(t.dims[0]) + " values in blocks of 32");
        t.mat.offset = c.read<uint64_t>();
        h.tensors.push_back(std::move(t));
    }
    uint64_t align = 32;
    if (const auto it = h.meta.find("general.alignment"); it != h.meta.end()) align = it->second.u;
    require(align >= 1 && align <= (1u << 20) && (align & (align - 1)) == 0, "alignment " + std::to_string(align));
    const uint64_t start = ((uint64_t) c.pos() + align - 1) / align * align;
    for (Tensor& t : h.tensors) {
        const uint64_t bytes = t.mat.bytes();   // count is at most the file's size
        require(start <= f.size && t.mat.offset <= f.size - start && bytes <= f.size - start - t.mat.offset,
                shown(t.name) + ": past the end of the file");
        t.mat.offset += start;
    }
    return h;
}

void check_arch(const Places& places, const std::string& arch) {
    require(places.archs.empty() || std::find(places.archs.begin(), places.archs.end(), arch) != places.archs.end(),
            "made for another model (" + shown(arch) + ")");
}

std::vector<Step> vector_steps(const Header& h, const File& file, const Places& places) {
    if (const std::string model = h.text("controlvector.model_hint"); !model.empty()) check_arch(places, model);
    const std::string hint = h.text("controlvector.mode_hint");
    const std::string mode = file.mode.empty() ? hint : file.mode;
    require(mode == "add" || mode == "project",
            mode.empty() ? "a control vector needs mode=add or mode=project" : "mode " + shown(mode) + ", expected add or project");
    std::map<std::pair<int, int>, int> residual;
    std::map<int, std::vector<int>> residual_widths;
    for (size_t i = 0; i < places.list.size(); ++i) {
        if (places.list[i].kind != Place::Kind::Residual) continue;
        const int layer = places.list[i].layer;
        const int width = places.list[i].out;
        residual.emplace(std::make_pair(layer, width), (int) i);
        residual_widths[layer].push_back(width);
    }
    require(!residual.empty(), "this model takes no control vector");
    std::vector<Step> steps;
    for (const Tensor& t : h.tensors) {
        const std::string prefix = "direction.";
        const std::string digits = t.name.rfind(prefix, 0) == 0 ? t.name.substr(prefix.size()) : "";
        require(!digits.empty() && digits.size() <= 4 && digits.find_first_not_of("0123456789") == std::string::npos,
                shown(t.name) + " is not supported in a control vector");
        const int layer = std::stoi(digits);
        if (file.first_layer >= 0 && (layer < file.first_layer || layer > file.last_layer)) continue;
        const auto widths = residual_widths.find(layer);
        require(widths != residual_widths.end(), shown(t.name) + ": the model takes no vector after this layer");
        std::vector<uint64_t> dims = t.dims;
        while (dims.size() > 1 && dims.back() == 1) dims.pop_back();   // a writer may pad a direction with unit dims
        require(dims.size() <= 2, shown(t.name) + ": " + std::to_string(dims.size()) + " dims, a direction has 1 or 2");
        const auto at = dims[0] <= (uint64_t) std::numeric_limits<int>::max() ? residual.find({layer, (int) dims[0]}) : residual.end();
        if (at == residual.end()) {
            std::string expected;
            for (size_t i = 0; i < widths->second.size(); ++i) {
                if (i > 0) expected += " or ";
                expected += std::to_string(widths->second[i]);
            }
            require(false, shown(t.name) + ": made for another model (" + std::to_string(dims[0]) + " wide; this model's is " +
                               expected + ")");
        }
        const int width = places.list[(size_t) at->second].out;
        const uint64_t several = dims.size() == 2 ? dims[1] : 1;
        require(several == 1 || (mode == "project" && several <= (uint64_t) kMaxProjectDirections),
                shown(t.name) + ": " + std::to_string(several) + " directions, which take mode=project and are at most " + std::to_string(kMaxProjectDirections));
        Step s;
        s.place = at->second;
        s.kind = mode == "add" ? Step::Kind::Add : Step::Kind::Project;
        s.rank = mode == "add" ? 0 : 1;
        s.a = t.mat;
        s.a.sj = 1;
        s.a.count = (uint64_t) width;
        for (uint64_t i = 0; i < several; ++i, s.a.offset += s.a.bytes()) steps.push_back(s);
    }
    return steps;
}

}  // namespace

std::vector<Step> gguf_steps(const Reader& f, const File& file, const Places& places, bool& no_alpha) {
    const Header h = header(f);
    const std::string arch = h.text("general.architecture");
    if (arch == "controlvector") return vector_steps(h, file, places);
    require(file.mode.empty(), "mode is for control vectors, this is a LoRA");
    require(h.text("general.type") == "adapter" && h.text("adapter.type") == "lora",
            "neither a LoRA adapter nor a control vector");
    check_arch(places, arch);
    // llama.cpp's rule: alpha over the tensor's own rank (a fused tensor's is the sum of its parts'), and no factor at all
    // when the file states no alpha
    double alpha = 0.0;
    if (const auto it = h.meta.find("adapter.lora.alpha"); it != h.meta.end()) {
        require(it->second.is_num() && std::isfinite(it->second.num()), "a bad adapter.lora.alpha");
        alpha = it->second.num();
    }
    require(!h.arrays.contains("adapter.alora.invocation_tokens"), "an adapter that waits for its invocation tokens is not supported");
    no_alpha = alpha == 0.0;
    Names names;
    for (size_t i = 0; i < places.list.size(); ++i)
        for (const Source& s : places.list[i].gguf) names.emplace(s.name, std::make_pair((int) i, &s));

    std::map<std::string, std::pair<const Tensor*, const Tensor*>> pairs;
    for (const Tensor& t : h.tensors) {
        const size_t dot = t.name.rfind('.');
        const std::string leaf = dot == std::string::npos ? "" : t.name.substr(dot + 1);
        require(leaf == "lora_a" || leaf == "lora_b", shown(t.name) + " is not supported");
        (leaf == "lora_a" ? pairs[t.name.substr(0, dot)].first : pairs[t.name.substr(0, dot)].second) = &t;
    }
    std::vector<Step> steps;
    for (const auto& [name, pair] : pairs) {
        const auto [a, b] = pair;
        require(a && b, shown(name) + ": one factor of two");
        const auto dim = [](const Tensor* t, size_t i) { return i < t->dims.size() ? t->dims[i] : 1; };
        const auto it = names.find(name);
        const bool one_hot = it != names.end() && places.list[(size_t) it->second.first].kind == Place::Kind::Embedding;
        // a [in, rank, experts] (an embedding's: [rank, vocabulary]), b [rank, out, experts]
        const uint64_t rank = dim(b, 0), in = one_hot ? dim(a, 1) : dim(a, 0), experts = dim(b, 2);
        require(dim(a, 3) == 1 && dim(b, 3) == 1 && dim(a, 2) == experts && (one_hot ? dim(a, 0) : dim(a, 1)) == rank,
                shown(name) + ": its factors do not fit each other");
        require(rank <= (uint64_t) kMaxRank, shown(name) + ": rank " + std::to_string(rank) + ", at most " + std::to_string(kMaxRank));
        Step s;
        s.rank = (int) rank;
        s.scale = alpha != 0.0 ? (float) (alpha / (double) rank) : 1.0f;
        s.a = a->mat;
        s.a.se = in * rank;
        s.a.sr = one_hot ? 1 : in;
        s.a.sj = one_hot ? rank : 1;
        s.b = b->mat;
        s.b.se = rank * dim(b, 1);
        s.b.sr = 1;
        s.b.sj = rank;
        add_steps(steps, places, names, name, (int64_t) in, (int64_t) dim(b, 1), (int64_t) experts, s);
    }
    return steps;
}

}  // namespace basalt::adapter::detail
