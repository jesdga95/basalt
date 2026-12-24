// src/adapter/read_peft.cpp - PEFT's adapter_config.json and adapter_model.safetensors.
// The checks of the configuration and of the safetensors header, and the layout of an expert's factors, are adapted from
// basalt-qwen4-lora (ReGo2552, MIT).
#include "steps.hpp"

#include "../program/grammar/json_value.hpp"

#include <algorithm>
#include <cmath>
#include <set>

namespace basalt::adapter::detail {
namespace {

using Json = program::grammar::JsonValue;
using Type = Json::Type;

Json json(const Reader& f, uint64_t off, uint64_t n) {
    std::string text((size_t) n, '\0');
    f.bytes(text.data(), n, off);
    Json v;
    std::string err;
    require(program::grammar::JsonReader::parse(text, v, err), err);
    require(v.is(Type::Object), "expected a JSON object");
    return v;
}

bool unset(const Json* v) {
    return !v || v->is(Type::Null) || (v->is(Type::Bool) && !v->b) || (v->is(Type::Array) && v->items.empty()) ||
           (v->is(Type::Object) && v->members.empty());
}

double positive(const Json* v, const char* what) {
    require(v && v->is(Type::Number), std::string("no number for ") + what);
    const double x = v->as_double();
    require(std::isfinite(x) && x > 0, std::string("a bad ") + what);
    return x;
}

bool ends_at_dot(const std::string& path, const std::string& tail) {
    return path == tail || (path.size() > tail.size() && path.compare(path.size() - tail.size(), tail.size(), tail) == 0 &&
                            path[path.size() - tail.size() - 1] == '.');
}

struct Config {
    double rank = 0, alpha = 0;
    bool root = false;                                   // rank-stabilized: alpha over the root of the rank
    bool own_ranks = false;                              // rank_pattern gives some modules their own
    std::vector<std::pair<std::string, double>> alphas;  // module path endings, the first match counts
    std::vector<std::string> parameters;                 // target_parameters
};

Config config(const Reader& f) {
    require(f.size <= (4u << 20), "adapter_config.json is too large");
    const Json c = json(f, 0, f.size);
    const auto* type = c.get("peft_type");
    require(type && type->s == "LORA", "adapter_config.json: peft_type is not LORA");
    require(unset(c.get("bias")) || c.get("bias")->s == "none", "bias is not supported");
    // these start from changed base weights: the factors alone do not hold the adapter
    if (const auto* init = c.get("init_lora_weights"); init && init->is(Type::String))
        require(init->s == "gaussian" || init->s == "orthogonal" || init->s == "eva",
                "init_lora_weights " + shown(init->s) + " is not supported");
    for (const auto& [key, v] : c.members)
        if (key.rfind("use_", 0) == 0 && key != "use_rslora") require(unset(&v), shown(key) + " is not supported");
    for (const char* key : {"fan_in_fan_out", "lora_bias", "modules_to_save", "layer_replication", "alora_invocation_tokens",
                            "trainable_token_indices", "arrow_config", "kasa_config", "loftq_config", "corda_config"})
        require(unset(c.get(key)), std::string(key) + " is not supported");
    Config out;
    out.rank = positive(c.get("r"), "r");
    out.alpha = positive(c.get("lora_alpha"), "lora_alpha");
    out.root = !unset(c.get("use_rslora"));
    out.own_ranks = !unset(c.get("rank_pattern"));
    if (const auto* p = c.get("alpha_pattern"); !unset(p)) {
        require(p->is(Type::Object), "a bad alpha_pattern");
        for (const auto& [raw, v] : p->members) {   // a regular expression to PEFT: plain module paths are read here
            std::string key;
            for (size_t i = 0; i < raw.size(); ++i) {
                if ((raw[i] == '^' && i == 0) || (raw[i] == '$' && i + 1 == raw.size())) continue;
                if (raw[i] == '\\' && i + 1 < raw.size() && raw[i + 1] == '.') ++i;
                const char ch = raw[i];
                require((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '.',
                        "alpha_pattern " + shown(raw) + " is not a plain module path");
                key += ch;
            }
            require(!key.empty(), "an empty alpha_pattern");
            out.alphas.emplace_back(key, positive(&v, "alpha_pattern value"));
        }
    }
    if (const auto* p = c.get("target_parameters"); !unset(p)) {
        require(p->is(Type::Array), "a bad target_parameters");
        for (const auto& v : p->items) {
            require(v.is(Type::String), "a bad target_parameters");
            out.parameters.push_back(v.s);
        }
    }
    return out;
}

/// The module path below the text model: "base_model.model.model.language_model.layers.3.x" is "layers.3.x".
std::string below_text(std::string s) {
    for (bool more = true; more;) {
        more = false;
        for (const char* p : {"base_model.", "model.", "language_model.", "text_model.", "llm."})
            if (s.rfind(p, 0) == 0) { s.erase(0, std::string(p).size()); more = true; }
    }
    return s;
}

/// The parameter a module's factors are for: the module itself, or the one entry of target_parameters inside it (PEFT names
/// the tensors of a wrapped parameter after the module that holds it).
std::string parameter_of(const Config& c, const std::string& module) {
    std::set<std::string> leaves;
    for (const std::string& p : c.parameters) {
        const size_t dot = p.rfind('.');
        if (dot == std::string::npos) continue;
        const std::string parent = below_text(p.substr(0, dot));
        if (!parent.empty() && ends_at_dot(module, parent)) leaves.insert(p.substr(dot + 1));
    }
    if (leaves.empty()) return module;
    require(leaves.size() == 1, shown(module) + ": several parameters of one module are not supported");
    return module + "." + *leaves.begin();
}

struct Tensor {
    std::vector<uint64_t> shape;
    Mat mat;
};

Tensor tensor(const std::string& name, const Json& d, uint64_t start, uint64_t data) {
    require(d.is(Type::Object), shown(name) + ": a bad entry");
    const auto *type = d.get("dtype"), *shape = d.get("shape"), *at = d.get("data_offsets");
    require(type && shape && at && shape->is(Type::Array) && at->is(Type::Array) && at->items.size() == 2, shown(name) + ": a bad entry");
    require(type->s == "F32" || type->s == "F16" || type->s == "BF16", shown(name) + ": type " + shown(type->s) + ", expected F32, F16 or BF16");
    Tensor t;
    t.mat.type = type->s == "F32" ? Num::F32 : type->s == "F16" ? Num::F16 : Num::BF16;
    int64_t lo = 0, hi = 0;
    require(at->items[0].parse_int64(lo) && at->items[1].parse_int64(hi) && lo >= 0 && hi >= lo && (uint64_t) hi <= data,
            shown(name) + ": past the end of the file");
    t.mat.count = 1;
    require(!shape->items.empty() && shape->items.size() <= 4, shown(name) + ": a bad shape");
    for (const auto& v : shape->items) {
        int64_t n = 0;
        require(v.parse_int64(n) && n > 0 && (uint64_t) n <= data && t.mat.count <= data / (uint64_t) n, shown(name) + ": a bad shape");
        t.mat.count *= (uint64_t) n;
        t.shape.push_back((uint64_t) n);
    }
    require((uint64_t) (hi - lo) == t.mat.count * size_of(t.mat.type), shown(name) + ": its shape and its bytes differ");
    t.mat.offset = start + (uint64_t) lo;
    return t;
}

}  // namespace

std::vector<Step> peft_steps(const Reader& f, const Reader& config_file, const Places& places) {
    const Config c = config(config_file);
    uint64_t n = 0;
    require(f.size > 8, "too short for a safetensors file");
    f.bytes(&n, 8, 0);
    require(n >= 2 && n <= kMaxHeader && n <= f.size - 8, "a header of " + std::to_string(n) + " bytes");
    const Json h = json(f, 8, n);
    require(h.members.size() <= kMaxTensors, "a header of " + std::to_string(h.members.size()) + " tensors");

    struct Pair { Tensor a, b; bool has_a = false, has_b = false, one_hot = false; };
    std::map<std::string, Pair> pairs;
    for (const auto& [name, d] : h.members) {
        if (name == "__metadata__") continue;
        std::string s = name;
        for (const char* tail : {".weight", ".default"}) {
            const std::string t = tail;
            if (s.size() > t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0) s.resize(s.size() - t.size());
        }
        const size_t dot = s.rfind('.');
        const std::string leaf = dot == std::string::npos ? "" : s.substr(dot + 1);
        const bool one_hot = leaf.rfind("lora_embedding_", 0) == 0;
        const bool is_a = leaf == "lora_A" || leaf == "lora_embedding_A", is_b = leaf == "lora_B" || leaf == "lora_embedding_B";
        require(is_a || is_b, shown(name) + " is not supported");
        Pair& p = pairs[s.substr(0, dot)];
        require(!(is_a ? p.has_a : p.has_b) && (p.one_hot == one_hot || !(p.has_a || p.has_b)), shown(name) + ": twice");
        (is_a ? p.a : p.b) = tensor(name, d, 8 + n, f.size - 8 - n);
        (is_a ? p.has_a : p.has_b) = true;
        p.one_hot = one_hot;
    }
    require(!pairs.empty(), "no factors in the file");

    Names names;
    for (size_t i = 0; i < places.list.size(); ++i)
        for (const Source& s : places.list[i].peft) names.emplace(s.name, std::make_pair((int) i, &s));
    std::vector<Step> steps;
    for (const auto& [path, p] : pairs) {
        require(p.has_a && p.has_b, shown(path) + ": one factor of two");
        const std::string name = parameter_of(c, below_text(path));
        const auto it = names.find(name);
        require(it != names.end(), shown(path) + " is not supported by this model");
        const Place& place = places.list[(size_t) it->second.first];
        require(p.one_hot == (place.kind == Place::Kind::Embedding), shown(path) + " is not supported by this model");
        require(p.a.shape.size() == 2 && p.b.shape.size() == 2 && p.a.shape[0] == p.b.shape[1], shown(path) + ": its factors do not fit each other");
        // A [experts rank, in], B [out, rank experts] with the expert varying fastest
        const uint64_t experts = place.experts > 0 ? (uint64_t) place.experts : 1, in = p.a.shape[1];
        require(p.a.shape[0] % experts == 0, shown(path) + ": not a rank for each of " + std::to_string(experts) + " experts");
        const uint64_t rank = p.a.shape[0] / experts;
        require(rank >= 1 && rank <= (uint64_t) kMaxRank, shown(path) + ": rank " + std::to_string(rank) + ", at most " + std::to_string(kMaxRank));
        require(c.own_ranks || (double) rank == c.rank, shown(path) + ": rank " + std::to_string(rank) + " differs from the r of adapter_config.json");
        double alpha = c.alpha;
        for (const auto& [key, v] : c.alphas)
            if (ends_at_dot(path, key) || ends_at_dot(name, key)) { alpha = v; break; }
        Step s;
        s.rank = (int) rank;
        s.scale = (float) (alpha / (c.root ? std::sqrt((double) rank) : (double) rank));
        s.a = p.a.mat;
        s.a.se = rank * in;
        s.a.sr = in;
        s.a.sj = 1;
        s.b = p.b.mat;
        s.b.se = 1;
        s.b.sr = experts;
        s.b.sj = rank * experts;
        add_steps(steps, places, names, name, (int64_t) in, (int64_t) p.b.shape[0], (int64_t) experts, s);
    }
    return steps;
}

}  // namespace basalt::adapter::detail
