// include/basalt/artifact/glp.hpp - a GLP control vector file (GGUF Layer Projection, spec_version 1): a llama.cpp
// control vector GGUF whose `glp.*` keys say how its directions apply.  The reader takes the file only as it says:
// mode (`project`: h <- h - alpha (h.d) d, `add`: h <- h + alpha d) must be the engine's, the hook point the
// post-layer residual, rank 1, unit directions, canonical layer names, layer ids and content hash as stored; anything
// else is refused, since a direction applied another way runs without an error and is silently wrong.  A key a later
// spec_version defines (rank-k scales, clamping, stream conventions, probes, biases) changes what a reader computes,
// so a version 1 file that carries one is inconsistent and refused too.
// Spec: https://github.com/msuiche/weightless/blob/main/docs/spec/GLP.md
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/artifact/sha256.hpp"

#include <cmath>
#include <cstdint>
#include <map>
#include <sstream>
#include <string>

namespace basalt {

/// What a GLP file asks for.  `glp` false: the file has no `glp.*` keys (a plain control vector, taken as before).
struct GlpInfo {
    bool glp = false;
    std::string mode;     ///< "project" or "add"
    bool has_alpha = false;
    double alpha = 1.0;   ///< glp.alpha_default (finite)
    uint64_t width = 0;   ///< the directions' width
};

/// The layer of a canonical `direction.N` name (N >= 0 in decimal, no sign, no leading zero), else -1: `direction.01`
/// and `direction.1` would name one layer twice.
inline long glp_direction_layer(const std::string& name) {
    if (name.rfind("direction.", 0) != 0) return -1;
    const std::string n = name.substr(10);
    if (n.empty() || n.size() > 9 || (n.size() > 1 && n[0] == '0')) return -1;
    long l = 0;
    for (char c : n) {
        if (c < '0' || c > '9') return -1;
        l = l * 10 + (c - '0');
    }
    return l;
}

/// Checks `f` against the GLP rules when it carries `glp.*` keys.  `mode` is the engine's ("project" or "add").
/// Returns false with `err` set when the file is GLP and breaks a rule.
inline bool glp_check(const GgufFile& f, const std::string& mode, GlpInfo& info, std::string& err) {
    info = GlpInfo{};
    const MetaValue* version = f.get("glp.spec_version");
    if (version == nullptr) {
        // glp.spec_version is required: a file with any glp.* key and no version claims GLP without saying which
        for (const auto& [k, v] : f.metadata())
            if (k.rfind("glp.", 0) == 0) { err = "GLP: " + k + " without glp.spec_version"; return false; }
        return true;
    }
    info.glp = true;
    const bool integral = version->is_num() && version->type != MetaType::F32 && version->type != MetaType::F64 &&
                          version->type != MetaType::BOOL;
    if (!integral || version->num() != 1) {
        err = "GLP: spec_version " + (version->is_num() ? std::to_string((long long) version->num()) : version->s) +
              " is not supported (1 is)";
        return false;
    }
    // keys of a later spec_version: each changes what a reader computes, so a version 1 reader may not pass over one
    for (const char* k : {"glp.dir_scales", "glp.layer_scales"})
        if (f.get(k) != nullptr) { err = std::string("GLP: ") + k + " is a spec_version 2 key"; return false; }
    for (const char* k : {"glp.clamp", "glp.stream_convention", "glp.layer_biases", "glp.probe_sha256",
                          "glp.orientation_margin", "glp.clamp_tau", "glp.layer_taus"})
        if (f.get(k) != nullptr) { err = std::string("GLP: ") + k + " is a spec_version 4 key"; return false; }
    const MetaValue* m = f.get("glp.mode");
    if (m != nullptr && m->type != MetaType::STRING) { err = "GLP: glp.mode is not a string"; return false; }
    info.mode = m == nullptr ? "add" : m->s;   // absent means add
    if (info.mode != "project" && info.mode != "add") { err = "GLP: unknown mode '" + info.mode + "'"; return false; }
    if (info.mode != mode) { err = "GLP: the file's mode is " + info.mode + ", so it needs --cvec-mode " + info.mode; return false; }
    const MetaValue* hook = f.get("glp.hook_point");
    if (hook == nullptr || hook->type != MetaType::STRING || hook->s != "residual_stream_post_layer") {
        err = "GLP: hook point '" + (hook ? hook->s : std::string()) + "' is not residual_stream_post_layer, where the vector applies";
        return false;
    }
    const MetaValue* rank = f.get("glp.rank");
    if (rank != nullptr && (!rank->is_num() || rank->num() != 1)) { err = "GLP: rank other than 1"; return false; }
    if (const MetaValue* a = f.get("glp.alpha_default"); a != nullptr) {
        if (!a->is_num() || a->type == MetaType::BOOL || !std::isfinite(a->num())) {
            err = "GLP: glp.alpha_default is not a finite number";
            return false;
        }
        info.has_alpha = true;
        info.alpha = a->num();
    }

    // the directions, in layer order: direction.N (N >= 1, canonical), F32, 1-D, one width, unit length
    std::map<long, const TensorInfo*> dirs;
    uint64_t width = 0;
    for (const TensorInfo& t : f.tensors()) {
        if (t.name.rfind("probe.", 0) == 0) { err = "GLP: " + t.name + " is a spec_version 4 tensor (oblique projection)"; return false; }
        if (t.name.rfind("direction.", 0) != 0) { err = "GLP: tensor " + t.name + " is not a direction.N"; return false; }
        const long l = glp_direction_layer(t.name);
        if (l < 0) { err = "GLP: " + t.name + " is not direction.N with N in plain decimal (rank-1 files only)"; return false; }
        if (l < 1) { err = "GLP: " + t.name + ": this reader has no apply at layer 0's output"; return false; }
        if (t.type != 0 || t.shape.size() != 1) { err = "GLP: " + t.name + " must be a 1-D F32 tensor"; return false; }
        if (width != 0 && t.elements() != width) { err = "GLP: " + t.name + " is not as wide as the other directions"; return false; }
        width = t.elements();
        if (!dirs.emplace(l, &t).second) { err = "GLP: two tensors name layer " + std::to_string(l); return false; }
    }
    if (dirs.empty()) { err = "GLP: no direction.N tensors"; return false; }
    if (const MetaValue* ids = f.get("glp.layer_ids_zero_based"); ids != nullptr) {
        std::string want;
        for (const auto& [l, t] : dirs) want += (want.empty() ? "" : ",") + std::to_string(l);
        std::string got;
        if (ids->type == MetaType::ARRAY) {
            for (const MetaValue& v : ids->items) got += (got.empty() ? "" : ",") + std::to_string((long long) v.num());
        } else {
            for (char c : ids->s) if (c != ' ') got += c;
        }
        if (got != want) { err = "GLP: layer_ids_zero_based (" + got + ") does not match the tensors (" + want + ")"; return false; }
    }
    std::string bytes;
    for (const auto& [l, t] : dirs) {
        const float* v = reinterpret_cast<const float*>(f.tensor_data(*t));
        double n = 0.0;
        for (uint64_t j = 0; j < width; ++j) {
            if (!std::isfinite(v[j])) { err = "GLP: " + t->name + " is not finite"; return false; }
            n += (double) v[j] * v[j];
        }
        if (std::fabs(std::sqrt(n) - 1.0) > 1e-3) {
            std::ostringstream o;
            o << "GLP: " << t->name << " has norm " << std::sqrt(n) << ", not 1";
            err = o.str();
            return false;
        }
        bytes.append(reinterpret_cast<const char*>(v), width * sizeof(float));
    }
    info.width = width;
    const MetaValue* sum = f.get("glp.content_sha256");
    if (sum != nullptr && sha256_hex(bytes) != sum->s) { err = "GLP: content_sha256 does not match the directions"; return false; }
    return true;
}

}  // namespace basalt
