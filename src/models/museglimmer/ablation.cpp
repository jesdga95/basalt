// src/models/museglimmer/ablation.cpp - reader and validator for OpenUncensored abliteration_edit.safetensors.
#include "models/museglimmer/ablation.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kMaxAblationFileBytes = 256ull << 20;

struct FdGuard {
    int fd = -1;
    ~FdGuard() {
        if (fd >= 0) platform::close_fd(fd);
    }
};

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t begin = 0;
    uint64_t end = 0;
};

bool is_nonneg_int(const core::Json& j) {
    return j.type == core::Json::Type::Int && !j.neg;
}

bool parse_v_layer_key(const std::string& name, int& layer, std::string& sublayer, std::string& field) {
    static constexpr const char kPrefix[] = "V.layers.";
    constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
    if (name.rfind(kPrefix, 0) != 0) return false;
    const size_t dot1 = name.find('.', kPrefixLen);
    if (dot1 == std::string::npos || dot1 == kPrefixLen) return false;
    if (dot1 - kPrefixLen > 1 && name[kPrefixLen] == '0') return false;
    uint64_t l = 0;
    for (size_t i = kPrefixLen; i < dot1; ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') return false;
        l = l * 10 + (uint64_t) (c - '0');
        if (l > 1000000) return false;
    }
    const size_t dot2 = name.find('.', dot1 + 1);
    if (dot2 == std::string::npos || dot2 == dot1 + 1 || dot2 + 1 >= name.size()) return false;
    sublayer = name.substr(dot1 + 1, dot2 - dot1 - 1);
    field = name.substr(dot2 + 1);
    layer = (int) l;
    return true;
}

bool read_regular_file(const std::string& path, std::vector<uint8_t>& out, std::string& err) {
    uint64_t bytes = 0;
    if (!platform::file_size(path, bytes)) {
        err = path + ": cannot stat regular file";
        return false;
    }
    if (bytes < 8) {
        err = path + ": safetensors file too small";
        return false;
    }
    if (bytes > kMaxAblationFileBytes) {
        err = path + ": file exceeds 256 MiB ablation size limit";
        return false;
    }
    FdGuard guard{platform::open_fd_utf8(path)};
    if (guard.fd < 0) {
        err = path + ": cannot open file";
        return false;
    }
    out.resize((size_t) bytes);
    if (!platform::pread_all(guard.fd, out.data(), out.size(), 0)) {
        err = path + ": cannot read file";
        return false;
    }
    return true;
}

bool parse_safetensors(const std::string& path, const std::vector<uint8_t>& buf, std::map<std::string, TensorEntry>& entries,
                       uint64_t& data_base, std::string& recipe, std::string& err) {
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, buf.data(), 8);
    if (hdr_len == 0 || hdr_len > buf.size() - 8) {
        err = path + ": invalid safetensors header length";
        return false;
    }
    core::Json hdr;
    std::string jerr;
    if (!core::parse_json(reinterpret_cast<const char*>(buf.data() + 8), (size_t) hdr_len, hdr, jerr)) {
        err = path + ": safetensors JSON header: " + jerr;
        return false;
    }
    if (!hdr.is_object()) {
        err = path + ": safetensors header is not a JSON object";
        return false;
    }
    data_base = 8 + hdr_len;
    const uint64_t data_bytes = (uint64_t) buf.size() - data_base;
    entries.clear();
    recipe.clear();
    for (const auto& [name, val] : hdr.members) {
        if (name == "__metadata__") {
            if (val.is_object()) {
                if (const core::Json* r = val.get("recipe"); r && r->is_string()) recipe = r->s;
            }
            continue;
        }
        if (!val.is_object()) {
            err = path + ": safetensors entry '" + name + "' is not an object";
            return false;
        }
        const core::Json* dt = val.get("dtype");
        const core::Json* sh = val.get("shape");
        const core::Json* off = val.get("data_offsets");
        if (!dt || !dt->is_string() || !sh || !sh->is_array() || !off || !off->is_array() || off->count != 2 ||
            off->items.size() != 2) {
            err = path + ": safetensors entry '" + name + "' missing dtype/shape/data_offsets";
            return false;
        }
        if (!is_nonneg_int(off->items[0]) || !is_nonneg_int(off->items[1])) {
            err = path + ": safetensors entry '" + name + "' has invalid data_offsets";
            return false;
        }
        TensorEntry e;
        e.dtype = dt->s;
        if (sh->count != sh->items.size()) {
            err = path + ": safetensors entry '" + name + "' has unsupported shape rank";
            return false;
        }
        for (const core::Json& s : sh->items) {
            if (!is_nonneg_int(s) || s.u64() > (uint64_t) INT64_MAX) {
                err = path + ": safetensors entry '" + name + "' has invalid shape dimension";
                return false;
            }
            e.shape.push_back((int64_t) s.u64());
        }
        e.begin = off->items[0].u64();
        e.end = off->items[1].u64();
        if (e.end < e.begin || e.end > data_bytes) {
            err = path + ": safetensors entry '" + name + "' has out-of-range offsets";
            return false;
        }
        entries.emplace(name, std::move(e));
    }
    return true;
}

bool read_sublayer(const std::string& path, const std::vector<uint8_t>& buf, uint64_t data_base,
                   const std::map<std::string, TensorEntry>& entries, int layer, const char* kind, int n_embd,
                   std::vector<float>& vec_out, float& scale_out, bool& active_out, std::string& err) {
    vec_out.clear();
    scale_out = 0.0f;
    active_out = false;
    const std::string prefix = "V.layers." + std::to_string(layer) + "." + kind;
    const std::string v_name = prefix + ".V";
    const std::string s_name = prefix + ".s";
    const auto vit = entries.find(v_name);
    const auto sit = entries.find(s_name);
    if (vit == entries.end() && sit == entries.end()) return true;
    if (vit == entries.end() || sit == entries.end()) {
        err = path + ": " + prefix + " is missing its matching " + (vit == entries.end() ? ".V" : ".s") + " tensor";
        return false;
    }
    const TensorEntry& se = sit->second;
    const bool s_shape_ok = se.shape.empty() || (se.shape.size() == 1 && se.shape[0] == 1);
    if (se.dtype != "F32" || !s_shape_ok || se.end - se.begin != sizeof(float)) {
        err = path + ": " + s_name + " must be a scalar F32 strength";
        return false;
    }
    float s = 0.0f;
    std::memcpy(&s, buf.data() + data_base + se.begin, sizeof(float));
    if (!std::isfinite(s)) {
        err = path + ": " + s_name + " holds a non-finite value";
        return false;
    }

    const TensorEntry& ve = vit->second;
    const bool v_shape_ok = (ve.shape.size() == 1 && ve.shape[0] == n_embd) ||
                            (ve.shape.size() == 2 && ve.shape[0] == n_embd && ve.shape[1] == 1);
    if (ve.dtype != "F32" || !v_shape_ok || ve.end - ve.begin != (uint64_t) n_embd * sizeof(float)) {
        err = path + ": " + v_name + " must be F32 [" + std::to_string(n_embd) + "] or [" + std::to_string(n_embd) + ", 1]";
        return false;
    }
    std::vector<float> v((size_t) n_embd);
    std::memcpy(v.data(), buf.data() + data_base + ve.begin, (size_t) n_embd * sizeof(float));
    double norm2 = 0.0;
    for (int i = 0; i < n_embd; ++i) {
        if (!std::isfinite(v[(size_t) i])) {
            err = path + ": " + v_name + " holds a non-finite value";
            return false;
        }
        norm2 += (double) v[(size_t) i] * (double) v[(size_t) i];
    }
    if (s == 0.0f) return true;
    const double nrm = std::sqrt(norm2);
    if (!(nrm > 0.0) || !std::isfinite(nrm)) {
        err = path + ": " + v_name + " has zero norm with non-zero strength";
        return false;
    }
    for (int i = 0; i < n_embd; ++i) v[(size_t) i] = (float) ((double) v[(size_t) i] / nrm);
    vec_out = std::move(v);
    scale_out = s;
    active_out = true;
    return true;
}

}  // namespace

bool load_ablation_file(const std::string& path, int n_layers, int n_embd, AblationBank& out, std::string& err) {
    out = AblationBank{};
    if (n_layers <= 0 || n_embd <= 0) {
        err = "invalid model geometry for ablation";
        return false;
    }
    std::vector<uint8_t> buf;
    if (!read_regular_file(path, buf, err)) return false;

    std::map<std::string, TensorEntry> entries;
    uint64_t data_base = 0;
    if (!parse_safetensors(path, buf, entries, data_base, out.recipe, err)) return false;

    for (const auto& [name, _] : entries) {
        if (name.rfind("V.layers.", 0) != 0) continue;
        int l = -1;
        std::string sub, field;
        if (!parse_v_layer_key(name, l, sub, field) || (sub != "attn" && sub != "mlp") || (field != "V" && field != "s")) {
            err = path + ": unexpected ablation tensor name '" + name + "'";
            return false;
        }
        if (l < 0 || l >= n_layers) {
            err = path + ": '" + name + "' layer " + std::to_string(l) + " is outside 0.." + std::to_string(n_layers - 1);
            return false;
        }
    }

    out.layers.assign((size_t) n_layers, AblationLayer{});
    for (int l = 0; l < n_layers; ++l) {
        AblationLayer& dst = out.layers[(size_t) l];
        bool active = false;
        if (!read_sublayer(path, buf, data_base, entries, l, "attn", n_embd, dst.attn, dst.attn_scale, active, err))
            return false;
        if (active) ++out.attn_active;
        if (!read_sublayer(path, buf, data_base, entries, l, "mlp", n_embd, dst.mlp, dst.mlp_scale, active, err))
            return false;
        if (active) ++out.mlp_active;
    }
    if (out.attn_active == 0 && out.mlp_active == 0) {
        err = path + ": no active V.layers.<layer>.{attn,mlp} ablation entries";
        return false;
    }
    return true;
}

}  // namespace basalt::models::museglimmer
