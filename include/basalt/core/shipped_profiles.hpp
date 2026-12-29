// include/basalt/core/shipped_profiles.hpp - the expert profiles the engine ships beside its binary (data/profiles).
//
// A model names the profiles its pack has (a model whose pack has none names nothing); the start calls this before any
// weights load, so a binary copied away from its data/ folder stops with the path instead of loading with the
// ranking-less fallback (every expert, no ranking: more VRAM taken, experts pushed to the file).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// The error for the first of `names` (file names under `profile_dir`) that is missing or empty; empty when all are there.
inline std::string missing_shipped_profile(const std::string& profile_dir, const std::vector<std::string>& names) {
    for (const std::string& name : names) {
        const std::string path = profile_dir + "/" + name;
        uint64_t bytes = 0;
        if (!basalt::platform::file_size(path, bytes) || bytes == 0) {
            return "expert profile " + (profile_dir.empty() ? name : path) + " is missing: data/ must sit next to bin/ "
                   "(the engine reads data/profiles from the directory above its own executable), so run the binary "
                   "from its install folder, or pass --expert-profile";
        }
    }
    return {};
}

/// The shipped files a start reads: all of `names`, the pack's main one ("<key>.prof") only when `own` says it is taken.
inline std::vector<std::string> profiles_read(std::vector<std::string> names, const std::string& key, bool own) {
    if (!own) std::erase(names, key + ".prof");
    return names;
}

/// The name of the engine's expert profile for a pack (data/profiles/<key>.prof): "<arch>-<layers>x<experts>", the layers
/// without the next-token ones. `nextn_counted`: the model's block count holds its next-token layers. They are taken off
/// when what is left is whole periods of the full-attention interval (the file's, else `default_interval`; 0: always).
inline std::string pack_profile_key(const Json& meta, uint64_t default_interval, bool nextn_counted) {
    using T = Json::Type;
    const Json* kv = meta.get("gguf_kv");
    const Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    // the counts under the architecture's own prefix, or under the one other prefix a converter wrote them with
    std::string prefix = arch->s;
    if (kv->get(prefix + ".block_count") == nullptr) {
        prefix.clear();
        for (const auto& [name, v] : kv->members) {
            const size_t at = name.size() > 12 ? name.size() - 12 : std::string::npos;
            if (at == std::string::npos || name.compare(at, 12, ".block_count") != 0) continue;
            if (!prefix.empty()) return {};
            prefix = name.substr(0, at);
        }
    }
    const Json* nl = kv->get(prefix + ".block_count");
    const Json* ne = kv->get(prefix + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    uint64_t n_layers = nl->u64();
    const Json* nn = kv->get(prefix + ".nextn_predict_layers");
    if (nextn_counted && nn != nullptr && nn->type == T::Int && !nn->neg) {
        const uint64_t nextn = nn->u64();
        const Json* iv = kv->get(prefix + ".full_attention_interval");
        uint64_t interval = default_interval;
        if (iv != nullptr && iv->type == T::Int && !iv->neg) interval = iv->u64();
        if (nextn > 0 && n_layers > nextn && (interval == 0 || (n_layers - nextn) % interval == 0))
            n_layers -= nextn;
    }
    return arch->s + "-" + std::to_string(n_layers) + "x" + std::to_string(ne->u64());
}

}  // namespace basalt::core
