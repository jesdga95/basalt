// include/basalt/model/shipped_profile.hpp - pack metadata -> shipped expert profile key and file resolution.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/core/shipped_profiles.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::model {

/// The base profile key derived from a pack's `gguf_kv` metadata (`<arch>-<layers>x<experts>`), or empty when absent.
inline std::string pack_profile_key(const core::Json& meta) {
    using T = core::Json::Type;
    const core::Json* kv = meta.get("gguf_kv");
    const core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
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
    const core::Json* nl = kv->get(prefix + ".block_count");
    const core::Json* ne = kv->get(prefix + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    return arch->s + "-" + std::to_string(nl->u64()) + "x" + std::to_string(ne->u64());
}

/// The final profile key for `meta` after applying `adapter.profile_key_override()`.
inline std::string resolve_profile_key(const core::Json& meta, const ModelAdapter& adapter) {
    return adapter.profile_key_override(meta, pack_profile_key(meta));
}

/// Validates that the adapter's shipped profiles for `meta` exist in `profile_dir` (allowing an explicit
/// `expert_profile` to stand in for `<key>.prof`), and sets `expert_profile` to `<profile_dir>/<key>.prof`
/// when `expert_profile` is empty and that file exists.
inline bool resolve_shipped_profile(const core::Json& meta, const ModelAdapter& adapter, const std::string& profile_dir,
                                    std::string& expert_profile, std::string& err) {
    const std::string key = resolve_profile_key(meta, adapter);
    std::vector<std::string> need;
    for (const std::string& name : adapter.shipped_profiles(key)) {
        if (!(name == key + ".prof" && !expert_profile.empty())) need.push_back(name);
    }
    const std::string miss = core::missing_shipped_profile(profile_dir, need);
    if (!miss.empty()) {
        err = miss;
        return false;
    }
    if (expert_profile.empty()) {
        const std::string prof = profile_dir + "/" + key + ".prof";
        uint64_t bytes = 0;
        if (!key.empty() && platform::file_size(prof, bytes) && bytes > 0) expert_profile = prof;
    }
    return true;
}

}  // namespace basalt::model
