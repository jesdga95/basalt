// The two dense 27B releases share a shape. Only explicit model metadata can distinguish them.
#pragma once

#include <string>
#include <string_view>

namespace basalt::models::qwen35 {

template<class Metadata>
bool unsupported_27b(const Metadata& kv, const std::string& pack_name) {
    auto field = [&](const char* key) -> std::string_view {
        const auto* v = kv.get(key);
        return v ? std::string_view(v->s) : std::string_view{};
    };
    bool retired = false, retained = false;
    auto inspect = [&](std::string_view name) {
        if (name.empty()) return;
        name.remove_prefix(name.find_last_of('/') + 1);
        std::string id(name.substr(0, name.find_first_of(":(")));
        for (char& c : id) {
            if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (c == ' ' || c == '_') c = '-';
        }
        if (id.starts_with("qwen-3.")) id.erase(4, 1);
        auto matches = [&](std::string_view model) {
            return id.starts_with(model) && (id.size() == model.size() || id[model.size()] == '-');
        };
        retired |= matches("qwen3.6-27b");
        retained |= matches("qwen3.8-27b");
    };
    inspect(pack_name);
    inspect(field("general.name"));
    // Multiple bases describe a merge, not an unambiguous release.
    const auto* count = kv.get("general.base_model.count");
    if ((!count || count->u == 1) && field("general.base_model.1.name").empty() && field("general.base_model.1.repo_url").empty()) {
        inspect(field("general.base_model.0.name"));
        inspect(field("general.base_model.0.repo_url"));
    }
    return retired && !retained;
}

}  // namespace basalt::models::qwen35
