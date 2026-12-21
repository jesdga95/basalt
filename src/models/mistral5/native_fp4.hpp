// src/models/mistral5/native_fp4.hpp - the local A/B selection of the native FP4 NVFP4 prompt path.
// The environment switch is a temporary local A/B tool, not an upstream setting: the final form is either a
// default-on replacement of the W4A8 path or a proper data/flags.toml flag.
#pragma once

#include <cstring>

namespace basalt::models::mistral5 {

/// Parse BASALT_NVFP4_NATIVE_FP4: nullptr/empty/0/off/false -> 0 (W4A8 path); one/one-term/1term/single -> 1
/// (native FP4 one-term activations, explicit opt-in); 1/2/on/true/yes/two/two-term/2term -> 2 (native FP4
/// two-term activations, the default when the path is enabled); anything else -> -1 (invalid, a hard startup error).
inline int parse_native_fp4_mode(const char* value) {
    if (!value || !*value) return 0;
    if (!std::strcmp(value, "0") || !std::strcmp(value, "off") || !std::strcmp(value, "false")) return 0;
    if (!std::strcmp(value, "one") || !std::strcmp(value, "one-term") || !std::strcmp(value, "1term") ||
        !std::strcmp(value, "single"))
        return 1;
    if (!std::strcmp(value, "1") || !std::strcmp(value, "2") || !std::strcmp(value, "on") ||
        !std::strcmp(value, "true") || !std::strcmp(value, "yes") || !std::strcmp(value, "two") ||
        !std::strcmp(value, "two-term") || !std::strcmp(value, "2term"))
        return 2;
    return -1;
}

}  // namespace basalt::models::mistral5
