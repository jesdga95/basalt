// src/models/mistral5/native_fp4.hpp - the local A/B selection and clamp rule of the native FP4 NVFP4 prompt path.
// The environment switch is a temporary local A/B tool, not an upstream setting: the final form is either a
// default-on replacement of the W4A8 path or a proper data/flags.toml flag.
#pragma once

#include <cmath>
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

/// The fixed FP32 scale g_h = clamp^2 / (6 * 448) of the squared-ReLU FP4 planes; 0 when clamp is not a finite
/// positive value, which the prompt path refuses instead of falling back to a scale that saturates the UE4M3 byte.
inline float native_fp4_plane_scale(float clamp) {
    if (!(clamp > 0.0f) || !std::isfinite(clamp)) return 0.0f;
    return (clamp * clamp) / (6.0f * 448.0f);
}

}  // namespace basalt::models::mistral5
