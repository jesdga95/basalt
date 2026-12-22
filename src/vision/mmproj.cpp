// src/vision/mmproj.cpp - see basalt/vision/mmproj.hpp.
#include "basalt/vision/mmproj.hpp"

#include <climits>
#include <cmath>

namespace basalt::vision {

bool Mmproj::open(const core::FileRange& range, std::string& err, const char* projector) {
    hp_ = {};
    projector_.clear();
    err.clear();
    auto fail = [&](const std::string& msg) {
        release();
        err = msg;
        return false;
    };
    Metadata kv;
    if (!read(range, kv, err)) return false;
    const std::string arch = kv["general.architecture"].s;
    const std::string proj_type = !kv["clip.projector_type"].s.empty() ? kv["clip.projector_type"].s
                                                                        : kv["clip.vision.projector_type"].s;
    if (arch != "clip" || proj_type != projector)
        return fail(std::string("not a ") + projector + " projector (architecture '" + arch + "', projector '" + proj_type + "')");
    auto num = [&](const char* k, double def, bool must = true) {
        auto it = kv.find(k);
        if (it == kv.end() || !it->second.num || !std::isfinite(it->second.d)) {
            if (must && err.empty()) err = std::string("missing or invalid metadata ") + k;
            return def;
        }
        return it->second.d;
    };
    auto int_param = [&](const char* k, int def, bool must = true) {
        const double d = num(k, (double) def, must);
        if (!std::isfinite(d) || d < (double) INT_MIN || d > (double) INT_MAX) {
            if (err.empty()) err = std::string("out-of-range metadata ") + k;
            return def;
        }
        return (int) d;
    };
    hp_.image_size = int_param("clip.vision.image_size", 0);
    hp_.patch = int_param("clip.vision.patch_size", 0);
    hp_.embd = int_param("clip.vision.embedding_length", 0);
    hp_.ffn = int_param("clip.vision.feed_forward_length", 0);
    hp_.layers = int_param("clip.vision.block_count", 0);
    hp_.heads = int_param("clip.vision.attention.head_count", 0);
    hp_.merge = int_param("clip.vision.spatial_merge_size",
                          kv.count("clip.vision.projector.scale_factor") ? int_param("clip.vision.projector.scale_factor", 2, false) : 2,
                          false);
    hp_.min_pixels = int_param("clip.vision.image_min_pixels", 0, false);
    projector_ = projector;
    hp_.proj = int_param("clip.vision.projection_dim", 0);
    hp_.eps = (float) num("clip.vision.attention.layer_norm_epsilon", 1e-6, false);
    hp_.rope_theta = (float) num("clip.vision.rope.freq_base", 0, false);
    if (!err.empty()) {
        release();
        return false;
    }
    if (hp_.patch <= 0 || hp_.embd <= 0 || hp_.ffn <= 0 || hp_.layers <= 0 || hp_.heads <= 0 || hp_.merge <= 0 ||
        hp_.proj <= 0 || hp_.embd % hp_.heads != 0 || hp_.image_size < 0 || hp_.min_pixels < 0 ||
        !std::isfinite(hp_.eps) || hp_.eps < 0.f || !std::isfinite(hp_.rope_theta) || hp_.rope_theta < 0.f) {
        return fail("invalid projector hyper-parameters");
    }
    for (const char* k : {"clip.vision.image_mean", "clip.vision.image_std"}) {
        auto it = kv.find(k);
        if (it == kv.end() || it->second.arr.size() != 3) return fail(std::string("missing metadata ") + k);
        const bool is_std = k[18] != 'm';
        for (int i = 0; i < 3; ++i) {
            const float val = (float) it->second.arr[i];
            if (!std::isfinite(val) || (is_std && !(val > 0.f))) return fail(std::string("invalid metadata ") + k);
            (is_std ? hp_.std : hp_.mean)[i] = val;
        }
    }
    return true;
}

}  // namespace basalt::vision
