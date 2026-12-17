// include/basalt/models/qwen4exp/vision_geometry.hpp - the image canvas this model's encoder reads.
#pragma once

#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/vision/preprocess.hpp"

namespace basalt::models::qwen4exp {

/// Qwen4-35B-A3B takes its processor's own limit (preprocessor_config.json's longest_edge, 16,777,216 pixels: 16,384
/// merged tokens); the other shapes keep the shared default.  The encoder borrows expert-cache slots for an image's own
/// size while it reads it, so the larger limit holds no VRAM until a large image arrives.
inline basalt::vision::Geometry vision_geometry() {
    basalt::vision::Geometry g;
    if (shape_index() == kA3bShape) g.max_tokens = 16384;
    return g;
}

}  // namespace basalt::models::qwen4exp
