// src/models/glm5next/vision.hpp - GLM-5.3-Flash image plan, patch rows, and glm5v/glm5next CUDA vision encoder.
#pragma once

#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

constexpr int kVisionPatch = 14;
constexpr int kVisionPatchValues = 3 * kVisionPatch * kVisionPatch;   ///< one spatial patch: channel, y, x
constexpr int kVisionMaxTokens = 8000;                                ///< merged tokens of the largest image
struct VisionPlan {
    int width = 0, height = 0;         ///< aligned canvas in pixels (multiples of patch * merge = 28)
    int content_w = 0, content_h = 0;  ///< aspect-preserving resized content at top-left (zero-padded to width x height)
    int gx = 0, gy = 0;                ///< patch grid
    int lw = 0, lh = 0;                ///< merged grid
    int merge = 2;
    int n_patches() const { return gx * gy; }
    int n_tokens() const { return lw * lh; }
};

/// Canvas for a w x h picture matching Glm5NextImageProcessorPil.smart_resize: aligned to patch * merge,
/// within [min_tokens, max_tokens] merged tokens (accounting for temporal_patch_size = 2).
VisionPlan plan_image(int w, int h, int merge, int min_pixels, int max_tokens = kVisionMaxTokens);

/// Patch rows [n_patches][588] in (oy, ox, ky, kx) spatial-merge block order: bicubic resized to the canvas,
/// normalised by the projector's mean/std.
void image_patches(const basalt::vision::Image& src, const VisionPlan& plan,
                   const float mean[3], const float std[3], std::vector<float>& rows);

/// Shared cuBLAS handle opened before the expert tier reads free RAM.
class VisionBlas {
public:
    VisionBlas();
    ~VisionBlas();
    VisionBlas(const VisionBlas&) = delete;
    VisionBlas& operator=(const VisionBlas&) = delete;

    bool open(std::string& err);

    struct Impl;

private:
    friend class VisionEncoder;
    std::unique_ptr<Impl> impl_;
};

class VisionEncoder {
public:
    VisionEncoder();
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    bool init(const basalt::vision::Mmproj& mp, VisionBlas& blas, std::string& err);
    bool reserve(const VisionPlan& plan, std::string& err);
    bool encode(const std::vector<float>& rows, const VisionPlan& plan, std::vector<float>& out, std::string& err);
    int width() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// What an image request takes on the card beside its plan, priced at load time so the expert tier can leave room for
/// it when homes are placed: the encoder's uploaded weights and its worst-case work buffers at the token cap.
uint64_t vision_card_bytes(const basalt::vision::Hparams& hp, int ctx_dim);

}  // namespace basalt::models::glm5next
