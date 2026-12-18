// src/models/museglimmer/vision/vision.hpp - Muse Glimmer image and video input: the release's preprocessing (transformers'
// MuseGlimmerImageProcessor and MuseGlimmerVideoProcessor) and the tower's shape from the pack.
//
// A picture is composited over white when it has transparency (Pillow's alpha_composite), resized with torchvision's LANCZOS
// (antialiased, on uint8, the CPU kernel's 16-bit fixed-point weights, the width first) to the patch grid smart_resize
// picks: whole 28-pixel cells, at most `max_tokens` of them, the aspect ratio kept as near as whole cells allow (small
// pictures are scaled up). Values are (v - 127.5) / 127.5. Every cell of 2 x 2 patches of 14 pixels becomes one row of the
// text model's width; a picture's rows stand in for its <|patch|> tokens. A video is sampled at `fps` frames a second
// (at most `max_frames`, an even count), each frame resized the same way to at most `max_frame_tokens` cells, and each
// pair of frames read as one group: a 2-frame patch per 14 x 14 square.
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::vision {

/// The tower's shape (the pack's museglimmer.vision.* keys) and what the text side gives it.
struct Geometry {
    int layers = 0, width = 0, ff = 0, heads = 0, patch = 14, merge = 2, temporal = 2, grid = 32, proj_hidden = 0;
    int text_width = 0;
    float eps = 1e-5f, theta = 1e4f, text_eps = 1e-5f;
    std::vector<bool> full;          ///< per layer: full attention over the frame (else 32 x 32-patch windows)
    int max_image_tokens = 4096, max_frame_tokens = 256, video_max_frames = 600;
    double video_fps = 2.0;
    int head_dim() const { return heads ? width / heads : 0; }
    int cell() const { return patch * merge; }
};

/// The tower's geometry from the pack's gguf_kv; false with `err` when it has none or one the engine does not run.
bool read_geometry(const core::Json& kv, int text_width, float text_eps, Geometry& g, std::string& err);

/// A picture or video frame as the encoder reads it: `rows` x `cols` cells of 2 x 2 patches.
struct ImagePlan {
    int rows = 0, cols = 0;
    int w(int cell = 28) const { return cols * cell; }
    int h(int cell = 28) const { return rows * cell; }
    int cells() const { return rows * cols; }
    int patches() const { return cells() * 4; }
};

/// transformers' smart_resize for a w x h picture and at most `max_cells` cells, its ties settled as Python's set order
/// settles them.
ImagePlan plan_image(int w, int h, int max_cells);

struct Rgb {
    int w = 0, h = 0;
    std::vector<uint8_t> px;   ///< interleaved, w * h * 3
};

/// The picture over white where `alpha` (w * h values, or empty) is below 255, as Pillow's alpha_composite computes it.
void composite_white(Rgb& img, const std::vector<uint8_t>& alpha);

/// torchvision's LANCZOS resize (antialias, uint8 on the CPU) of `src` to ow x oh; the same picture when the size is its own.
Rgb resize_lanczos(const Rgb& src, int ow, int oh);

/// The processor's patch rows of one frame pair (or a picture, `b` null: its frame in both slots): [gh * gw][1176], rows in
/// raster order of 14-pixel patches, each (frame, channel, row, column), values (v - 127.5) / 127.5. For tests and the
/// reference: the encoder cuts the same rows on the card.
void patch_rows(const Rgb& a, const Rgb* b, std::vector<float>& out);

/// The window order of a gh x gw frame (the reference's get_vision_window_index for 32 x 32-patch windows): order[i] is the
/// raster index of the i-th row, `windows` each window's row count (empty windows dropped).
void window_order(int gh, int gw, int window, std::vector<int32_t>& order, std::vector<int>& windows);

/// The source frames a video of `total` frames at `src_fps` (0 or less: 24) is read at: the video processor's sample_frames.
std::vector<int64_t> sample_frames(int64_t total, double src_fps, double fps, int max_frames, int temporal = 2);

/// The text of one video in the prompt around its groups' <|video|> runs: "Time: t.ts" before each group, the groups
/// apart by <|vid_frame_separator|>. `times` the timestamp of each group's first frame. For the serve side's tests.
std::string group_label(double t);

}  // namespace basalt::models::museglimmer::vision
