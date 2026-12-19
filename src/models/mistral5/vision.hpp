// src/models/mistral5/vision.hpp - Mistral 5 image input: the release's preprocessing and its image encoder (a 2D-rotary
// transformer over 14-pixel patches, a 2x2 patch merger and a two-layer adapter to the text model's width).
//
// A picture is scaled so its longer side is at most the encoder's image size, then resized (bicubic, a = -0.75, the
// release's cv2 INTER_CUBIC on float pixels) to whole 28-pixel cells and normalised with the CLIP mean and std. Its
// prompt block is a row of [IMG] per cell column and an [IMG_BREAK] per cell row, the last one [IMG_END]; the encoder's
// rows stand in for the [IMG] tokens' embeddings, the break and end tokens keep their own. The engine hands the whole
// block's rows back (the break and end rows from the token embedding), so the prompt holds one [IMG] per row.
#pragma once

#include "basalt/vision/preprocess.hpp"

#include "models/mistral5/pack.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Pack;

/// A picture's cells across and down, and the pixel size it is read at (28 pixels a cell).
struct ImagePlan {
    int cols = 0, rows = 0;
    int w() const { return cols * 28; }
    int h() const { return rows * 28; }
    int block_rows() const { return rows * (cols + 1); }   ///< its prompt block: a row a cell, a break a cell row
};

/// The release's plan of a w x h picture for an encoder of `image_size` pixels a side at most (28-pixel cells).
ImagePlan plan_image(int w, int h, int image_size);
/// The picture as planar float [3][h][w] at the plan's size: cv2-style bicubic (a = -0.75, replicated border) of the
/// 0-255 values, then (v / 255 - mean) / std with the CLIP statistics.
void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar);

/// --vision: the encoder's BF16 weights are staged once, pinned in page-locked RAM by default or with --vision-stream
/// left in the model file and streamed a layer at a time through transient pinned staging; an encode takes its work
/// buffers for the picture, then gives them back.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Validates the pack's v.* tensors and records `fd` and their file offsets.  `stream == false` pins all the
    /// weights in page-locked RAM at stage and reads them from `fd` (the original path); `stream == true` allocates
    /// nothing and reads no bytes, validating the tensors and recording their offsets only, and streams them from the
    /// model file during run().
    bool stage(const Pack& pack, int fd, bool stream, std::string& err);
    bool staged() const { return impl_ != nullptr; }
    /// The encoder's total weight bytes, in both modes.
    uint64_t weights_bytes() const;
    /// The page-locked bytes `stage` takes for this geometry.
    static uint64_t staged_bytes(const Geometry& g);
    /// The device bytes an encode of the largest picture takes.
    uint64_t region_bytes() const;

    /// A picture file's prompt block rows [block_rows][text width]: the [IMG] rows the encoder's, the [IMG_BREAK] and
    /// [IMG_END] rows `brk` and `end` (those tokens' embeddings).
    bool encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows, int& n_rows,
                int& w, int& h, std::string& err);
    /// The encoder's rows of a planar picture at a plan's size ([rows * cols][text width], cells in raster order).
    bool run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& rows, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
