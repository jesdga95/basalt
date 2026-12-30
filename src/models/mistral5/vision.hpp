// src/models/mistral5/vision.hpp - Mistral 5 image input: the release's preprocessing and its image encoder (a 2D-rotary
// transformer over 14-pixel patches, a 2x2 patch merger and a two-layer adapter to the text model's width).
//
// A picture is scaled so its longer side is at most the encoder's image size, then resized (bicubic, a = -0.75, the
// release's cv2 INTER_CUBIC on float pixels) to whole 28-pixel cells and normalised with the CLIP mean and std. Its
// prompt block is a row of [IMG] per cell column and an [IMG_BREAK] per cell row, the last one [IMG_END]; the encoder's
// rows stand in for the [IMG] tokens' embeddings, the break and end tokens keep their own. The engine hands the whole
// block's rows back (the break and end rows from the token embedding), so the prompt holds one [IMG] per row.
#pragma once

#include "basalt/platform/memory.hpp"
#include "basalt/vision/preprocess.hpp"

#include "models/mistral5/pack.hpp"

#include <algorithm>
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

/// A decoded picture and its cells, prepared before the borrow sizes the encoder's device region.
struct Picture {
    vision::Image img;
    ImagePlan plan;
};

/// --vision: the encoder's BF16 weights staged in page-locked RAM once; an encode streams them through the card a layer at
/// a time and takes its work buffers for the picture, then gives them back.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Stages the pack's v.* tensors (read from `fd`) into page-locked RAM (all layers when host memory allows, else a
    /// 2-layer streaming ring), or with `resident` into VRAM on `device` and releases the host copy; an offloaded
    /// (resident) encoder keeps its weights, streams, cuBLAS handle and region there.
    bool stage(const Pack& pack, int fd, std::string& err, int device = -1, bool resident = false, uint64_t ram_reserve = 0,
               const platform::HostMemory* hm_override = nullptr);
    bool staged() const { return impl_ != nullptr; }
    /// True: the encoder runs on another card with its weights and persistent region in that card's VRAM.
    bool offloaded() const;
    int device() const;
    bool weights_pinned() const;
    bool full_pin_refused() const;
    void set_fail_pinned_weights(bool fail);
    uint64_t weights_bytes() const;
    /// Full pinned size (all layers) and minimum 2-layer streaming ring size.
    static uint64_t staged_bytes_full(const Geometry& g) {
        auto align256 = [](uint64_t n) { return (n + 255) & ~uint64_t{255}; };
        const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd,
                       pp = 3ull * g.v_patch * g.v_patch;
        const uint64_t globals = align256(W * pp * 2 * 2) + align256(W * 4) + align256(W * 4) +
                                 align256(W * W * 4 * 2) + align256(E * W * 2) + align256(E * E * 2);
        const uint64_t layer = align256(3 * W * W * 2) + align256(W * W * 2) + align256(2 * F * W * 2) +
                               align256(W * F * 2) + align256(W * 4) + align256(W * 4);
        return globals + (uint64_t) g.v_layers * layer;
    }
    static uint64_t staged_bytes_ring(const Geometry& g) {
        auto align256 = [](uint64_t n) { return (n + 255) & ~uint64_t{255}; };
        const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd,
                       pp = 3ull * g.v_patch * g.v_patch;
        const uint64_t globals = align256(W * pp * 2 * 2) + align256(W * 4) + align256(W * 4) +
                                 align256(W * W * 4 * 2) + align256(E * W * 2) + align256(E * E * 2);
        const uint64_t layer = align256(3 * W * W * 2) + align256(W * W * 2) + align256(2 * F * W * 2) +
                               align256(W * F * 2) + align256(W * 4) + align256(W * 4);
        const uint64_t buffers = g.v_layers > 0 ? std::min<uint64_t>(2, (uint64_t) g.v_layers) * layer : 0;
        return globals + buffers;
    }
    /// Whether host memory (including leaf/cgroup cap and `ram_reserve` via `platform::ram_usable`) allows pinning all layers.
    static bool can_pin_all(const Geometry& g, const platform::HostMemory& hm, uint64_t ram_reserve) {
        if (g.v_layers <= 2) return false;
        const uint64_t full = staged_bytes_full(g);
        constexpr uint64_t kPinHeadroom = 4ull << 30;
        const uint64_t usable = platform::ram_usable(hm, ram_reserve, /*page_locked=*/true);
        return usable >= full + kPinHeadroom;
    }
    /// The page-locked bytes `stage` plans for this geometry and host memory state.
    static uint64_t staged_bytes(const Geometry& g);
    static uint64_t staged_bytes(const Geometry& g, const platform::HostMemory& hm, uint64_t ram_reserve) {
        return can_pin_all(g, hm, ram_reserve) ? staged_bytes_full(g) : staged_bytes_ring(g);
    }
    /// The device bytes an encode of a `cols x rows` cell picture takes (0 x 0: the largest picture of `g`).
    static uint64_t region_bytes(const Geometry& g, int cols = 0, int rows = 0);
    /// The device bytes a resident (offloaded) encoder needs on its card: its weights, the largest picture's work
    /// region, the rotary table and the encoder's runtime overhead.
    static uint64_t resident_bytes(const Geometry& g);

    /// Decodes a picture file, lays a transparent one over white and plans its cells.
    bool prepare(const uint8_t* data, size_t bytes, Picture& pic, std::string& err);
    /// A prepared picture's prompt block rows [block_rows][text width]: the [IMG] rows the encoder's, the [IMG_BREAK]
    /// and [IMG_END] rows `brk` and `end` (those tokens' embeddings).
    bool encode(const Picture& pic, const float* brk, const float* end, std::vector<float>& rows, int& n_rows, int& w, int& h,
                std::string& err);
    /// The encoder's rows of a planar picture at a plan's size ([rows * cols][text width], cells in raster order).
    bool run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& rows, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool fail_pinned_weights_ = false;
};

/// Allocates staged vision weights: page-locked first, 4 KiB-aligned pageable fallback only on known CUDA pin refusals.
bool alloc_staged_weights(uint8_t*& ptr, bool& pinned, uint64_t bytes, std::string& err, int simulated_pin_error = 0);
/// Releases a buffer from `alloc_staged_weights` and clears `ptr` and `pinned`. Returns the CUDA status code.
int free_staged_weights(uint8_t*& ptr, bool& pinned);

}  // namespace basalt::models::mistral5
