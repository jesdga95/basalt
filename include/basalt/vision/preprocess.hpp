// basalt/vision/preprocess.hpp - an image to the encoder's input: decode, fit to the token budget, normalise.
//
// The picture is resized (Pillow-style bicubic) straight to a multiple of 32 pixels on each side inside the token
// budget, normalised to [-1, 1] and cut into 16x16 patches ordered by 2x2 merge group.  Every step is deterministic
// integer or floating-point math so the result is reproducible bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>


namespace basalt::vision {

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;   ///< interleaved, w * h * 3
};

struct Geometry {
    int patch = 16;          ///< pixels per patch side
    int merge = 2;           ///< patches per merged token side
    int min_tokens = 64;     ///< merged tokens (the Qwen3-VL processors' shortest_edge, 65,536 pixels)
    int max_tokens = 4096;
};

struct Size {
    int w = 0, h = 0;
    bool operator==(const Size& o) const { return w == o.w && h == o.h; }
};

/// How a stored picture is turned to be upright, to the nearest quarter turn, mirrored or not: its pixel at (x, y) upright is
/// the stored one at (x, y), or at (y, x) with `transpose`, counted from the right edge with `flip_x` and from the bottom
/// with `flip_y`.
struct Turn {
    bool transpose = false, flip_x = false, flip_y = false;
};

/// The stored picture `c`, turned to be upright.
Image upright(Image c, const Turn& t);

/// The most pixels one image may have.  A decode guard, not the model's input size: `fit_size` scales the picture
/// into `max_tokens` merged tokens, so this only bounds the work one request can ask for.  64 MP accepts a phone
/// camera's full-resolution photo.
inline constexpr int64_t kMaxImagePixels = 64ll << 20;

/// Validate an encoded image's header and report its source dimensions, upright, without allocating or decoding its pixels.
bool image_dimensions(const uint8_t* data, size_t len, Size& out, std::string& err,
                      int64_t max_pixels = kMaxImagePixels);

/// JPEG, PNG, BMP or GIF (first frame) from memory, three channels; the alpha channel is dropped, or, with `alpha`, kept
/// there (w * h values) when the file has one (cleared when it has none).  False on a bad image, or on one whose header
/// claims more than `max_pixels` - checked before any pixel buffer is allocated.  A photo stored turned comes out upright
/// when an EXIF block with its Orientation alone is the JPEG's first segment, where the server puts it.
bool decode_image(const uint8_t* data, size_t len, Image& out, std::string& err,
                  int64_t max_pixels = kMaxImagePixels, std::vector<uint8_t>* alpha = nullptr);

/// The picture over white where `alpha` (as decode_image gives it) is below 255, with the arithmetic of Pillow's paste
/// under a mask.  An empty `alpha` leaves it as it is.
void over_white(Image& img, const std::vector<uint8_t>& alpha);

/// One axis of a separable resample: output sample i is the sum of the count[i] source samples from start[i] on, times
/// their weights from w[i * ksize] on, rounded and clamped to a byte. The weights are in units of 2^-kBits; the sizes of
/// one sample's sum to less than 2, so a sum fits 32 bits.
struct Taps {
    static constexpr int kBits = 22;
    int ksize = 0;
    int max_count = 0;
    std::vector<int> start, count;
    std::vector<int32_t> w;
};

/// `src` resampled to w x h, each axis that changes by the taps `taps(in, out)` gives for it: the width first, in bytes.
Image resample(const Image& src, int w, int h, const std::function<Taps(int in, int out)>& taps);

/// `src` resampled to w x h (Pillow-style bicubic).
Image resize_bicubic_to(const Image& src, int w, int h);

/// The canvas size for a w x h picture: a multiple of patch * merge, within [min_tokens, max_tokens] merged tokens.
Size fit_size(int w, int h, const Geometry& g);

/// The picture resized to the `target` canvas, each side on its own (no padding).
Image to_canvas(const Image& src, Size target);

/// The canvas as planar float [3][h][w], (v - 127.5) / 127.5: the processor's fused rescale and normalise with mean and std 0.5.
void normalize_planar(const Image& canvas, std::vector<float>& out);

/// Patch rows [n_patches][3 * patch * patch] (channel, row, column order), the patches in merge order: for each
/// 2x2 group of patches in raster order, its (dy, dx) patches.  `planar` as from normalize_planar.
void patchify(const std::vector<float>& planar, Size canvas, const Geometry& g, std::vector<float>& out);

/// The canvas of whole merge groups (patch * merge pixels a side) holding a w x h picture at its top left.
Size padded_canvas(int w, int h, const Geometry& g);

/// The CLIP normalisation (OpenAI's mean and std, 0-1 scale) a processor applies before the encoder's own.
inline constexpr float kClipMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
inline constexpr float kClipStd[3] = {0.26862954f, 0.2613026f, 0.2757771f};

/// Patch rows as `patchify` gives them for the picture at the top left of its padded_canvas, every pixel past the picture
/// -1 on the 0-255 scale, as the class-token tower's reference makes its bf16 pixels: x = bf16((v / 255 - kClipMean[c]) /
/// kClipStd[c]), then bf16((x bf16(kClipStd[c]) + bf16(kClipMean[c]) - mean[c]) / std[c]) (mean, std: the encoder's).
void patchify_padded(const Image& img, const Geometry& g, const float mean[3], const float std[3], std::vector<float>& out);

}  // namespace basalt::vision
