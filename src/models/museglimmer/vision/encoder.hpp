// src/models/museglimmer/vision/encoder.hpp - the Muse Glimmer image encoder on the model's card, as the session drives it.
#pragma once

#include "basalt/vision/encoder_region.hpp"
#include "models/museglimmer/vision/vision.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::vision {

/// A pack tensor's type id, absolute file offset and bytes; false when the pack has none of that name.
using TensorFind = std::function<bool(const std::string& name, int& type, uint64_t& offset, uint64_t& bytes)>;

/// --vision dynamic: the tower's weights (v.*) staged once in page-locked RAM (or pageable RAM on pin refusal), or
/// resident in VRAM on the encoder's own card with the first MLP's BF16 cache; a main-card host-staged encoder holds no
/// VRAM at rest. A request's pictures open one device region (the tower's global weights, two layers streamed through it,
/// the fc1 weights widened to BF16 for the layer in hand, and the work buffers for the largest picture), its room lent by
/// the model (set_lender); `release` gives the region back and the lender its room. A resident encoder keeps its region
/// open. The MXFP8 products run on the FP8 block-scaled tensor cores with the rows
/// rounded to MXFP8 per 32 values (W8A8, as the release is served), fc1 with BF16 rows (W4A16), the adapter and projection
/// on BF16 weights and rows; the residual stream is fp32.
class ImageEncoder {
public:
    enum class ResourceResult { Ready, NoRoom, Error };

    struct Prepared {
        Rgb picture;
        ImagePlan plan;
    };

    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Reads the pack's v.* tensors (from `fd`) into page-locked RAM, or pageable RAM when CUDA refuses pinning, or with
    /// `resident` into VRAM on `device` and releases the host copy. `device`: the CUDA device its streams, cuBLAS handle,
    /// weights (when resident) and a picture's region use (-1: the current device).
    bool stage(const Geometry& g, int fd, const TensorFind& find, std::string& err, int device = -1, bool resident = false);
    /// Share `source`'s immutable staged weight image and create execution state on `device`.
    ResourceResult stage_shared(const ImageEncoder& source, int device, std::string& err);
    void clear_shared();
    bool staged() const { return impl_ != nullptr; }
    bool weights_pinned() const;
    /// Test hook: when true, `stage` simulates a CUDA pin refusal and falls back to pageable host memory.
    void set_fail_pinned_weights(bool fail);
    bool region_open() const;
    const Geometry& geometry() const;
    /// Use the supplied device scratch in place until release. Only ask for room when the region outgrows it.
    void set_lender(basalt::vision::RegionLender lender, std::span<uint8_t> scratch);
    uint64_t weights_bytes() const;
    /// True when the weights were staged into VRAM (`stage(..., resident=true)`) instead of page-locked host RAM.
    bool weights_on_device() const;
    /// The device bytes of the region for a picture of `cells` cells (default the largest picture).
    uint64_t region_bytes(int cells = 0) const;
    int max_patches() const;

    /// The same decode, white background and resize as a single image. Opens no device region.
    bool prepare(const uint8_t* data, size_t bytes, Prepared& image, std::string& err) const;
    ResourceResult reserve(const Prepared& image, std::string& err);
    /// A picture file's rows [cells][text width] (cells in raster order); opens the region when none is open.
    bool encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, int& w, int& h, std::string& err);
    /// The rows of one frame pair (a video group; `b` the second frame) or one picture (`b` null), both already at a plan's
    /// size (whole cells of 28 x `pool` pixels, at most the largest frame's). After ln_post each `pool` x `pool` square of
    /// patches is averaged (fp32, vLLM's _pool_video_features) before the 2 x 2 shuffle: a cell is one row. `shuffled`
    /// (diagnostic, may be null): the adapter's input rows [cells][4 x width] (bf16 values) as well.
    bool run(const Rgb& a, const Rgb* b, int pool, std::vector<float>& rows, std::string& err, std::vector<float>* shuffled = nullptr);
    /// One picture (`b` null) or frame pair of a batch.
    struct Frame {
        const Rgb* a = nullptr;
        const Rgb* b = nullptr;
    };
    /// run() on several pictures or frame pairs at once, `rows[i]` those of frames[i]: each layer is streamed to the card
    /// once for all of them, and every picture gets the rows it gets alone. Together at most the largest frame's patches.
    bool run_batch(std::span<const Frame> frames, int pool, std::vector<std::vector<float>>& rows, std::string& err,
                   std::vector<float>* shuffled = nullptr);
    /// `turn` is called between groups of layers, with the encoder's work so far done; false ends the encode. Empty: none.
    void set_turn(std::function<bool()> turn);
    /// The patches a batch may hold: what fits the borrowed scratch, or the largest frame's
    /// where the scratch holds no picture and the lender makes room.
    int batch_patches() const;
    int batch_patches_for(uint64_t scratch_bytes) const;
    /// The pictures of a request in order, as many at a time as batch_patches() holds: `done(i, rows, n_rows, w, h)` takes
    /// each one's rows (false: stop, once those encoded together are given).
    bool encode_images(std::span<const std::vector<uint8_t>> files,
                       const std::function<bool(size_t, std::vector<float>&&, int, int, int)>& done, std::string& err);
    /// A video's sampled frames (`n` frames of w x h, the video plan's size, RGB, in time order) a two-frame group at a
    /// time (an odd last frame paired with itself), pooled by the geometry's video_pool: `group(rows, n)` takes each
    /// group's rows (false: stop, as above), from group `from`. `per_group` the rows of a group.
    bool encode_frames(const std::vector<uint8_t>& frames, int n, int w, int h, int from,
                       const std::function<bool(const std::vector<float>&, int)>& group, int& per_group, std::string& err);
    /// Drop the view of borrowed scratch or free the owned region, then return the loan.
    void release();

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
    bool fail_pinned_weights_ = false;
};

/// Allocates staged vision weights: page-locked first, 4 KiB-aligned pageable fallback only on known CUDA pin refusals.
bool alloc_staged_weights(uint8_t*& ptr, bool& pinned, uint64_t bytes, std::string& err, int simulated_pin_error = 0);
/// Releases a buffer from `alloc_staged_weights` and clears `ptr` and `pinned`. Returns the CUDA status code.
int free_staged_weights(uint8_t*& ptr, bool& pinned);

/// The device bytes of the region for a picture of `cells` cells (0: the largest picture), from the geometry alone.
uint64_t region_bytes(const Geometry& g, int cells = 0);

/// The device bytes of the tower's staged weights for this geometry.
uint64_t weights_bytes(const Geometry& g);

/// The device bytes an offloaded resident encoder needs on its card: its weights, the first MLP's widened BF16 cache,
/// the largest picture's region and the encoder's runtime overhead (streams, cuBLAS handle, kernel modules).
uint64_t resident_bytes(const Geometry& g);

}  // namespace basalt::models::museglimmer::vision
