// src/models/hy4flash/vision_encoder.hpp - the image encoder on the model's card or on --vision-gpu, as the session drives it.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/hy4flash/vision.hpp"

#include <memory>
#include <string>
#include <vector>

namespace basalt::models::hy4flash {

/// The merged grid as the engine passes it with the rows: the newline column counts as a column.
inline model::ImageGrid image_grid(const ImagePlan& p) { return {p.ow + 1, p.oh, p.canvas.w, p.canvas.h}; }

/// --vision (dynamic): the projector of the pack's vision/mmproj section. On the model's card its weights stay in
/// page-locked RAM and a request's pictures get a device region (the weights and the work buffers), which the session
/// makes room for by lending the expert tier's slots, and release gives back. With --vision-gpu on another card its
/// weights and the largest picture's work region stay resident in that card's VRAM with its own stream, cuBLAS handle
/// and region: a picture borrows no expert slot and an encode runs on a worker beside the decode slots.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Stages the projector for device: on the model's card (offloaded false) a full-size gray picture warms the
    /// encoder in a temporary region; offloaded true keeps the weights and the largest picture's region resident there.
    bool stage(const core::FileRange& section, int n_embd, int device, bool offloaded, std::string& err);
    /// The bytes a resident encoder needs on its card for the largest picture, from the projector's metadata alone
    /// (no weight read or allocation): weights and resident (the arena plus the encoder's runtime overhead).
    static bool resident_sizing(const core::FileRange& section, int n_embd, size_t& weights, size_t& resident,
                                std::string& err);
    bool staged() const { return enc_ != nullptr; }
    bool offloaded() const { return offloaded_; }
    int device() const { return device_; }
    size_t weights_bytes() const;
    /// Device bytes held by the encoder's own arena (0 for the lent form between pictures).
    size_t device_bytes() const;
    /// Whether plan needs a new device region (none open, or the open one is too small).
    bool needs_region(const ImagePlan& plan) const { return !offloaded_ && tokens_ < plan.n_merged(); }
    /// Opens a region for plan (and a typical picture or more, so a request's pictures share it); false with err when
    /// the card has no room for it, and the session makes room.
    bool reserve(const ImagePlan& plan, std::string& err);
    /// The device bytes reserve takes for plan.
    size_t region_bytes(const ImagePlan& plan) const;

    /// A picture's block of rows [n_rows][n_embd] and its grid; reserves the region when needs_region.
    bool encode(const vision::Image& img, const ImagePlan& plan, std::vector<float>& rows, int& n_rows,
                model::ImageGrid& grid, std::string& err);
    /// The lent form gives its region back to the driver; a resident encoder stays on its card until destruction.
    void release();

private:
    std::unique_ptr<vision::CudaEncoder> enc_;
    void* region_ = nullptr;
    int tokens_ = 0;   ///< merged tokens the open region is sized for
    int device_ = -1;
    bool offloaded_ = false;
};

}  // namespace basalt::models::hy4flash
