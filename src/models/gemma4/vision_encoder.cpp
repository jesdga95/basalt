// src/models/gemma4/vision_encoder.cpp - see vision_encoder.hpp.
#include "models/gemma4/vision_encoder.hpp"

#include "basalt/vision/mmproj.hpp"

#include <algorithm>

namespace basalt::models::gemma4 {

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

size_t ImageEncoder::weights_bytes() const { return enc_ ? enc_->weights_bytes() : 0; }
size_t ImageEncoder::region_bytes() const { return enc_ ? enc_->arena_bytes(max_cells_) : 0; }

bool ImageEncoder::stage(const core::FileRange& section, int n_embd, int max_cells, std::string& err) {
    if (section.empty() || section.bytes == 0) { err = "--vision needs the pack's vision/mmproj section"; return false; }
    if (max_cells < 1) { err = "the pack names no soft-token budget for a picture"; return false; }
    vision::Mmproj mp;
    auto e = std::make_unique<vision::CudaEncoder>();
    if (!mp.open(section, err, kProjector) || !e->stage(mp, true, err) || !e->create(err)) return false;
    if (mp.hp().proj != n_embd) { err = "the vision projector's width differs from the model's"; return false; }
    patch_ = mp.hp().patch;
    k_ = mp.hp().merge;
    max_cells_ = max_cells;
    mp.release();
    enc_ = std::move(e);
    // the warm-up: a gray picture of the largest square size in a region of its own, freed before the caches are sized
    vision::Image gray;
    gray.w = gray.h = 1024;
    gray.rgb.assign((size_t) gray.w * gray.h * 3, 128);
    ImagePlan plan;
    std::vector<float> rows;
    const bool ok = plan_image(gray.w, gray.h, patch_, k_, max_cells_, plan, err) && run(gray, {}, plan, rows, err);
    region_.drop();
    if (!ok) enc_.reset();
    return ok;
}

bool ImageEncoder::run(const vision::Image& src, const std::vector<uint8_t>& alpha, const ImagePlan& plan,
                       std::vector<float>& rows, std::string& err) {
    if (region_.tokens() == 0 && !region_.open(*enc_, max_cells_, err)) return false;
    vision::Image prepared;   // the decoded picture is what the encoder reads unless it has alpha or is resized: no copy then
    if (!alpha.empty() || plan.resized) prepared = encoder_input(src, alpha, plan);
    if (!enc_->encode_padded(prepared.rgb.empty() ? src : prepared, rows)) {
        err = "the vision encoder failed: " + enc_->last_error();
        return false;
    }
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, int& w, int& h,
                          std::string& err) {
    if (!enc_) { err = "started without --vision"; return false; }
    vision::Image img;
    std::vector<uint8_t> alpha;
    ImagePlan plan;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha) ||
        !plan_image(img.w, img.h, patch_, k_, max_cells_, plan, err) || !run(img, alpha, plan, rows, err))
        return false;
    n_rows = plan.cells();
    w = plan.w;
    h = plan.h;
    if (rows.empty() || rows.size() % (size_t) n_rows != 0) {
        err = "the vision encoder returned an unexpected number of rows";
        return false;
    }
    return true;
}

bool ImageEncoder::encode_frames(const std::vector<uint8_t>& frames, int n_frames, int w, int h, int max_cells,
                                 const std::function<bool(const std::vector<float>&, int)>& group, ImagePlan& plan,
                                 std::string& err) {
    if (!enc_) { err = "started without --vision"; return false; }
    if (n_frames < 1 || w <= 0 || h <= 0) { err = "no video frames to encode"; return false; }
    const size_t stride = (size_t) w * (size_t) h * 3;
    if (frames.size() != (size_t) n_frames * stride) { err = "video frame buffer size mismatch"; return false; }
    const int budget = std::min(max_cells, max_cells_);
    if (!plan_image(w, h, patch_, k_, budget, plan, err)) return false;
    const int cells = plan.cells();
    vision::Image frame;
    frame.w = w;
    frame.h = h;
    frame.rgb.resize(stride);
    std::vector<float> rows;
    for (int f = 0; f < n_frames; ++f) {
        std::copy_n(frames.data() + (size_t) f * stride, stride, frame.rgb.data());
        if (!run(frame, {}, plan, rows, err)) return false;
        if (rows.empty() || rows.size() % (size_t) cells != 0) {
            err = "the vision encoder returned an unexpected number of rows";
            return false;
        }
        if (!group(rows, cells)) {
            err = "failed to write encoded video frame";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::gemma4
