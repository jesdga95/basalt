// src/models/hy4flash/vision_encoder.cpp - see vision_encoder.hpp.
#include "models/hy4flash/vision_encoder.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/vision/mmproj.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::hy4flash {

namespace {
// streams, events and the product library's own state beside the arena
constexpr size_t kVisionRuntimeBytes = 4ull << 20;
}  // namespace

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() { release(); }

size_t ImageEncoder::weights_bytes() const { return enc_ ? enc_->weights_bytes() : 0; }
size_t ImageEncoder::device_bytes() const { return enc_ ? enc_->device_bytes() : 0; }

bool ImageEncoder::resident_sizing(const core::FileRange& section, int n_embd, size_t& weights, size_t& resident,
                                   std::string& err) {
    if (section.empty() || section.bytes == 0) {
        err = "--vision needs the pack's vision/mmproj section (convert with --mmproj)";
        return false;
    }
    vision::Mmproj mp;
    if (!mp.open_meta(section, err, kProjector)) return false;
    if (mp.hp().proj != n_embd) {
        err = "the vision projector's width differs from the model's";
        return false;
    }
    vision::EncoderSizing s;
    if (!vision::encoder_sizing(mp, vision_geometry().max_tokens, s, err)) return false;
    weights = s.weights;
    resident = s.arena + kVisionRuntimeBytes;
    return true;
}

bool ImageEncoder::stage(const core::FileRange& section, int n_embd, int device, bool offloaded, std::string& err) {
    if (section.empty() || section.bytes == 0) {
        err = "--vision needs the pack's vision/mmproj section (convert with --mmproj)";
        return false;
    }
    if (device < 0) {
        int current = 0;
        if (cudaGetDevice(&current) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "cannot query the image encoder's CUDA device";
            return false;
        }
        device = current;
    }
    const core::OnDevice on(device);
    if (!on.ok()) {
        err = "cannot select the image encoder's CUDA device";
        return false;
    }
    vision::Mmproj mp;
    if (!mp.open(section, err, kProjector)) return false;
    if (mp.hp().proj != n_embd) {
        err = "the vision projector's width differs from the model's";
        return false;
    }
    auto e = std::make_unique<vision::CudaEncoder>();
    enc_.reset();
    region_ = nullptr;
    tokens_ = 0;
    device_ = device;
    offloaded_ = offloaded;
    if (offloaded_) {
        const int max_tokens = vision_geometry().max_tokens;
        if (!e->init(mp, max_tokens, err)) {
            if (err.empty()) err = e->last_error();
            offloaded_ = false;
            return false;
        }
        mp.release();
        enc_ = std::move(e);
        tokens_ = max_tokens;
    } else {
        if (!e->stage(mp, true, err) || !e->create(err)) {
            offloaded_ = false;
            return false;
        }
        mp.release();
        enc_ = std::move(e);
    }
    // the warm-up: a full-size gray picture in a region of its own, freed before the tier is sized (the leg form)
    const vision::Image gray{2048, 2048, std::vector<uint8_t>((size_t) 2048 * 2048 * 3, 128)};
    ImagePlan plan;
    std::vector<float> rows;
    int n = 0;
    model::ImageGrid grid;
    const bool ok = plan_image(gray.w, gray.h, plan, err) && encode(gray, plan, rows, n, grid, err);
    if (!ok) {
        enc_.reset();
        tokens_ = 0;
        offloaded_ = false;
        return false;
    }
    if (!offloaded_) release();
    return true;
}

// sized for this picture and no smaller than a typical one, so a few pictures of a request share one region
static int region_tokens(const ImagePlan& plan) { return std::min(std::max(plan.n_merged(), 1024), vision_geometry().max_tokens); }

size_t ImageEncoder::region_bytes(const ImagePlan& plan) const { return enc_ ? enc_->arena_bytes(region_tokens(plan)) : 0; }

bool ImageEncoder::reserve(const ImagePlan& plan, std::string& err) {
    release();
    cudaGetDevice(&device_);
    const int tokens = region_tokens(plan);
    const size_t bytes = enc_->arena_bytes(tokens);
    if (cudaMalloc(&region_, bytes) != cudaSuccess) {
        cudaGetLastError();
        region_ = nullptr;
        err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB)";
        return false;
    }
    if (!enc_->attach(region_, bytes, tokens, err)) {
        release();
        return false;
    }
    tokens_ = tokens;
    return true;
}

void ImageEncoder::release() {
    if (offloaded_) return;
    if (!region_) return;
    const core::OnDevice on(device_);
    if (enc_) enc_->detach();
    cudaFree(region_);
    region_ = nullptr;
    tokens_ = 0;
}

bool ImageEncoder::encode(const vision::Image& img, const ImagePlan& plan, std::vector<float>& rows, int& n_rows,
                          model::ImageGrid& grid, std::string& err) {
    if (!enc_) { err = "started without --vision"; return false; }
    const core::OnDevice on(device_);
    if (needs_region(plan) && !reserve(plan, err)) return false;
    std::vector<float> patches;
    image_patches(img, plan, patches);
    if (!enc_->encode(patches, plan.canvas, rows, vision::TapFn{})) {
        err = "the vision encoder failed: " + enc_->last_error();
        return false;
    }
    n_rows = plan.n_rows();
    grid = image_grid(plan);
    if (n_rows <= 0 || rows.size() % (size_t) n_rows != 0) {
        err = "the vision encoder returned an unexpected number of rows";
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
