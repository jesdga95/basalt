// src/models/gemma4/audio_encoder.hpp - the Gemma 4 audio Conformer encoder on the model's card.
#pragma once

#include "basalt/audio/encoder_cuda.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_region.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::gemma4 {

/// Staged once in page-locked RAM when the pack carries `audio/mmproj`; holds zero VRAM at rest and borrows its device
/// arena from the model's lender while encoding audio, releasing it back on `release()`.
class AudioEncoder {
public:
    AudioEncoder();
    ~AudioEncoder();
    AudioEncoder(const AudioEncoder&) = delete;
    AudioEncoder& operator=(const AudioEncoder&) = delete;

    bool stage(const core::FileRange& section, int n_embd, std::string& err);
    bool staged() const { return enc_ != nullptr; }
    void set_lender(vision::RegionLender lender) { region_.set_lender(std::move(lender)); }
    size_t weights_bytes() const;
    size_t region_bytes() const;

    /// Decodes `path`, splits into 30 s log-mel chunks, encodes each chunk via CUDA, and emits each chunk to `chunk`.
    bool encode_file(const std::string& path, const std::function<bool(const std::vector<float>&, int)>& chunk,
                     std::vector<int>& chunk_rows, std::string& err);
    void release();

private:
    std::unique_ptr<audio::CudaAudioEncoder> enc_;
    vision::EncoderRegion region_;   ///< after enc_: dropped before it
    int max_frames_ = 2999;
};

}  // namespace basalt::models::gemma4
