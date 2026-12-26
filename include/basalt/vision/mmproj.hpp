// basalt/vision/mmproj.hpp - the vision projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
//
// Only the layout the Qwen3-VL style encoder uses
// is checked, and a file that does not match is refused with the reason.
#pragma once

#include "basalt/vision/clip_file.hpp"

#include <string>

namespace basalt::vision {

struct Hparams {
    int image_size = 0, patch = 0, embd = 0, ffn = 0, layers = 0, heads = 0, merge = 0, proj = 0;
    int min_pixels = 0;   ///< smallest input area in pixels, when the file states one
    float eps = 0.f;
    float rope_theta = 0.f;   ///< the rotary base, when the file states one (clip.vision.rope.freq_base)
    float mean[3] = {0, 0, 0}, std[3] = {1, 1, 1};
};

class Mmproj : public ClipFile {
public:
    /// Reads the projector GGUF at `range` and checks it is the `projector` type.  False with `err` otherwise.  release()
    /// drops the file's bytes afterwards; hp() stays.
    bool open(const core::FileRange& range, std::string& err, const char* projector = "qwen3vl_merger");

    const Hparams& hp() const { return hp_; }
    /// The `projector` the file was opened as (the name its model asked for).
    const std::string& projector() const { return projector_; }

private:
    Hparams hp_;
    std::string projector_;
};

}  // namespace basalt::vision
