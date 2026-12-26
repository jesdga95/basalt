// include/basalt/audio/amproj.hpp - the audio projector file (GGUF, architecture "clip"): hyper-parameters and tensors.
#pragma once

#include "basalt/audio/mel.hpp"
#include "basalt/vision/clip_file.hpp"

#include <string>

namespace basalt::audio {

using vision::TensorRef;

struct AudioHparams {
    int embd = 0, ffn = 0, layers = 0, heads = 0, proj = 0, out_dims = 0;
    int n_mel = 128, conv_kernel = 5, chunk_size = 12, context_left = 13, context_right = 0;
    int max_seq_len = 750;
    int conv_ch[2] = {128, 32};
    float eps = 1e-6f, logit_cap = 50.f, residual_weight = 0.5f;
    MelConfig mel{};
};

class AudioProjector : public vision::ClipFile {
public:
    bool open(const core::FileRange& range, std::string& err, const char* projector = "gemma4a");
    const AudioHparams& hp() const { return hp_; }

private:
    AudioHparams hp_;
};

}  // namespace basalt::audio
