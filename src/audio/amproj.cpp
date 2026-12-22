// src/audio/amproj.cpp - see basalt/audio/amproj.hpp.
#include "basalt/audio/amproj.hpp"

namespace basalt::audio {

bool AudioProjector::open(const core::FileRange& range, std::string& err, const char* projector) {
    hp_ = {};
    err.clear();
    auto fail = [&](const std::string& m) { err = m; release(); return false; };
    vision::Metadata kv;
    if (!read(range, kv, err)) return false;

    auto str_v = [&](const char* k) -> std::string {
        auto it = kv.find(k);
        return it != kv.end() ? it->second.s : std::string();
    };
    auto num = [&](const char* k, double def, bool req) -> double {
        auto it = kv.find(k);
        if (it == kv.end() || !it->second.num) {
            if (req && err.empty()) err = std::string("missing audio metadata ") + k;
            return def;
        }
        return it->second.d;
    };

    if (str_v("general.architecture") != "clip") return fail("audio projector architecture is not clip");
    const std::string type = str_v("clip.audio.projector_type");
    if (projector && projector[0] && type != projector)
        return fail("unexpected audio projector type: " + type);

    hp_.embd = (int) num("clip.audio.embedding_length", 0, true);
    hp_.ffn = (int) num("clip.audio.feed_forward_length", 0, true);
    hp_.layers = (int) num("clip.audio.block_count", 0, true);
    hp_.heads = (int) num("clip.audio.attention.head_count", 0, true);
    hp_.proj = (int) num("clip.audio.projection_dim", 0, true);
    hp_.out_dims = (int) num("clip.audio.output_proj_dims", 0, true);
    hp_.n_mel = (int) num("clip.audio.num_mel_bins", 128, false);
    hp_.conv_kernel = (int) num("clip.audio.conv_kernel_size", 5, false);
    hp_.chunk_size = (int) num("clip.audio.chunk_size", 12, false);
    hp_.context_left = (int) num("clip.audio.attention.context_left", 13, false);
    hp_.context_right = (int) num("clip.audio.attention.context_right", 0, false);
    hp_.max_seq_len = (int) num("clip.audio.max_seq_length", 750, false);
    hp_.eps = (float) num("clip.audio.attention.layer_norm_epsilon", 1e-6, false);
    hp_.logit_cap = (float) num("clip.audio.attention.logit_cap", 50.0, false);
    hp_.residual_weight = (float) num("clip.audio.residual_weight", 0.5, false);
    hp_.mel.sample_rate = (int) num("clip.audio.sample_rate", 16000, false);
    hp_.mel.frame_length = (int) num("clip.audio.frame_length", 320, false);
    hp_.mel.hop_length = (int) num("clip.audio.hop_length", 160, false);
    hp_.mel.fft_length = (int) num("clip.audio.fft_length", 512, false);
    hp_.mel.n_mel_bins = hp_.n_mel;
    hp_.mel.mel_floor = (float) num("clip.audio.mel_floor", 1e-3, false);
    hp_.mel.min_frequency = (float) num("clip.audio.min_frequency", 0.0, false);
    hp_.mel.max_frequency = (float) num("clip.audio.max_frequency", 8000.0, false);
    hp_.mel.max_seq_length = hp_.max_seq_len;
    if (auto it = kv.find("clip.audio.subsampling_conv_channels"); it != kv.end() && it->second.arr.size() == 2) {
        hp_.conv_ch[0] = (int) it->second.arr[0];
        hp_.conv_ch[1] = (int) it->second.arr[1];
    }
    if (!err.empty()) return fail(err);
    if (hp_.embd <= 0 || hp_.ffn <= 0 || hp_.layers <= 0 || hp_.heads <= 0 || hp_.proj <= 0 || hp_.out_dims <= 0 ||
        hp_.embd % hp_.heads != 0 || hp_.n_mel <= 0 || hp_.conv_kernel < 1 || hp_.context_left < 1)
        return fail("invalid audio projector hyper-parameters");

    return true;
}

}  // namespace basalt::audio
