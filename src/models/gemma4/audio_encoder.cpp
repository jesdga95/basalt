// src/models/gemma4/audio_encoder.cpp - see audio_encoder.hpp.
#include "models/gemma4/audio_encoder.hpp"

#include "basalt/audio/amproj.hpp"
#include "basalt/audio/decode.hpp"
#include "basalt/audio/mel.hpp"
#include "basalt/core/progress.hpp"

#include <exception>

namespace basalt::models::gemma4 {

AudioEncoder::AudioEncoder() = default;
AudioEncoder::~AudioEncoder() { release(); }

size_t AudioEncoder::weights_bytes() const { return enc_ ? enc_->weights_bytes() : 0; }
size_t AudioEncoder::region_bytes() const { return enc_ ? enc_->arena_bytes(max_frames_) : 0; }

bool AudioEncoder::stage(const core::FileRange& section, int n_embd, std::string& err) {
    if (section.empty() || section.bytes == 0) { err = "pack has no audio/mmproj section"; return false; }
    audio::AudioProjector ap;
    auto e = std::make_unique<audio::CudaAudioEncoder>();
    if (!ap.open(section, err) || !e->stage(ap, true, err) || !e->create(err)) return false;
    if (ap.hp().proj != n_embd) { err = "audio projector width differs from model width"; return false; }
    max_frames_ = audio::compute_mel_frame_count(ap.hp().mel.max_chunk_samples, ap.hp().mel);
    if (max_frames_ < 1) max_frames_ = 2999;
    ap.release();
    enc_ = std::move(e);
    return true;
}

void AudioEncoder::release() { region_.release(); }

bool AudioEncoder::encode_file(const std::string& path,
                               const std::function<bool(const std::vector<float>&, int)>& chunk,
                               std::vector<int>& chunk_rows, std::string& err) try {
    if (!enc_) { err = "started without audio encoder"; return false; }
    audio::AudioPcm pcm;
    if (!audio::decode_audio_file(path, enc_->hp().mel.sample_rate, pcm, err)) return false;
    std::vector<audio::MelSpectrogram> mels;
    if (!audio::compute_log_mel_chunks(pcm.samples.data(), pcm.samples.size(), mels, err, enc_->hp().mel))
        return false;
    if (mels.empty()) { err = "audio clip produced no mel frames"; return false; }
    if (region_.tokens() == 0 && !region_.open(*enc_, max_frames_, err)) return false;

    chunk_rows.clear();
    chunk_rows.reserve(mels.size());
    std::vector<float> rows;
    for (const audio::MelSpectrogram& m : mels) {
        core::progress_beat();
        int n_tok = 0;
        if (!enc_->encode_mel(m.data.data(), m.n_frames, rows, n_tok)) {
            err = "audio encoder failed: " + enc_->last_error();
            return false;
        }
        if (n_tok < 1 || rows.empty() || rows.size() % (size_t) n_tok != 0) {
            err = "audio encoder returned unexpected rows";
            return false;
        }
        if (!chunk(rows, n_tok)) {
            err = "failed writing encoded audio chunk";
            return false;
        }
        chunk_rows.push_back(n_tok);
    }
    return true;
} catch (const std::exception& e) {   // a clip's allocation fails as an error reply, not as the engine's end
    err = std::string("audio: ") + e.what();
    return false;
}

}  // namespace basalt::models::gemma4
