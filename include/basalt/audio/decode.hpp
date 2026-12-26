// basalt/audio/decode.hpp - audio decoding (direct WAV PCM + FFmpeg fallback) and resampling to mono float32.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::audio {

/// A clip's longest duration (the video decoder's limit): a small file may claim hours at a low sample rate.
inline constexpr int kMaxAudioSeconds = 600;
/// A clip's highest sample rate: a resampler's filter grows with it, and a small file may claim any.
inline constexpr int kMaxAudioRate = 768000;

struct AudioPcm {
    int sample_rate = 0;
    std::vector<float> samples;   ///< mono float32 samples nominally in [-1, 1]
};

/// True when `data` begins with a RIFF/WAVE header.
bool is_wav_header(const uint8_t* data, size_t size);

/// Anti-aliased Hann-windowed sinc resampler from `in_rate` to `out_rate`.
bool resample_pcm(const float* in, size_t in_len, int in_rate, int out_rate,
                  std::vector<float>& out, std::string& err);

/// Decodes a WAV buffer (8/16/24/32-bit PCM, 32/64-bit IEEE float, WAVE_FORMAT_EXTENSIBLE),
/// mixes multi-channel audio down to mono, and resamples to `target_sample_rate` (when > 0 and different).
bool decode_wav_memory(const uint8_t* data, size_t size, int target_sample_rate,
                       AudioPcm& out, std::string& err);

/// Decodes a local audio file to mono float32 PCM at `target_sample_rate` (default 16000 Hz):
/// PCM and float WAV files decode directly with no external dependency; MP3/FLAC/OGG/M4A and compressed WAV use dynamic FFmpeg.
bool decode_audio_file(const std::string& path, int target_sample_rate,
                       AudioPcm& out, std::string& err);

}  // namespace basalt::audio
