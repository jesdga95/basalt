// basalt/audio/mel.hpp - Gemma 4 log-mel spectrogram frontend and audio token length arithmetic.
//
// Matches HuggingFace Gemma4AudioFeatureExtractor and Gemma4Processor._compute_audio_num_tokens:
// 16 kHz mono float32 PCM, 128 HTK mel bins [0, 8000 Hz], 320-sample periodic Hann window,
// 160-sample hop, 512-point RFFT magnitude, semicausal left padding (160 zeros), log(mel + 1e-3),
// and 30-second chunking (max 750 post-SSCP tokens per chunk).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::audio {

struct MelConfig {
    int sample_rate = 16000;
    int n_mel_bins = 128;
    int frame_length = 320;
    int hop_length = 160;
    int fft_length = 512;
    float min_frequency = 0.0f;
    float max_frequency = 8000.0f;
    float mel_floor = 1e-3f;
    int max_seq_length = 750;
    int max_chunk_samples = 480000;   // 30 s at 16 kHz
    int sscp_layers = 2;              // two stride-2 Conv2d layers (kernel=3, pad=1)
};

struct MelSpectrogram {
    int n_frames = 0;                 ///< valid mel frames T
    int n_mel = 0;                    ///< mel frequency bins (128)
    int n_tokens = 0;                 ///< post-SSCP soft tokens, capped at max_seq_length
    std::vector<float> data;          ///< row-major [n_frames][n_mel]
};

/// Exact valid mel frame count for `n_samples` PCM samples (semicausal left pad + unfold(frame_length + 1, hop)).
int compute_mel_frame_count(int64_t n_samples, const MelConfig& cfg = {});

/// Exact Gemma 4 audio soft token count for `n_samples` PCM samples, matching Gemma4Processor._compute_audio_num_tokens.
int compute_audio_num_tokens(int64_t n_samples, const MelConfig& cfg = {});

/// Reusable log-mel extractor holding the precomputed Hann window, HTK mel filterbank and FFT twiddle tables.
class MelExtractor {
public:
    bool init(const MelConfig& cfg, std::string& err);

    /// Extracts log-mel features for a single segment (up to cfg.max_chunk_samples; longer inputs are NOT split here).
    bool extract(const float* samples, size_t n_samples, MelSpectrogram& out, std::string& err) const;

    /// Splits audio into chunks of at most cfg.max_chunk_samples (30 s / 750 tokens) and extracts log-mel for each.
    bool extract_chunks(const float* samples, size_t n_samples, std::vector<MelSpectrogram>& chunks,
                        std::string& err) const;

    const MelConfig& config() const { return cfg_; }
    bool ready() const { return !window_.empty(); }

private:
    MelConfig cfg_;
    std::vector<float> window_;       ///< [frame_length] periodic Hann window
    std::vector<double> filters_;     ///< [n_freq_bins * n_mel_bins] row-major [bin][mel]
    std::vector<std::pair<int, int>> spans_;   ///< [n_mel_bins] the bins [first, last) a filter weighs: the rest are zero
    std::vector<double> cos_tbl_;     ///< [fft_length / 2] radix-2 twiddle cos
    std::vector<double> sin_tbl_;     ///< [fft_length / 2] radix-2 twiddle sin
    std::vector<int> bitrev_;         ///< [fft_length] bit-reversal permutation

    void fft_forward(double* re, double* im) const;
};

/// One-shot convenience helpers using `cfg`.
bool compute_log_mel(const float* samples, size_t n_samples, MelSpectrogram& out, std::string& err,
                     const MelConfig& cfg = {});
bool compute_log_mel_chunks(const float* samples, size_t n_samples, std::vector<MelSpectrogram>& chunks,
                            std::string& err, const MelConfig& cfg = {});

}  // namespace basalt::audio
