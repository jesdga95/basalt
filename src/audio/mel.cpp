// src/audio/mel.cpp - see basalt/audio/mel.hpp.
#include "basalt/audio/mel.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;

double hz_to_mel_htk(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

double mel_to_hz_htk(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

bool is_power_of_two(int n) {
    return n > 0 && (n & (n - 1)) == 0;
}

bool validate_config(const MelConfig& cfg, std::string& err) {
    if (cfg.sample_rate <= 0 || cfg.n_mel_bins <= 0 || cfg.frame_length <= 0 || cfg.hop_length <= 0) {
        err = "invalid audio mel parameters (positive sample_rate, n_mel_bins, frame_length and hop_length required)";
        return false;
    }
    if (!is_power_of_two(cfg.fft_length) || cfg.fft_length < cfg.frame_length) {
        err = "fft_length must be a power of two >= frame_length";
        return false;
    }
    if (cfg.min_frequency < 0.0f || cfg.min_frequency >= cfg.max_frequency ||
        cfg.max_frequency > (float) cfg.sample_rate * 0.5f + 1e-3f) {
        err = "invalid mel frequency range";
        return false;
    }
    if (!(cfg.mel_floor > 0.0f) || !std::isfinite(cfg.mel_floor)) {
        err = "mel_floor must be positive and finite";
        return false;
    }
    if (cfg.max_seq_length <= 0 || cfg.max_chunk_samples <= 0 || cfg.sscp_layers < 0) {
        err = "invalid audio chunking or subsampling parameters";
        return false;
    }
    return true;
}

void build_hann_window(int frame_length, std::vector<float>& out) {
    // Periodic Hann window matching transformers.audio_utils.window_function(frame_length, "hann", periodic=True):
    // np.hanning(frame_length + 1)[:-1].astype(np.float32) -> 0.5 - 0.5 * cos(2*pi*n / frame_length)
    out.resize((size_t) frame_length);
    for (int n = 0; n < frame_length; ++n) {
        const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * (double) n / (double) frame_length);
        out[(size_t) n] = (float) w;
    }
}

void build_htk_mel_filterbank(const MelConfig& cfg, std::vector<double>& filters) {
    const int n_bins = cfg.fft_length / 2 + 1;
    const int n_mel = cfg.n_mel_bins;
    const double mel_min = hz_to_mel_htk((double) cfg.min_frequency);
    const double mel_max = hz_to_mel_htk((double) cfg.max_frequency);

    std::vector<double> filter_freqs((size_t) n_mel + 2);
    for (int i = 0; i < n_mel + 2; ++i) {
        const double mel = mel_min + (mel_max - mel_min) * (double) i / (double) (n_mel + 1);
        filter_freqs[(size_t) i] = mel_to_hz_htk(mel);
    }

    const double nyquist = (double) (cfg.sample_rate / 2);
    filters.assign((size_t) n_bins * (size_t) n_mel, 0.0);
    for (int k = 0; k < n_bins; ++k) {
        const double freq = nyquist * (double) k / (double) (n_bins - 1);
        double* row = filters.data() + (size_t) k * (size_t) n_mel;
        for (int m = 0; m < n_mel; ++m) {
            const double f_lo = filter_freqs[(size_t) m];
            const double f_mid = filter_freqs[(size_t) m + 1];
            const double f_hi = filter_freqs[(size_t) m + 2];
            const double down = (freq - f_lo) / (f_mid - f_lo);
            const double up = (f_hi - freq) / (f_hi - f_mid);
            row[m] = std::max(0.0, std::min(down, up));
        }
    }
}

void build_fft_tables(int n, std::vector<double>& cos_tbl, std::vector<double>& sin_tbl, std::vector<int>& bitrev) {
    const int half = n / 2;
    cos_tbl.resize((size_t) half);
    sin_tbl.resize((size_t) half);
    for (int k = 0; k < half; ++k) {
        const double angle = -2.0 * kPi * (double) k / (double) n;
        cos_tbl[(size_t) k] = std::cos(angle);
        sin_tbl[(size_t) k] = std::sin(angle);
    }
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    bitrev.resize((size_t) n);
    for (int i = 0; i < n; ++i) {
        int r = 0;
        for (int b = 0; b < bits; ++b) r = (r << 1) | ((i >> b) & 1);
        bitrev[(size_t) i] = r;
    }
}

}  // namespace

int compute_mel_frame_count(int64_t n_samples, const MelConfig& cfg) {
    if (n_samples <= 0 || cfg.frame_length <= 0 || cfg.hop_length <= 0) return 0;
    const int64_t pad_left = cfg.frame_length / 2;
    const int64_t unfold_size = (int64_t) cfg.frame_length + 1;
    const int64_t total = n_samples + pad_left;
    if (total < unfold_size) return 0;
    return (int) ((total - unfold_size) / cfg.hop_length + 1);
}

int compute_audio_num_tokens(int64_t n_samples, const MelConfig& cfg) {
    int t = compute_mel_frame_count(n_samples, cfg);
    if (t <= 0) return 0;
    // Two stride-2 Conv2d layers (kernel=3, padding=1): t = (t + 2*1 - 3) / 2 + 1
    for (int i = 0; i < cfg.sscp_layers; ++i) {
        t = (t - 1) / 2 + 1;
    }
    return std::min(t, cfg.max_seq_length);
}

bool MelExtractor::init(const MelConfig& cfg, std::string& err) {
    if (!validate_config(cfg, err)) return false;
    cfg_ = cfg;
    build_hann_window(cfg_.frame_length, window_);
    build_htk_mel_filterbank(cfg_, filters_);
    spans_.assign((size_t) cfg_.n_mel_bins, {0, 0});
    for (int m = 0; m < cfg_.n_mel_bins; ++m) {
        auto& [first, last] = spans_[(size_t) m];
        for (int k = 0; k <= cfg_.fft_length / 2; ++k) {
            if (filters_[(size_t) k * (size_t) cfg_.n_mel_bins + (size_t) m] == 0.0) continue;
            if (last == 0) first = k;
            last = k + 1;
        }
    }
    build_fft_tables(cfg_.fft_length, cos_tbl_, sin_tbl_, bitrev_);
    return true;
}

void MelExtractor::fft_forward(double* re, double* im) const {
    const int n = cfg_.fft_length;
    for (int i = 0; i < n; ++i) {
        const int j = bitrev_[(size_t) i];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const int half = len >> 1;
        const int step = n / len;
        for (int base = 0; base < n; base += len) {
            for (int k = 0; k < half; ++k) {
                const int tw = k * step;
                const double wr = cos_tbl_[(size_t) tw];
                const double wi = sin_tbl_[(size_t) tw];
                const int i0 = base + k;
                const int i1 = i0 + half;
                const double tr = wr * re[i1] - wi * im[i1];
                const double ti = wr * im[i1] + wi * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] += tr;
                im[i0] += ti;
            }
        }
    }
}

bool MelExtractor::extract(const float* samples, size_t n_samples, MelSpectrogram& out, std::string& err) const {
    if (!ready()) { err = "mel extractor is not initialized"; return false; }
    if (samples == nullptr && n_samples > 0) { err = "null audio sample buffer"; return false; }
    const int n_frames = compute_mel_frame_count((int64_t) n_samples, cfg_);
    if (n_frames <= 0) {
        err = "audio clip is too short to produce a mel frame";
        return false;
    }
    const int n_fft = cfg_.fft_length;
    const int n_bins = n_fft / 2 + 1;
    const int n_mel = cfg_.n_mel_bins;
    const int pad_left = cfg_.frame_length / 2;
    const double mel_floor = (double) cfg_.mel_floor;

    out.n_frames = n_frames;
    out.n_mel = n_mel;
    out.n_tokens = compute_audio_num_tokens((int64_t) n_samples, cfg_);
    out.data.assign((size_t) n_frames * (size_t) n_mel, 0.0f);

    std::vector<double> re((size_t) n_fft);
    std::vector<double> im((size_t) n_fft);
    std::vector<double> mag((size_t) n_bins);

    for (int f = 0; f < n_frames; ++f) {
        const int64_t start = (int64_t) f * cfg_.hop_length - pad_left;
        for (int j = 0; j < cfg_.frame_length; ++j) {
            const int64_t idx = start + j;
            const float x = (idx >= 0 && idx < (int64_t) n_samples) ? samples[(size_t) idx] : 0.0f;
            re[(size_t) j] = (double) (x * window_[(size_t) j]);
            im[(size_t) j] = 0.0;
        }
        for (int j = cfg_.frame_length; j < n_fft; ++j) {
            re[(size_t) j] = 0.0;
            im[(size_t) j] = 0.0;
        }
        fft_forward(re.data(), im.data());
        for (int k = 0; k < n_bins; ++k) {
            mag[(size_t) k] = std::hypot(re[(size_t) k], im[(size_t) k]);
        }
        float* dst = out.data.data() + (size_t) f * (size_t) n_mel;
        for (int m = 0; m < n_mel; ++m) {
            double acc = 0.0;
            for (int k = spans_[(size_t) m].first; k < spans_[(size_t) m].second; ++k) {
                acc += mag[(size_t) k] * filters_[(size_t) k * (size_t) n_mel + (size_t) m];
            }
            dst[m] = (float) std::log(acc + mel_floor);
        }
    }
    return true;
}

bool MelExtractor::extract_chunks(const float* samples, size_t n_samples, std::vector<MelSpectrogram>& chunks,
                                  std::string& err) const {
    if (!ready()) { err = "mel extractor is not initialized"; return false; }
    if (samples == nullptr && n_samples > 0) { err = "null audio sample buffer"; return false; }
    chunks.clear();
    const size_t step = (size_t) cfg_.max_chunk_samples;
    for (size_t off = 0; off < n_samples; off += step) {
        const size_t len = std::min(step, n_samples - off);
        if (compute_mel_frame_count((int64_t) len, cfg_) <= 0) {
            if (chunks.empty()) {
                err = "audio clip is too short to produce a mel frame";
                return false;
            }
            break;   // drop a tiny trailing sliver shorter than one mel frame
        }
        MelSpectrogram seg;
        if (!extract(samples + off, len, seg, err)) return false;
        chunks.push_back(std::move(seg));
    }
    if (chunks.empty()) {
        err = "audio clip is empty";
        return false;
    }
    return true;
}

bool compute_log_mel(const float* samples, size_t n_samples, MelSpectrogram& out, std::string& err,
                     const MelConfig& cfg) {
    MelExtractor ext;
    if (!ext.init(cfg, err)) return false;
    return ext.extract(samples, n_samples, out, err);
}

bool compute_log_mel_chunks(const float* samples, size_t n_samples, std::vector<MelSpectrogram>& chunks,
                            std::string& err, const MelConfig& cfg) {
    MelExtractor ext;
    if (!ext.init(cfg, err)) return false;
    return ext.extract_chunks(samples, n_samples, chunks, err);
}

}  // namespace basalt::audio
