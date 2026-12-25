// src/audio/decode.cpp - see basalt/audio/decode.hpp.
#include "basalt/audio/decode.hpp"

#include "basalt/audio/ffmpeg_audio.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace basalt::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kSincHalfTaps = 16;
constexpr size_t kMaxWavFileBytes = 512ULL * 1024ULL * 1024ULL;   // 512 MiB guard

uint16_t read_u16(const uint8_t* p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

uint32_t read_u32(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

struct WavFmt {
    uint16_t format = 0;   // 1 = PCM int, 3 = IEEE float
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t block_align = 0;
    uint16_t bits_per_sample = 0;
};

// `compressed`: the samples are in a codec's format (mu-law, ADPCM), which FFmpeg reads.
bool parse_wav_fmt(const uint8_t* p, size_t len, WavFmt& fmt, bool& compressed, std::string& err) {
    if (len < 16) { err = "WAV fmt chunk is truncated"; return false; }
    fmt.format = read_u16(p + 0);
    fmt.channels = read_u16(p + 2);
    fmt.sample_rate = read_u32(p + 4);
    fmt.block_align = read_u16(p + 12);
    fmt.bits_per_sample = read_u16(p + 14);
    if (fmt.format == 0xFFFE) {   // WAVE_FORMAT_EXTENSIBLE
        if (len < 40) { err = "WAVE_FORMAT_EXTENSIBLE fmt chunk is truncated"; return false; }
        fmt.format = read_u16(p + 24);   // first 2 bytes of SubFormat GUID (1=PCM, 3=IEEE float)
    }
    compressed = fmt.format != 1 && fmt.format != 3;
    if (compressed) {
        err = "unsupported WAV format tag " + std::to_string(fmt.format) + " (expected PCM or IEEE float)";
        return false;
    }
    if (fmt.channels == 0 || fmt.sample_rate == 0 || fmt.sample_rate > (uint32_t) kMaxAudioRate) {
        err = "WAV has zero channels or a sample rate outside 1 to " + std::to_string(kMaxAudioRate);
        return false;
    }
    const bool ok_bits = (fmt.format == 1 && (fmt.bits_per_sample == 8 || fmt.bits_per_sample == 16 ||
                                              fmt.bits_per_sample == 24 || fmt.bits_per_sample == 32)) ||
                         (fmt.format == 3 && (fmt.bits_per_sample == 32 || fmt.bits_per_sample == 64));
    if (!ok_bits) {
        err = "unsupported WAV bit depth " + std::to_string(fmt.bits_per_sample);
        return false;
    }
    const uint32_t min_align = (uint32_t) fmt.channels * (fmt.bits_per_sample / 8);
    if (fmt.block_align < min_align) {
        err = "WAV block_align is smaller than channels * sample_bytes";
        return false;
    }
    return true;
}

double sinc_weight(double d, double half_width, double cutoff) {
    if (std::abs(d) > half_width) return 0.0;
    const double win = 0.5 * (1.0 + std::cos(kPi * d / half_width));
    const double x = kPi * cutoff * d;
    return cutoff * (std::abs(x) < 1e-12 ? 1.0 : std::sin(x) / x) * win;
}

double decode_sample(const uint8_t* p, uint16_t format, uint16_t bits) {
    if (format == 1) {
        if (bits == 8) return ((int) p[0] - 128) / 128.0;
        if (bits == 16) {
            const int16_t v = (int16_t) read_u16(p);
            return (double) v / 32768.0;
        }
        if (bits == 24) {
            int32_t v = (int32_t) p[0] | ((int32_t) p[1] << 8) | ((int32_t) p[2] << 16);
            if (v & 0x800000) v |= ~0xFFFFFF;
            return (double) v / 8388608.0;
        }
        const int32_t v = (int32_t) read_u32(p);
        return (double) v / 2147483648.0;
    }
    if (bits == 32) {
        float v = 0.0f;
        std::memcpy(&v, p, sizeof v);
        return (double) v;
    }
    double v = 0.0;
    std::memcpy(&v, p, sizeof v);
    return v;
}

}  // namespace

bool is_wav_header(const uint8_t* data, size_t size) {
    return data != nullptr && size >= 12 &&
           std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WAVE", 4) == 0;
}

bool resample_pcm(const float* in, size_t in_len, int in_rate, int out_rate,
                  std::vector<float>& out, std::string& err) {
    if (in_rate <= 0 || out_rate <= 0) {
        err = "sample rates must be positive";
        return false;
    }
    if (in_len == 0) {
        out.clear();
        return true;
    }
    if (in == nullptr) {
        err = "null input sample buffer";
        return false;
    }
    if (in_rate == out_rate) {
        out.assign(in, in + in_len);
        return true;
    }

    const double ratio = (double) out_rate / (double) in_rate;
    const size_t out_len = (size_t) std::llround((double) in_len * ratio);
    if (out_len == 0) {
        out.clear();
        return true;
    }
    out.resize(out_len);

    // Anti-aliased Hann-windowed sinc interpolation. An output sample sits at one of `phases` offsets between input samples, so
    // each offset's weights are computed once.
    const double cutoff = std::min(1.0, ratio);
    const double half_width = (double) kSincHalfTaps / cutoff;
    const int radius = (int) std::ceil(half_width);
    const int64_t common = std::gcd(in_rate, out_rate);
    const int64_t phases = out_rate / common, phase_step = in_rate / common;
    const int64_t taps = 2 * (int64_t) radius + 2;
    const int64_t used_phases = std::min<int64_t>(phases, (int64_t) out_len);
    std::vector<double> weights((size_t) (used_phases * taps));
    for (int64_t i = 0; i < used_phases; ++i)
        for (int64_t tap = 0; tap < taps; ++tap)
            weights[(size_t) (i * taps + tap)] =
                sinc_weight((double) (i * phase_step % phases) / (double) phases - (double) (tap - radius), half_width,
                            cutoff);

    for (size_t i = 0; i < out_len; ++i) {
        const int64_t first_input = (int64_t) i * phase_step / phases - radius;
        const double* tap_weights = weights.data() + (int64_t) i % phases * taps;
        const int64_t tap_end = std::min(taps, (int64_t) in_len - first_input);
        double acc = 0.0;
        double wsum = 0.0;
        for (int64_t tap = std::max<int64_t>(0, -first_input); tap < tap_end; ++tap) {
            acc += (double) in[first_input + tap] * tap_weights[tap];
            wsum += tap_weights[tap];
        }
        out[i] = wsum > 1e-12 ? (float) (acc / wsum) : 0.0f;
    }
    return true;
}

static bool decode_wav(const uint8_t* data, size_t size, int target_sample_rate, AudioPcm& out, bool& compressed,
                       std::string& err) {
    if (!is_wav_header(data, size)) {
        err = "not a RIFF/WAVE audio file";
        return false;
    }
    bool have_fmt = false;
    WavFmt fmt{};
    const uint8_t* pcm_ptr = nullptr;
    size_t pcm_bytes = 0;

    size_t pos = 12;
    while (pos + 8 <= size) {
        const uint8_t* id = data + pos;
        uint32_t ck_size = read_u32(data + pos + 4);
        pos += 8;
        if (ck_size > size - pos) {
            if (std::memcmp(id, "data", 4) != 0) {
                err = "WAV chunk extends past end of buffer";
                return false;
            }
            ck_size = (uint32_t) (size - pos);   // a streamed or cut file: the samples it has
        }
        if (std::memcmp(id, "fmt ", 4) == 0) {
            if (!parse_wav_fmt(data + pos, ck_size, fmt, compressed, err)) return false;
            have_fmt = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            pcm_ptr = data + pos;
            pcm_bytes = ck_size;
        }
        pos += ck_size + (ck_size & 1u);
    }
    if (!have_fmt || pcm_ptr == nullptr) {
        err = "WAV is missing a fmt or data chunk";
        return false;
    }
    const size_t n_frames = pcm_bytes / fmt.block_align;
    if (n_frames == 0) {
        err = "WAV data chunk has zero samples";
        return false;
    }
    if (n_frames > (uint64_t) kMaxAudioSeconds * fmt.sample_rate) {
        err = "audio is longer than " + std::to_string(kMaxAudioSeconds) + " s";
        return false;
    }
    const size_t sample_bytes = fmt.bits_per_sample / 8;
    const double inv_ch = 1.0 / (double) fmt.channels;
    std::vector<float> mono(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        const uint8_t* frame = pcm_ptr + i * fmt.block_align;
        double sum = 0.0;
        for (uint16_t c = 0; c < fmt.channels; ++c) {
            sum += decode_sample(frame + c * sample_bytes, fmt.format, fmt.bits_per_sample);
        }
        mono[i] = (float) (sum * inv_ch);
    }

    if (target_sample_rate > 0 && (int) fmt.sample_rate != target_sample_rate) {
        if (!resample_pcm(mono.data(), mono.size(), (int) fmt.sample_rate, target_sample_rate, out.samples, err)) {
            return false;
        }
        out.sample_rate = target_sample_rate;
    } else {
        out.samples = std::move(mono);
        out.sample_rate = (int) fmt.sample_rate;
    }
    return true;
}

bool decode_wav_memory(const uint8_t* data, size_t size, int target_sample_rate,
                       AudioPcm& out, std::string& err) {
    bool compressed = false;
    return decode_wav(data, size, target_sample_rate, out, compressed, err);
}

bool decode_audio_file(const std::string& path, int target_sample_rate,
                       AudioPcm& out, std::string& err) {
    std::FILE* f = platform::open_file_utf8(path, "rb");
    if (f == nullptr) {
        err = "cannot open the audio file";
        return false;
    }
    uint8_t hdr[12] = {};
    const size_t got = std::fread(hdr, 1, sizeof hdr, f);
    if (is_wav_header(hdr, got)) {
        std::vector<uint8_t> buf(hdr, hdr + got);
        uint8_t chunk[65536];
        for (;;) {
            const size_t n = std::fread(chunk, 1, sizeof chunk, f);
            if (n == 0) break;
            if (buf.size() + n > kMaxWavFileBytes) {
                std::fclose(f);
                err = "WAV file exceeds maximum supported size";
                return false;
            }
            buf.insert(buf.end(), chunk, chunk + n);
        }
        std::fclose(f);
        bool compressed = false;
        if (decode_wav(buf.data(), buf.size(), target_sample_rate, out, compressed, err)) return true;
        if (!compressed) return false;
    } else {
        std::fclose(f);
    }
    return decode_audio_ffmpeg(path, target_sample_rate, out.samples, out.sample_rate, err);
}

}  // namespace basalt::audio
