// tests/audio/mel_test.cpp - Unit tests and parity CLI for Basalt's Gemma 4 audio frontend (log-mel + WAV/FFmpeg decode).
//
//   audio_mel_test
//   audio_mel_test --dump-mel <audio_path> <out_f32_bin>
//   audio_mel_test --dump-chunks <audio_path> <out_prefix>
//   audio_mel_test --dump-pcm <audio_path> <out_f32_bin>
#include "basalt/audio/decode.hpp"
#include "basalt/audio/ffmpeg_audio.hpp"
#include "basalt/audio/mel.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace basalt::audio;

namespace {

int g_fail = 0;

void expect(bool ok, const std::string& msg) {
    std::printf("%-64s %s\n", msg.c_str(), ok ? "ok" : "FAIL");
    g_fail += !ok;
}

void push_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back((uint8_t) (v & 0xFF));
    b.push_back((uint8_t) ((v >> 8) & 0xFF));
}

void push_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) ((v >> (8 * i)) & 0xFF));
}

void push_str(std::vector<uint8_t>& b, const char* s) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) s[i]);
}

std::vector<uint8_t> make_wav(uint16_t fmt, uint16_t channels, uint32_t rate, uint16_t bits,
                              const std::vector<uint8_t>& pcm, bool with_junk = false) {
    std::vector<uint8_t> body;
    push_str(body, "WAVE");
    if (with_junk) {
        push_str(body, "JUNK");
        push_u32(body, 5);   // odd length to exercise RIFF pad byte
        for (int i = 0; i < 5; ++i) body.push_back(0xAA);
        body.push_back(0);
    }
    push_str(body, "fmt ");
    push_u32(body, 16);
    push_u16(body, fmt);
    push_u16(body, channels);
    push_u32(body, rate);
    const uint16_t align = (uint16_t) (channels * (bits / 8));
    push_u32(body, rate * align);
    push_u16(body, align);
    push_u16(body, bits);
    push_str(body, "data");
    push_u32(body, (uint32_t) pcm.size());
    body.insert(body.end(), pcm.begin(), pcm.end());
    if (pcm.size() & 1u) body.push_back(0);

    std::vector<uint8_t> out;
    push_str(out, "RIFF");
    push_u32(out, (uint32_t) body.size());
    out.insert(out.end(), body.begin(), body.end());
    return out;
}

void test_frame_and_token_counts() {
    struct Case { int64_t samples; int frames; int tokens; };
    const Case cases[] = {
        {0, 0, 0},
        {160, 0, 0},
        {161, 1, 1},
        {320, 1, 1},
        {321, 2, 1},
        {16000, 99, 25},
        {48000, 299, 75},
        {480000, 2999, 750},
        {512000, 3199, 750},
    };
    for (const Case& c : cases) {
        const int f = compute_mel_frame_count(c.samples);
        const int t = compute_audio_num_tokens(c.samples);
        expect(f == c.frames && t == c.tokens,
               "samples=" + std::to_string(c.samples) + " -> frames=" + std::to_string(f) +
                   " tokens=" + std::to_string(t));
    }
}

void test_silence_and_chunking() {
    std::string err;
    std::vector<float> silence(16000, 0.0f);
    MelSpectrogram mel;
    expect(compute_log_mel(silence.data(), silence.size(), mel, err), "1s silence log-mel");
    expect(mel.n_frames == 99 && mel.n_mel == 128 && mel.n_tokens == 25, "1s silence shape and tokens");
    const float want = std::log(1e-3f);
    float max_err = 0.0f;
    for (float v : mel.data) max_err = std::max(max_err, std::abs(v - want));
    expect(max_err < 1e-6f, "silence equals log(mel_floor) across all bins");

    // 32 s clip -> 2 chunks: 30 s (750 tokens) + 2 s (50 tokens)
    std::vector<float> long_clip(512000, 0.0f);
    for (size_t i = 0; i < long_clip.size(); ++i) {
        long_clip[i] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * (float) i / 16000.0f);
    }
    std::vector<MelSpectrogram> chunks;
    expect(compute_log_mel_chunks(long_clip.data(), long_clip.size(), chunks, err), "32s chunking succeeds");
    expect(chunks.size() == 2 && chunks[0].n_frames == 2999 && chunks[0].n_tokens == 750 &&
               chunks[1].n_frames == 199 && chunks[1].n_tokens == 50,
           "32s splits into [2999 frames / 750 tok, 199 frames / 50 tok]");
}

void test_wav_decoding_and_resampling() {
    std::string err;
    // 1. 8-bit unsigned PCM mono
    {
        std::vector<uint8_t> pcm = {128, 192, 64, 128};
        auto wav = make_wav(1, 1, 16000, 8, pcm, true);
        AudioPcm out;
        expect(decode_wav_memory(wav.data(), wav.size(), 16000, out, err) && out.samples.size() == 4 &&
                   std::abs(out.samples[0]) < 1e-6f && std::abs(out.samples[1] - 0.5f) < 1e-6f &&
                   std::abs(out.samples[2] + 0.5f) < 1e-6f,
               "WAV 8-bit PCM + JUNK chunk");
    }
    // 2. 16-bit signed stereo -> mono mixdown
    {
        std::vector<uint8_t> pcm;
        push_u16(pcm, (uint16_t) 16384);
        push_u16(pcm, (uint16_t) -16384);
        push_u16(pcm, (uint16_t) 16384);
        push_u16(pcm, (uint16_t) 16384);
        auto wav = make_wav(1, 2, 16000, 16, pcm);
        AudioPcm out;
        expect(decode_wav_memory(wav.data(), wav.size(), 16000, out, err) && out.samples.size() == 2 &&
                   std::abs(out.samples[0]) < 1e-5f && std::abs(out.samples[1] - 0.5f) < 1e-5f,
               "WAV 16-bit stereo mixdown to mono");
    }
    // 3. 24-bit signed PCM mono
    {
        std::vector<uint8_t> pcm = {0x00, 0x00, 0x40, 0x00, 0x00, 0xC0};   // +0.5, -0.5
        auto wav = make_wav(1, 1, 16000, 24, pcm);
        AudioPcm out;
        expect(decode_wav_memory(wav.data(), wav.size(), 16000, out, err) && out.samples.size() == 2 &&
                   std::abs(out.samples[0] - 0.5f) < 1e-6f && std::abs(out.samples[1] + 0.5f) < 1e-6f,
               "WAV 24-bit PCM mono");
    }
    // 4. 32-bit signed PCM & 32-bit IEEE float
    {
        std::vector<uint8_t> pcm;
        push_u32(pcm, 0x40000000u);   // +0.5
        auto wav = make_wav(1, 1, 16000, 32, pcm);
        AudioPcm out;
        expect(decode_wav_memory(wav.data(), wav.size(), 16000, out, err) && out.samples.size() == 1 &&
                   std::abs(out.samples[0] - 0.5f) < 1e-6f,
               "WAV 32-bit int PCM mono");
    }
    {
        float fvals[2] = {0.25f, -0.75f};
        std::vector<uint8_t> pcm(sizeof fvals);
        std::memcpy(pcm.data(), fvals, sizeof fvals);
        auto wav = make_wav(3, 1, 16000, 32, pcm);
        AudioPcm out;
        expect(decode_wav_memory(wav.data(), wav.size(), 16000, out, err) && out.samples.size() == 2 &&
                   std::abs(out.samples[0] - 0.25f) < 1e-6f && std::abs(out.samples[1] + 0.75f) < 1e-6f,
               "WAV 32-bit IEEE float mono");
    }
    // 5. Resample 48 kHz sine wave -> 16 kHz preserves 440 Hz tone
    {
        std::vector<float> s48(48000);
        for (size_t i = 0; i < s48.size(); ++i) {
            s48[i] = 0.5f * std::sin(2.0f * 3.1415926535897932f * 440.0f * (float) i / 48000.0f);
        }
        std::vector<uint8_t> pcm(s48.size() * sizeof(float));
        std::memcpy(pcm.data(), s48.data(), pcm.size());
        auto wav = make_wav(3, 1, 48000, 32, pcm);
        AudioPcm out;
        expect(decode_wav_memory(wav.data(), wav.size(), 16000, out, err) && out.sample_rate == 16000 &&
                   out.samples.size() == 16000,
               "WAV 48 kHz -> 16 kHz resample length");
        float max_diff = 0.0f;
        // Skip 32-sample filter edge at start/end
        for (size_t i = 32; i + 32 < out.samples.size(); ++i) {
            const float ref = 0.5f * std::sin(2.0f * 3.1415926535897932f * 440.0f * (float) i / 16000.0f);
            max_diff = std::max(max_diff, std::abs(out.samples[i] - ref));
        }
        expect(max_diff < 1e-3f, "48 kHz -> 16 kHz resampled 440 Hz sine max_err=" + std::to_string(max_diff));
    }
    // 6. Reject corrupt / non-WAV
    {
        const uint8_t junk[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        AudioPcm out;
        expect(!decode_wav_memory(junk, sizeof junk, 16000, out, err), "rejects non-WAV bytes");
    }
}

void test_wav_limits() {
    std::string err;
    AudioPcm out;
    const auto slow = make_wav(1, 1, 1, 8, std::vector<uint8_t>(601, 128));   // 601 s at 1 Hz
    expect(!decode_wav_memory(slow.data(), slow.size(), 16000, out, err), "refuses a clip longer than 600 s");
    const auto fast = make_wav(1, 1, 1000000, 8, std::vector<uint8_t>(64, 128));
    expect(!decode_wav_memory(fast.data(), fast.size(), 16000, out, err), "refuses a sample rate above 768 kHz");
    const auto mulaw = make_wav(7, 1, 8000, 8, std::vector<uint8_t>(800, 0xFF));
    expect(!decode_wav_memory(mulaw.data(), mulaw.size(), 16000, out, err), "the WAV reader reads no mu-law");
    auto streamed = make_wav(1, 1, 16000, 8, {128, 192, 64, 128});
    std::memset(streamed.data() + streamed.size() - 8, 0xFF, 4);   // the data chunk's size, unknown to a streaming writer
    expect(decode_wav_memory(streamed.data(), streamed.size(), 16000, out, err) && out.samples.size() == 4,
           "reads what a data chunk of unknown size holds");
}

bool decode_bytes(const std::vector<uint8_t>& bytes, const std::string& name, AudioPcm& out, std::string& err) {
    const std::string path = (std::filesystem::temp_directory_path() / name).string();
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const bool wrote = f != nullptr && std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    if (f != nullptr) std::fclose(f);
    const bool ok = wrote && decode_audio_file(path, 16000, out, err);
    std::filesystem::remove(path);
    return ok;
}

// What the WAV reader leaves to FFmpeg: a compressed WAV, and the sample rate limit on its own path.
void test_ffmpeg_formats() {
    std::string err;
    if (ffmpeg_audio(err) == nullptr) return;
    AudioPcm out;
    expect(decode_bytes(make_wav(7, 1, 8000, 8, std::vector<uint8_t>(800, 0xFF)), "basalt_audio_mulaw.wav", out, err) &&
               out.sample_rate == 16000 && out.samples.size() > 1500,
           "mu-law WAV read through FFmpeg");
    // a Sun .au header: magic, data offset, data size, format 2 (8-bit PCM), rate, channels
    std::vector<uint8_t> au;
    for (const uint32_t v : {0x2e736e64u, 24u, 64u, 2u, 50000000u, 1u})
        for (int shift = 24; shift >= 0; shift -= 8) au.push_back((uint8_t) (v >> shift));
    au.resize(au.size() + 64, 0);
    expect(!decode_bytes(au, "basalt_audio_fast.au", out, err) && err.find("sample rate") != std::string::npos,
           "FFmpeg refuses a sample rate above 768 kHz");
}

// FFmpeg reads WAV too, so its length limit is checked against the WAV reader's on the same clips.
void test_ffmpeg_limit() {
    std::string err;
    if (ffmpeg_audio(err) == nullptr) return;
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_audio_limit.wav").string();
    for (const uint32_t rate : {8000u, 16000u, 44100u})
        for (const uint32_t extra : {0u, rate / 100}) {
            const auto wav = make_wav(1, 1, rate, 8, std::vector<uint8_t>((size_t) 600 * rate + extra, 128));
            std::FILE* f = std::fopen(path.c_str(), "wb");
            const bool wrote = f != nullptr && std::fwrite(wav.data(), 1, wav.size(), f) == wav.size();
            if (f != nullptr) std::fclose(f);
            std::vector<float> got;
            int got_rate = 0;
            const bool ok = decode_audio_ffmpeg(path, 16000, got, got_rate, err);
            expect(wrote && ok == (extra == 0) && (!ok || got.size() == 9600000),
                   "FFmpeg " + std::to_string(rate) + " Hz, " + (extra ? "600.01 s refused" : "600 s read whole"));
        }
    std::filesystem::remove(path);
}

bool write_raw_f32(const std::string& path, const float* data, size_t count) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(data, sizeof(float), count, f) == count;
    std::fclose(f);
    return ok;
}

int run_cli(int argc, char** argv) {
    const std::string mode = argv[1];
    if (mode == "--ffmpeg-status") {
        std::printf("%s\n", audio_ffmpeg_line().c_str());
        return 0;
    }
    if (argc < 4) {
        std::printf("usage: audio_mel_test [--dump-mel|--dump-chunks|--dump-pcm] <in_audio> <out_path>\n");
        return 2;
    }
    const std::string in_path = argv[2];
    const std::string out_path = argv[3];
    AudioPcm pcm;
    std::string err;
    if (!decode_audio_file(in_path, 16000, pcm, err)) {
        std::printf("ERR decode: %s\n", err.c_str());
        return 1;
    }
    if (mode == "--dump-pcm") {
        if (!write_raw_f32(out_path, pcm.samples.data(), pcm.samples.size())) {
            std::printf("ERR write %s\n", out_path.c_str());
            return 1;
        }
        std::printf("PCM sample_rate=%d samples=%zu\n", pcm.sample_rate, pcm.samples.size());
        return 0;
    }
    if (mode == "--dump-mel") {
        MelSpectrogram mel;
        const size_t cap = std::min<size_t>(pcm.samples.size(), 480000);
        if (!compute_log_mel(pcm.samples.data(), cap, mel, err)) {
            std::printf("ERR mel: %s\n", err.c_str());
            return 1;
        }
        if (!write_raw_f32(out_path, mel.data.data(), mel.data.size())) {
            std::printf("ERR write %s\n", out_path.c_str());
            return 1;
        }
        std::printf("MEL samples=%zu frames=%d n_mel=%d tokens=%d\n",
                    pcm.samples.size(), mel.n_frames, mel.n_mel, mel.n_tokens);
        return 0;
    }
    if (mode == "--dump-chunks") {
        std::vector<MelSpectrogram> chunks;
        if (!compute_log_mel_chunks(pcm.samples.data(), pcm.samples.size(), chunks, err)) {
            std::printf("ERR chunks: %s\n", err.c_str());
            return 1;
        }
        std::printf("CHUNKS count=%zu samples=%zu\n", chunks.size(), pcm.samples.size());
        for (size_t i = 0; i < chunks.size(); ++i) {
            const std::string p = out_path + "." + std::to_string(i) + ".bin";
            if (!write_raw_f32(p, chunks[i].data.data(), chunks[i].data.size())) {
                std::printf("ERR write %s\n", p.c_str());
                return 1;
            }
            std::printf("CHUNK %zu frames=%d n_mel=%d tokens=%d\n",
                        i, chunks[i].n_frames, chunks[i].n_mel, chunks[i].n_tokens);
        }
        return 0;
    }
    std::printf("ERR unknown mode %s\n", mode.c_str());
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) return run_cli(argc, argv);
    test_frame_and_token_counts();
    test_silence_and_chunking();
    test_wav_decoding_and_resampling();
    test_wav_limits();
    test_ffmpeg_limit();
    test_ffmpeg_formats();
    std::printf("%s\n", audio_ffmpeg_line().c_str());
    std::printf("%s\n", g_fail ? "FAILED" : "all ok");
    return g_fail ? 1 : 0;
}
