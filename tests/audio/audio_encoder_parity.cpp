// tests/audio/audio_encoder_parity.cpp - Gemma 4 CUDA audio encoder parity driver on real .basalt pack.
//
//   audio_encoder_parity <model.basalt> [--dump DIR] [--layers] [--reps N] <wav>...
#include "basalt/audio/amproj.hpp"
#include "basalt/audio/decode.hpp"
#include "basalt/audio/encoder_cuda.hpp"
#include "basalt/audio/mel.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/platform/clock.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using namespace basalt;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::string stem(const std::string& path) {
    const size_t slash = path.find_last_of("/\\");
    std::string s = slash == std::string::npos ? path : path.substr(slash + 1);
    const size_t dot = s.find_last_of('.');
    return dot == std::string::npos ? s : s.substr(0, dot);
}

bool write_bytes(const std::string& path, const void* p, size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    const bool ok = f && std::fwrite(p, 1, n, f) == n;
    if (f) std::fclose(f);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model, dump;
    int reps = 3, fail = 0;
    bool dump_layers = false;
    std::vector<std::string> files;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::max(1, std::atoi(argv[++i]));
        else if (a == "--layers") dump_layers = true;
        else if (model.empty()) model = a;
        else files.push_back(a);
    }
    if (model.empty() || files.empty()) {
        std::fprintf(stderr, "usage: audio_encoder_parity <model.basalt> [--dump DIR] [--layers] [--reps N] <audio>...\n");
        return 2;
    }

    std::string err;
    core::ModelFile mf;
    if (!mf.open(model, err) || mf.range("audio/mmproj").empty()) {
        std::printf("no audio/mmproj in %s (%s)\n", model.c_str(), err.c_str());
        return 2;
    }
    audio::AudioProjector ap;
    if (!ap.open(mf.range("audio/mmproj"), err)) {
        std::printf("amproj open: %s\n", err.c_str());
        return 2;
    }
    const int max_frames = 2999;  // 30s at 16kHz
    audio::CudaAudioEncoder enc;
    if (!enc.init(ap, max_frames, err)) {
        std::printf("audio cuda init: %s\n", err.c_str());
        return 2;
    }
    std::printf("audio encoder: %d layers, %d wide, %d heads, device arena %.1f MiB (weights %.1f MiB) for %d frames\n",
                ap.hp().layers, ap.hp().embd, ap.hp().heads, enc.arena_bytes(max_frames) / 1048576.0,
                enc.weights_bytes() / 1048576.0, max_frames);

    for (const std::string& path : files) {
        audio::AudioPcm pcm;
        const auto t0 = Clock::now();
        if (!audio::decode_audio_file(path, ap.hp().mel.sample_rate, pcm, err)) {
            std::printf("%s: decode failed (%s)\n", path.c_str(), err.c_str());
            ++fail;
            continue;
        }
        // Truncate to 30s single chunk for parity against HF single-segment dump
        const size_t max_samples = (size_t) ap.hp().mel.sample_rate * 30u;
        const size_t n_samp = std::min(pcm.samples.size(), max_samples);
        audio::MelSpectrogram mel;
        if (!audio::compute_log_mel(pcm.samples.data(), n_samp, mel, err, ap.hp().mel)) {
            std::printf("%s: mel failed (%s)\n", path.c_str(), err.c_str());
            ++fail;
            continue;
        }
        const double t_mel = ms_since(t0);

        std::vector<float> out;
        int n_tokens = 0;
        std::vector<std::pair<std::string, std::vector<float>>> taps;
        auto tap_fn = [&](const std::string& name, const float* p, size_t c) {
            if (dump_layers && (name == "subsample" || name.rfind("layer_out.", 0) == 0))
                taps.emplace_back(name, std::vector<float>(p, p + c));
        };
        if (!enc.encode_mel(mel.data.data(), mel.n_frames, out, n_tokens, tap_fn)) {
            std::printf("%s: encode failed (%s)\n", path.c_str(), enc.last_error().c_str());
            ++fail;
            continue;
        }
        const auto t1 = Clock::now();
        for (int r = 0; r < reps; ++r) {
            if (!enc.encode_mel(mel.data.data(), mel.n_frames, out, n_tokens)) { ++fail; break; }
        }
        const double t_enc = ms_since(t1) / reps;
        std::printf("%s: samples=%zu frames=%d tokens=%d; mel %.2f ms, encode %.2f ms\n",
                    stem(path).c_str(), n_samp, mel.n_frames, n_tokens, t_mel, t_enc);
        if (!dump.empty()) {
            const std::string base = dump + "/" + stem(path);
            bool ok_w = write_bytes(base + ".out.f32", out.data(), out.size() * 4);
            for (const auto& [tn, tv] : taps) ok_w = ok_w && write_bytes(base + "." + tn + ".f32", tv.data(), tv.size() * 4);
            if (!ok_w) { std::printf("  cannot write dump\n"); ++fail; }
        }
    }
    std::printf("%s\n", fail ? "FAILED" : "all ok");
    return fail ? 1 : 0;
}
