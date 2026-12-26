// src/audio/ffmpeg_audio.cpp - see basalt/audio/ffmpeg_audio.hpp.
#include "basalt/audio/ffmpeg_audio.hpp"

#include "basalt/audio/decode.hpp"

#include "basalt/vision/ffmpeg_load.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

namespace basalt::audio {

using platform::DynLib;

namespace {

// Looks up what audio needs beyond the common set, then hands the binder back.
vision::FfmpegBinder bind_audio(const DynLib& u, const DynLib& f, const DynLib& c, const DynLib& r, FfmpegAudio& out) {
    vision::FfmpegBinder b;
    vision::bind_ffmpeg_common(b, u, f, c, out);
    b.get(u, "av_opt_get_int", out.av_opt_get_int);
    b.get(u, "av_opt_get_chlayout", out.av_opt_get_chlayout);
    b.get(u, "av_channel_layout_default", out.av_channel_layout_default);
    b.get(u, "av_channel_layout_uninit", out.av_channel_layout_uninit);
    b.get(r, "swresample_version", out.swresample_version);
    b.get(r, "swr_alloc_set_opts2", out.swr_alloc_set_opts2);
    b.get(r, "swr_init", out.swr_init);
    b.get(r, "swr_convert", out.swr_convert);
    b.get(r, "swr_get_delay", out.swr_get_delay);
    b.get(r, "swr_free", out.swr_free);
    return b;
}

struct AudioDecodeState {
    const FfmpegAudio& F;
    ff::AVFormatContext* fmt = nullptr;
    ff::AVCodecContext* cc = nullptr;
    ff::AVPacket* pkt = nullptr;
    ff::AVFrame* frm = nullptr;
    SwrContext* swr = nullptr;
    int stream_index = -1;
    int in_rate = 0;
    int out_rate = 0;
    int in_format = 0, in_channels = 0;   // the first frame's: what the resampler reads

    explicit AudioDecodeState(const FfmpegAudio& api) : F(api) {}
    ~AudioDecodeState() {
        if (swr) F.swr_free(&swr);
        if (frm) F.av_frame_free(&frm);
        if (pkt) F.av_packet_free(&pkt);
        if (cc) F.avcodec_free_context(&cc);
        if (fmt) F.avformat_close_input(&fmt);
    }

    bool open(const std::string& path, int target_rate, std::string& err) {
        int r = F.open_audio_input(&fmt, path);
        if (r < 0) { err = "FFmpeg cannot open the audio: " + F.error_text(r); return false; }
        r = F.avformat_find_stream_info(fmt, nullptr);
        if (r < 0) { err = "FFmpeg cannot inspect the audio: " + F.error_text(r); return false; }
        const ff::AVCodec* dec = nullptr;
        stream_index = F.av_find_best_stream(fmt, kMediaTypeAudio, -1, -1, &dec, 0);
        if (stream_index < 0 || dec == nullptr) {
            err = "no audio stream in the file";
            return false;
        }
        const unsigned nb = ff::field<unsigned>(fmt, ff::kFmtNbStreams);
        ff::AVStream* const* streams = ff::field<ff::AVStream* const*>(fmt, ff::kFmtStreams);
        if ((unsigned) stream_index >= nb || streams == nullptr || streams[stream_index] == nullptr) {
            err = "FFmpeg returned an invalid audio stream index";
            return false;
        }
        const ff::AVCodecParameters* par =
            ff::field<const ff::AVCodecParameters*>(streams[stream_index], F.abi.st_codecpar);
        cc = F.avcodec_alloc_context3(dec);
        if (cc == nullptr) { err = "FFmpeg cannot allocate audio decoder context"; return false; }
        r = F.avcodec_parameters_to_context(cc, par);
        if (r < 0) { err = "FFmpeg cannot configure audio decoder: " + F.error_text(r); return false; }
        r = F.avcodec_open2(cc, dec, nullptr);
        if (r < 0) { err = "FFmpeg cannot open audio decoder: " + F.error_text(r); return false; }

        int64_t ar = 0;
        if (F.av_opt_get_int(cc, "ar", 0, &ar) < 0) {
            err = "FFmpeg audio stream has an unknown sample rate";
            return false;
        }
        if (!rate_ok(ar, err)) return false;
        in_rate = (int) ar;
        out_rate = target_rate > 0 ? target_rate : in_rate;
        pkt = F.av_packet_alloc();
        frm = F.av_frame_alloc();
        if (pkt == nullptr || frm == nullptr) {
            err = "FFmpeg cannot allocate audio packet or frame";
            return false;
        }
        return true;
    }

    static bool rate_ok(int64_t rate, std::string& err) {
        if (rate > 0 && rate <= kMaxAudioRate) return true;
        err = "the audio's sample rate is outside 1 to " + std::to_string(kMaxAudioRate);
        return false;
    }

    bool init_resampler(int in_sample_fmt, std::string& err) {
        AVChannelLayoutBuf in_layout{};
        AVChannelLayoutBuf out_layout{};
        const int lr = F.av_opt_get_chlayout(cc, "ch_layout", 0, in_layout.data);
        if (lr < 0) {
            err = "FFmpeg cannot read input audio channel layout: " + F.error_text(lr);
            return false;
        }
        F.av_channel_layout_default(out_layout.data, 1);
        const int r = F.swr_alloc_set_opts2(&swr, out_layout.data, kSampleFmtFlt, out_rate,
                                            in_layout.data, in_sample_fmt, in_rate, 0, nullptr);
        F.av_channel_layout_uninit(in_layout.data);
        F.av_channel_layout_uninit(out_layout.data);
        if (r < 0 || swr == nullptr) {
            err = "FFmpeg cannot configure resampler: " + F.error_text(r);
            return false;
        }
        const int ir = F.swr_init(swr);
        if (ir < 0) {
            err = "FFmpeg cannot initialize resampler: " + F.error_text(ir);
            return false;
        }
        return true;
    }

    bool append_converted(const uint8_t** in_data, int in_samples, std::vector<float>& out, std::string& err) {
        const int64_t delay = F.swr_get_delay(swr, in_rate);
        const int64_t est = ((int64_t) in_samples + delay) * (int64_t) out_rate / (int64_t) in_rate + 64;
        const size_t prev = out.size();
        const int64_t limit = (int64_t) kMaxAudioSeconds * out_rate;
        const int out_cap = (int) std::min({est, (int64_t) 1 << 22, limit - (int64_t) prev + 1});   // one past the limit tells
        out.resize(prev + (size_t) out_cap);
        uint8_t* dst = reinterpret_cast<uint8_t*>(out.data() + prev);
        const int got = F.swr_convert(swr, &dst, out_cap, in_data, in_samples);
        if (got < 0) {
            out.resize(prev);
            err = "FFmpeg audio resampling failed: " + F.error_text(got);
            return false;
        }
        out.resize(prev + (size_t) got);
        if ((int64_t) out.size() > limit) {
            err = "audio is longer than " + std::to_string(kMaxAudioSeconds) + " s";
            return false;
        }
        return true;
    }

    // A frame's samples are laid out by its format and channel count: the resampler takes the first frame's, and a stream
    // that changes them (or its rate) is refused.
    bool check_format(int format, std::string& err) {
        int64_t rate = 0;
        AVChannelLayoutBuf layout{};
        if (F.av_opt_get_int(cc, "ar", 0, &rate) < 0 || F.av_opt_get_chlayout(cc, "ch_layout", 0, layout.data) < 0) {
            err = "FFmpeg cannot read the audio format";
            return false;
        }
        int channels = 0;
        std::memcpy(&channels, layout.data + 4, sizeof channels);   // AVChannelLayout: order, nb_channels
        F.av_channel_layout_uninit(layout.data);
        if (swr == nullptr) {
            in_rate = (int) rate, in_format = format, in_channels = channels;
            return rate_ok(rate, err) && init_resampler(format, err);
        }
        if (rate == in_rate && format == in_format && channels == in_channels) return true;
        err = "the audio's format changes mid-stream";
        return false;
    }

    bool drain_frames(std::vector<float>& out, std::string& err) {
        for (;;) {
            const int r = F.avcodec_receive_frame(cc, frm);
            if (r == ff::kErrorEagain || r == ff::kErrorEof) return true;
            if (r < 0) {
                err = "FFmpeg audio decode error: " + F.error_text(r);
                return false;
            }
            const int nb = ff::field<int>(frm, kFrameNbSamples);
            const int fmt_val = ff::field<int>(frm, ff::kFrameFormat);
            const uint8_t** ext = ff::field<const uint8_t**>(frm, kFrameExtendedData);
            if (!check_format(fmt_val, err)) {
                F.av_frame_unref(frm);
                return false;
            }
            const bool ok = nb <= 0 || append_converted(ext, nb, out, err);
            F.av_frame_unref(frm);
            if (!ok) return false;
        }
    }
};

}  // namespace

std::string FfmpegAudio::error_text(int code) const { return vision::ffmpeg_error_text(*this, code); }

int FfmpegAudio::open_audio_input(ff::AVFormatContext** fmt, const std::string& file_path) const {
    return vision::ffmpeg_open_local(*this, fmt, file_path,
                                     "wav,mp3,ogg,flac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aac,aiff,asf,caf,au,amr,opus,mpeg,mpegts");
}

bool load_ffmpeg_audio(const std::vector<AudioAbiRow>& rows, FfmpegAudio& out, std::string& why) {
    return vision::load_ffmpeg_release(rows, "swresample", &AudioAbiRow::swresample, bind_audio,
                                       [](const FfmpegAudio& x) { return x.swresample_version(); }, out, why);
}

const FfmpegAudio* ffmpeg_audio(std::string& why) {
    static std::once_flag once;
    static FfmpegAudio lib;
    static std::string reason;
    static bool ok = false;
    std::call_once(once, [] {
        ok = load_ffmpeg_audio({std::begin(kAudioAbiRows), std::end(kAudioAbiRows)}, lib, reason);
    });
    if (!ok) why = reason;
    return ok ? &lib : nullptr;
}

std::string audio_ffmpeg_line() {
    std::string why;
    const FfmpegAudio* f = ffmpeg_audio(why);
    return f != nullptr ? "AUDIO_FFMPEG on " + f->version + (f->path.empty() ? "" : " from " + f->path)
                        : "AUDIO_FFMPEG off " + why;
}

bool decode_audio_ffmpeg(const std::string& path, int target_rate, std::vector<float>& out_samples,
                         int& out_rate, std::string& err) {
    const FfmpegAudio* api = ffmpeg_audio(err);
    if (api == nullptr) return false;
    AudioDecodeState st(*api);
    if (!st.open(path, target_rate, err)) return false;

    out_samples.clear();
    for (;;) {
        const int rr = api->av_read_frame(st.fmt, st.pkt);
        if (rr < 0) break;
        if (ff::field<int>(st.pkt, ff::kPacketStreamIndex) == st.stream_index) {
            api->avcodec_send_packet(st.cc, st.pkt);   // a damaged packet is skipped
            api->av_packet_unref(st.pkt);
            if (!st.drain_frames(out_samples, err)) return false;
        } else {
            api->av_packet_unref(st.pkt);
        }
    }
    api->avcodec_send_packet(st.cc, nullptr);
    if (!st.drain_frames(out_samples, err)) return false;
    if (st.swr != nullptr) {
        // Flush resampler delay buffer
        while (true) {
            const size_t before = out_samples.size();
            if (!st.append_converted(nullptr, 0, out_samples, err)) return false;
            if (out_samples.size() == before) break;
        }
    }
    out_rate = st.out_rate;
    if (out_samples.empty()) {
        err = "FFmpeg decoded no audio samples";
        return false;
    }
    return true;
}

}  // namespace basalt::audio
