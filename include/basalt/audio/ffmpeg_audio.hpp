// basalt/audio/ffmpeg_audio.hpp - FFmpeg's audio decoding libraries loaded at run time.
//
// Loads one release's libavformat, libavcodec, libavutil and libswresample together (newest release first) via
// platform::DynLib::open_app. A machine without FFmpeg still runs WAV decoding directly; non-WAV formats report
// why FFmpeg is unavailable.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "basalt/vision/ffmpeg_abi.hpp"

namespace basalt::audio {

namespace ff = vision::ff;

struct SwrContext;

struct alignas(8) AVChannelLayoutBuf {
    uint8_t data[64] = {};
};

using av_opt_get_int_fn = int (*)(void* obj, const char* name, int search_flags, int64_t* out_val);
using av_opt_get_chlayout_fn = int (*)(void* obj, const char* name, int search_flags, void* out_layout);
using av_channel_layout_default_fn = void (*)(void* ch_layout, int nb_channels);
using av_channel_layout_uninit_fn = void (*)(void* ch_layout);

using swresample_version_fn = unsigned (*)();
using swr_alloc_set_opts2_fn = int (*)(SwrContext** ps, const void* out_ch_layout, int out_sample_fmt,
                                       int out_sample_rate, const void* in_ch_layout, int in_sample_fmt,
                                       int in_sample_rate, int log_offset, void* log_ctx);
using swr_init_fn = int (*)(SwrContext* s);
using swr_convert_fn = int (*)(SwrContext* s, uint8_t** out, int out_count, const uint8_t** in, int in_count);
using swr_get_delay_fn = int64_t (*)(SwrContext* s, int64_t base);
using swr_free_fn = void (*)(SwrContext** s);

struct AudioAbiRow {
    const char* release;
    int avformat, avcodec, avutil, swresample;
    size_t st_codecpar;
};

inline constexpr AudioAbiRow kAudioAbiRows[] = {
    {"9", 63, 63, 61, 7, 16},
    {"8", 62, 62, 60, 6, 16},
    {"7", 61, 61, 59, 5, 16},
    {"6", 60, 60, 58, 4, 16},
};

constexpr int kMediaTypeAudio = 1;
constexpr int kSampleFmtFlt = 3;
constexpr size_t kFrameExtendedData = 96;
constexpr size_t kFrameNbSamples = 112;

struct FfmpegAudio {
    AudioAbiRow abi{};
    std::string version;
    std::string path;

    ff::avutil_version_fn avutil_version = nullptr;
    ff::av_frame_alloc_fn av_frame_alloc = nullptr;
    ff::av_frame_free_fn av_frame_free = nullptr;
    ff::av_frame_unref_fn av_frame_unref = nullptr;
    ff::av_strerror_fn av_strerror = nullptr;
    ff::av_dict_set_fn av_dict_set = nullptr;
    ff::av_dict_free_fn av_dict_free = nullptr;
    ff::av_log_set_level_fn av_log_set_level = nullptr;
    av_opt_get_int_fn av_opt_get_int = nullptr;
    av_opt_get_chlayout_fn av_opt_get_chlayout = nullptr;
    av_channel_layout_default_fn av_channel_layout_default = nullptr;
    av_channel_layout_uninit_fn av_channel_layout_uninit = nullptr;

    ff::avformat_version_fn avformat_version = nullptr;
    ff::avformat_open_input_fn avformat_open_input = nullptr;
    ff::avformat_find_stream_info_fn avformat_find_stream_info = nullptr;
    ff::av_find_best_stream_fn av_find_best_stream = nullptr;
    ff::av_read_frame_fn av_read_frame = nullptr;
    ff::avformat_close_input_fn avformat_close_input = nullptr;

    ff::avcodec_version_fn avcodec_version = nullptr;
    ff::avcodec_alloc_context3_fn avcodec_alloc_context3 = nullptr;
    ff::avcodec_parameters_to_context_fn avcodec_parameters_to_context = nullptr;
    ff::avcodec_open2_fn avcodec_open2 = nullptr;
    ff::avcodec_send_packet_fn avcodec_send_packet = nullptr;
    ff::avcodec_receive_frame_fn avcodec_receive_frame = nullptr;
    ff::avcodec_free_context_fn avcodec_free_context = nullptr;
    ff::av_packet_alloc_fn av_packet_alloc = nullptr;
    ff::av_packet_free_fn av_packet_free = nullptr;
    ff::av_packet_unref_fn av_packet_unref = nullptr;

    swresample_version_fn swresample_version = nullptr;
    swr_alloc_set_opts2_fn swr_alloc_set_opts2 = nullptr;
    swr_init_fn swr_init = nullptr;
    swr_convert_fn swr_convert = nullptr;
    swr_get_delay_fn swr_get_delay = nullptr;
    swr_free_fn swr_free = nullptr;

    std::string error_text(int code) const;
    int open_audio_input(ff::AVFormatContext** fmt, const std::string& file_path) const;
};

bool load_ffmpeg_audio(const std::vector<AudioAbiRow>& rows, FfmpegAudio& out, std::string& why);
const FfmpegAudio* ffmpeg_audio(std::string& why);
std::string audio_ffmpeg_line();

/// Decodes a local audio file (MP3, FLAC, OGG, M4A, Opus, etc.) via FFmpeg to mono float32 PCM at `target_rate`.
bool decode_audio_ffmpeg(const std::string& path, int target_rate, std::vector<float>& out_samples,
                         int& out_rate, std::string& err);

}  // namespace basalt::audio
