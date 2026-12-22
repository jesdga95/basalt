// basalt/vision/ffmpeg_load.hpp - loading one FFmpeg release: what the video and the audio decoder both do.
//
// libavformat, libavcodec, libavutil and a fourth library (libswscale for video, libswresample for audio) of one row of
// releases are loaded together, newest first, where the platform looks for application libraries (DynLib::open_app); every
// function is looked up, and the four libraries must report the row's majors.
#pragma once

#include <string>
#include <type_traits>
#include <vector>

#include "basalt/platform/dynlib.hpp"
#include "basalt/vision/ffmpeg_abi.hpp"

namespace basalt::vision {

inline std::string ffmpeg_version_text(unsigned v) {
    return std::to_string(v >> 16) + "." + std::to_string((v >> 8) & 255) + "." + std::to_string(v & 255);
}

/// Looks functions up one by one; `why` names the first one missing.
struct FfmpegBinder {
    bool ok = true;
    std::string why;
    template <class Fn>
    void get(const platform::DynLib& lib, const char* name, Fn& fn) {
        if (!ok) return;
        fn = lib.sym<std::remove_reference_t<Fn>>(name);
        if (fn == nullptr) {
            ok = false;
            why = "FFmpeg's libraries lack " + std::string(name);
        }
    }
};

/// The functions of libavutil, libavformat and libavcodec both decoders call, into members of those names.
template <class Api>
void bind_ffmpeg_common(FfmpegBinder& b, const platform::DynLib& u, const platform::DynLib& f, const platform::DynLib& c,
                        Api& out) {
    b.get(u, "avutil_version", out.avutil_version);
    b.get(u, "av_frame_alloc", out.av_frame_alloc);
    b.get(u, "av_frame_free", out.av_frame_free);
    b.get(u, "av_frame_unref", out.av_frame_unref);
    b.get(u, "av_strerror", out.av_strerror);
    b.get(u, "av_dict_set", out.av_dict_set);
    b.get(u, "av_dict_free", out.av_dict_free);
    b.get(u, "av_log_set_level", out.av_log_set_level);
    b.get(f, "avformat_version", out.avformat_version);
    b.get(f, "avformat_open_input", out.avformat_open_input);
    b.get(f, "avformat_find_stream_info", out.avformat_find_stream_info);
    b.get(f, "av_find_best_stream", out.av_find_best_stream);
    b.get(f, "av_read_frame", out.av_read_frame);
    b.get(f, "avformat_close_input", out.avformat_close_input);
    b.get(c, "avcodec_version", out.avcodec_version);
    b.get(c, "avcodec_alloc_context3", out.avcodec_alloc_context3);
    b.get(c, "avcodec_parameters_to_context", out.avcodec_parameters_to_context);
    b.get(c, "avcodec_open2", out.avcodec_open2);
    b.get(c, "avcodec_send_packet", out.avcodec_send_packet);
    b.get(c, "avcodec_receive_frame", out.avcodec_receive_frame);
    b.get(c, "avcodec_free_context", out.avcodec_free_context);
    b.get(c, "av_packet_alloc", out.av_packet_alloc);
    b.get(c, "av_packet_free", out.av_packet_free);
    b.get(c, "av_packet_unref", out.av_packet_unref);
}

/// Tries each row in order and fills `out` from the first whose four libraries load and agree. `fourth` names the fourth
/// library ("swscale"), `major` is the row's major of it, `bind(u, f, c, x, got)` returns the binder after every look-up and
/// `version(got)` the fourth library's version. False with `why` (the names tried, or what the first library found lacks).
template <class Row, class Api, class Bind, class Version>
bool load_ffmpeg_release(const std::vector<Row>& rows, const char* fourth, int Row::*major, Bind bind, Version version,
                         Api& out, std::string& why) {
    using platform::DynLib;
    std::string tried;
    std::string last_err;
    for (const Row& row : rows) {
        const std::string fname = DynLib::versioned_name("avformat", row.avformat);
        DynLib f = DynLib::open_app(fname);
        if (!f) {
            tried += (tried.empty() ? "" : ", ") + fname;
            continue;
        }
        // Prefer companion libraries from the directory avformat loaded from before searching other locations.
        const std::string fpath = f.path();
        const size_t cut = fpath.find_last_of("\\/");
        const std::string dir = cut != std::string::npos ? fpath.substr(0, cut) : std::string();
        DynLib u = DynLib::open_app(DynLib::versioned_name("avutil", row.avutil), dir);
        DynLib c = DynLib::open_app(DynLib::versioned_name("avcodec", row.avcodec), dir);
        DynLib x = DynLib::open_app(DynLib::versioned_name(fourth, row.*major), dir);
        const char* missing = !u ? "avutil" : !c ? "avcodec" : !x ? fourth : nullptr;
        if (missing != nullptr) {
            const int lost = !u ? row.avutil : !c ? row.avcodec : row.*major;
            last_err = "FFmpeg " + std::string(row.release) + " is incomplete: " + fname + " loaded, " +
                       DynLib::versioned_name(missing, lost) + " did not";
            continue;
        }
        Api got;
        const FfmpegBinder bound = bind(u, f, c, x, got);
        if (!bound.ok) {
            last_err = bound.why;
            continue;
        }
        const unsigned vf = got.avformat_version(), vc = got.avcodec_version(), vu = got.avutil_version(), vx = version(got);
        if ((int) (vf >> 16) != row.avformat || (int) (vc >> 16) != row.avcodec || (int) (vu >> 16) != row.avutil ||
            (int) (vx >> 16) != row.*major) {
            last_err = "FFmpeg's libraries are from different releases (libavformat " + ffmpeg_version_text(vf) +
                       ", libavcodec " + ffmpeg_version_text(vc) + ", libavutil " + ffmpeg_version_text(vu) + ", lib" + fourth +
                       " " + ffmpeg_version_text(vx) + ")";
            continue;
        }
        got.abi = row;
        got.version = "FFmpeg " + std::string(row.release) + " (libavformat " + ffmpeg_version_text(vf) + ")";
        got.path = fpath;
        got.av_log_set_level(ff::kLogQuiet);   // failures come back as error codes; the library prints nothing
        out = got;   // a DynLib never closes its library, so the functions stay valid for the life of the process
        return true;
    }
    why = !last_err.empty() ? last_err : "no FFmpeg libraries found (tried " + tried + ")";
    return false;
}

/// FFmpeg's text for an error code.
template <class Api>
std::string ffmpeg_error_text(const Api& api, int code) {
    char buf[256] = {0};
    if (api.av_strerror == nullptr || api.av_strerror(code, buf, sizeof buf) < 0) return "error " + std::to_string(code);
    return buf;
}

/// Opens only a local file in one of the `formats` containers, and fails if either restriction cannot be installed:
/// playlists, manifests and scripts can open the files or URLs named within them.
template <class Api>
int ffmpeg_open_local(const Api& api, ff::AVFormatContext** fmt, const std::string& path, const char* formats) {
    ff::AVDictionary* opts = nullptr;
    int r = api.av_dict_set(&opts, "format_whitelist", formats, 0);
    if (r >= 0) r = api.av_dict_set(&opts, "protocol_whitelist", "file", 0);
    if (r >= 0) r = api.avformat_open_input(fmt, path.c_str(), nullptr, &opts);
    api.av_dict_free(&opts);
    return r;
}

}  // namespace basalt::vision
