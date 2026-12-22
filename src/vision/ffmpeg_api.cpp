// src/vision/ffmpeg_api.cpp - see basalt/vision/ffmpeg_api.hpp.
#include "basalt/vision/ffmpeg_api.hpp"

#include <iterator>
#include <mutex>

#include "basalt/vision/ffmpeg_load.hpp"

namespace basalt::vision {

namespace {

using platform::DynLib;

// Looks up what video needs beyond the common set, then hands the binder back.
FfmpegBinder bind_functions(const DynLib& u, const DynLib& f, const DynLib& c, const DynLib& s, Ffmpeg& out) {
    FfmpegBinder b;
    bind_ffmpeg_common(b, u, f, c, out);
    b.get(u, "av_frame_apply_cropping", out.av_frame_apply_cropping);
    b.get(u, "av_frame_clone", out.av_frame_clone);
    b.get(u, "av_frame_get_side_data", out.av_frame_get_side_data);
    b.get(u, "av_hwdevice_ctx_create", out.av_hwdevice_ctx_create);
    b.get(u, "av_buffer_ref", out.av_buffer_ref);
    b.get(u, "av_buffer_unref", out.av_buffer_unref);
    b.get(u, "av_hwdevice_ctx_alloc", out.av_hwdevice_ctx_alloc);
    b.get(u, "av_hwdevice_ctx_init", out.av_hwdevice_ctx_init);
    b.get(u, "av_hwframe_transfer_data", out.av_hwframe_transfer_data);
    b.get(s, "swscale_version", out.swscale_version);
    b.get(s, "sws_getContext", out.sws_getContext);
    b.get(s, "sws_scale", out.sws_scale);
    b.get(s, "sws_freeContext", out.sws_freeContext);
    b.get(s, "sws_getCoefficients", out.sws_getCoefficients);
    b.get(s, "sws_getColorspaceDetails", out.sws_getColorspaceDetails);
    b.get(s, "sws_setColorspaceDetails", out.sws_setColorspaceDetails);
    out.av_format_inject_global_side_data = f.sym<ff::av_format_inject_global_side_data_fn>("av_format_inject_global_side_data");
    return b;
}

}  // namespace

std::string Ffmpeg::error_text(int code) const { return ffmpeg_error_text(*this, code); }

int Ffmpeg::open_video_input(ff::AVFormatContext** fmt, const std::string& path) const {
    return ffmpeg_open_local(*this, fmt, path, "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,ogg,flv,asf,"
                                               "mxf,dv,nut,rm,wtv,ivf,obu,h264,hevc,m4v,vc1,gif");
}

bool load_ffmpeg(const std::vector<ff::AbiRow>& rows, Ffmpeg& out, std::string& why) {
    return load_ffmpeg_release(rows, "swscale", &ff::AbiRow::swscale, bind_functions,
                               [](const Ffmpeg& a) { return a.swscale_version(); }, out, why);
}

const Ffmpeg* ffmpeg(std::string& why) {
    static std::once_flag once;
    static Ffmpeg lib;
    static std::string reason;
    static bool ok = false;
    std::call_once(once, [] { ok = load_ffmpeg({std::begin(ff::kAbiRows), std::end(ff::kAbiRows)}, lib, reason); });
    if (!ok) why = reason;
    return ok ? &lib : nullptr;
}

std::string video_line() {
    std::string why;
    const Ffmpeg* f = ffmpeg(why);
    return f != nullptr ? "VIDEO on " + f->version + (f->path.empty() ? "" : " from " + f->path) : "VIDEO off " + why;
}

}  // namespace basalt::vision
