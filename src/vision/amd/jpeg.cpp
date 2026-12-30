#include "jpeg.hpp"

#include <cstring>
#include <limits>
#include "vision/preprocess_internal.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/hwcontext.h>
}

namespace basalt::vision::amd {
namespace {

AVPixelFormat hardware_format(AVCodecContext*, const AVPixelFormat* formats) {
    for (; *formats != AV_PIX_FMT_NONE; ++formats)
        if (*formats == AV_PIX_FMT_VAAPI) return *formats;
    return AV_PIX_FMT_NONE;
}

struct Decoder {
    AVCodecContext* context = nullptr;
    AVPacket* packet = av_packet_alloc();
    AVFrame* device = av_frame_alloc();
    AVFrame* host = av_frame_alloc();

    ~Decoder() {
        av_frame_free(&host);
        av_frame_free(&device);
        av_packet_free(&packet);
        avcodec_free_context(&context);
    }
};

}  // namespace

bool decode_jpeg(const std::vector<uint8_t>& data, Image& out) {
    if (data.size() < 4 || data[0] != 0xff || data[1] != 0xd8 ||
        data.size() > size_t(std::numeric_limits<int>::max() - AV_INPUT_BUFFER_PADDING_SIZE))
        return false;
    Size size;
    int channels = 0;
    std::string error;
    if (!image_info(data.data(), data.size(), size, channels, error, kMaxImagePixels) || channels != 3)
        return false;

    const auto* codec = avcodec_find_decoder(AV_CODEC_ID_MJPEG);
    if (!codec) return false;
    Decoder d;
    d.context = avcodec_alloc_context3(codec);
    if (!d.context || !d.device || !d.host || !d.packet) return false;
    d.context->max_pixels = kMaxImagePixels;
    d.context->thread_count = 1;
    d.context->get_format = hardware_format;
    if (av_hwdevice_ctx_create(&d.context->hw_device_ctx, AV_HWDEVICE_TYPE_VAAPI, nullptr, nullptr, 0) < 0 ||
        avcodec_open2(d.context, codec, nullptr) < 0 || av_new_packet(d.packet, int(data.size())) < 0)
        return false;
    std::memcpy(d.packet->data, data.data(), data.size());
    if (avcodec_send_packet(d.context, d.packet) < 0 || avcodec_receive_frame(d.context, d.device) < 0 ||
        d.device->format != AV_PIX_FMT_VAAPI || !d.device->hw_frames_ctx || d.device->decode_error_flags ||
        d.device->width != size.w || d.device->height != size.h ||
        av_hwframe_transfer_data(d.host, d.device, 0) < 0)
        return false;

    if (d.host->format != AV_PIX_FMT_NV12 || d.host->width < size.w || d.host->height < size.h)
        return false;
    out = {size.w, size.h, detail::jpeg_nv12_rgb(size.w, size.h, d.host->data[0], d.host->linesize[0],
                                               d.host->data[1], d.host->linesize[1])};
    return true;
}

}  // namespace basalt::vision::amd
