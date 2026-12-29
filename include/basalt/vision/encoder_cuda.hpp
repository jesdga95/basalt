// basalt/vision/encoder_cuda.hpp - the vision encoder on one CUDA device.
//
// BF16 weights stay on the device as stored; the activations between the products are fp32 (the residual stream) or
// bf16 (the product inputs), attention runs on fp16 tensor cores with fp32 softmax state.  Work buffers are sized
// for `max_tokens` merged tokens at init, so no allocation happens after the encoder is ready.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "basalt/vision/encoder_cpu.hpp"

namespace basalt::vision {

/// Where the staged weights live between attaches. `Ram` keeps one committed host image (pageable under `ram`,
/// page-locked preferred under `auto`); `Disk` keeps no host weight image and gathers each chunk per `attach` from
/// the pack's vision/mmproj section (kept mapped); `Auto` is the upstream staging -- the resident page-locked-
/// preferred image; `Dynamic` stages like `Disk` and lets each `attach` build or drop the resident image as live
/// host RAM allows (mistral5's rule).
enum class VisionResidency { Auto, Ram, Disk, Dynamic };

/// Parses a `--vision-cache` value (`auto`, `ram`, `disk` or `dynamic`) into `out`; unknown values fail with `err`.
bool parse_vision_residency(const std::string& value, VisionResidency& out, std::string& err);
/// The --vision-cache word for a residency.
const char* vision_residency_name(VisionResidency residency);
class CudaEncoder {
public:
    CudaEncoder();
    ~CudaEncoder();
    CudaEncoder(const CudaEncoder&) = delete;
    CudaEncoder& operator=(const CudaEncoder&) = delete;

    /// Borrow the immutable staged weight image and its layout from `source`. Device streams, handles, errors,
    /// attachments and workspaces remain private. Both encoders may upload the shared bytes concurrently.
    bool share_stage(const CudaEncoder& source, std::string& err);
    bool shares_stage_with(const CudaEncoder& source) const;
    bool device_created() const;

    /// Uploads the weights of `mp` to the current device and sizes the buffers for `max_tokens` merged tokens.
    bool init(const Mmproj& mp, int max_tokens, std::string& err);

    /// The lent-memory form of `init`: `stage` copies the weights into one host image (page-locked when `pinned`, so
    /// the upload runs at link speed), `create` makes the stream and product handle on the current device, and
    /// `attach` places the weights and the work buffers for `max_tokens` merged tokens in the device region
    /// [arena, arena + bytes) (at least `arena_bytes(max_tokens)`) and uploads the weights.  `detach` waits for the
    /// stream and forgets the region; the encoder can attach to another region (or this one again) afterwards.
    /// When `pinned` is requested and the driver refuses page-locked memory, `stage` logs a warning and falls back to
    /// pageable host memory.
    /// With `stream_layers`, a page-locked unpooled tower can keep two layer slots on the device and overlap the next
    /// layer's upload with the current layer. `arena_bytes` is then the streamable minimum; `attach` uses the resident
    /// layout instead when its supplied region is at least `resident_arena_bytes`. If page locking is unavailable,
    /// staging keeps the full resident layout.
    bool stage(const Mmproj& mp, bool pinned, std::string& err, bool stream_layers = false);
    /// The residency form: takes ownership of `mp` so `Disk` (and `Dynamic`, which starts there) can keep the mapped
    /// vision/mmproj section alive and gather each chunk per `attach`; `Ram` fills a pageable image from `mp`,
    /// `Auto` fills the page-locked-preferred image. `pinned` is rejected for every residency
    /// (it is mistral5-only); use `Ram` for the pageable image.
    /// `stream_layers` maps through: the resident forms stream the device-side layer slots from the host image;
    /// `Disk` keeps no host image and uploads the whole image per `attach` via the chunk gather (the pool tower
    /// streams its layers device-side).
    bool stage(std::unique_ptr<Mmproj> mp, VisionResidency residency, bool pinned, std::string& err,
               bool stream_layers = false, bool logs = false);
    /// The residency `stage` resolved to (Ram when nothing is staged yet).
    VisionResidency residency() const;
    /// Whether this encoder earns the movement logs: only when `--vision-cache` was passed for the model, any mode.
    bool movement_logs() const;
    bool create(std::string& err);
    size_t weights_bytes() const;
    /// Whether the staged weight image is page-locked (false when the driver refused pinning and the image is pageable).
    bool weights_pinned() const;
    /// Test hook: makes the next `stage` with `pinned` see the driver refuse page-locked memory.
    void set_fail_pinned_weights(bool fail);
    size_t arena_bytes(int max_tokens) const;
    size_t resident_arena_bytes(int max_tokens) const;
    bool attach(void* arena, size_t bytes, int max_tokens, std::string& err);
    void detach();
    bool layers_streamed() const;
    /// `dynamic` residency only: the engine calls this once its own pinned allocations (KV pool, expert
    /// complement, weight shares) have landed, i.e. right before it starts serving. Builds wait for it so the
    /// staging probe's ticks cannot claim RAM the plan was about to spend; drops are never gated.
    void note_engine_ready();

    /// As CpuEncoder::encode (a picture's 768-wide rows or a video group's 1536-wide ones); the taps copy to the host
    /// and are for parity runs only.
    bool encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap = {});
    /// A tower that reads the picture itself: the picture's bytes go to the device, which cuts the patch rows. The
    /// class-token tower as CpuEncoder::encode_padded (the picture padded to whole cells); the pooled tower takes a picture
    /// of whole cells of k x k patches and gives a row per cell, the cells in raster order.
    bool encode_padded(const Image& img, std::vector<float>& out, const TapFn& tap = {});

    /// Device bytes held by the weights and the work buffers.
    size_t device_bytes() const;
    std::string last_error() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

/// Launches one empty kernel on the current device. False with CUDA's own text when this binary holds no code for
/// the card it runs on: the way a build made for another compute capability reports itself at startup.
bool probe_device(std::string& err);

/// The CUDA driver context current on this thread (a CUcontext: the device's primary one, made current here if it is
/// not yet), for a library that works on the same device in this process (FFmpeg's NVDEC); null when there is none.
void* current_context();

}  // namespace basalt::vision
