// include/basalt/audio/encoder_cuda.hpp - CUDA Gemma 4 USM Conformer audio encoder.
#pragma once

#include "basalt/audio/amproj.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace basalt::audio {

class CudaAudioEncoder {
public:
    using TapFn = std::function<void(const std::string& name, const float* data, size_t count)>;

    CudaAudioEncoder();
    ~CudaAudioEncoder();
    CudaAudioEncoder(const CudaAudioEncoder&) = delete;
    CudaAudioEncoder& operator=(const CudaAudioEncoder&) = delete;

    /// Stages weights from `ap` into host memory (page-locked when `pinned` is true) so layers stream through 2 slots.
    bool stage(const AudioProjector& ap, bool pinned, std::string& err);
    bool create(std::string& err);
    size_t weights_bytes() const;
    size_t arena_bytes(int max_frames) const;
    bool attach(void* base, size_t bytes, int max_frames, std::string& err);
    void detach();
    /// Convenience: stage + create + allocate own arena for up to `max_frames` log-mel frames (e.g. 2999 for 30s).
    bool init(const AudioProjector& ap, int max_frames, std::string& err);

    /// Encodes `mel` [n_frames][128] float32 log-mel into `out` [n_tokens][proj] float32.
    bool encode_mel(const float* mel, int n_frames, std::vector<float>& out, int& n_tokens, const TapFn& tap = {});

    const AudioHparams& hp() const;
    const std::string& last_error() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::audio
