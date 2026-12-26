// A positional cache transfer drains both owners before backing and finishes every queued copy before returning.
#pragma once

#include "basalt/core/cell_copy_layout.hpp"
#include "basalt/core/on_device.hpp"

#include <cuda_runtime_api.h>

#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

class CellCopyPlan {
public:
    void add_stream(int device, cudaStream_t stream) {
        for (const Stream& s : streams_)
            if (s.device == device && s.stream == stream) return;
        streams_.push_back({device, stream});
    }

    void rows(void* to, const void* from, size_t row_bytes, int64_t positions, int64_t to_pitch, int64_t from_pitch,
              int device, cudaStream_t to_stream, cudaStream_t from_stream) {
        spans_.push_back({to, from, {row_bytes, positions, to_pitch, from_pitch}, device, to_stream});
        add_stream(device, to_stream);
        add_stream(device, from_stream);
    }

    void contiguous(void* to, const void* from, size_t bytes, int device, cudaStream_t to_stream, cudaStream_t from_stream) {
        rows(to, from, bytes, bytes == 0 ? 0 : 1, 0, 0, device, to_stream, from_stream);
    }

    bool valid(std::string& err) const {
        for (const Stream& s : streams_)
            if (s.device < 0) {
                err = "a positional cache copy has no device";
                return false;
            }
        for (const Span& s : spans_)
            if (!s.layout.valid(s.to, s.from)) {
                err = "a positional cache copy has invalid or overlapping rows";
                return false;
            }
        return true;
    }

    bool drain(std::string& err) const {
        bool ok = true;
        for (const Stream& s : streams_) {
            const OnDevice on(s.device);
            const cudaError_t e = selected(s.device);
            const cudaError_t waited = e == cudaSuccess ? cudaStreamSynchronize(s.stream) : e;
            if (waited != cudaSuccess) {
                if (ok) err = "draining positional caches: " + std::string(cudaGetErrorString(waited));
                ok = false;
            }
        }
        return ok;
    }

    // Back every destination before this call. A driver failure can leave copied rows, so the caller invalidates the slot.
    bool copy(std::string& err) const {
        if (!valid(err)) return false;
        bool ok = true;
        for (const Span& s : spans_) {
            if (s.layout.positions == 0) continue;
            const OnDevice on(s.device);
            cudaError_t e = selected(s.device);
            const size_t to_pitch = s.layout.pitch(s.layout.to_pitch), from_pitch = s.layout.pitch(s.layout.from_pitch);
            if (e == cudaSuccess) {
                if (to_pitch == s.layout.row_bytes && from_pitch == s.layout.row_bytes)
                    e = cudaMemcpyAsync(s.to, s.from, (size_t) s.layout.positions * s.layout.row_bytes,
                                        cudaMemcpyDeviceToDevice, s.stream);
                else
                    e = cudaMemcpy2DAsync(s.to, to_pitch, s.from, from_pitch, s.layout.row_bytes,
                                          (size_t) s.layout.positions, cudaMemcpyDeviceToDevice, s.stream);
            }
            if (e != cudaSuccess) {
                err = "copying positional caches: " + std::string(cudaGetErrorString(e));
                ok = false;
                break;
            }
        }
        std::string waited;
        if (!drain(waited)) {
            if (ok) err = std::move(waited);
            ok = false;
        }
        return ok;
    }

private:
    struct Stream { int device; cudaStream_t stream; };
    struct Span {
        void* to;
        const void* from;
        CellCopyRows layout;
        int device;
        cudaStream_t stream;
    };

    static cudaError_t selected(int device) {
        int current = -1;
        const cudaError_t e = cudaGetDevice(&current);
        return e != cudaSuccess ? e : current == device ? cudaSuccess : cudaErrorInvalidDevice;
    }

    std::vector<Stream> streams_;
    std::vector<Span> spans_;
};

}  // namespace basalt::core
