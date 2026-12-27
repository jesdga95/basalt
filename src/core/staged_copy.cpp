// src/core/staged_copy.cpp - see include/basalt/core/staged_copy.hpp.
#include "basalt/core/staged_copy.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"

#include <algorithm>

namespace basalt::core {

namespace {

bool has_any_handle(cudaStream_t s, const cudaEvent_t (&ev)[StagedCopy::kBufs]) {
    if (s != nullptr) return true;
    for (cudaEvent_t e : ev)
        if (e != nullptr) return true;
    return false;
}

bool drain_stream(int dev, cudaStream_t stream) {
    const OnDevice on(dev);
    const bool ok = on.ok() && cudaStreamSynchronize(stream) == cudaSuccess;
    (void) cudaGetLastError();
    if (!ok) gpu_left_running().store(true);
    return ok;
}

bool is_host(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}

}  // namespace

StagedCopy::~StagedCopy() { (void) release(); }

bool StagedCopy::release() {
    ready_ = false;
    bool ok = true;
    bool synced = true;
    if (src_dev_ >= 0 && src_stream_ != nullptr) {
        const OnDevice on(src_dev_);
        if (!on.ok() || cudaStreamSynchronize(src_stream_) != cudaSuccess) {
            ok = false;
            synced = false;
        }
    }
    if (dst_dev_ >= 0 && dst_stream_ != nullptr) {
        const OnDevice on(dst_dev_);
        if (!on.ok() || cudaStreamSynchronize(dst_stream_) != cudaSuccess) {
            ok = false;
            synced = false;
        }
    }
    if (synced) {
        if (src_dev_ >= 0 && has_any_handle(src_stream_, d2h_)) {
            const OnDevice on(src_dev_);
            if (on.ok()) {
                if (src_stream_ != nullptr) {
                    if (cudaStreamDestroy(src_stream_) == cudaSuccess) src_stream_ = nullptr;
                    else ok = false;
                }
                for (cudaEvent_t& e : d2h_) {
                    if (e != nullptr) {
                        if (cudaEventDestroy(e) == cudaSuccess) e = nullptr;
                        else ok = false;
                    }
                }
            } else {
                ok = false;
            }
        }
        if (dst_dev_ >= 0 && has_any_handle(dst_stream_, h2d_)) {
            const OnDevice on(dst_dev_);
            if (on.ok()) {
                if (dst_stream_ != nullptr) {
                    if (cudaStreamDestroy(dst_stream_) == cudaSuccess) dst_stream_ = nullptr;
                    else ok = false;
                }
                for (cudaEvent_t& e : h2d_) {
                    if (e != nullptr) {
                        if (cudaEventDestroy(e) == cudaSuccess) e = nullptr;
                        else ok = false;
                    }
                }
            } else {
                ok = false;
            }
        }
        for (int b = 0; b < kBufs; ++b) {
            if (buf_[b] != nullptr) {
                if (cudaFreeHost(buf_[b]) == cudaSuccess) buf_[b] = nullptr;
                else ok = false;
            }
            live_[b] = false;
        }
    }
    if (!has_any_handle(src_stream_, d2h_)) src_dev_ = -1;
    if (!has_any_handle(dst_stream_, h2d_)) dst_dev_ = -1;
    if (ok) {
        piece_ = 0;
        next_ = 0;
    }
    return ok;
}

bool StagedCopy::init(int src_dev, int dst_dev, size_t piece_bytes, std::string& err) {
    if (!release()) {
        const cudaError_t ce = cudaGetLastError();
        err = "a staged copy between two cards: failed to release prior resources";
        if (ce != cudaSuccess) err += ": " + cuda_error_text(ce);
        return false;
    }
    if (piece_bytes == 0) {
        err = "a staged copy between two cards: piece size must be positive";
        return false;
    }
    if (src_dev < 0 || dst_dev < 0) {
        err = "a staged copy between two cards: invalid device";
        return false;
    }
    src_dev_ = src_dev;
    dst_dev_ = dst_dev;
    piece_ = piece_bytes;
    const char* failed_side = nullptr;
    int failed_dev = -1;
    cudaError_t ce = cudaSuccess;
    auto setup_side = [&](int dev, const char* side, cudaStream_t& stream, cudaEvent_t (&ev)[kBufs]) {
        const OnDevice on(dev);
        if (!on.ok()) {
            failed_side = side;
            failed_dev = dev;
            ce = cudaGetLastError();
            return false;
        }
        ce = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (ce != cudaSuccess) return false;
        for (int b = 0; b < kBufs; ++b) {
            ce = cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming);
            if (ce != cudaSuccess) return false;
        }
        return true;
    };
    bool ok = setup_side(src_dev_, "source", src_stream_, d2h_) &&
              setup_side(dst_dev_, "destination", dst_stream_, h2d_);
    for (int b = 0; ok && b < kBufs; ++b) {
        ce = host_alloc((void**) &buf_[b], piece_, cudaHostAllocPortable);
        ok = ce == cudaSuccess;
    }
    if (!ok) {
        (void) cudaGetLastError();
        (void) release();
        (void) cudaGetLastError();
        if (failed_side != nullptr) {
            err = std::string("a staged copy between two cards: cannot select ") + failed_side + " CUDA" +
                  std::to_string(failed_dev);
            if (ce != cudaSuccess) err += ": " + cuda_error_text(ce);
        } else {
            err = "a staged copy between two cards: its pinned buffers or streams";
            if (ce != cudaSuccess) err += ": " + cuda_error_text(ce);
        }
        return false;
    }
    ready_ = true;
    return true;
}

bool StagedCopy::copy(void* dst, const void* src, uint64_t bytes, std::string& err) {
    if (!ready()) {
        err = "a staged copy between two cards: not initialized";
        return false;
    }
    // pinned host memory on one side: one copy over that card's link, ordered on the destination stream
    if (bytes > 0 && (is_host(src) || is_host(dst))) {
        bool ok = true;
        bool src_queued = false;
        if (is_host(src)) {
            const OnDevice on(dst_dev_);
            ok = on.ok() && cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyHostToDevice, dst_stream_) == cudaSuccess;
        } else {
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            {
                const OnDevice on(src_dev_);
                ok = on.ok() &&
                     cudaMemcpyAsync(dst, src, (size_t) bytes, cudaMemcpyDeviceToHost, src_stream_) == cudaSuccess;
                src_queued = ok;
                ok = ok && cudaEventRecord(d2h_[b], src_stream_) == cudaSuccess;
            }
            if (ok) {
                const OnDevice on(dst_dev_);
                ok = on.ok() && cudaStreamWaitEvent(dst_stream_, d2h_[b], 0) == cudaSuccess &&
                     cudaEventRecord(h2d_[b], dst_stream_) == cudaSuccess;
            }
            if (ok) live_[b] = true;
        }
        if (!ok) {
            const cudaError_t ce = cudaGetLastError();
            if (src_queued && !drain_stream(src_dev_, src_stream_)) ready_ = false;
            err = "a staged copy between two cards: " + cuda_error_text(ce);
        }
        return ok;
    }
    bool src_queued = false;
    bool dst_queued = false;
    for (uint64_t at = 0; at < bytes;) {
        const size_t n = (size_t) std::min<uint64_t>(piece_, bytes - at);
        const int b = next_;
        next_ = (next_ + 1) % kBufs;
        bool ok = true;
        {
            const OnDevice on(src_dev_);
            ok = on.ok();
            if (ok && live_[b]) ok = cudaStreamWaitEvent(src_stream_, h2d_[b], 0) == cudaSuccess;   // the buffer's last upload
            ok = ok && cudaMemcpyAsync(buf_[b], (const uint8_t*) src + at, n, cudaMemcpyDeviceToHost, src_stream_) == cudaSuccess;
            if (ok) src_queued = true;
            ok = ok && cudaEventRecord(d2h_[b], src_stream_) == cudaSuccess;
        }
        if (ok) {
            const OnDevice on(dst_dev_);
            ok = on.ok() && cudaStreamWaitEvent(dst_stream_, d2h_[b], 0) == cudaSuccess &&
                 cudaMemcpyAsync((uint8_t*) dst + at, buf_[b], n, cudaMemcpyHostToDevice, dst_stream_) == cudaSuccess;
            if (ok) dst_queued = true;
            ok = ok && cudaEventRecord(h2d_[b], dst_stream_) == cudaSuccess;
        }
        if (!ok) {
            const cudaError_t ce = cudaGetLastError();
            bool drained = true;
            if (src_queued && !drain_stream(src_dev_, src_stream_)) drained = false;
            if (dst_queued && !drain_stream(dst_dev_, dst_stream_)) drained = false;
            if (!drained) ready_ = false;
            err = "a staged copy between two cards: " + cuda_error_text(ce);
            return false;
        }
        live_[b] = true;
        at += n;
    }
    return true;
}

bool StagedCopy::copy_rows(void* dst, const void* src, size_t width, size_t rows, size_t src_pitch, std::string& err) {
    return copy_2d(dst, width, src, src_pitch, width, rows, err);
}

bool StagedCopy::copy_2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, size_t rows,
                         std::string& err) {
    if (!ready()) {
        err = "a staged copy between two cards: not initialized";
        return false;
    }
    if (rows == 0 || width == 0) return true;
    if (dst_pitch == width && src_pitch == width) return copy(dst, src, (uint64_t) width * rows, err);
    if (is_host(src) || is_host(dst)) {
        bool ok = true;
        bool src_queued = false;
        if (is_host(src)) {
            const OnDevice on(dst_dev_);
            ok = on.ok() && cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, cudaMemcpyHostToDevice,
                                              dst_stream_) == cudaSuccess;
        } else {
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            {
                const OnDevice on(src_dev_);
                ok = on.ok() &&
                     cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, rows, cudaMemcpyDeviceToHost,
                                       src_stream_) == cudaSuccess;
                src_queued = ok;
                ok = ok && cudaEventRecord(d2h_[b], src_stream_) == cudaSuccess;
            }
            if (ok) {
                const OnDevice on(dst_dev_);
                ok = on.ok() && cudaStreamWaitEvent(dst_stream_, d2h_[b], 0) == cudaSuccess &&
                     cudaEventRecord(h2d_[b], dst_stream_) == cudaSuccess;
            }
            if (ok) live_[b] = true;
        }
        if (!ok) {
            const cudaError_t ce = cudaGetLastError();
            if (src_queued && !drain_stream(src_dev_, src_stream_)) ready_ = false;
            err = "a staged copy between two cards: " + cuda_error_text(ce);
        }
        return ok;
    }
    const size_t per = piece_ / width;   // whole rows a buffer takes
    if (per == 0) {
        err = "a staged copy between two cards: a row wider than its pinned buffers";
        return false;
    }
    bool src_queued = false;
    bool dst_queued = false;
    for (size_t at = 0; at < rows;) {
        const size_t n = std::min(per, rows - at);
        const int b = next_;
        next_ = (next_ + 1) % kBufs;
        bool ok = true;
        {
            const OnDevice on(src_dev_);
            ok = on.ok();
            if (ok && live_[b]) ok = cudaStreamWaitEvent(src_stream_, h2d_[b], 0) == cudaSuccess;   // the buffer's last upload
            const uint8_t* sp = (const uint8_t*) src + at * src_pitch;
            ok = ok && (src_pitch == width
                            ? cudaMemcpyAsync(buf_[b], sp, n * width, cudaMemcpyDeviceToHost, src_stream_)
                            : cudaMemcpy2DAsync(buf_[b], width, sp, src_pitch, width, n, cudaMemcpyDeviceToHost,
                                                src_stream_)) == cudaSuccess;
            if (ok) src_queued = true;
            ok = ok && cudaEventRecord(d2h_[b], src_stream_) == cudaSuccess;
        }
        if (ok) {
            const OnDevice on(dst_dev_);
            ok = on.ok() && cudaStreamWaitEvent(dst_stream_, d2h_[b], 0) == cudaSuccess;
            uint8_t* dp = (uint8_t*) dst + at * dst_pitch;
            ok = ok && (dst_pitch == width
                            ? cudaMemcpyAsync(dp, buf_[b], n * width, cudaMemcpyHostToDevice, dst_stream_)
                            : cudaMemcpy2DAsync(dp, dst_pitch, buf_[b], width, width, n, cudaMemcpyHostToDevice,
                                                dst_stream_)) == cudaSuccess;
            if (ok) dst_queued = true;
            ok = ok && cudaEventRecord(h2d_[b], dst_stream_) == cudaSuccess;
        }
        if (!ok) {
            const cudaError_t ce = cudaGetLastError();
            bool drained = true;
            if (src_queued && !drain_stream(src_dev_, src_stream_)) drained = false;
            if (dst_queued && !drain_stream(dst_dev_, dst_stream_)) drained = false;
            if (!drained) ready_ = false;
            err = "a staged copy between two cards: " + cuda_error_text(ce);
            return false;
        }
        live_[b] = true;
        at += n;
    }
    return true;
}

bool StagedCopy::wait(std::string& err) {
    if (!ready()) {
        err = "a staged copy between two cards: not initialized";
        return false;
    }
    const OnDevice on(dst_dev_);
    const cudaError_t ce = on.ok() ? cudaStreamSynchronize(dst_stream_) : cudaGetLastError();
    if (!on.ok() || ce != cudaSuccess) {
        // The caller can abandon the request here. Drain before allowing a later one to use the copy.
        (void) cudaGetLastError();
        if (!drain_stream(dst_dev_, dst_stream_)) ready_ = false;
        err = "a staged copy between two cards: " +
              (ce != cudaSuccess ? cuda_error_text(ce) : std::string("cannot select destination device"));
        return false;
    }
    return true;
}

void StagedCopy::wait_and_update(bool& ok, std::string& err) {
    // A stage must not return its buffers to the session while a transfer may still be using them.
    const GpuLeftRunningExit left_running;
    std::string ignored;
    if (!wait(ok ? err : ignored)) ok = false;
}

}  // namespace basalt::core
