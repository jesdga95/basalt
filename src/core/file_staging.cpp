// src/core/file_staging.cpp - expert blobs only the pack holds, read into pinned buffers and copied to a card.
#include "basalt/core/file_staging.hpp"

#include "basalt/core/on_device.hpp"

#include <algorithm>

namespace basalt::core {

bool FileStaging::open(const std::string& path, int fd, uint64_t stride, int batch, std::string& err) {
    if (is_open()) return true;
    stride_ = stride;
    batch_ = std::max(batch, 1);
    for (int i = 0; i < 2; ++i) {
        if (host_[i]) continue;
        if (cudaMallocHost((void**) &host_[i], (size_t) batch_ * stride_) != cudaSuccess) {
            cudaGetLastError();
            close();
            err = "cannot allocate the pinned buffers for experts read from the pack";
            return false;
        }
    }
    if (!reads_.is_open() && !reads_.open(path, fd, err)) {
        close();
        return false;
    }
    return true;
}

void FileStaging::close() {
    for (int c = 0; c < kCards; ++c) {
        if (!copied_[c][0] && !copied_[c][1]) continue;
        const OnDevice on(device_[c]);
        for (int i = 0; i < 2; ++i) {
            if (!copied_[c][i]) continue;
            cudaEventSynchronize(copied_[c][i]);
            cudaEventDestroy(copied_[c][i]);
            copied_[c][i] = nullptr;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (host_[i]) cudaFreeHost(host_[i]);
        host_[i] = nullptr;
    }
}

bool FileStaging::copy(const std::vector<Copy>& to, cudaStream_t s, int card, std::string& err) {
    for (size_t b0 = 0; b0 < to.size(); b0 += (size_t) batch_) {
        const size_t n = std::min<size_t>((size_t) batch_, to.size() - b0);
        const int h = next_;
        next_ ^= 1;
        for (int c = 0; c < kCards; ++c) {   // the buffer's earlier copies have landed on either card
            if (!copied_[c][h]) continue;
            const cudaError_t se = cudaEventSynchronize(copied_[c][h]);
            if (se != cudaSuccess) {
                cudaGetLastError();
                err = std::string("waiting for pack-read copy event failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        if (!copied_[card][h]) {
            if (cudaEventCreateWithFlags(&copied_[card][h], cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                copied_[card][h] = nullptr;
                err = "cannot create the event for experts read from the pack";
                return false;
            }
            cudaGetDevice(&device_[card]);
        }
        blobs_.clear();
        for (size_t i = 0; i < n; ++i) {
            if (to[b0 + i].bytes > stride_) {
                err = "an expert read from the pack is larger than its pinned buffer slot";
                return false;
            }
            blobs_.push_back({to[b0 + i].off, to[b0 + i].bytes, host_[h] + stride_ * i});
        }
        reads_.start(blobs_);
        if (!reads_.wait(err)) return false;
        for (size_t i = 0; i < n; ++i) {
            const cudaError_t ce = cudaMemcpyAsync(to[b0 + i].dst, host_[h] + stride_ * i, to[b0 + i].bytes,
                                                   cudaMemcpyHostToDevice, s);
            if (ce != cudaSuccess) {
                cudaGetLastError();
                cudaEventRecord(copied_[card][h], s);   // the copies already queued from the buffer are waited for
                err = std::string("copying experts read from the pack failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        const cudaError_t re = cudaEventRecord(copied_[card][h], s);
        if (re != cudaSuccess) {
            cudaGetLastError();
            err = std::string("recording pack-read copy event failed: ") + cudaGetErrorString(re);
            return false;
        }
    }
    return true;
}

}  // namespace basalt::core
