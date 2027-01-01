// src/models/deepseek41/prefill_reads.hpp - the prompt's file reader and its one outstanding IQ prediction.
#pragma once

#include "basalt/platform/direct_file.hpp"

#include <optional>
#include <string>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

template<class Reader>
class PromptFileReads {
public:
    /// `--expert-mirror`: a byte-identical copy of the pack on a second disk. Set once by the owner, applied
    /// whenever this pool first opens its reader; every path that reaches these reads (long chunks, IQ
    /// priming, demand reads) streams through both disks' queues, piece by piece.
    void set_mirror(const std::string& path, uint64_t lo, uint64_t hi) {
        mirror_ = path;
        mirror_lo_ = lo;
        mirror_hi_ = hi;
    }
    Reader* open(const std::string& path, int fd, std::string& err) {
        if (reader_) return &*reader_;
        if (reader_.emplace().open(path, fd, err, platform::FileCache::BypassOnLinux, mirror_, mirror_lo_, mirror_hi_))
            return &*reader_;
        reader_.reset();   // release any buffers acquired before the worker failed to start
        return nullptr;
    }

    template<class WaitCopies>
    bool prime(int layer, const std::string& path, int fd, const std::vector<typename Reader::Blob>& blobs,
               WaitCopies wait_copies, std::string& err) {
        finish();
        if (blobs.empty()) return true;
        // Only a routed miss needs the reader. A failed copy fence still makes the stage unsafe.
        std::string ignored;
        Reader* reader = open(path, fd, ignored);
        if (!reader) return true;
        if (!wait_copies(err)) return false;
        reader->start(blobs);
        primed_layer_ = layer;
        return true;
    }

    // Drain even a mismatched batch. Only a successful read for this layer can supply its experts.
    bool finish(int layer = -1) {
        if (primed_layer_ < 0) return false;
        const bool match = layer == primed_layer_;
        primed_layer_ = -1;
        std::string ignored;
        return reader_->wait(ignored) && match;
    }

private:
    std::optional<Reader> reader_;
    std::string mirror_;
    uint64_t mirror_lo_ = 0;
    uint64_t mirror_hi_ = 0;
    int primed_layer_ = -1;
};

}  // namespace basalt::models::deepseek41::prefillp
