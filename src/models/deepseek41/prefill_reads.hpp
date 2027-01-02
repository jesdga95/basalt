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
    Reader* open(const std::string& path, int fd, std::string& err, platform::FileCache cache = platform::FileCache::Bypass) {
        if (reader_) return &*reader_;
        if (reader_.emplace().open(path, fd, err, cache)) return &*reader_;
        reader_.reset();   // release any buffers acquired before the worker failed to start
        return nullptr;
    }

    template<class WaitCopies>
    bool prime(int layer, const std::string& path, int fd, const std::vector<typename Reader::Blob>& blobs,
               WaitCopies wait_copies, std::string& err, platform::FileCache cache = platform::FileCache::Bypass) {
        finish();
        if (blobs.empty()) return true;
        // Only a routed miss needs the reader. A failed copy fence still makes the stage unsafe.
        std::string ignored;
        Reader* reader = open(path, fd, ignored, cache);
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
    int primed_layer_ = -1;
};

}  // namespace basalt::models::deepseek41::prefillp
