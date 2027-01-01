// src/models/deepseek41/prefill_reads.hpp - the prompt's file reader and its one outstanding IQ prediction.
#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41::prefillp {

template<class Reader>
class PromptFileReads {
public:
    /// `args` go on to the reader's own open: its sidecars, then the error.
    template<class... Args>
    Reader* open(const std::string& path, int fd, Args&&... args) {
        if (reader_) return &*reader_;
        if (reader_.emplace().open(path, fd, std::forward<Args>(args)...)) return &*reader_;
        reader_.reset();   // release any buffers acquired before the worker failed to start
        return nullptr;
    }

    template<class WaitCopies, class... Sidecars>
    bool prime(int layer, const std::string& path, int fd, const std::vector<typename Reader::Blob>& blobs,
               WaitCopies wait_copies, std::string& err, const Sidecars&... sidecars) {
        finish();
        if (blobs.empty()) return true;
        // Only a routed miss needs the reader. A failed copy fence still makes the stage unsafe.
        std::string ignored;
        Reader* reader = open(path, fd, sidecars..., ignored);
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
