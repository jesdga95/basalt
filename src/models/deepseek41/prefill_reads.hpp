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
    template<class... Extra>
    Reader* open(const std::string& path, int fd, Extra&&... extra) {
        if (reader_) return &*reader_;
        if (reader_.emplace().open(path, fd, std::forward<Extra>(extra)...)) return &*reader_;
        reader_.reset();   // release any buffers acquired before the worker failed to start
        return nullptr;
    }

    template<class OpenReader, class WaitCopies>
    bool prime_with(int layer, OpenReader open_reader, const std::vector<typename Reader::Blob>& blobs,
                    WaitCopies wait_copies, std::string& err) {
        finish();
        if (blobs.empty()) return true;
        // Only a routed miss needs the reader. A failed copy fence still makes the stage unsafe.
        std::string ignored;
        Reader* reader = open_reader(ignored);
        if (!reader) return true;
        if (!wait_copies(err)) return false;
        reader->start(blobs);
        primed_layer_ = layer;
        return true;
    }

    template<class WaitCopies>
    bool prime(int layer, const std::string& path, int fd, const std::vector<typename Reader::Blob>& blobs,
               WaitCopies wait_copies, std::string& err) {
        return prime_with(layer, [&](std::string& e) { return open(path, fd, e); }, blobs, wait_copies, err);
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
