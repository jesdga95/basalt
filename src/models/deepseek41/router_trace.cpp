#include "models/deepseek41/router_trace.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cmath>
#include <cstring>

namespace basalt::models::deepseek41 {
namespace {

struct Header {
    char magic[8];
    uint32_t version, record_bytes;
    int32_t layers, experts, layer_lo, context_dimensions;
    uint64_t max_records, header_bytes;
};
struct Record {
    uint64_t sequence;
    int64_t position;
    uint64_t window_ns, ready_ns;
    int32_t layer;
    uint32_t rows, flags, reserved;
};
static_assert(sizeof(Header) == 48 && sizeof(Record) == 48);

}  // namespace

bool RouterInputProjection::open(int inputs, int dimensions, std::string& err) {
    inputs_ = 0;
    dimensions_ = 0;
    weights_.clear();
    if (inputs < 1 || inputs > 65536 || dimensions < 0 || dimensions > 64) {
        err = "router input projection: invalid input or output bound";
        return false;
    }
    inputs_ = inputs;
    dimensions_ = dimensions;
    scale_ = 1.0f / std::sqrt((float) inputs);
    weights_.resize((size_t) inputs * (size_t) dimensions);
    for (int i = 0; i < inputs; ++i) {
        for (int d = 0; d < dimensions; ++d) {
            uint64_t x = seed() + (uint64_t) (d + 1) * 0x9e3779b97f4a7c15ull + (uint64_t) (i + 1) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            x ^= x >> 31;
            weights_[(size_t) i * dimensions + d] = (x & 1) ? 1.0f : -1.0f;
        }
    }
    return true;
}

void RouterInputProjection::project(const float* input, float* output) const {
    float sums[64] = {};
    for (int i = 0; i < inputs_; ++i)
        for (int d = 0; d < dimensions_; ++d) sums[d] += input[i] * weights_[(size_t) i * dimensions_ + d];
    for (int d = 0; d < dimensions_; ++d) output[d] = sums[d] * scale_;
}

bool RouterScoreTrace::open(const std::string& path, int layers, int experts, int layer_lo, uint64_t max_records, std::string& err,
                            int context_dimensions) {
    if (file_ != nullptr) close();
    file_ = nullptr;
    records_ = 0;
    sequence_ = 0;
    capped_ = false;
    layers_ = layers;
    experts_ = experts;
    layer_lo_ = layer_lo;
    context_dimensions_ = context_dimensions;
    max_records_ = max_records;
    if (layers < 1 || layer_lo < 0 || experts < 1 || experts > 512 || max_records == 0 ||
        context_dimensions < 0 || context_dimensions > 64) {
        err = "router score trace: invalid geometry or record limit";
        return false;
    }
    file_ = platform::open_file_utf8(path, "wb");
    if (file_ == nullptr) {
        err = "router score trace: cannot open " + path;
        return false;
    }
    started_ = std::chrono::steady_clock::now();
    Header h{};
    std::memcpy(h.magic, "BSROUT01", 8);
    h.version = context_dimensions ? 2 : 1;
    h.record_bytes = sizeof(Record) + (uint32_t) (experts * 2 + context_dimensions) * sizeof(float);
    h.layers = layers_;
    h.experts = experts;
    h.layer_lo = layer_lo;
    h.context_dimensions = context_dimensions;
    h.max_records = max_records;
    h.header_bytes = sizeof(Header);
    if (std::fwrite(&h, sizeof h, 1, file_) != 1) {
        err = "router score trace: cannot write its header";
        close();
        return false;
    }
    return true;
}

void RouterScoreTrace::close() {
    if (file_ == nullptr) return;
    bool failed = std::fflush(file_) != 0;
    failed |= std::fclose(file_) != 0;
    if (failed) basalt::log::warn("basalt deepseek41", "router score trace could not be flushed");
    file_ = nullptr;
    if (capped_) basalt::log::info("basalt deepseek41", "router score trace stopped at %zu records", records_);
}

uint64_t RouterScoreTrace::time_ns() const {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started_).count();
}

void RouterScoreTrace::mark_window() {
    if (file_ != nullptr) window_ns_ = time_ns();
}

bool RouterScoreTrace::write(int layer, int64_t position, int rows, const float* logits, const float* bias, std::string& err,
                             const float* context) {
    if (file_ == nullptr || rows != 1) return true;
    if (layer < 0 || layer >= layers_ || logits == nullptr || bias == nullptr || (context_dimensions_ && context == nullptr)) {
        err = "router score trace: invalid layer, rows or scores";
        return false;
    }
    if (records_ >= max_records_) {
        capped_ = true;
        return true;
    }
    Record r{};
    r.sequence = sequence_++;
    r.position = position;
    r.window_ns = window_ns_;
    r.ready_ns = time_ns();
    r.layer = layer;
    r.rows = (uint32_t) rows;
    const bool ok = std::fwrite(&r, sizeof r, 1, file_) == 1 &&
                    std::fwrite(logits, sizeof(float), (size_t) experts_, file_) == (size_t) experts_ &&
                    std::fwrite(bias, sizeof(float), (size_t) experts_, file_) == (size_t) experts_ &&
                    (!context_dimensions_ || std::fwrite(context, sizeof(float), (size_t) context_dimensions_, file_) ==
                                              (size_t) context_dimensions_);
    if (!ok) {
        err = "router score trace: write failed";
        return false;
    }
    ++records_;
    return true;
}

}  // namespace basalt::models::deepseek41
