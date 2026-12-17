#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

class RouterInputProjection {
public:
    bool open(int inputs, int dimensions, std::string& err);
    void project(const float* input, float* output) const;
    int dimensions() const { return dimensions_; }
    uint64_t seed() const { return 0x425343545831ull; }

private:
    int inputs_ = 0, dimensions_ = 0;
    float scale_ = 0;
    std::vector<float> weights_;
};

class RouterScoreTrace {
public:
    ~RouterScoreTrace() { close(); }
    bool open(const std::string& path, int layers, int experts, int layer_lo, uint64_t max_records, std::string& err,
              int context_dimensions = 0);
    void close();
    bool enabled() const { return file_ != nullptr; }
    bool capped() const { return capped_; }
    size_t records() const { return records_; }
    uint64_t time_ns() const;
    void mark_window();
    bool write(int layer, int64_t position, int rows, const float* logits, const float* bias, std::string& err,
               const float* context = nullptr);

private:
    std::FILE* file_ = nullptr;
    std::chrono::steady_clock::time_point started_;
    uint64_t window_ns_ = 0;
    uint64_t sequence_ = 0, max_records_ = 0;
    int layers_ = 0, experts_ = 0, layer_lo_ = 0, context_dimensions_ = 0;
    size_t records_ = 0;
    bool capped_ = false;
};

}  // namespace basalt::models::deepseek41
