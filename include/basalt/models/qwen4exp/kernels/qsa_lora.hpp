#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

struct ModelGeometry;

// Each projection owns its scratch rows. Q and V may run on different streams in the same graph.
struct QsaLoraProjection {
    static constexpr int chunk = 512;
    int in = 0, out = 0, rank = 0;
    float scale = 0.0f;
    float* data = nullptr;   // contiguous device A[rank,in], B[out,rank], scratch[chunk,rank]

    bool active() const { return data && scale != 0.0f; }
    void add(const float* x, float* y, int rows, void* stream) const;
    void add(const uint16_t* x_half, float* y, int rows, void* stream) const;
    void add_bf16(const uint16_t* x_half, uint16_t* y_bf16, int rows, void* stream) const;
};

struct QsaLoraLayer {
    QsaLoraProjection q, v;
};

class QsaLora {
public:
    QsaLora() = default;
    ~QsaLora();
    QsaLora(const QsaLora&) = delete;
    QsaLora& operator=(const QsaLora&) = delete;

    bool load(const std::string& file, float scale, const ModelGeometry& g, std::string& err);
    const QsaLoraLayer* layers() const { return layers_.data(); }
    uint64_t bytes() const { return bytes_; }

private:
    std::vector<QsaLoraLayer> layers_;
    uint64_t bytes_ = 0;
};

}  // namespace basalt::core
