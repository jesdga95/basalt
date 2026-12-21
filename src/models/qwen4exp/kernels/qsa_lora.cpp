#include "basalt/models/qwen4exp/kernels/qsa_lora.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

namespace basalt::core {

QsaLora::~QsaLora() {
    for (const auto& layer : layers_) {
        if (layer.q.data) cudaFree(layer.q.data);
        if (layer.v.data) cudaFree(layer.v.data);
    }
}

bool QsaLora::load(const std::string& file, float scale, const ModelGeometry& g, std::string& err) {
    auto fail = [&](const std::string& why) {
        err = file + ": " + why;
        return false;
    };
    std::unique_ptr<std::FILE, decltype(&std::fclose)> input(basalt::platform::open_file_utf8(file, "rb"), &std::fclose);
    if (!input) return fail("cannot open adapter");
    char magic[8];
    uint32_t version, count;
    auto read = [&](auto& item) { return std::fread(&item, sizeof(item), 1, input.get()) == 1; };
    if (!read(magic) || std::memcmp(magic, "TJLORA01", 8) != 0 || !read(version) || version != 1 ||
        !read(count) || count == 0 || count > 2 * g.n_qsa_layers())
        return fail("bad TJLORA01 header");

    QsaLora pending;
    pending.layers_.resize((size_t) g.n_layers);
    std::vector<float> host;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t layer;
        uint32_t proj, cols, rows, rank;
        float factor;
        if (!read(layer) || !read(proj) || !read(cols) || !read(rows) || !read(rank) || !read(factor))
            return fail("truncated entry header");
        if (layer < 0 || layer >= g.n_layers || !is_qsa_layer(g, layer) || proj > 1)
            return fail("expected a Q or V projection of a full-attention layer");
        const auto width = (proj == 0 ? 2 * g.n_head : g.n_head_kv) * g.head_dim;
        if (cols != g.n_embd || rows != width || rank == 0 || rank > 64 || !std::isfinite(factor * scale))
            return fail("invalid projection dimensions, rank or scale at layer " + std::to_string(layer));
        auto& pair = pending.layers_[(size_t) layer];
        auto& entry = proj == 0 ? pair.q : pair.v;
        if (entry.data) return fail("duplicate projection at layer " + std::to_string(layer));

        host.resize(((size_t) cols + rows) * rank);
        const size_t weights = host.size() * sizeof(float);
        if (std::fread(host.data(), 1, weights, input.get()) != weights)
            return fail("truncated projection weights");
        if (!std::all_of(host.begin(), host.end(), [](float x) { return std::isfinite(x); }))
            return fail("non-finite projection weight");

        entry.in = (int) cols;
        entry.out = (int) rows;
        entry.rank = (int) rank;
        entry.scale = factor * scale;
        const size_t bytes = weights + entry.chunk * rank * sizeof(float);
        cudaError_t rc = cudaMalloc(reinterpret_cast<void**>(&entry.data), bytes);
        if (rc == cudaSuccess) rc = device_copy(entry.data, host.data(), weights, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) return fail(cudaGetErrorString(rc));
        pending.bytes_ += bytes;
    }
    if (std::fgetc(input.get()) != EOF || std::ferror(input.get())) return fail("invalid end of adapter");
    layers_.swap(pending.layers_);
    bytes_ = pending.bytes_;
    return true;
}

}  // namespace basalt::core
