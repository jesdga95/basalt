#pragma once

#include "basalt/artifact/gguf_reader.hpp"

namespace basalt::models::qwen4exp {

// Validate split GGUF tensors once and keep their original packed layout on the device.
template<class Arena>
class GgufWeights {
public:
    using Slice = typename Arena::Slice;
    struct Matrix {
        Slice data;
        uint32_t inner, cols;
    };

    GgufWeights(Arena& arena, const GgufModel& model, uint64_t alignment)
        : arena_(arena), model_(model), alignment_(alignment) {}

    const uint8_t* tensor(const std::string& name, uint32_t type, const std::vector<uint64_t>& shape) const {
        size_t shard = 0;
        const auto* t = model_.find(name, &shard);
        if (!t || t->type != type || t->shape != shape || !model_.in_bounds(*t, shard))
            throw std::runtime_error("invalid Qwen4 tensor " + name);
        return model_.shard(shard).tensor_data(*t);
    }

    Slice upload(const void* src, uint64_t bytes) const {
        auto slice = arena_.allocate(bytes, alignment_);
        arena_.upload(slice, src, bytes);
        return slice;
    }

    Matrix q8(const std::string& name, uint32_t inner, uint32_t cols) const {
        const auto* data = tensor(name, 8, {inner, cols});
        return {upload(data, uint64_t(inner / 32) * 34 * cols), inner, cols};
    }

protected:
    Arena& arena_;

private:
    const GgufModel& model_;
    uint64_t alignment_;
};

}  // namespace basalt::models::qwen4exp
