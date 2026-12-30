#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"

#include <array>
#include <span>

namespace basalt::models::qwen4exp {

// Borrows the mapped shard. Only the rows selected for this token cross into FP32.
class GgufPle {
public:
    explicit GgufPle(const GgufModel& model) {
        const auto error = kernels::ple_consts_from_meta(model.meta(), constants_);
        if (!error.empty()) throw std::runtime_error(error);
        size_t shard = 0;
        const auto* t = model.find("per_layer_token_embd.weight", &shard);
        if (!t || t->type != 2 || t->shape.size() != 2 || t->shape[0] != width ||
            t->shape[1] > UINT32_MAX || !model.in_bounds(*t, shard))
            throw std::runtime_error("expected Q4_0 PLE with 128 channels");
        for (int h = 0; h < kernels::PLE_N_HEADS; ++h) {
            const auto start = constants_.offset[h], count = constants_.vocab[h];
            if (!count || start >= t->shape[1] || count > t->shape[1] - start)
                throw std::runtime_error("invalid PLE head range");
        }
        data_ = model.shard(shard).tensor_data(*t);
    }

    using Rows = std::array<uint32_t, kernels::PLE_N_HEADS>;
    static constexpr size_t width = 128;
    Rows gather(int32_t token, const std::array<int32_t, 2>& history,
                std::span<float, kernels::PLE_N_HEADS * width> out) const {
        Rows rows;
        kernels::ngram_rows(&token, history.data(), 1, constants_, rows.data());
        for (size_t h = 0; h < rows.size(); ++h) {
            const auto* row = data_ + size_t(rows[h]) * (width / 32 * 18);
            for (size_t b = 0; b < width / 32; ++b)
                dequantize_q4_0(row + b * 18, out.data() + h * width + b * 32);
        }
        return rows;
    }

private:
    kernels::PleConsts constants_{};
    const uint8_t* data_;
};

}  // namespace basalt::models::qwen4exp
