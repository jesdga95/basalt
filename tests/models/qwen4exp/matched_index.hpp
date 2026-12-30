#pragma once

#include "basalt/artifact/dequant.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::matched {

inline constexpr unsigned max_context = 8192;
using BlockMask = std::vector<uint8_t>;

// Pooled rows are written in causal order before the chunk's parallel reads.
// Each query sees only its own complete blocks and its unpooled tail.
class Index {
    std::vector<float> wk, wq, pooled;
    std::array<float, 128> kn{}, qn{};

public:
    struct Tail {
        std::array<float, 128> sum{};
        std::array<int32_t, 3> origin{};
    };

private:
    Tail tail;

public:
    template<class Weights>
    Index(const Weights& w, const std::string& prefix, unsigned context) {
        if (context <= 2048) return;
        pooled.resize(context / 4 * 128);
        const auto p = prefix + "indexer.";
        auto matrix = [&](const char* name, unsigned rows, std::vector<float>& dst) {
            dst.resize(rows * 2048);
            dequantize_bf16(w.tensor(p + name, 30, {2048, rows}), dst.data(), int(dst.size()));
        };
        matrix("k_proj.weight", 128, wk);
        matrix("q_proj.weight", 512, wq);
        std::memcpy(kn.data(), w.tensor(p + "k_norm.weight", 0, {128}), sizeof(kn));
        std::memcpy(qn.data(), w.tensor(p + "q_norm.weight", 0, {128}), sizeof(qn));
    }

    void append(const float* input, int position, const int32_t* coords, bool prefill = false);
    BlockMask select(const float* input, int position, const int32_t* coords, bool prefill = false) const;
    Tail checkpoint() const { return tail; }
    void restore(const Tail& saved) { tail = saved; }
};

BlockMask select_blocks(const float* keys, const float* query, int cells);
void project_index(const float* input, const float* weights, float* result, int rows, bool prefill);

}  // namespace basalt::models::qwen4exp::matched
