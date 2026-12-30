#pragma once

#include "matched_index.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::models::qwen4exp::matched {

// GDN and PLE have 8192 channels. Mixers and experts use shorter rows.
void silu_channels(float* x, int size = 8192);

inline void expert_swiglu(float* gate, const float* up) {
    silu_channels(gate, 512);
    for (int i = 0; i < 512; ++i) gate[i] *= up[i];
}

// Keys are contiguous per position, values per channel. Append before reading a chunk.
void append_kv(const float* kv, float* cache, int position, const float* kn, const int32_t* coords, int context);
void attend(float* query, const float* cache, float* output, int position, const float* qn, bool prefill,
            const int32_t* coords, int context, const BlockMask& mask);

// Replace projected key and incoming residual with gated values and their convolution.
void update(float* k, float* q, const float* v, std::size_t position, const float* kn, const float* qn,
            const float* cn, const float* filter, float* history);

}  // namespace basalt::models::qwen4exp::matched
