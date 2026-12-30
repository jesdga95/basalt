#pragma once

#include "basalt/core/token_mixture.hpp"
#include "basalt/kernels/elementwise.hpp"

namespace basalt::kernels {

// Gather, scale and accumulate on the same stream, with one spare row for the alternate embeddings.
template<class Gather>
bool mix_token_rows(core::TokenMixtures rows, int64_t first, int64_t width, float* embeddings, float* scratch,
                    void* stream, Gather gather) {
    return core::mix_token_rows(rows, first, width, embeddings, scratch, gather,
        [&](float* x, float w) { scale_inplace(x, width, w, stream); },
        [&](float* x, const float* y) { add_inplace(x, y, width, stream); });
}

}  // namespace basalt::kernels
