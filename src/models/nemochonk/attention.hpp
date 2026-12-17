// Single-token NoPE multi-query attention and the sparse indexer's top-2048 selection.
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

size_t attention_scratch_bytes(int capacity);

// pos is the zero-based device position. bucket is a power of two bounding
// pos + 1, capped at capacity. Cache one BF16 row [K256, V256, IK128] per token.
// q and out have 16 x 256 floats. iq (4 x 128) and raw iw (4) are only
// needed for bucket > 2048. ik is post-LayerNorm and needed at every step.
// Align iq as float4. Allocate scratch once per stream, aligned as for cudaMalloc.
void attention(const int* pos, int capacity, int bucket, const float* q, const float* k, const float* v,
               const float* iq, const float* ik, const float* iw, uint16_t* cache, void* scratch, float* out,
               cudaStream_t stream, int n = 1);

}  // namespace basalt::models::nemochonk
