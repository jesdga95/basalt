// NoPE multi-query attention and the sparse indexer's top-2048 selection.
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

// E4M3 K and V with four FP32 scales, followed by E4M3 IK and its FP32 scale.
inline constexpr int fp8_row_bytes = 528 + 132;

size_t attention_scratch_bytes(int capacity);

// Fill or replace just the cache rows, with no attention output.
void attention_store(const int* pos, const float* k, const float* v, const float* ik,
                     uint16_t* cache, int n, cudaStream_t stream);

// pos is the zero-based device position. bucket is a power of two bounding
// pos + 1, capped at capacity. Each cache row has 640 BF16 elements by default,
// or fp8_row_bytes bytes with fp8 enabled. The base must be word-aligned.
// q and out have 16 x 256 floats. iq (4 x 128) and raw iw (4) are only
// needed for bucket > 2048. ik is post-LayerNorm and needed at every step.
// Align iq as float4. Allocate scratch once per stream, aligned as for cudaMalloc.
void attention(const int* pos, int capacity, int bucket, const float* q, const float* k, const float* v,
               const float* iq, const float* ik, const float* iw, uint16_t* cache, void* scratch, float* out,
               cudaStream_t stream, int n = 1, bool fp8 = false);

}  // namespace basalt::models::nemochonk
