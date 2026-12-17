// The packed routed experts of NemoChonk Nano.
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace basalt::models::nemochonk {

inline constexpr int kExpertLatent = 768;
inline constexpr int kExpertHidden = 4096;
inline constexpr int kExpertTopK = 10;
inline constexpr int kExpertMatrixBytes = kExpertLatent * kExpertHidden / 2;
inline constexpr int kExpertScaleBytes = kExpertLatent * kExpertHidden / 32;
inline constexpr int kExpertBytes = 2 * (kExpertMatrixBytes + kExpertScaleBytes);

// One token. table[512] points to device or mapped host blobs laid out as
// W1, W1 scales, W2, W2 scales in the checkpoint's row-major MXFP4 format.
// The router provides ten valid ids and their final weights. x and out have
// 768 channels, mid and partial hold ten rows of 4096 and 768 floats.
// Packed weights must be word-aligned, x and mid must be float4-aligned.
void experts(const uint8_t* const* table, const int* ids, const float* weights, const float* x,
             float* mid, float* partial, float* out, cudaStream_t stream);

// Contiguous token-major inputs, workspaces and output with the same per-token
// sizes as experts(). Scratch holds the grouped router entries on device.
size_t experts_scratch_bytes(int n);
void experts_batch(const uint8_t* const* table, const int* ids, const float* weights, const float* x,
                   float* mid, float* partial, float* out, int n, void* scratch, cudaStream_t stream);

}  // namespace basalt::models::nemochonk
