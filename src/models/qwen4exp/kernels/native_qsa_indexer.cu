// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// the qwen4exp graph; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/log.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape runs a copy of this file's code below (its own or one of the same width) and has a case in each entry point");

// the code once for each width it holds: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "native_qsa_indexer_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "native_qsa_indexer_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// Qwen4-35B-A3B's indexer width is Flash-Next's: it runs that copy
static_assert(kA3b.idx_dim == kFlash.idx_dim, "the copy kA3bShape dispatches to has its indexer width");

// the entry points, to the active shape's copy
void native_qsa_indexer_warm() { q4_flash::warm(); }   // both copies are this file's
void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base, const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream, const int32_t* rope_pos_device) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::native_qsa_indexer_append(raw, relative_pos_device, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream, rope_pos_device); break;
        case kA3bShape: q4_flash::native_qsa_indexer_append(raw, relative_pos_device, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream, rope_pos_device); break;
        default: q4_flash::native_qsa_indexer_append(raw, relative_pos_device, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream, rope_pos_device);
    }
}
void native_qsa_indexer_commit_layers(const QsaCommitLayers& a, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::native_qsa_indexer_commit_layers(a, s, scaling, stream); break;
        case kA3bShape: q4_flash::native_qsa_indexer_commit_layers(a, s, scaling, stream); break;
        default: q4_flash::native_qsa_indexer_commit_layers(a, s, scaling, stream);
    }
}
void native_qsa_indexer_commit_seg(const QsaSegCommit& a, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::native_qsa_indexer_commit_seg(a, s, scaling, stream); break;
        case kA3bShape: q4_flash::native_qsa_indexer_commit_seg(a, s, scaling, stream); break;
        default: q4_flash::native_qsa_indexer_commit_seg(a, s, scaling, stream);
    }
}
void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma, float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::native_qsa_indexer_append_batch(raw, n, p0, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream); break;
        case kA3bShape: q4_flash::native_qsa_indexer_append_batch(raw, n, p0, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream); break;
        default: q4_flash::native_qsa_indexer_append_batch(raw, n, p0, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
    }
}

namespace {
// The restore paths' spare row: one thread per dim, each coding `dead[d]` exactly as the append that wrote
// the row did (kv4_e4m3_code - the same intrinsic, so the codes agree bit for bit with the appended ones).
__global__ void indexer_spare_codes_kernel(const float* __restrict__ dead, uint8_t* __restrict__ row, int n) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d < n) row[d] = (uint8_t) kv4_e4m3_code(dead[d]);
}
}  // namespace

void native_qsa_indexer_spare_codes(const float* dead, uint8_t* pooled_fp8_row, int64_t idx_dim, void* stream) {
    if (dead == nullptr || pooled_fp8_row == nullptr || idx_dim < 1 || idx_dim > 65535 * 256 || stream == nullptr) {
        basalt::log::error("basalt", "native_qsa_indexer_spare_codes: bad arguments");
        std::exit(1);   // the kernels' own "unsupported geometry" convention
    }
    indexer_spare_codes_kernel<<<(unsigned) ((idx_dim + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        dead, pooled_fp8_row, (int) idx_dim);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "native_qsa_indexer_spare_codes: %s", cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace basalt::kernels
