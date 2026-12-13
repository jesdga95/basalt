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
#include "qsa_pooled_store.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

namespace {
__global__ void restore_spare_fp16(float* row, const float* dead) {
    qsa_store_pooled<kA3b.idx_dim>(row, kA3b.idx_dim / 2, threadIdx.x, dead[threadIdx.x]);
}
}  // namespace

cudaError_t qsa_restore_spare(float* dst, const float* dead, int dim, int stride, void* stream) {
    if (!dst || !dead || dim <= 0) return cudaErrorInvalidValue;
    const auto cs = static_cast<cudaStream_t>(stream);
    if (qsa_pooled_fp16(dim, stride)) {
        restore_spare_fp16<<<1, kA3b.idx_dim, 0, cs>>>(dst, dead);
        return cudaGetLastError();
    }
    if (stride < dim) return cudaErrorInvalidValue;
    return cudaMemcpyAsync(dst, dead, std::size_t(dim) * sizeof(float), cudaMemcpyDeviceToDevice, cs);
}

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

}  // namespace basalt::kernels
