// Q6_K quantization follows ggml_quants.c (MIT, Copyright (c) 2023-2026 The ggml authors, see THIRD_PARTY_LICENSES).
#include "basalt/kernels/lora_merge.hpp"
#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"

namespace basalt::kernels {
namespace {

constexpr int kCols = 8192;
constexpr int kRows = 512;
constexpr int kRank = 64;
constexpr size_t kBlasBytes = 4 << 20;
constexpr size_t kScratch = kBlasBytes + (kCols * kRows + kCols * kRank + kRows * kRank) * sizeof(float) + sizeof(int);
static_assert(kScratch <= (32 << 20));

__device__ int q6_code(float x) {
    return max(-32, min(31, __float2int_rn(x)));
}

__device__ float q6_group(const float* x, int* codes) {
    float peak = 0;
    for (int i = 0; i < 16; ++i)
        if (fabsf(x[i]) > fabsf(peak)) peak = x[i];
    if (fabsf(peak) < 1e-15f) {
        for (int i = 0; i < 16; ++i) codes[i] = 0;
        return 0;
    }
    float best = 0, scale = 0;
    // The ggml fit starts at the signed peak, then tries the surrounding inverse scales in order.
    for (int trial = 0; trial < 19; ++trial) {
        const int shift = trial == 0 ? 0 : trial <= 9 ? trial - 10 : trial - 9;
        const float inv = -(32 + 0.1f * shift) / peak;
        float sumlx = 0, suml2 = 0;
        int trial_codes[16];
        for (int i = 0; i < 16; ++i) {
            const int q = q6_code(inv * x[i]);
            const float w = x[i] * x[i];
            sumlx += w * x[i] * q;
            suml2 += w * q * q;
            trial_codes[i] = q + 32;
        }
        if (trial == 0 || (suml2 > 0 && sumlx * sumlx > best * suml2)) {
            scale = suml2 ? sumlx / suml2 : 0;
            best = scale * sumlx;
            for (int i = 0; i < 16; ++i) codes[i] = trial_codes[i];
        }
    }
    return scale;
}

__device__ void merge_q6_block(block_q6_K& block, const float* delta, int* invalid) {
    __shared__ float x[256], groups[16], inv;
    __shared__ int codes[256];
    const int lane = threadIdx.x;
    const int half = lane / 128, quarter = lane / 32 % 4, pos = lane % 32;
    const int low = half * 64 + (quarter % 2) * 32 + pos;
    const int high = half * 32 + pos;
    const int code = ((block.ql[low] >> (4 * (quarter / 2))) & 15) |
                     (((block.qh[high] >> (2 * quarter)) & 3) << 4);
    const float value = __half2float(block.d) * block.scales[lane / 16] * (code - 32) + delta[lane];
    if (__syncthreads_or(!isfinite(value) || fabsf(value) > 65504.0f * 128.0f * 32.0f)) {
        if (lane == 0) atomicExch(invalid, 1);
        return;
    }
    x[lane] = value;
    __syncthreads();
    if (lane < 16) groups[lane] = q6_group(x + lane * 16, codes + lane * 16);
    __syncthreads();
    if (lane == 0) {
        float peak = 0;
        for (float s : groups)
            if (fabsf(s) > fabsf(peak)) peak = s;
        inv = fabsf(peak) < 1e-15f ? 0.0f : -128.0f / peak;
        block.d = __float2half_rn(inv == 0.0f ? 0.0f : 1.0f / inv);
    }
    __syncthreads();
    const float block_scale = __half2float(block.d);
    if (!isfinite(block_scale)) {
        if (lane == 0) atomicExch(invalid, 1);
        return;
    }
    if (lane < 16) block.scales[lane] = (int8_t) min(127, __float2int_rn(inv * groups[lane]));
    __syncthreads();
    const float d = block_scale * block.scales[lane / 16];
    if (inv == 0.0f) codes[lane] = 0;
    else if (d != 0.0f) codes[lane] = q6_code(value / d) + 32;
    __syncthreads();
    if (lane < 64) {
        const int i = (lane / 32) * 128 + pos;
        const int a = codes[i], b = codes[i + 32], c = codes[i + 64], e = codes[i + 96];
        const int low_base = (lane / 32) * 64 + pos;
        block.ql[low_base] = (a & 15) | ((c & 15) << 4);
        block.ql[low_base + 32] = (b & 15) | ((e & 15) << 4);
        block.qh[lane] = (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((e >> 4) << 6);
    }
}

__device__ void merge_q8_block(block_q8_0& block, const float* delta, int* invalid) {
    const int lane = threadIdx.x;
    const float value = __half2float(block.d) * block.qs[lane] + delta[lane];
    constexpr unsigned mask = 0xffffffffu;
    if (__any_sync(mask, !isfinite(value) || fabsf(value) > 65504.0f * 127.0f)) {
        if (lane == 0) atomicExch(invalid, 1);
        return;
    }
    float peak = fabsf(value);
    for (int step = 16; step > 0; step /= 2) peak = fmaxf(peak, __shfl_xor_sync(mask, peak, step));
    const float d = peak / 127.0f;
    const float inv = d == 0.0f ? 0.0f : 1.0f / d;
    block.qs[lane] = (int8_t) roundf(value * inv);
    if (lane == 0) block.d = __float2half_rn(d);
}

template<typename Block, int Width>
__global__ void requantize(Block* weights, int stride, const float* delta, int blocks_per_row, int* invalid) {
    auto& block = weights[(size_t) blockIdx.y * stride + blockIdx.x];
    const auto* values = delta + ((size_t) blockIdx.y * blocks_per_row + blockIdx.x) * Width;
    if constexpr (Width == 256) merge_q6_block(block, values, invalid);
    else merge_q8_block(block, values, invalid);
}

bool cuda_ok(cudaError_t status, const char* action, std::string& err) {
    if (status == cudaSuccess) return true;
    err = std::string(action) + ": " + cudaGetErrorString(status);
    return false;
}

bool blas_ok(cublasStatus_t status, const char* action, std::string& err) {
    if (status == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(action) + ": " + cublasGetStatusString(status);
    return false;
}

} // namespace

LoraMerger::~LoraMerger() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (stream_) cudaStreamDestroy(stream_);
    if (scratch_) cudaFree(scratch_);
}

size_t LoraMerger::scratch_bytes() { return kScratch; }

bool LoraMerger::open(std::string& err) {
    if (!cuda_ok(cudaMalloc(&scratch_, kScratch), "allocating LoRA scratch", err) ||
        !cuda_ok(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "creating LoRA stream", err))
        return false;
    cublasHandle_t blas = nullptr;
    if (!blas_ok(cublasCreate(&blas), "creating LoRA cuBLAS handle", err)) return false;
    blas_ = blas;
    return blas_ok(cublasSetStream(blas, stream_), "setting LoRA cuBLAS stream", err) &&
           blas_ok(cublasSetWorkspace(blas, scratch_, kBlasBytes), "setting LoRA cuBLAS workspace", err) &&
           blas_ok(cublasSetMathMode(blas, CUBLAS_PEDANTIC_MATH), "setting LoRA FP32 math mode", err);
}

bool LoraMerger::merge(void* weights, int type, int in, int out, const LoraMergeTerm* terms, size_t count,
                       std::string& err) {
    const int width = type == GGML_TYPE_Q6_K ? 256 : 32;
    if (!weights || (type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0) || in <= 0 || in % width || out <= 0) {
        err = "invalid native LoRA merge target";
        return false;
    }
    bool active = false;
    for (size_t i = 0; i < count; ++i) {
        const auto& t = terms[i];
        if (t.scale == 0.0f) continue;
        if (!t.a || !t.b || t.rank <= 0 || !std::isfinite(t.scale)) {
            err = "invalid LoRA merge factor";
            return false;
        }
        active = true;
    }
    if (!active) return true;
    if (!blas_) { err = "LoRA merge workspace is closed"; return false; }
    auto* delta = reinterpret_cast<float*>(static_cast<char*>(scratch_) + kBlasBytes);
    float* a = delta + kCols * kRows;
    float* b = a + kCols * kRank;
    auto* invalid = reinterpret_cast<int*>(b + kRows * kRank);
    auto run = [&] {
        if (!cuda_ok(cudaMemsetAsync(invalid, 0, sizeof(int), stream_), "clearing LoRA status", err)) return false;
        for (int row = 0; row < out;) {
            const int rows = (std::min)(out - row, kRows);
            for (int col = 0; col < in;) {
                const int cols = (std::min)(in - col, kCols);
                float beta = 0.0f;
                for (size_t i = 0; i < count; ++i) {
                    const auto& t = terms[i];
                    if (t.scale == 0.0f) continue;
                    for (int k = 0; k < t.rank;) {
                        const int rank = (std::min)(t.rank - k, kRank);
                        if (!cuda_ok(cudaMemcpy2DAsync(a, (size_t) cols * 4, t.a + (size_t) k * in + col,
                                                      (size_t) in * 4, (size_t) cols * 4, rank,
                                                      cudaMemcpyHostToDevice, stream_), "uploading LoRA A", err) ||
                            !cuda_ok(cudaMemcpy2DAsync(b, (size_t) rank * 4, t.b + (size_t) row * t.rank + k,
                                                      (size_t) t.rank * 4, (size_t) rank * 4, rows,
                                                      cudaMemcpyHostToDevice, stream_), "uploading LoRA B", err) ||
                            !blas_ok(cublasSgemm((cublasHandle_t) blas_, CUBLAS_OP_N, CUBLAS_OP_N, cols, rows,
                                                 rank, &t.scale, a, cols, b, rank, &beta, delta, cols),
                                     "accumulating LoRA tile", err))
                            return false;
                        beta = 1.0f;
                        k += rank;
                    }
                }
                const int stride = in / width;
                const dim3 grid(cols / width, rows);
                const size_t start = (size_t) row * stride + col / width;
                if (width == 256)
                    requantize<block_q6_K, 256><<<grid, 256, 0, stream_>>>(
                        static_cast<block_q6_K*>(weights) + start, stride, delta, grid.x, invalid);
                else
                    requantize<block_q8_0, 32><<<grid, 32, 0, stream_>>>(
                        static_cast<block_q8_0*>(weights) + start, stride, delta, grid.x, invalid);
                if (!cuda_ok(cudaGetLastError(), "launching LoRA requantization", err)) return false;
                col += cols;
            }
            row += rows;
        }
        int bad = 0;
        if (!cuda_ok(cudaMemcpyAsync(&bad, invalid, sizeof bad, cudaMemcpyDeviceToHost, stream_),
                     "reading LoRA status", err) ||
            !cuda_ok(cudaStreamSynchronize(stream_), "finishing LoRA merge", err))
            return false;
        if (bad) { err = "LoRA merge produced non-finite or out-of-range weights"; return false; }
        return true;
    };
    if (run()) return true;
    cudaStreamSynchronize(stream_);   // queued uploads must finish before the caller releases the factors
    return false;
}

} // namespace basalt::kernels
