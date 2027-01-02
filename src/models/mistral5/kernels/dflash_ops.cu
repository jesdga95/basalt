// src/models/mistral5/kernels/dflash_ops.cu - the block drafter's glue (dflash_ops.hpp).
#include "models/mistral5/kernels/dflash_ops.hpp"

#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 64;
constexpr int kGather = 256;   // gather_rows: threads to a block

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

// one thread per row
__device__ __forceinline__ void dflash_rows_stage(int block, int thread, int32_t* __restrict__ pos, int32_t* __restrict__ tok,
                                                  const RowRuns& runs, int32_t rest) {
    const int r = block * kThreads + thread;
    if (r >= runs.at.row0[runs.at.n]) return;
    const int k = basalt::kernels::seg_of(runs.at, r), i = r - runs.at.row0[k];
    pos[r * 3] = pos[r * 3 + 1] = pos[r * 3 + 2] = (int32_t) (runs.pos0[k] + i);
    if (tok) tok[r] = i == 0 ? runs.first[k] : rest;
}

__global__ void dflash_rows_kernel(int32_t* __restrict__ pos, int32_t* __restrict__ tok, const RowRuns runs, int32_t rest) {
    dflash_rows_stage(blockIdx.x, threadIdx.x, pos, tok, runs, rest);
}

// one thread per 16 bytes
__device__ __forceinline__ void gather_rows_stage(int block, int thread, uint4* __restrict__ dst, const uint4* __restrict__ src,
                                                  const RowList& at, int rows, int64_t width) {
    const int64_t i = (int64_t) block * kGather + thread;
    if (i >= rows * width) return;
    dst[i] = src[at.row[i / width] * width + i % width];
}

__global__ void gather_rows_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, const RowList at, int rows, int64_t width) {
    gather_rows_stage(blockIdx.x, threadIdx.x, dst, src, at, rows, width);
}

// one thread per candidate
__device__ __forceinline__ void map_candidates_stage(int block, int thread, float* __restrict__ lp_rows, int stride, int rows,
                                                     int top, const int32_t* __restrict__ map) {
    const int i = block * kThreads + thread;
    if (i >= rows * top) return;
    float* slot = lp_rows + (size_t) (i / top) * stride + 2 + 2 * (i % top);
    const int32_t id = __float_as_int(*slot);
    if (id >= 0) *slot = __int_as_float(map[id]);
}

__global__ void map_candidates_kernel(float* __restrict__ lp_rows, int stride, int rows, int top, const int32_t* __restrict__ map) {
    map_candidates_stage(blockIdx.x, threadIdx.x, lp_rows, stride, rows, top, map);
}

}  // namespace

void dflash_rows(int32_t* pos, int32_t* tok, const RowRuns& runs, int32_t rest, void* stream) {
    const int rows = runs.at.row0[runs.at.n];
    if (rows <= 0) return;
    dflash_rows_kernel<<<(unsigned) ((rows + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(pos, tok, runs, rest);
    check("dflash_rows");
}

void gather_rows(void* dst, const void* src, const RowList& at, int rows, int64_t bytes, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchCap || bytes % 16 != 0) basalt::throw_runtime("mistral5 gather_rows: %d rows of %lld bytes", rows, (long long) bytes);
    const int64_t width = bytes / 16;
    gather_rows_kernel<<<(unsigned) ((rows * width + kGather - 1) / kGather), kGather, 0, (cudaStream_t) stream>>>(
        static_cast<uint4*>(dst), static_cast<const uint4*>(src), at, rows, width);
    check("gather_rows");
}

void map_candidates(float* lp_rows, int stride, int rows, int top, const int32_t* map, void* stream) {
    if (rows <= 0 || top <= 0) return;
    const int n = rows * top;
    map_candidates_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(lp_rows, stride, rows,
                                                                                                           top, map);
    check("map_candidates");
}

}  // namespace basalt::models::mistral5
