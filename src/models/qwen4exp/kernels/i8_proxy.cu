// src/models/qwen4exp/kernels/i8_proxy.cu - see include/basalt/models/qwen4exp/kernels/i8_proxy.hpp.
//
// The exact rows repeat i8_gemm.cu's GEMV: an exact int32 dot, then (float) sum * token scale * row scale, each product
// rounded (__fmul_rn), so the rescored logits are the W8A8 head's bits under any build flags.
#include "basalt/models/qwen4exp/kernels/i8_proxy.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kIn = 2048;            // the copy's row width
constexpr int kNb = kIn / 32;        // 32-weight groups a row
constexpr int kVec = kIn / 512;      // a lane's 16-byte runs of a row (lane l: bytes 16 l + 512 j)

static_assert(kI8ProxyMaxRows == px::kMaxCand, "the rescored rows' cap");

// The scratch: every copy row's approximate score, then the tiles' softmax partials.
float* row_scores(void* scratch) { return (float*) scratch; }
float2* tile_parts(void* scratch, int64_t n_cap) { return (float2*) ((float*) scratch + px::tiles(n_cap) * 32); }

// The approximate pass over the 2-bit copy, a tile of 32 rows a block (head_proxy.cuh): every row's score and the
// tile's partial; the map is read after the wait.
__global__ void __launch_bounds__(128) i8_proxy_score_kernel(const uint4* __restrict__ wq, const uint32_t* __restrict__ sc,
                                                            const px::X81* __restrict__ x, int n_rows,
                                                            const int32_t* __restrict__ map, float* __restrict__ scores,
                                                            float2* __restrict__ part) {
    __shared__ px::ScoreShared<kIn> sh;
    const float v = px::tile_scores<kIn, true, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, map);
    if (threadIdx.x >= 32) return;
    px::emit_rows((int) blockIdx.x, v, scores, part);
}

// One thread per 32-weight group: the group's int8 values times the row's scale, fitted into the copy.
__global__ void i8_proxy_pack_kernel(const int8_t* __restrict__ codes, const float* __restrict__ scales,
                                     const int32_t* __restrict__ rows, int64_t row0, int64_t n, uint4* __restrict__ wq,
                                     uint16_t* __restrict__ sc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * kNb) return;
    const int64_t row = row0 + i / kNb;
    const int g = (int) (i % kNb);
    const int64_t wr = rows[row];
    if (wr < 0) return;
    const float s = scales[wr];
    const int8_t* c = codes + (size_t) wr * kIn + (size_t) g * 32;
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = s * (float) c[l];
    px::pack_group<kIn, true>(w, row, g, wq, sc);
}

__device__ __forceinline__ void row_load(const int8_t* __restrict__ w, int lane, int4 (&r)[kVec]) {
#pragma unroll
    for (int j = 0; j < kVec; ++j) r[j] = __ldcs(reinterpret_cast<const int4*>(w + lane * 16 + 512 * j));
}

// One block: the rows within delta of the best approximate score (at most 64) are scored exactly (a warp per row, two
// rows in flight), the exact best is the pick (head_proxy.cuh's collect_rows, pick_rows).
__global__ void __launch_bounds__(512) i8_proxy_final_kernel(const int8_t* __restrict__ codes,
                                                            const float* __restrict__ w_scale,
                                                            const int8_t* act, const float* a_scale, int n_tiles,
                                                            const int32_t* __restrict__ map,
                                                            const float* __restrict__ scores,
                                                            const float2* __restrict__ part, int* __restrict__ out_id,
                                                            float* __restrict__ out_prob, float* __restrict__ out_logit,
                                                            int32_t* __restrict__ out_rows, float delta) {
    __shared__ px::FinalRows f;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    int4 a[kVec];   // the row's W8A8 codes and scale, written by the quantize before (no __restrict__: read after the wait)
#pragma unroll
    for (int j = 0; j < kVec; ++j) a[j] = *reinterpret_cast<const int4*>(act + lane * 16 + 512 * j);
    const float sa = *a_scale;
    const int n = px::collect_rows(f, n_tiles, scores, part, delta);
    if (out_rows && tid <= n) out_rows[tid] = tid == 0 ? n : f.list[tid - 1];
    if (n == 0) {   // every row left out
        if (tid == 0) {
            *out_id = map[0] < 0 ? 0 : map[0];
            *out_prob = 0.0f;
            if (out_logit) *out_logit = __int_as_float(0xff800000);
        }
        return;
    }
    auto id_of = [&](int c) { return max(__ldg(map + f.list[c]), 0); };
    int4 cur[kVec], nxt[kVec];
    if (warp < n) row_load(codes + (size_t) id_of(warp) * kIn, lane, cur);
    for (int c = warp; c < n; c += 16) {
        if (c + 16 < n) row_load(codes + (size_t) id_of(c + 16) * kIn, lane, nxt);
        int s = 0;
#pragma unroll
        for (int j = 0; j < kVec; ++j) {
            s = DP4A(cur[j].x, a[j].x, s);
            s = DP4A(cur[j].y, a[j].y, s);
            s = DP4A(cur[j].z, a[j].z, s);
            s = DP4A(cur[j].w, a[j].w, s);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) f.ex[c] = __fmul_rn(__fmul_rn((float) s, sa), __ldg(w_scale + id_of(c)));
#pragma unroll
        for (int j = 0; j < kVec; ++j) cur[j] = nxt[j];
    }
    __syncthreads();
    const float bv = px::pick_rows(f, n, n_tiles, scores, part, map, out_id, out_prob);
    if (out_logit && tid == 0) *out_logit = bv;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool i8_proxy_supported(int n_in) noexcept { return n_in == kIn; }

size_t i8_proxy_bytes(int n_in, int64_t n_cap) { return px::bytes(n_cap, n_in); }

size_t i8_proxy_scratch_bytes(int64_t n_cap) { return (size_t) px::tiles(n_cap) * (32 * sizeof(float) + sizeof(float2)); }

void i8_proxy_pack(const void* plane, int n_in, int64_t n_out, const int32_t* rows, int64_t row0, int64_t n, void* proxy,
                   int64_t n_cap, void* stream) {
    if (n <= 0) return;
    if (!i8_proxy_supported(n_in) || rows == nullptr || row0 < 0 || row0 + n > n_cap) {
        basalt::log::error("basalt", "i8_proxy_pack: rows [%lld, +%lld) of %lld, n_in %d", (long long) row0, (long long) n,
                           (long long) n_cap, n_in);
        std::exit(1);
    }
    namespace i8 = basalt::prefill::i8;
    const int64_t total = n * kNb;
    i8_proxy_pack_kernel<<<(unsigned) ((total + 127) / 128), 128, 0, (cudaStream_t) stream>>>(
        (const int8_t*) plane, i8::plane_scales(const_cast<void*>(plane), n_out, n_in), rows, row0, n, (uint4*) proxy,
        px::scales(proxy, n_cap, kIn));
    check("i8_proxy_pack");
}

bool i8_proxy_top1(const void* proxy, const void* plane, int n_in, int64_t n_out, const void* x_q8_1, const void* act,
                   int n_rows, int64_t n_cap, const int32_t* map, int32_t* out_id, float* out_prob, void* scratch,
                   void* stream, float* out_logit, float delta, int32_t* out_rows) {
    if (!i8_proxy_supported(n_in) || n_rows <= 0 || n_rows > n_cap || !proxy || !plane || !x_q8_1 || !act || !map ||
        !out_id || !out_prob || !scratch || !(delta >= 0.0f))
        return false;
    namespace i8 = basalt::prefill::i8;
    const cudaStream_t s = (cudaStream_t) stream;
    const int tiles = (int) px::tiles(n_rows);
    float* scores = row_scores(scratch);
    float2* part = tile_parts(scratch, n_cap);
    launch_pdl(i8_proxy_score_kernel, dim3((unsigned) tiles), dim3(128), 0, s, (const uint4*) proxy,
               (const uint32_t*) px::scales(const_cast<void*>(proxy), n_cap, kIn), (const px::X81*) x_q8_1, n_rows, map,
               scores, part);
    launch_pdl(i8_proxy_final_kernel, dim3(1), dim3(512), 0, s, (const int8_t*) plane,
               (const float*) i8::plane_scales(const_cast<void*>(plane), n_out, n_in), (const int8_t*) act,
               (const float*) i8::plane_scales(const_cast<void*>(act), 1, n_in), tiles, map, (const float*) scores,
               (const float2*) part, (int*) out_id, out_prob, out_logit, out_rows, delta);
    check("i8_proxy_top1");
    return true;
}

}  // namespace basalt::kernels
