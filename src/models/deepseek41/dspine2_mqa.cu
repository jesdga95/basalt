// src/models/deepseek41/dspine2_mqa.cu - the keys of a DSpine2 stage (see dspine2_kernels.hpp).  A stage attends the
// target's window rows plus the drafter's own latents, the selected layer-20 rows, and the block's own rows.  Every
// row is decoded once per block into fp16, which holds each of them exactly but the window sums, and sparse_mqa then
// reads them as its F16 caches for all slots and heads.
#include "models/deepseek41/dspine2_kernels.hpp"

#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/throw.hpp"
#include "kernels/cache_rows.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <string>

namespace basalt::models::deepseek41 {
namespace {

static_assert(kDspine2Latent == kLatent && kDspine2Win == kWindow && kDspine2Ring == kWindowSlots);

constexpr int kRopePairs32 = kAttnRopeDim / 2;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float bf16f(uint32_t b) { return __uint_as_float(b << 16); }

/// The nearest bf16, ties to even.
__device__ __forceinline__ uint16_t to_bf16(float v) {
    const uint32_t b = __float_as_uint(v);
    return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

// Two rows a block, four values a thread.
__global__ void __launch_bounds__(256)
k_win_keys(const Dspine2KeySegs segs, int cap_slots, __half* __restrict__ out) {
    const int r = blockIdx.x * 2 + (threadIdx.x >> 7), i = threadIdx.x & 127;
    const int l = blockIdx.y, s = blockIdx.z;
    const Dspine2KeySeg& g = segs.s[s];
    if (r >= g.n) return;
    const int64_t p = g.start + r;
    const uint8_t* row = g.win[l] + (size_t) (p % g.win_cap) * kWinRowBytes;
    float k[4];
    rows::fp8_values<4>(reinterpret_cast<const uint32_t*>(row)[i], row[kLatent + (i >> 3)], k);
    if ((g.own_mask[r >> 5] >> (r & 31)) & 1u) {
        const uint16_t* own = g.own + ((size_t) l * kWindowSlots + (size_t) (p % kWindowSlots)) * kLatent;
        const uint2 o = reinterpret_cast<const uint2*>(own)[i];
        k[0] += bf16f(o.x & 0xffffu);
        k[1] += bf16f(o.x >> 16);
        k[2] += bf16f(o.y & 0xffffu);
        k[3] += bf16f(o.y >> 16);
    }
    const __half2 a = __floats2half2_rn(k[0], k[1]), b = __floats2half2_rn(k[2], k[3]);
    __half* dst = out + ((size_t) (l * cap_slots + s) * kWindow + r) * kLatent;
    reinterpret_cast<uint2*>(dst)[i] =
        make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// Four rows a block, eight values a thread.
__global__ void __launch_bounds__(256)
k_glob_keys(const Dspine2KeySegs segs, int rows_per_slot, __half* __restrict__ out, int32_t* __restrict__ sel) {
    const int j = blockIdx.x * 4 + (threadIdx.x >> 6), i = threadIdx.x & 63;
    const int s = blockIdx.y;
    const Dspine2KeySeg& g = segs.s[s];
    const int32_t id = g.ids ? g.ids[j] : -1;
    const bool ok = id >= 0 && id < g.limit;
    if (i < rows_per_slot) sel[(size_t) (s * rows_per_slot + i) * kDspine2Sel + j] = ok ? s * kDspine2Sel + j : -1;
    if (!ok) return;
    const uint8_t* row = g.glob + (size_t) id * kCompRowBytes;
    float k[8];
    rows::fp4_values<8>(reinterpret_cast<const uint32_t*>(row)[i], row[kLatent / 2 + (i >> 1)], k);
    uint32_t w[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const __half2 h = __floats2half2_rn(k[2 * q], k[2 * q + 1]);
        w[q] = *reinterpret_cast<const uint32_t*>(&h);
    }
    reinterpret_cast<uint4*>(out + ((size_t) s * kDspine2Sel + j) * kLatent)[i] = make_uint4(w[0], w[1], w[2], w[3]);
}

// The thread's value of rope(rms_norm(raw) * w * w2) for one row of 512 a block, a thread a value.
__device__ __forceinline__ float latent_value(float v, float w, float eps, int64_t pos, const RopeTable& rope,
                                              float* __restrict__ sh, float* __restrict__ red) {
    const int c = threadIdx.x;
    float ss = v * v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((c & 31) == 0) red[c >> 5] = ss;
    __syncthreads();
    ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kLatent / 32; ++i) ss += red[i];
    const float y = v * (1.0f / sqrtf(ss / kLatent + eps)) * w;
    const int r = c - kAttnNopeDim;
    if (r >= 0) sh[r] = y;
    __syncthreads();
    if (r < 0) return y;
    const int p = r >> 1;
    float sn, cs;
    sincosf((float) pos * rope.step[p], &sn, &cs);
    sn *= rope.mscale;
    cs *= rope.mscale;
    const float x0 = sh[2 * p], x1 = sh[2 * p + 1];
    return (r & 1) ? x0 * sn + x1 * cs : x0 * cs - x1 * sn;
}

__global__ void __launch_bounds__(kDspine2Latent)
k_own_rows(const float* __restrict__ raw, const float* __restrict__ norm_w, const float* __restrict__ gate, int64_t pos0,
           float eps, RopeTable rope, uint16_t* __restrict__ ring) {
    __shared__ float sh[2 * kRopePairs32], red[kLatent / 32];
    const int t = blockIdx.x, c = threadIdx.x;
    const int64_t p = pos0 + t;
    const float v = latent_value(raw[(size_t) t * kLatent + c], norm_w[c] * gate[c], eps, p, rope, sh, red);
    ring[(size_t) (p % kWindowSlots) * kLatent + c] = to_bf16(v);
}

__global__ void __launch_bounds__(kDspine2Latent)
k_block_keys(const float* __restrict__ raw, const float* __restrict__ norm_w, const int32_t* __restrict__ pos,
             int rows_per_slot, float eps, RopeTable rope, __half* __restrict__ comp) {
    __shared__ float sh[2 * kRopePairs32], red[kLatent / 32];
    const int r = blockIdx.x, c = threadIdx.x;
    const float v = latent_value(raw[(size_t) r * kLatent + c], norm_w[c], eps, pos[r], rope, sh, red);
    // put_fp8's rounding and its value back
    const float s = rows::pow2_ceil(fmaxf(rows::group_amax(v, 32), 1e-4f) * (1.0f / 448.0f));
    const float q = rows::e4m3_value(rows::e4m3_code(fminf(fmaxf(v / s, -448.0f), 448.0f))) * s;
    const size_t row = (size_t) (r / rows_per_slot) * kDspine2Sel + kDspine2Union + r % rows_per_slot;
    comp[row * kLatent + c] = __float2half_rn(q);
}

// One block: a thread a row of idx32.
__global__ void __launch_bounds__(kTopK)
k_union(const int32_t* __restrict__ idx36, const int32_t* __restrict__ idx32, int32_t* __restrict__ out) {
    __shared__ int32_t a[kTopK];
    __shared__ int cnt[kTopK / 32];
    constexpr int kExtra = kDspine2Union - kTopK;
    const int i = threadIdx.x, lane = i & 31, w = i >> 5;
    const int32_t v36 = idx36[i], v = idx32[i];
    a[i] = v36;
    out[i] = v36;
    if (i < kExtra) out[kTopK + i] = -1;
    __syncthreads();
    bool fresh = v >= 0;
    for (int j = 0; j < kTopK; ++j) fresh = fresh && a[j] != v;
    const uint32_t m = __ballot_sync(0xffffffffu, fresh);
    if (lane == 0) cnt[w] = __popc(m);
    __syncthreads();
    int at = __popc(m & ((1u << lane) - 1u));
    for (int j = 0; j < w; ++j) at += cnt[j];
    if (fresh && at < kExtra) out[kTopK + at] = v;
}

}  // namespace

void dspine2_win_keys(const Dspine2KeySegs& segs, int n_slots, int cap_slots, uint16_t* win, void* stream) {
    if (n_slots < 1 || n_slots > cap_slots || cap_slots > kDspine2Slots)
        basalt::throw_invalid("dspine2_win_keys: slots");
    k_win_keys<<<dim3(kWindow / 2, 3, n_slots), 256, 0, (cudaStream_t) stream>>>(segs, cap_slots,
                                                                                 reinterpret_cast<__half*>(win));
    check("dspine2_win_keys");
}

void dspine2_glob_keys(const Dspine2KeySegs& segs, int n_slots, int rows_per_slot, uint16_t* comp, int32_t* sel,
                       void* stream) {
    if (n_slots < 1 || n_slots > kDspine2Slots || rows_per_slot < 1 || rows_per_slot > kDspine2Block)
        basalt::throw_invalid("dspine2_glob_keys: shape");
    k_glob_keys<<<dim3(kDspine2Union / 4, n_slots), 256, 0, (cudaStream_t) stream>>>(
        segs, rows_per_slot, reinterpret_cast<__half*>(comp), sel);
    check("dspine2_glob_keys");
}

void dspine2_own_rows(const float* raw, const float* norm_w, const float* gate, int64_t pos0, int n_rows, float eps,
                      const RopeTable& rope, uint16_t* ring, void* stream) {
    k_own_rows<<<n_rows, kLatent, 0, (cudaStream_t) stream>>>(raw, norm_w, gate, pos0, eps, rope, ring);
    check("dspine2_own_rows");
}

void dspine2_block_keys(const float* raw, const float* norm_w, const int32_t* pos, int n_slots, int rows, float eps,
                        const RopeTable& rope, uint16_t* comp, void* stream) {
    k_block_keys<<<n_slots * rows, kLatent, 0, (cudaStream_t) stream>>>(raw, norm_w, pos, rows, eps, rope,
                                                                        reinterpret_cast<__half*>(comp));
    check("dspine2_block_keys");
}

void dspine2_union(const int32_t* idx36, const int32_t* idx32, int32_t* out, void* stream) {
    k_union<<<1, kTopK, 0, (cudaStream_t) stream>>>(idx36, idx32, out);
    check("dspine2_union");
}

void dspine2_preload_key_kernels() {
    cudaFuncAttributes a{};
    (void) cudaFuncGetAttributes(&a, k_win_keys);
    (void) cudaFuncGetAttributes(&a, k_glob_keys);
    (void) cudaFuncGetAttributes(&a, k_own_rows);
    (void) cudaFuncGetAttributes(&a, k_block_keys);
    (void) cudaFuncGetAttributes(&a, k_union);
}

}  // namespace basalt::models::deepseek41
