// src/models/qwen4exp/kernels/dense_w8a8.cu - the W8A8 head of a verify window (see dense_tc.hpp).
//
// The window's head input is quantized once, from the float rows, to one int8 scale per token: the dot of a head row
// with a token is one int32 sum over the whole K on the tensor cores and the row's fp32 scale and the token's scale
// meet once, in the epilogue.  The design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight
// scales, per-token activation scales, the scales applied to the accumulator at the end.
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>

namespace basalt::kernels {
namespace {

constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;

// one block a token: the token's scale is its largest magnitude / 127; the codes round once from the float row
__global__ void __launch_bounds__(256) w8a8_quantize_kernel(const float* x, int8_t* xo, float* xs, int n_in, int ncols) {
    const int tok = (int) blockIdx.x;
    pdl_wait();
    if (tok >= ncols) return;
    const float* xr = x + (size_t) tok * n_in;
    __shared__ float red[8];
    float amax = 0.0f;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
    __syncthreads();
    amax = red[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) amax = fmaxf(amax, red[i]);
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (threadIdx.x == 0) xs[tok] = s;
    for (int i = threadIdx.x * 4; i < n_in; i += 1024) {
        const float4 v = *reinterpret_cast<const float4*>(xr + i);
        const int q0 = max(-127, min(127, __float2int_rn(v.x * inv))), q1 = max(-127, min(127, __float2int_rn(v.y * inv))),
                  q2 = max(-127, min(127, __float2int_rn(v.z * inv))), q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<uint32_t*>(xo + (size_t) tok * n_in + i) = (uint32_t) (uint8_t) q0 | ((uint32_t) (uint8_t) q1 << 8) |
                                                                      ((uint32_t) (uint8_t) q2 << 16) | ((uint32_t) (uint8_t) q3 << 24);
    }
}

// one plane a (device, activation buffer): a plane follows its buffer's stream order
struct Plane {
    uint8_t* p = nullptr;
    int n_in = 0, ncols = 0;
};
Plane& scratch_of(const void* key) {
    static std::mutex mu;
    static std::map<std::pair<int, const void*>, Plane> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    Plane& pl = all[{dev, key}];
    uint8_t*& p = pl.p;
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
    cudaThreadExchangeStreamCaptureMode(&mode);
    const bool fail = (!p && cudaMalloc(&p, basalt::prefill::i8::plane_bytes(kMaxTok, kMaxIn)) != cudaSuccess);
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) {
        basalt::log::error("basalt", "w8a8: scratch allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    return pl;
}

}  // namespace

void w8a8_quantize(const float* x, const void* key, int n_in, int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    Plane& pl = scratch_of(key);
    pl.n_in = n_in;
    pl.ncols = ncols;
    launch_pdl(w8a8_quantize_kernel, dim3((unsigned) ncols), dim3(256), (size_t) 0, s, x, (int8_t*) pl.p,
               i8::plane_scales(pl.p, ncols, n_in), n_in, ncols);
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

const float* w8a8_plane_scales_ptr(const void* plane, long long n_out, int n_in) {
    return basalt::prefill::i8::plane_scales(const_cast<void*>(plane), n_out, n_in);
}

void* w8a8_act_plane(const void* key) { return scratch_of(key).p; }

void w8a8_head_slice(const void* codes, const float* scales, int n_in, int n_rows, const void* act_plane, int ncols,
                     float* y, int ld_y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const i8::Segment seg{codes, n_rows, y, ld_y, scales};
    i8::gemm_segmented(&seg, 1, n_in, act_plane, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head_slice: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void w8a8_head_rows(const void* plane, int n_in, int n_out, const int32_t* ids, int n_rows, const void* x_q8_1, int ncols,
                    float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head_rows: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)",
                           n_in, ncols);
        std::exit(1);
    }
    i8::Segment seg{plane, n_rows, y, n_rows, i8::plane_scales(const_cast<void*>(plane), n_out, n_in)};
    seg.row_ids = ids;
    i8::gemv_segmented(&seg, 1, n_in, pl.p, ncols, i8::Epilogue::Store, stream);
}

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    Plane& pl = scratch_of(x_q8_1);
    if (pl.p == nullptr || pl.n_in != n_in || pl.ncols != ncols) {
        basalt::log::error("basalt", "w8a8_head: no int8 plane quantized for this activation buffer (n_in %d, ncols %d)", n_in, ncols);
        std::exit(1);
    }
    uint8_t* act = pl.p;
    const i8::Segment seg{plane, n_out, y, n_out, nullptr};
    i8::gemm_segmented(&seg, 1, n_in, act, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
