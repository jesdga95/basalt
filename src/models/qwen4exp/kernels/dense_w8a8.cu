// src/models/qwen4exp/kernels/dense_w8a8.cu - W8A8 dense projections of a wide verify window (see dense_tc.hpp).
//
// The decode window's activations arrive as q8_1 blocks (a scale per 32 values).  Here a token takes one scale for all
// its values (the largest block scale, the codes rescaled to it), so the dot of a row with a token is one int32 sum over
// the whole K on the tensor cores and the weight row's fp32 scale and the token's scale meet once, in the epilogue.  The
// design follows NInfer's row-scaled W8A8 projection (Apache-2.0): per-row weight scales, per-token activation scales,
// the scales applied to the accumulator at the end.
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

constexpr int kQ81B = 36;       // bytes of a q8_1 block: half2 (d, d * sum), 32 codes
constexpr int kMaxTok = 1024;   // columns a call takes in one scratch
constexpr int kMaxIn = 8192;

// one warp a token: the token's scale is its largest block scale; the codes are rescaled to it
__global__ void __launch_bounds__(32) w8a8_repack_kernel(const uint8_t* x, int8_t* xo, float* xs, int nb32, int ncols) {
    const int warp = (int) blockIdx.x, lane = threadIdx.x & 31;
    pdl_wait();
    if (warp >= ncols) return;
    const uint8_t* xr = x + (size_t) warp * nb32 * kQ81B;
    float dmax = 0.0f;
    for (int b = lane; b < nb32; b += 32) dmax = fmaxf(dmax, fabsf(__half2float(*reinterpret_cast<const __half*>(xr + (size_t) b * kQ81B))));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, o));
    const float inv = dmax > 0.0f ? 1.0f / dmax : 0.0f;
    if (lane == 0) xs[warp] = dmax;
    const int nw = nb32 * 9;
    for (int w = lane; w < nw; w += 32) {
        const int b = w / 9, j = w - b * 9;
        if (j == 0) continue;
        const float f = __half2float(*reinterpret_cast<const __half*>(xr + (size_t) b * kQ81B)) * inv;
        const uint32_t v = *reinterpret_cast<const uint32_t*>(xr + (size_t) w * 4);
        uint32_t o = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = (int) (int8_t) (uint8_t) (v >> (8 * i));
            const int q = max(-127, min(127, __float2int_rn((float) c * f)));
            o |= ((uint32_t) (uint8_t) (int8_t) q) << (8 * i);
        }
        *reinterpret_cast<uint32_t*>(xo + (size_t) warp * nb32 * 32 + (size_t) b * 32 + (size_t) (j - 1) * 4) = o;
    }
}

// a warp a row: Q8_0 blocks (fp16 scale, 32 codes) to codes of one row scale (the row's largest value / 127)
__global__ void __launch_bounds__(256) w8a8_from_q80_kernel(const uint8_t* q, int8_t* codes, float* scales, int nb32, long long rows) {
    const long long row = (long long) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint8_t* r = q + (size_t) row * nb32 * 34;
    float amax = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = r + (size_t) b * 34;
        const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
        int m = 0;
        for (int i = 0; i < 32; ++i) m = max(m, abs((int) (int8_t) blk[2 + i]));
        amax = fmaxf(amax, fabsf(d) * (float) m);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float s = amax / 127.0f, inv = s > 0.0f ? 1.0f / s : 0.0f;
    if (lane == 0) scales[row] = s;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = r + (size_t) b * 34;
        const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
        for (int i = 0; i < 32; ++i)
            codes[(size_t) row * nb32 * 32 + (size_t) b * 32 + i] =
                (int8_t) max(-127, min(127, __float2int_rn(d * (float) (int8_t) blk[2 + i] * inv)));
    }
}

// one scratch a (device, stream): the streams of a decode window overlap
uint8_t* scratch_of(cudaStream_t s) {
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, uint8_t*> all;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    uint8_t*& p = all[{dev, s}];
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;   // the first call may come inside a graph capture
    cudaThreadExchangeStreamCaptureMode(&mode);
    const bool fail = !p && cudaMalloc(&p, basalt::prefill::i8::plane_bytes(kMaxTok, kMaxIn)) != cudaSuccess;
    cudaThreadExchangeStreamCaptureMode(&mode);
    if (fail) {
        basalt::log::error("basalt", "dense_w8a8: scratch allocation failed (%s)", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    return p;
}

}  // namespace

bool dense_w8a8_supported(int n_in, int ncols, int n_out0, int n_out1, const void* w0, const void* w1, const void* x) noexcept {
    return n_in > 0 && n_in % 128 == 0 && n_in <= kMaxIn && ncols >= 1 && ncols <= kMaxTok && n_out0 % 128 == 0 &&
           (w1 == nullptr || n_out1 % 128 == 0) && ((uintptr_t) w0 & 15) == 0 && (w1 == nullptr || ((uintptr_t) w1 & 15) == 0) &&
           ((uintptr_t) x & 3) == 0;
}

void dense_w8a8(const void* w0, float* y0, int n_out0, const void* w1, float* y1, int n_out1, const void* x_q8_1, int n_in,
                int ncols, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    uint8_t* plane = scratch_of(s);
    launch_pdl(w8a8_repack_kernel, dim3((unsigned) ncols), dim3(32), (size_t) 0, s, (const uint8_t*) x_q8_1,
               (int8_t*) plane, i8::plane_scales(plane, ncols, n_in), n_in / 32, ncols);
    i8::Segment seg[2];
    seg[0] = {w0, n_out0, y0, n_out0, nullptr};
    int nseg = 1;
    if (w1) seg[nseg++] = {w1, n_out1, y1, n_out1, nullptr};
    i8::gemm_segmented(seg, nseg, n_in, plane, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "dense_w8a8: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

std::size_t w8a8_plane_bytes(long long n_out, int n_in) { return basalt::prefill::i8::plane_bytes(n_out, n_in); }

void w8a8_from_q80(const void* q80_rows, int n_in, long long n_out, void* plane, void* stream) {
    namespace i8 = basalt::prefill::i8;
    w8a8_from_q80_kernel<<<(unsigned) ((n_out + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        (const uint8_t*) q80_rows, (int8_t*) plane, i8::plane_scales(plane, n_out, n_in), n_in / 32, n_out);
}

void w8a8_head(const void* plane, int n_in, int n_out, const void* x_q8_1, int ncols, float* y, void* stream) {
    namespace i8 = basalt::prefill::i8;
    const auto s = (cudaStream_t) stream;
    uint8_t* act = scratch_of(s);
    launch_pdl(w8a8_repack_kernel, dim3((unsigned) ncols), dim3(32), (size_t) 0, s, (const uint8_t*) x_q8_1,
               (int8_t*) act, i8::plane_scales(act, ncols, n_in), n_in / 32, ncols);
    const i8::Segment seg{plane, n_out, y, n_out, nullptr};
    i8::gemm_segmented(&seg, 1, n_in, act, ncols, i8::Epilogue::Store, stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "w8a8_head: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
