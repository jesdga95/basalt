// src/models/hy4flash/kernels/exl3_mxfp8_prompt.cu - the prompt path of EXL3 (mul1) routed experts on the Blackwell
// block-scaled FP8 tensor cores (prefill::mxfp8::run): the chunk's experts' trellis matrices are decoded ONCE into
// block_mxfp8 weight blocks (128 values = 4 UE8M0 scales + 128 E4M3 codes = 132 bytes) and the Hadamard transforms
// stay off the weights: the input transform H(suh * x) is applied to the activations and the output transform
// H(z) * svh to the GEMM result, in fp32.
//
// W = diag(suh) H inner H diag(svh) (H the normalized 128-point Hadamard, inner the mul1 codebook values in the
// trellis' 16 x 16 tiles): the raw trellis values are quantized to E4M3 per 32-value block with a power-of-two scale
// (the block_mxfp8 layout prefill::mxfp8::run reads); each activation row is transformed per 128-input block and
// quantized the same way; each output row is transformed and scaled after its product.  Rounding therefore differs
// from the fp16 dequantizer: weights and activations are E4M3 (per-32 power-of-two scales) instead of fp16.
#include "exl3_rows_dev.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/throw.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"

#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>


namespace basalt::kernels {
namespace {

constexpr int kMxBlockBytes = 132;   // block_mxfp8: 4 UE8M0 scales + 128 E4M3 codes
constexpr int kMxStageRows = 128;
constexpr int kMxStageStride = 144;  // 16-byte aligned per-row staging (covers 132 + pad)
constexpr int kMxActThreads = 128;

// Decode one 128-output x 128-input block of a mul1 matrix (blob roles: gate, up, down) to block_mxfp8 blocks:
// each thread holds 32 raw codebook values (one output column j, one 32-input chunk q), the 32 values are one
// MXFP8 block.  Block (ob, kb, m): m = 3 * expert + role; the matrices are L x L.
template<int K2>
__global__ void __launch_bounds__(512, 2) exl3_mul1_mxfp8_kernel_t(const unsigned long long* __restrict__ blobs,
                                                                  uint8_t* __restrict__ dst, size_t stride, int L,
                                                                  int n_mat) {
    __shared__ uint32_t tw_all[64 * 4 * K2];           // the block's 64 tiles (16 out tiles x 16? 8 x 8 of 16x16)
    __shared__ uint8_t stage[kMxStageRows * kMxStageStride];
    const int m = (int) blockIdx.z;
    if (m >= n_mat) return;
    const int e = m / 3, role = m % 3;
    constexpr int TW = 4 * K2;
    const size_t mbytes = (size_t) L * (size_t) L * (size_t) K2 / 16;           // one trellis matrix
    const size_t mx_mat = (size_t) L * (size_t) (L / kHad) * kMxBlockBytes;     // one block_mxfp8 matrix
    const uint8_t* blob = (const uint8_t*) blobs[e];
    const uint32_t* tiles = (const uint32_t*) (blob + (size_t) role * mbytes);
    uint8_t* out = dst + (size_t) e * stride + (size_t) role * mx_mat;
    const int ob = (int) blockIdx.x, kb = (int) blockIdx.y, tid = (int) threadIdx.x;
    const int kt_n = L / 16;
    const int nb = L / kHad;                             // 128-input blocks per row
    const size_t row_bytes = (size_t) nb * kMxBlockBytes;
    {   // coalesced load of the block's 64 tiles: 512 / TW tiles a round
        constexpr int G = 512 / TW;
        const int gt = tid / TW, gw = tid % TW;
        for (int base = 0; base < 64; base += G) {
            const int ti = base + gt;
            if (ti < 64) {
                const int kt = kb * 8 + (ti >> 3), nt = ob * 8 + (ti & 7);
                tw_all[ti * TW + gw] = __ldg(tiles + ((size_t) nt * kt_n + kt) * TW + gw);
            }
        }
    }
    __syncthreads();
    const int j = tid >> 2, q = tid & 3;                 // output column in the block, input chunk (32 inputs)
    const int c = j & 15, jtile = j >> 4;
    float v[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {                       // decode the thread's 32 mul1 weights straight from the tile words
        const int r_in = r & 15;
        const int ti = ((q * 2 + (r >> 4)) << 3) | jtile;
        const int t = ((((c & 7) << 2) | ((r_in & 6) >> 1)) << 3) | (r_in & 1) | ((r_in >> 3) << 1) | ((c >> 3) << 2);
        const int end = step_end(K2, t);
        const int hi = (end - 1) >> 5, sh = ((hi + 1) << 5) - end;
        const int m1 = hi == 0 ? TW - 1 : hi - 1;
        const uint32_t* myt = tw_all + ti * TW;
        const uint64_t w = ((uint64_t) myt[m1] << 32) | myt[hi];
        v[r] = mul1((uint32_t) ((w >> sh) & 0xffffu));
    }
    float amax = 0.f;
#pragma unroll
    for (int r = 0; r < 32; ++r) amax = fmaxf(amax, fabsf(v[r]));
    float inv;
    const uint8_t sb = prefill::mxfp8::block_scale(amax, inv);
    // stage the block in shared per output row j (row stride 16-aligned): 4 scales at [0..3], 128 codes at [4..131]
    if (tid < kMxStageRows) {
        uint8_t* zr = stage + tid * kMxStageStride;
        zr[0] = zr[1] = zr[2] = zr[3] = 0;
    }
    __syncthreads();
    {
        uint8_t* rs = stage + j * kMxStageStride;
        rs[q] = sb;
        uint8_t* cp = rs + 4 + q * 32;
#pragma unroll
        for (int r = 0; r < 32; ++r)
            cp[r] = (uint8_t) __nv_cvt_float_to_fp8(v[r] * inv, __NV_SATFINITE, __NV_E4M3);
    }
    __syncthreads();
    {   // coalesced 4-byte stores of 128 rows x 132 bytes: 4224 words over 512 threads
        const int col_off = kb * kMxBlockBytes;
        for (int i = tid; i < kMxStageRows * 33; i += 512) {
            const int row = i / 33, word = i - row * 33;
            const uint32_t wv = reinterpret_cast<const uint32_t*>(stage + row * kMxStageStride)[word];
            *reinterpret_cast<uint32_t*>(out + (size_t) (ob * kMxStageRows + row) * row_bytes + col_off + word * 4) = wv;
        }
    }
}

// One 128-input block of one activation row: a = Hnorm(suh * x[tok[r]]) quantized to MFXP8 planes.  m = 0 gate, 1 up.
__global__ void __launch_bounds__(kMxActThreads) exl3_act_gu_mxfp8_kernel(
    const float* __restrict__ xlat, const int32_t* __restrict__ tok,
    const unsigned long long* __restrict__ blobs, const int32_t* __restrict__ bounds, int n,
    int64_t L, int64_t vec_off, uint8_t* __restrict__ gact, uint8_t* __restrict__ uact, int64_t rows) {
    __shared__ float sm[kHad];
    const int r = (int) blockIdx.x, b = (int) blockIdx.y, t = (int) threadIdx.x;
    (void) n;
    int j = 0;
    while (j + 1 < n && bounds[j + 1] <= r) ++j;
    const uint8_t* blob = (const uint8_t*) blobs[j];
    const int idx = b * kHad + t;
    const float xv = xlat[(size_t) tok[r] * (size_t) L + (size_t) idx];
    for (int role = 0; role < 2; ++role) {
        const __half* suh = (const __half*) (blob + vec_off) + (role ? 2 * L : 0);   // suh_g, then suh_u at 2L halfs (L == F)
        const float v = fwht128(xv * __half2float(suh[idx]), sm, t);
        prefill::mxfp8::put_block(v, role ? uact : gact, (size_t) r * (size_t) L + (size_t) idx, (int) rows, (int) L);
    }
}

// One pair row: g = Hnorm(z_g) * svh_g, u = Hnorm(z_u) * svh_u, h = silu(min(g, limit)) * clamp(u), then the down
// input transform d = Hnorm(suh_d * h) quantized to MXFP8 planes.  One 128-thread block per row.
__global__ void __launch_bounds__(kMxActThreads) exl3_swiglu_out_mxfp8_kernel(
    const float* __restrict__ z, const unsigned long long* __restrict__ blobs, const int32_t* __restrict__ bounds,
    int n, int64_t L, int64_t F, int64_t vec_off, float limit, uint8_t* __restrict__ hact, int64_t rows) {
    extern __shared__ float dsm[];
    float* sm = dsm;                 // kHad floats for fwht128
    float* hs = dsm + kHad;          // F floats: the row's clamped SwiGLU
    const int r = (int) blockIdx.x, t = (int) threadIdx.x;
    (void) n;
    int j = 0;
    while (j + 1 < n && bounds[j + 1] <= r) ++j;
    const __half* vec = (const __half*) (((const uint8_t*) blobs[j]) + vec_off);
    const __half* svh_g = vec + L;        // [suh_g L][svh_g][suh_u][svh_u][suh_d][svh_d]
    const __half* svh_u = vec + 3 * L;
    const __half* suh_d = vec + 4 * L;
    const int nb = (int) (F / kHad);
    const float* zr = z + (size_t) r * (size_t) (2 * F);
    for (int b = 0; b < nb; ++b) {
        const int idx = b * kHad + t;
        const float vg = fwht128(zr[idx], sm, t) * __half2float(svh_g[idx]);
        const float vu = fwht128(zr[F + idx], sm, t) * __half2float(svh_u[idx]);
        const float g = fminf(vg, limit), u = fminf(fmaxf(vu, -limit), limit);
        hs[idx] = __fdiv_rn(g, 1.0f + __expf(-g)) * u;
    }
    for (int b = 0; b < nb; ++b) {
        const int idx = b * kHad + t;
        const float v = fwht128(hs[idx] * __half2float(suh_d[idx]), sm, t);
        prefill::mxfp8::put_block(v, hact, (size_t) r * (size_t) F + (size_t) idx, (int) rows, (int) F);
    }
}

// One 128-output block of one pair row: z = Hnorm(z) * svh_d in place.
__global__ void __launch_bounds__(kMxActThreads) exl3_down_out_kernel(float* __restrict__ z,
                                                                     const unsigned long long* __restrict__ blobs,
                                                                     const int32_t* __restrict__ bounds, int n,
                                                                     int64_t L, int64_t vec_off) {
    __shared__ float sm[kHad];
    const int b = (int) blockIdx.x, r = (int) blockIdx.y, t = (int) threadIdx.x;
    (void) n;
    int j = 0;
    while (j + 1 < n && bounds[j + 1] <= r) ++j;
    const __half* svh_d = (const __half*) (((const uint8_t*) blobs[j]) + vec_off) + 5 * L;
    const int idx = b * kHad + t;
    float* p = z + (size_t) r * (size_t) L + (size_t) idx;
    *p = fwht128(*p, sm, t) * __half2float(svh_d[idx]);
}

template<int K2>
void launch_mul1_mxfp8(const unsigned long long* blobs, uint8_t* dst, size_t stride, int L, int n_mat,
                       cudaStream_t st) {
    const dim3 grid((unsigned) (L / kHad), (unsigned) (L / kHad), (unsigned) n_mat);
    exl3_mul1_mxfp8_kernel_t<K2><<<grid, 512, 0, st>>>(blobs, dst, stride, L, n_mat);
}

}  // namespace

size_t exl3_mxfp8_expert_bytes(int64_t n_embd, int64_t n_ff) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad || n_ff % kHad) return 0;
    const size_t gu = (size_t) n_ff * (size_t) (n_embd / kHad) * kMxBlockBytes;
    const size_t dn = (size_t) n_embd * (size_t) (n_ff / kHad) * kMxBlockBytes;
    return 2 * gu + dn;
}

void exl3_expert_to_mxfp8(const void* const* blobs_dev, int n, int64_t L, int k2, uint8_t* dst, size_t stride,
                          void* stream) {
    if (n <= 0) return;
    if (L <= 0 || L % kHad || L / kHad > 64)
        basalt::throw_invalid("exl3_expert_to_mxfp8: width must be whole 128-value blocks");
    if (stride < exl3_mxfp8_expert_bytes(L, L))
        basalt::throw_invalid("exl3_expert_to_mxfp8: stride below the expert's block_mxfp8 size");
    if (!blobs_dev || !dst) basalt::throw_invalid("exl3_expert_to_mxfp8: null buffer");
    const cudaStream_t st = (cudaStream_t) stream;
    const auto* tab = (const unsigned long long*) blobs_dev;
    const int n_mat = 3 * n;
    switch (k2) {
        case 2: launch_mul1_mxfp8<2>(tab, dst, stride, (int) L, n_mat, st); break;
        case 3: launch_mul1_mxfp8<3>(tab, dst, stride, (int) L, n_mat, st); break;
        case 4: launch_mul1_mxfp8<4>(tab, dst, stride, (int) L, n_mat, st); break;
        case 5: launch_mul1_mxfp8<5>(tab, dst, stride, (int) L, n_mat, st); break;
        case 6: launch_mul1_mxfp8<6>(tab, dst, stride, (int) L, n_mat, st); break;
        case 7: launch_mul1_mxfp8<7>(tab, dst, stride, (int) L, n_mat, st); break;
        case 8: launch_mul1_mxfp8<8>(tab, dst, stride, (int) L, n_mat, st); break;
        case 10: launch_mul1_mxfp8<10>(tab, dst, stride, (int) L, n_mat, st); break;
        case 12: launch_mul1_mxfp8<12>(tab, dst, stride, (int) L, n_mat, st); break;
        case 14: launch_mul1_mxfp8<14>(tab, dst, stride, (int) L, n_mat, st); break;
        case 16: launch_mul1_mxfp8<16>(tab, dst, stride, (int) L, n_mat, st); break;
        default: basalt::throw_invalid("exl3_expert_to_mxfp8: k2 %d is not an EXL3 rate", k2);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("exl3_expert_to_mxfp8: %s", cudaGetErrorString(e));
}

void exl3_act_gu_mxfp8(const float* xlat, const int32_t* tok, const void* const* blobs_dev, const int32_t* bounds,
                       int n, int64_t L, int64_t vec_off, uint8_t* gact, uint8_t* uact, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if (L <= 0 || L % kHad || rows > (int64_t) 1 << 24)
        basalt::throw_invalid("exl3_act_gu_mxfp8: bad shape");
    const dim3 grid((unsigned) rows, (unsigned) (L / kHad));
    exl3_act_gu_mxfp8_kernel<<<grid, kMxActThreads, 0, (cudaStream_t) stream>>>(
        xlat, tok, (const unsigned long long*) blobs_dev, bounds, n, L, vec_off, gact, uact, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("exl3_act_gu_mxfp8: %s", cudaGetErrorString(e));
}

void exl3_swiglu_out_mxfp8(const float* z, const void* const* blobs_dev, const int32_t* bounds, int n, int64_t L,
                           int64_t F, int64_t vec_off, float limit, uint8_t* hact, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    if (L <= 0 || F <= 0 || L % kHad || F % kHad || L != F)
        basalt::throw_invalid("exl3_swiglu_out_mxfp8: bad shape");
    const size_t smem = (size_t) (kHad + F) * sizeof(float);
    exl3_swiglu_out_mxfp8_kernel<<<(unsigned) rows, kMxActThreads, smem, (cudaStream_t) stream>>>(
        z, (const unsigned long long*) blobs_dev, bounds, n, L, F, vec_off, limit, hact, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("exl3_swiglu_out_mxfp8: %s", cudaGetErrorString(e));
}

void exl3_down_out(float* z, const void* const* blobs_dev, const int32_t* bounds, int n, int64_t L, int64_t vec_off,
                   int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    const dim3 grid((unsigned) (L / kHad), (unsigned) rows);
    exl3_down_out_kernel<<<grid, kMxActThreads, 0, (cudaStream_t) stream>>>(
        z, (const unsigned long long*) blobs_dev, bounds, n, L, vec_off);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("exl3_down_out: %s", cudaGetErrorString(e));
}

}  // namespace basalt::kernels
