// src/kernels/cuda/dense_mul1.cu - dense EXL3 (mul1) projections of a hybrid pack: one dense matrix
// W = diag(suh) Hk inner Hn diag(svh) (tools/convert/exl3.py) decoded on the tensor cores for y[R, n_out] = x[R, n_in] W.
//
// Blob layout (a hybrid pack's dense EXL3 tensors, type 224 + k2):
//   trellis  output-major: tile (kt, nt) at nt * (n_in/16) + kt, 4 k2 uint32 words a tile (8 k2 uint16)
//   suh      fp16 [n_in]   (inputs)
//   svh      fp16 [n_out]  (outputs)
// Window / small calls (dense_mul1_gemm) run the EXL3 expert path's own code: exl3_act.cuh split128 (v = H(suh * x) as
// fp16 hi + lo with a power-of-two scale per 128-value input block), exl3_rows_dev.cuh band_entries (mul1 codebook
// fragment, mma m16n8k16, entries in groups of up to 8 rows), and the output stage applies the normalized 128-point
// Hadamard and svh as exl3_out_item does.
// Prompt-sized calls (dense_mul1_to_q8) dequantize the matrix once to Q8 planes (codes [rows_p][K] int8, scales fp16
// [K/32][rows_p]) in registers: a thread owns one output column and one 32-input chunk of the 128 x 128 tile block,
// decodes its 32 mul1 weights straight from the shared tile words, runs the 2-D raw Hadamard there (input stages via
// registers and warp shuffles, the four output stages above bit 4 through a 16 KiB shared exchange buffer) and
// quantizes its own block. ~33 KiB shared per block: three blocks per SM.
#include "exl3_rows_dev.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/throw.hpp"

#include <algorithm>

namespace basalt::kernels {
namespace {

constexpr int kDenseMul1Warps = 4;   // 128 threads: one fwht128 block, and the rows kernel's NWARP
constexpr int kDenseMul1Align = 256;

size_t dense_al(size_t n) { return (n + kDenseMul1Align - 1) / kDenseMul1Align * kDenseMul1Align; }

// ---- window / small: the trellis decoded on the tensor cores -----------------------------------------------------------------
// x [g, ld_x] fp32 -> xa rows [0, g) (stride n_in): v = x * suh; v = H(v) per 128 inputs; split128 writes hi, lo, inv.
// One 128-thread block per (row, input block).
__global__ void dense_mul1_prep_kernel(const float* __restrict__ x, int ld_x, const __half* __restrict__ suh,
                                       ActRef xa, int n_in, int g) {
    __shared__ float sm[kHad];
    __shared__ float smax[8];
    const int b = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    if (r >= g) return;
    const int i = b * kHad + t;
    float v = x[(size_t) r * ld_x + i] * __half2float(suh[i]);
    v = fwht128(v, sm, t);
    split128(v, smax, xa, (size_t) r, n_in, b, (unsigned) t);
}

// The inner products of rows [row0, row0 + nc) (nc <= 8) against one 16-output band: the shared mul1 rows kernel.
// The matrix's tiles cover n_out_p = round_up(n_out, 128) output rows (a 64-row tail is zero-padded by the quantizer);
// `out` and `n_out` here are the padded geometry. Grid (bands of 16 outputs, row groups of 8).
template<int K2>
__global__ void __launch_bounds__(32 * kDenseMul1Warps, 1)
dense_mul1_inner_kernel(const uint32_t* __restrict__ tiles, ActRef x, float* __restrict__ out,
                        int n_in, int n_out_p, int g) {
    __shared__ float part[kDenseMul1Warps][8][16];
    const int band = blockIdx.x, row0 = blockIdx.y * 8;
    const int nc = min(8, g - row0);
    if (nc <= 0) return;
    const uint32_t* tb = tiles + band_words<K2, 0>(band, n_in / 16);
    band_entries<K2, 0, kDenseMul1Warps, 16>(tb, x, (size_t) row0, nc, n_in, out + (size_t) row0 * n_out_p, n_out_p,
                                             band, part, nullptr, false, false);
}

// The output stage per (row, 128-output block of the padded matrix): y = H(inner) * svh; only the first n_out (true)
// rows of each 128-block are written (a 64-row tail: the padded half of the block was zero in the quantizer's matrix,
// so the top-left 64 x 64 of the normalized Hadamard is the 64-wide transform times 1/sqrt(2)). Grid (n_out_p/128, g).
__global__ void dense_mul1_finish_kernel(const float* __restrict__ inner, const __half* __restrict__ svh,
                                         float* __restrict__ y, int ld_y, int n_out, int n_out_p, int g) {
    __shared__ float sm[kHad];
    const int ob = blockIdx.x, r = blockIdx.y, t = threadIdx.x;
    if (r >= g) return;
    const int i = ob * kHad + t;
    float v = fwht128(inner[(size_t) r * n_out_p + i], sm, t);
    if (i < n_out) y[(size_t) r * ld_y + i] = v * __half2float(svh[i]);
}

// Scratch bytes for `g` rows of an n_in x n_out matrix: [hi | lo | inv | inner], each region 256-byte aligned.
size_t dense_scratch_bytes(int g, int64_t n_in, int64_t n_out) {
    const int64_t n_out_p = (n_out + kHad - 1) / kHad * kHad;
    const size_t hi_b = dense_al((size_t) g * (size_t) n_in * 2);
    const size_t inv_b = dense_al((size_t) g * (size_t) (n_in / kHad) * 4);
    const size_t out_b = dense_al((size_t) g * (size_t) n_out_p * 4);
    return 2 * hi_b + inv_b + out_b;
}

template<int K2>
void launch_dense_mul1(const void* blob, const float* x, float* y, int n_in, int n_out, int R, int ld_x, int ld_y,
                       void* scratch, size_t scratch_bytes, cudaStream_t s) {
    const int n_out_p = (n_out + kHad - 1) / kHad * kHad;   // the quantizer's 128-row output blocks
    const uint32_t* tiles = (const uint32_t*) blob;
    const size_t tiles_bytes = (size_t) n_out_p * (size_t) n_in * K2 / 16;
    const __half* suh = (const __half*) ((const char*) blob + tiles_bytes);
    const __half* svh = suh + n_in;
    char* base = (char*) scratch;
    for (int r0 = 0; r0 < R; r0 += kDenseMul1Rows) {
        const int g = std::min(R - r0, kDenseMul1Rows);
        const size_t hi_b = dense_al((size_t) g * (size_t) n_in * 2);
        const size_t inv_b = dense_al((size_t) g * (size_t) (n_in / kHad) * 4);
        const size_t all = 2 * hi_b + inv_b + dense_al((size_t) g * (size_t) n_out_p * 4);
        if (all > scratch_bytes) basalt::throw_runtime("dense_mul1_gemm: scratch buffer too small");
        ActRef xa;
        xa.hi = (__half*) base;
        xa.lo = (__half*) (base + hi_b);
        xa.inv = (float*) (base + 2 * hi_b);
        float* inner = (float*) (base + 2 * hi_b + inv_b);
        dense_mul1_prep_kernel<<<dim3(n_in / kHad, g), 128, 0, s>>>(x + (size_t) r0 * ld_x, ld_x, suh, xa, n_in, g);
        dense_mul1_inner_kernel<K2><<<dim3(n_out_p / 16, (g + 7) / 8), 32 * kDenseMul1Warps, 0, s>>>(
            tiles, xa, inner, n_in, n_out_p, g);
        dense_mul1_finish_kernel<<<dim3(n_out_p / kHad, g), 128, 0, s>>>(inner, svh, y + (size_t) r0 * ld_y, ld_y,
                                                                         n_out, n_out_p, g);
    }
}

// ---- prompt: one dense matrix dequantized to Q8 planes (codes [rows_p][K] int8, scales [K/32][rows_p] fp16) -----------
// Grid (rows_p / 128 output blocks, K / 128 input blocks), 512 threads: thread t owns output column j = t >> 2 and
// input chunk q = t & 3 (the 32 inputs k = q*32 + r) of the 128 x 128 block. Inverse of exl3.py PERM for element
// (r in 0..15, c in 0..15) of a 16 x 16 tile: step = g*8 + jj, g = (c & 7)*4 + ((r & 6) >> 1),
// jj = (r & 1) + (((r & 8) >> 3) << 1) + ((c & 8) >> 3 << 2).
template<int K2>
__global__ void __launch_bounds__(512, 2) dense_mul1_to_q8_kernel(const uint32_t* __restrict__ tiles,
                                                               const __half* __restrict__ suh,
                                                               const __half* __restrict__ svh,
                                                               int8_t* __restrict__ codes,
                                                               uint16_t* __restrict__ scales, int K, int ld_scale) {
    __shared__ uint32_t tw_all[64 * 4 * K2];   // the block's 64 tiles' words (TW = 4 K2 u32 each, <= 16 KiB)
    __shared__ float ex[512 * 8];              // exchange buffer for the outer output stages (16 KiB)
    __shared__ float suh_s[kHad];
    const int ob = blockIdx.x, kb = blockIdx.y, tid = threadIdx.x;
    constexpr int TW = 4 * K2;
    const int kt_n = K / 16;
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
    if (tid < kHad) suh_s[tid] = __half2float(__ldg(suh + kb * kHad + tid));
    __syncthreads();
    const int j = tid >> 2, q = tid & 3;         // output column in the block, input chunk
    const int c = j & 15, jtile = j >> 4;
    float v[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) {               // decode the thread's 32 mul1 weights straight from the tile words
        const int r_in = r & 15;
        const int ti = ((q * 2 + (r >> 4)) << 3) | jtile;
        const int t = ((((c & 7) << 2) | ((r_in & 6) >> 1)) << 3) | (r_in & 1) | ((r_in >> 3) << 1) | ((c >> 3) << 2);
        const int e = step_end(K2, t);
        const int hi = (e - 1) >> 5, sh = ((hi + 1) << 5) - e;
        const int m1 = hi == 0 ? TW - 1 : hi - 1;
        const uint32_t* myt = tw_all + ti * TW;
        const uint64_t w = ((uint64_t) myt[m1] << 32) | myt[hi];
        v[r] = mul1((uint32_t) ((w >> sh) & 0xffffu));
    }
    // inputs: raw Hk (128): bits 1..16 in registers, bits 32 and 64 between the four q threads of a column (t ^ 1, 2)
#pragma unroll
    for (int len = 1; len < 32; len <<= 1) {
#pragma unroll
        for (int r = 0; r < 32; ++r)
            if (!(r & len)) {
                const float a = v[r], b = v[r + len];
                v[r] = a + b; v[r + len] = a - b;
            }
    }
#pragma unroll
    for (int bit = 1; bit <= 2; bit <<= 1) {
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float o = __shfl_xor_sync(0xffffffffu, v[r], bit);
            v[r] = (q & bit) ? (o - v[r]) : (v[r] + o);
        }
    }
    // outputs: raw Hn (128): bits 1..4 between the lane's columns (t ^ 4, 8, 16); bits 8..64 through `ex`
#pragma unroll
    for (int m = 4; m <= 16; m <<= 1) {
        const int bit = m >> 2;   // the output column bit this lane mask flips
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float o = __shfl_xor_sync(0xffffffffu, v[r], m);
            v[r] = (j & bit) ? (o - v[r]) : (v[r] + o);
        }
    }
#pragma unroll
    for (int tmask = 32; tmask <= 256; tmask <<= 1) {
        const int bit = tmask >> 2;
        const bool hi = (j & bit) != 0;
#pragma unroll
        for (int ck = 0; ck < 4; ++ck) {
#pragma unroll
            for (int i = 0; i < 8; ++i) ex[tid * 8 + i] = v[ck * 8 + i];
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float own = v[ck * 8 + i];
                const float oth = ex[(tid ^ tmask) * 8 + i];
                v[ck * 8 + i] = hi ? (oth - own) : (own + oth);
            }
            __syncthreads();
        }
    }
    {   // Q8_0 over the thread's (output row jg, input chunk q): scale amax/127 (fp16), codes round-to-nearest
        const int jg = ob * kHad + j, base_k = q * 32;
        const float sv = __half2float(__ldg(svh + jg)) * (1.f / 128.f);
        float amax = 0.f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            v[r] *= suh_s[base_k + r] * sv;
            amax = fmaxf(amax, fabsf(v[r]));
        }
        const __half d16 = __float2half_rn(amax / 127.f);
        const float d = __half2float(d16);
        const float inv = d > 0.f ? 1.f / d : 0.f;
        // 32 contiguous, 32-byte aligned codes: packed into eight u32 and stored as two 16-byte vectors
        uint32_t words[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t wd = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int qv = max(-127, min(127, (int) rintf(v[k * 4 + b] * inv)));
                wd |= ((uint32_t) (uint8_t) (int8_t) qv) << (8 * b);
            }
            words[k] = wd;
        }
        uint4* dstv = (uint4*) (codes + (size_t) jg * K + kb * kHad + base_k);
        dstv[0] = make_uint4(words[0], words[1], words[2], words[3]);
        dstv[1] = make_uint4(words[4], words[5], words[6], words[7]);
        scales[(size_t) (kb * 4 + q) * ld_scale + jg] = __half_as_ushort(d16);
    }
}

template<int K2>
void launch_to_q8(const void* blob, int8_t* codes, uint16_t* scales, int K, int rows_p, cudaStream_t s) {
    const size_t tiles_bytes = (size_t) rows_p * (size_t) K * K2 / 16;
    const uint32_t* tiles = (const uint32_t*) blob;
    const __half* suh = (const __half*) ((const char*) blob + tiles_bytes);
    const __half* svh = suh + K;
    dense_mul1_to_q8_kernel<K2><<<dim3(rows_p / kHad, K / kHad), 512, 0, s>>>(tiles, suh, svh, codes, scales, K, rows_p);
}

}  // namespace

size_t dense_mul1_scratch_bytes(int rows, int64_t n_in, int64_t n_out) {
    if (n_in <= 0 || n_out <= 0) return 0;
    const int g = std::max(1, std::min(rows, kDenseMul1Rows));
    return dense_scratch_bytes(g, n_in, n_out);
}

void dense_mul1_gemm(const void* blob, const float* x, float* y, int n_in, int n_out, int R, int k2, void* scratch,
                     size_t scratch_bytes, void* stream, int ld_x, int ld_y) {
    if (n_in <= 0 || n_out <= 0 || R <= 0 || n_in % kHad || n_out % 64)
        basalt::throw_invalid("dense_mul1_gemm: n_in must be a positive multiple of 128, n_out of 64");
    if (!blob || !x || !y || !scratch) basalt::throw_invalid("dense_mul1_gemm: null buffer");
    if (ld_x != 0 && ld_x < n_in) basalt::throw_invalid("dense_mul1_gemm: ld_x below n_in");
    if (ld_y != 0 && ld_y < n_out) basalt::throw_invalid("dense_mul1_gemm: ld_y below n_out");
    if (ld_x == 0) ld_x = n_in;
    if (ld_y == 0) ld_y = n_out;
    // Only the rows of the largest chunk this call launches need scratch, so a caller sharing one scratch for chunks of
    // at most min(R, kDenseMul1Rows) rows (e.g. a 64-row scratch) is not refused for R below kDenseMul1Rows.
    const size_t need = dense_mul1_scratch_bytes(std::min(R, kDenseMul1Rows), n_in, n_out);
    if (scratch_bytes < need) basalt::throw_invalid("dense_mul1_gemm: scratch_bytes below the layout size");
    cudaStream_t s = (cudaStream_t) stream;
    switch (k2) {
        case 2: launch_dense_mul1<2>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 3: launch_dense_mul1<3>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 4: launch_dense_mul1<4>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 5: launch_dense_mul1<5>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 6: launch_dense_mul1<6>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 7: launch_dense_mul1<7>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 8: launch_dense_mul1<8>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 10: launch_dense_mul1<10>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 12: launch_dense_mul1<12>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 14: launch_dense_mul1<14>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        case 16: launch_dense_mul1<16>(blob, x, y, n_in, n_out, R, ld_x, ld_y, scratch, scratch_bytes, s); break;
        default: basalt::throw_invalid("dense_mul1_gemm: k2 %d is not an EXL3 rate", k2);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("dense_mul1_gemm: %s", cudaGetErrorString(e));
}

void dense_mul1_to_q8(const void* blob, void* scratch, size_t scratch_bytes, int n_in, int rows, int k2, void* stream) {
    if (n_in <= 0 || rows <= 0 || n_in % kHad || rows % 64)
        basalt::throw_invalid("dense_mul1_to_q8: n_in must be a positive multiple of 128, rows of 64");
    if (!blob || !scratch) basalt::throw_invalid("dense_mul1_to_q8: null buffer");
    const size_t need = dense_q8_scratch_bytes((int64_t) rows, (int64_t) n_in);
    if (scratch_bytes < need) basalt::throw_invalid("dense_mul1_to_q8: scratch_bytes below the layout size");
    const int rows_p = (int) dense_exl3_rows_padded((int64_t) rows);
    int8_t* codes = (int8_t*) scratch;
    uint16_t* scales = (uint16_t*) ((char*) scratch + dense_q8_scales_offset((int64_t) rows, (int64_t) n_in));
    cudaStream_t s = (cudaStream_t) stream;
    switch (k2) {
        case 2: launch_to_q8<2>(blob, codes, scales, n_in, rows_p, s); break;
        case 3: launch_to_q8<3>(blob, codes, scales, n_in, rows_p, s); break;
        case 4: launch_to_q8<4>(blob, codes, scales, n_in, rows_p, s); break;
        case 5: launch_to_q8<5>(blob, codes, scales, n_in, rows_p, s); break;
        case 6: launch_to_q8<6>(blob, codes, scales, n_in, rows_p, s); break;
        case 7: launch_to_q8<7>(blob, codes, scales, n_in, rows_p, s); break;
        case 8: launch_to_q8<8>(blob, codes, scales, n_in, rows_p, s); break;
        case 10: launch_to_q8<10>(blob, codes, scales, n_in, rows_p, s); break;
        case 12: launch_to_q8<12>(blob, codes, scales, n_in, rows_p, s); break;
        case 14: launch_to_q8<14>(blob, codes, scales, n_in, rows_p, s); break;
        case 16: launch_to_q8<16>(blob, codes, scales, n_in, rows_p, s); break;
        default: basalt::throw_invalid("dense_mul1_to_q8: k2 %d is not an EXL3 rate", k2);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("dense_mul1_to_q8: %s", cudaGetErrorString(e));
}

}  // namespace basalt::kernels
