// src/kernels/cuda/iq_mmvq.cu - iq_kernels.hpp's dense products, embedding rows and dequantizers.
#include "iq_kernels_files.hpp"

#include "iq_kernels_dequant.cuh"
#include "iq_kernels_multi.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include "basalt/prefill/mxfp8_scale.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

// The codebook tables stay in constant memory here (blocks of 128 threads, one per 4 rows): staging their 2-8 KB per block
// cost more than it saved, while the grouped expert kernels gain from it (bitwise the same either way).
template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 cudaStream_t s) {
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    auto go = [&](auto kernel) { launch_pdl(kernel, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols); };
    if constexpr (!kSplit<TY>) go(mmvq_kernel<TY>);
    else if (iq_old_kernels()) go(mmvq_kernel<TY>);
    else if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
    else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
    else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
    else if (ncols <= 6) go(mmvq_multi_kernel<TY, 6>);
    else go(mmvq_multi_kernel<TY, 8>);   // 8 at a time past 8
}

// a block per token, four warps taking its 256-value blocks in turn (a warp a block, as the lane layout of dq_dispatch wants)
__global__ void __launch_bounds__(128) embed_rows_kernel(int ty, const uint8_t* __restrict__ table, const uint8_t* __restrict__ hot,
                                  int64_t n_hot, size_t row_bytes, const int32_t* __restrict__ tokens, int64_t n_embd,
                                  float* __restrict__ y) {
    const int t = blockIdx.x;
    const int32_t tok = tokens[t];
    const uint8_t* row = (tok < n_hot ? hot : table) + (size_t) tok * row_bytes;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int64_t b = warp; b < n_embd / QK_K; b += 4)
        dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, lane);
}

}  // namespace

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    iq_files::load_modules();
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define MMVQ_CASE(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        MMVQ_FMTS(MMVQ_CASE)
#undef MMVQ_CASE
        default: basalt::log::error("basalt", "iq_mmvq: type %d is not supported", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !iq_supported(t)) { basalt::log::error("basalt", "iq_dequant_f16: bad arguments"); std::exit(1); }
    iq_files::load_modules();
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream, const void* hot, int64_t n_hot) {
    if (n_tok <= 0) return;
    if (n_embd % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_embed_rows: bad arguments"); std::exit(1); }
    if (hot == nullptr) n_hot = 0;
    iq_files::load_modules();
    // a block a token: the grid is a token count (at most 2^31 - 1), not limited as a grid's y dimension is
    embed_rows_kernel<<<(unsigned) n_tok, 128, 0, (cudaStream_t) stream>>>(
        t, (const uint8_t*) table, (const uint8_t*) hot, n_hot, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { basalt::log::error("basalt", "iq_dequant_f32: bad arguments"); std::exit(1); }
    iq_files::load_modules();
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* scale, int up_type) {
    if (up_type < 0) up_type = t;
    // checked like the other entry points: an unknown type would leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !iq_supported(t) || !iq_supported(up_type)) { basalt::log::error("basalt", "iq_dequant_gu_f16: type %d / %d / %lld", t, up_type, (long long) n_embd); std::exit(1); }
    iq_files::load_modules();
    const int64_t per_row = n_embd / 256;
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream>>>(t, up_type, gate, up, per_row,
                                                                                           (__half*) dst, scale);
    check("iq_dequant_gu_f16");
}

namespace {
// Store 8 values per thread (where il = tid / 8 in 0..3 and ib = tid % 8 in 0..7 share a 32-value sub-block)
// through a warp-local shared buffer into two block_mxfp8 structs (66 uint32_t = 264 B) with unit-stride
// coalesced global stores and packed uint32_t UE8M0 scale words (zero cross-warp sync).
__device__ __forceinline__ void store_mxfp8_ib8(const float v[8], block_mxfp8* dst_sb, int tid,
                                                uint32_t* s_w) {
    const int il = tid >> 3, ib = tid & 7;
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
    float inv;
    const uint8_t sb = basalt::prefill::mxfp8::block_scale(amax, inv);
    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p2 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[4] * inv, v[5] * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p3 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[6] * inv, v[7] * inv), __NV_SATFINITE, __NV_E4M3);
    const int blk_off = (ib >> 2) * 33;
    const int q_off = blk_off + 1 + ((ib & 3) << 3) + (il << 1);
    s_w[q_off + 0] = (uint32_t) p0 | ((uint32_t) p1 << 16);
    s_w[q_off + 1] = (uint32_t) p2 | ((uint32_t) p3 << 16);
    // Pack the 4 UE8M0 scale bytes of each block_mxfp8 into one uint32_t.
    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, (ib & 4) + 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, (ib & 4) + 1);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, (ib & 4) + 2);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, (ib & 4) + 3);
    if (il == 0 && (ib & 3) == 0)
        s_w[blk_off] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    __syncwarp();
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_sb);
    dst_u32[tid] = s_w[tid];
    dst_u32[tid + 32] = s_w[tid + 32];
    if (tid < 2) dst_u32[tid + 64] = s_w[tid + 64];
    __syncwarp();
}

template<int TY>
struct IqMxGridWords {
    static constexpr int value = (TY == 22 || TY == 19 || TY == 29) ? 2048 :
                                 (TY == 17) ? 1024 :
                                 (TY == 16 || TY == 21) ? 512 : 256;
};

template<int TY>
__global__ void __launch_bounds__(256) dequant_experts_mxfp8_iq_kernel(
        const unsigned long long* __restrict__ ptrs, size_t mat_off, int64_t sbs_per_exp,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    __shared__ uint32_t s_grid[IqMxGridWords<TY>::value];
    __shared__ uint8_t s_ksigns[128];
    __shared__ uint32_t s_out[8][66];
    const int tid = threadIdx.x;
    if constexpr (TY == 16) {
        const uint2* src = (const uint2*) iq2xxs_grid;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 256; i += 256) dst[i] = src[i];
    } else if constexpr (TY == 17) {
        const uint2* src = (const uint2*) iq2xs_grid;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 512; i += 256) dst[i] = src[i];
    } else if constexpr (TY == 22) {
        const uint2* src = (const uint2*) iq2s_grid;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    } else if constexpr (TY == 18) {
        s_grid[tid] = iq3xxs_grid[tid];
    } else if constexpr (TY == 21) {
        for (int i = tid; i < 512; i += 256) s_grid[i] = iq3s_grid[i];
    } else if constexpr (TY == 19 || TY == 29) {
        const uint2* src = (const uint2*) iq1s_grid_gpu;
        uint2* dst = (uint2*) s_grid;
        for (int i = tid; i < 1024; i += 256) dst[i] = src[i];
    }
    if constexpr (TY == 16 || TY == 17 || TY == 18) {
        if (tid < 128) s_ksigns[tid] = ksigns_iq2xs[tid];
    }
    __syncthreads();

    const int e = blockIdx.y;
    const void* vx = (const uint8_t*) ptrs[e] + mat_off;
    block_mxfp8* dst_mat = reinterpret_cast<block_mxfp8*>(dst_base + (size_t) e * dst_stride);
    const int warp = tid >> 5, lane = tid & 31;
    const int il = lane >> 3, ib = lane & 7;

    for (int64_t ibs = (int64_t) blockIdx.x * 8 + warp; ibs < sbs_per_exp; ibs += (int64_t) gridDim.x * 8) {
        float v[8];
        if constexpr (TY == 16) {
            const block_iq2_xxs* x = (const block_iq2_xxs*) vx;
            const uint16_t* q2 = x[ibs].qs + 4 * ib;
            const uint8_t* aux8 = (const uint8_t*) q2;
            const uint8_t* grid = (const uint8_t*) (((const uint64_t*) s_grid) + aux8[il]);
            const uint32_t aux32 = q2[2] | ((uint32_t) q2[3] << 16);
            const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.25f;
            const uint8_t signs = s_ksigns[(aux32 >> (7 * il)) & 127];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d * (float) grid[j] * ((signs & (1u << j)) ? -1.f : 1.f);
        } else if constexpr (TY == 17) {
            const block_iq2_xs* x = (const block_iq2_xs*) vx;
            const uint16_t* q2 = x[ibs].qs + 4 * ib;
            const uint8_t* grid = (const uint8_t*) (((const uint64_t*) s_grid) + (q2[il] & 511));
            const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> (4 * (il >> 1))) & 0xf)) * 0.25f;
            const uint8_t signs = s_ksigns[q2[il] >> 9];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d * (float) grid[j] * ((signs & (1u << j)) ? -1.f : 1.f);
        } else if constexpr (TY == 22) {
            const block_iq2_s* x = (const block_iq2_s*) vx;
            const uint8_t* grid = (const uint8_t*) (((const uint64_t*) s_grid) +
                (x[ibs].qs[4 * ib + il] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 0x300)));
            const float d = (float) x[ibs].d * (0.5f + ((x[ibs].scales[ib] >> (4 * (il >> 1))) & 0xf)) * 0.25f;
            const uint8_t signs = x[ibs].qs[QK_K / 8 + 4 * ib + il];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d * (float) grid[j] * ((signs & (1u << j)) ? -1.f : 1.f);
        } else if constexpr (TY == 18) {
            const block_iq3_xxs* x = (const block_iq3_xxs*) vx;
            const uint8_t* q3 = x[ibs].qs + 8 * ib;
            const uint16_t* gas = (const uint16_t*) (x[ibs].qs + QK_K / 4) + 2 * ib;
            const uint8_t* g1 = (const uint8_t*) (s_grid + q3[2 * il + 0]);
            const uint8_t* g2 = (const uint8_t*) (s_grid + q3[2 * il + 1]);
            const uint32_t aux32 = gas[0] | ((uint32_t) gas[1] << 16);
            const float d = (float) x[ibs].d * (0.5f + (aux32 >> 28)) * 0.5f;
            const uint8_t signs = s_ksigns[(aux32 >> (7 * il)) & 127];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j + 0] = d * (float) g1[j] * ((signs & (1u << (j + 0))) ? -1.f : 1.f);
                v[j + 4] = d * (float) g2[j] * ((signs & (1u << (j + 4))) ? -1.f : 1.f);
            }
        } else if constexpr (TY == 21) {
            const block_iq3_s* x = (const block_iq3_s*) vx;
            const uint8_t* qs = x[ibs].qs + 8 * ib;
            const uint8_t* g1 = (const uint8_t*) (s_grid + (qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)));
            const uint8_t* g2 = (const uint8_t*) (s_grid + (qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)));
            const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib >> 1] >> (4 * (ib & 1))) & 0xf));
            const uint8_t signs = x[ibs].signs[4 * ib + il];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j + 0] = d * (float) g1[j] * ((signs & (1u << (j + 0))) ? -1.f : 1.f);
                v[j + 4] = d * (float) g2[j] * ((signs & (1u << (j + 4))) ? -1.f : 1.f);
            }
        } else if constexpr (TY == 19) {
            const block_iq1_s* x = (const block_iq1_s*) vx;
            const int qh = x[ibs].qh[ib];
            const float delta = (qh & 0x8000) ? (-1.f - IQ1S_DELTA) : (-1.f + IQ1S_DELTA);
            const float d = (float) x[ibs].d * (2 * ((qh >> 12) & 7) + 1);
            const uint32_t g0 = s_grid[x[ibs].qs[4 * ib + il] | (((qh >> (3 * il)) & 7) << 8)];
            const uint32_t grid32[2] = {g0 & 0x0f0f0f0fu, (g0 >> 4) & 0x0f0f0f0fu};
            const int8_t* q = (const int8_t*) grid32;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d * ((float) q[j] + delta);
        } else if constexpr (TY == 29) {
            const block_iq1_m* x = (const block_iq1_m*) vx;
            const uint16_t* sc = (const uint16_t*) x[ibs].scales;
            iq1m_scale_t scale;
            scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
            const int64_t ib16 = 2 * ib + (il >> 1);
            const float d = (float) scale.f16 * (2 * ((sc[ib16 >> 2] >> (3 * (ib16 & 3))) & 0x7) + 1);
            const float delta = (x[ibs].qh[ib16] & (0x08 << (4 * (il & 1)))) ? (-1.f - IQ1M_DELTA) : (-1.f + IQ1M_DELTA);
            const uint32_t g0 = s_grid[x[ibs].qs[4 * ib + il] | (((x[ibs].qh[ib16] >> (4 * (il & 1))) & 7) << 8)];
            const uint32_t grid32[2] = {g0 & 0x0f0f0f0fu, (g0 >> 4) & 0x0f0f0f0fu};
            const int8_t* q = (const int8_t*) grid32;
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = d * ((float) q[j] + delta);
        }
        store_mxfp8_ib8(v, dst_mat + ibs * 2, lane, s_out[warp]);
    }
}

__global__ void __launch_bounds__(256) dequant_experts_mxfp8_generic_kernel(
        int ty, const unsigned long long* __restrict__ ptrs, size_t mat_off, int64_t sbs_per_exp,
        uint8_t* __restrict__ dst_base, size_t dst_stride) {
    __shared__ float s_y[8][256];
    __shared__ uint32_t s_out[8][66];
    const int e = blockIdx.y;
    const void* vx = (const uint8_t*) ptrs[e] + mat_off;
    block_mxfp8* dst_mat = reinterpret_cast<block_mxfp8*>(dst_base + (size_t) e * dst_stride);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int il = lane >> 3, ib = lane & 7;
    for (int64_t ibs = (int64_t) blockIdx.x * 8 + warp; ibs < sbs_per_exp; ibs += (int64_t) gridDim.x * 8) {
        dq_dispatch<float>(ty, vx, ibs, s_y[warp], lane);
        __syncwarp();
        float v[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = s_y[warp][32 * ib + 8 * il + j];
        store_mxfp8_ib8(v, dst_mat + ibs * 2, lane, s_out[warp]);
    }
}
}  // namespace

void iq_dequant_experts_mxfp8(int t, const unsigned long long* ptrs, size_t mat_off, int n_exp,
                              int64_t n_rows, int64_t n_cols, void* dst, size_t dst_stride, void* stream) {
    if (n_exp <= 0 || n_rows <= 0 || n_cols <= 0) return;
    if (n_cols % 256 != 0 || !iq_supported(t) || ((uintptr_t) dst & 3u) != 0 || (dst_stride & 3u) != 0) {
        basalt::log::error("basalt", "iq_dequant_experts_mxfp8: bad arguments t=%d n_exp=%d [%lld x %lld]",
                           t, n_exp, (long long) n_rows, (long long) n_cols);
        std::exit(1);
    }
    const int64_t sbs_per_exp = n_rows * (n_cols / 256);
    const unsigned blocks_per_exp = (unsigned) std::min<int64_t>((sbs_per_exp + 7) / 8, 128);
    const dim3 grid(blocks_per_exp, (unsigned) n_exp);
    iq_files::load_modules();
    cudaStream_t s = (cudaStream_t) stream;
    uint8_t* dst_b = static_cast<uint8_t*>(dst);
    switch (t) {
        case 16: dequant_experts_mxfp8_iq_kernel<16><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 17: dequant_experts_mxfp8_iq_kernel<17><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 18: dequant_experts_mxfp8_iq_kernel<18><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 19: dequant_experts_mxfp8_iq_kernel<19><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 21: dequant_experts_mxfp8_iq_kernel<21><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 22: dequant_experts_mxfp8_iq_kernel<22><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        case 29: dequant_experts_mxfp8_iq_kernel<29><<<grid, 256, 0, s>>>(ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
        default: dequant_experts_mxfp8_generic_kernel<<<grid, 256, 0, s>>>(t, ptrs, mat_off, sbs_per_exp, dst_b, dst_stride); break;
    }
    check("iq_dequant_experts_mxfp8");
}

void iq_files::load_mmvq() { cuda_launch::load_module<embed_rows_kernel>(); }

}  // namespace basalt::kernels
