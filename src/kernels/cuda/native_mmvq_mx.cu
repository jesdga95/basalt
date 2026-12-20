// src/kernels/cuda/native_mmvq_mx.cu - native_mmvq for MXFP8 (type 46) and BF16 (type 30) rows on tensor cores, against
// the Q8_1 activations of every other native_mmvq type (see include/basalt/kernels/native_mmvq.hpp).
//
// The arithmetic of nvfp4_grouped_mma.cuh's MXFP8 experts (mx_tile_mma): a block of 8 or 16 weight rows, its 8 logical
// warps taking the rows' 32-value blocks u = w + 8 j in turn; each block is two k16 MMAs from zero on exact operands
// (E4M3 codes and int8 values as f16, or BF16 weights and int8 values as bf16), then added as (d_x d_w) times that to
// one of four fp32 chains (j mod 4). Each logical warp's chains are added as (c0 + c2) + (c1 + c3), the warps as
// ((w0 + w4) + (w2 + w6)) + ((w1 + w5) + (w3 + w7)). A 16-warp block pairs (c0, c2) on warps 0..7 and (c1, c3) on
// warps 8..15; a 32-warp block splits all four chains across four physical warps per logical warp (wp = 8 c + w). All
// variants replay the exact same tree, so every output is bitwise identical across warp counts, row block sizes, load
// widths, and column counts.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q8_1_warp.cuh"
#include "basalt/kernels/pdl.hpp"
#include "mx_mma.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kMxBlock = 132;   // block_mxfp8: 4 UE8M0 scales, then 128 E4M3 codes
constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

int device_sms(cudaStream_t stream) {
    static std::atomic<int> known[64];
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    if (dev < 0 || dev >= 64) return 0;
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int sms = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            v = sms;
        } else {
            (void) cudaGetLastError();
            v = -1;
        }
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Read-only weight load for MXFP8: wide blocks (16 or 32 warps, >= 4 superblocks per step) add a 256B L2 prefetch
// hint on the read-only path (without evict_first, so resident L2 data for adjacent kernels is not displaced); 8-warp
// blocks keep plain __ldg to avoid L2 over-fetching across high concurrent row counts.
template <int WPB>
__device__ __forceinline__ uint32_t ld_mx_u32(const void* p) {
    if constexpr (WPB >= 16) {
        uint32_t v;
        asm volatile("ld.global.nc.L2::256B.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
        return v;
    } else {
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    }
}
#endif

// A 16-output tile consists of 512 code bytes per 32 inputs followed by
// 16 scale bytes per 32 inputs. Four 128-byte planes cover the two halves
// of the two k16 operands. Each sector holds two inputs for all 16 outputs.
// The first and second halfwords feed output g and output g+8, respectively.
__global__ void pair_layout(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                            int n_in, unsigned* invalid) {
    const int nb = n_in / 32;
    const int row = 16 * blockIdx.x;
    const int u = 8 * blockIdx.y + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane % 8, t = lane / 8;
    const int stride = (n_in / 128) * kMxBlock;
    const uint8_t* a = src + (row + g) * stride + (u >> 2) * kMxBlock;
    const uint8_t* b = a + 8 * stride;
    uint8_t* tile = dst + row * stride;
    if (t == 0) {
        reinterpret_cast<uint16_t*>(tile + 512 * nb)[8 * u + g] = a[u & 3] | (b[u & 3] << 8);
    }
    uint32_t* word = reinterpret_cast<uint32_t*>(tile + 512 * u) + lane;
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = 4 + 32 * (u & 3) + 4 * t + 16 * j;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(a + k);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(b + k);
        // A skipped zero times a NaN would change a result. Leave any
        // matrix with a nonfinite E4M3 code in the ordinary layout.
        bad |= __vcmpeq4(lo & 0x7f7f7f7fu, 0x7f7f7f7fu);
        bad |= __vcmpeq4(hi & 0x7f7f7f7fu, 0x7f7f7f7fu);
        word[64 * j]      = __byte_perm(lo, hi, 0x5410);
        word[64 * j + 32] = __byte_perm(lo, hi, 0x7632);
    }
    if (bad) atomicOr(invalid, 1u);
}

__device__ __forceinline__ unsigned conditional_word(const unsigned* p, unsigned mask) {
    unsigned value = 0;
    asm("{ .reg .pred active; setp.ne.b32 active,%1,0; @active ld.global.cg.b32 %0,[%2]; }" : "+r"(value) : "r"(mask), "l"(p));
    return value;
}

__device__ __forceinline__ unsigned all_columns(unsigned word) {
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    return word | __shfl_xor_sync(0xffffffffu, word, 8);
}

// In a quad of groups, the four g values read the live activation columns,
// substituting column zero for inactive lanes. Shuffle by 4 and 8 lanes
// to join the masks across the quad. Both quads therefore skip exactly
// the pairs that are zero for every live column. Keep the same two
// accumulation chains per output and 16-way reduction as the dense path.
template <int K>
__global__ void __launch_bounds__(512, 2)
    pair_down(const unsigned char* __restrict__ w, const unsigned* __restrict__ x, float* __restrict__ y, int t_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float partial[16 * 128];
    pdl_launch_dependents();
    pdl_wait();
    constexpr int nb = K / 32;
    constexpr int M = 3072;
    const int r = blockIdx.x;
    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int c = g % 4 < t_count ? g % 4 : 0;
    const unsigned* xg = x + 9 * nb * c;
    const unsigned* x0 = x + 9 * nb * (t * 2 < t_count ? t * 2 : 0);
    const unsigned* x1 = x + 9 * nb * (t * 2 + 1 < t_count ? t * 2 + 1 : 0);
    const unsigned char* base = w + r * nb * 528;
    const unsigned* tile = reinterpret_cast<const unsigned*>(base) + 8 * t + g;
    const unsigned short* sc = reinterpret_cast<const unsigned short*>(base + nb * 512) + g;
    constexpr float zero[4] = {};
    float acc[2][4] = {};
#pragma unroll 2
    for (int i = 0; i < nb / 16; i++) {
        const int u = wp + 16 * i;
        const unsigned lo = __ldg(xg + u * 9 + 1 + t), hi = __ldg(xg + u * 9 + 5 + t);
        const unsigned ml = all_columns(lo), mh = all_columns(hi);
        const unsigned s = __ldg(sc + 8 * u);
        const unsigned* p = tile + 128 * u;
        const unsigned a = conditional_word(p, ml & 65535);
        const unsigned b = conditional_word(p + 32, ml >> 16);
        const unsigned d = conditional_word(p + 64, mh & 65535);
        const unsigned e = conditional_word(p + 96, mh >> 16);
        const float dx0 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x0 + u * 9))));
        const float dx1 = __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(x1 + u * 9))));
        const float dw0 = mxmma::ue8m0_f32(s & 255), dw1 = mxmma::ue8m0_f32(s >> 8);
        unsigned a0[4] = {mxmma::e4m3x2_half2(a), mxmma::e4m3x2_half2(a >> 16), mxmma::e4m3x2_half2(b),
                          mxmma::e4m3x2_half2(b >> 16)};
        unsigned a1[4] = {mxmma::e4m3x2_half2(d), mxmma::e4m3x2_half2(d >> 16), mxmma::e4m3x2_half2(e),
                          mxmma::e4m3x2_half2(e >> 16)};
        unsigned b00, b01, b10, b11;
        mxmma::s8x4_half2(lo, b00, b01);
        mxmma::s8x4_half2(hi, b10, b11);
        float dot[4];
        mxmma::mma_f16_k16(dot, a0, b00, b01, zero);
        mxmma::mma_f16_k16(dot, a1, b10, b11, dot);
        acc[i % 2][0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], acc[i % 2][0]);
        acc[i % 2][1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], acc[i % 2][1]);
        acc[i % 2][2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], acc[i % 2][2]);
        acc[i % 2][3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], acc[i % 2][3]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int idx = (t * 2 + (q & 1)) * 16 + (q / 2) * 8 + g;
        partial[wp * 128 + (idx ^ ((idx >> 2) & 24))] = __fadd_rn(acc[0][q], acc[1][q]);
    }
    __syncthreads();
    if (tid < t_count * 16) {
        const float* p = partial + (tid ^ ((tid >> 2) & 24));
        float z[8];
#pragma unroll
        for (int j = 0; j < 8; j++)
            z[j] = __fadd_rn(p[j * 128], p[(j + 8) * 128]);
        const float l = __fadd_rn(__fadd_rn(z[0], z[4]), __fadd_rn(z[2], z[6]));
        const float h = __fadd_rn(__fadd_rn(z[1], z[5]), __fadd_rn(z[3], z[7]));
        y[tid / 16 * M + 16 * r + tid % 16] = __fadd_rn(l, h);
    }
#else
    __trap();
#endif
}

// Read-only loads can move before a grid dependency wait. Use coherent reads
// of activations in fixed-width specializations where the compiler can hoist them.
template <bool COHERENT, class T>
__device__ __forceinline__ T mx_input(const T* p) {
    if constexpr (COHERENT) return *p;
    else return __ldg(p);
}

/// Stage: rows [row0, row0 + RPB) of `w_base` times columns [col0, col0 + 8 CT) of `x_base` (column c at
/// `x_base + c * x_col_words`), written to `y_base + (col0 + col) * y_col_stride + row0 + row`.
/// WPB is 8 (4 chains/warp), 16 (2 chains/warp), or 32 (1 chain/warp); RPB is 8 or 16 rows/block.
/// BF16_U4 uses 16-byte cache-streaming loads for BF16. GATHER: the block's rows are w_base's rows gather[row0 + i]
/// (written at row0 + i as before), each the bits it has in place.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool VERIFY = false, bool PAIRS = false,
          bool COHERENT_X = false, bool CODES = false>
__device__ __forceinline__ void mx_mmvq_stage(const uint8_t* __restrict__ w_base, const uint32_t* x_base,
                                              float* __restrict__ y_base, int n_in, int ncols, int64_t x_col_words,
                                              int64_t y_col_stride, int row0, int col0, int tid, float* s_part,
                                              const int* __restrict__ gather = nullptr, float cap = 0.f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16 || WPB == 32);
    static_assert(RPB == 8 || RPB == 16);
    constexpr int kThreads = 32 * WPB;
    constexpr int kChains = 32 / WPB;
    constexpr int kQ = RPB == 16 ? 4 : 2;
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp_lo = wp & 7, wp_hi = wp >> 3;
    const int nb = n_in / 32;
    const int64_t rb = row_bytes<TY>(n_in);
    const uint8_t* wra = w_base + (int64_t) (GATHER ? gather[row0 + g] : row0 + g) * rb;
    const uint8_t* wrb = GATHER ? w_base + (int64_t) gather[row0 + 8 + g] * rb : wra + 8 * rb;
    // the thread's activation columns: B fragment column 8 ct + g, C fragment columns 8 ct + 2 t and the next
    const uint32_t* xg[CT];
    const uint32_t* x0[CT];
    const uint32_t* x1[CT];
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        const int cg = col0 + 8 * ct + g, c0 = col0 + 8 * ct + 2 * t;
        if constexpr (VERIFY) {
            // The MMA always consumes eight columns. Empty columns can read the
            // first column since only live columns are stored.
            xg[ct] = x_base + (int64_t) (cg < ncols ? cg : 0) * x_col_words;
            x0[ct] = x_base + (int64_t) (c0 < ncols ? c0 : 0) * x_col_words;
            x1[ct] = x_base + (int64_t) (c0 + 1 < ncols ? c0 + 1 : 0) * x_col_words;
        } else {
            xg[ct] = cg < ncols ? x_base + (int64_t) cg * x_col_words : nullptr;
            x0[ct] = c0 < ncols ? x_base + (int64_t) c0 * x_col_words : nullptr;
            x1[ct] = c0 + 1 < ncols ? x_base + (int64_t) (c0 + 1) * x_col_words : nullptr;
        }
    }
    float acc[CT][kChains][kQ] = {};
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int src0 = (g << 2) | (t >> 1), src1 = src0 | 2;
#pragma unroll 4
    for (int m = 0; m < (nb + WPB - 1) / WPB; ++m) {
        const int u = wp + WPB * m;
        if (u >= nb) break;   // warp-uniform: the warps past the row's last block
        const int s = kChains == 1 ? 0 : (m & (kChains - 1));
        uint32_t a0[4], a1[4];
        float dwa = 1.0f, dwb = 1.0f;
        if constexpr (PAIRS) {
            static_assert(TY == 46 && RPB == 16 && !GATHER);
            const uint8_t* tile = w_base + row0 * rb;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + u * 512) + t * 8 + g;
            const uint32_t scales = __ldg(reinterpret_cast<const uint16_t*>(tile + 512 * nb) + u * 8 + g);
            dwa = mxmma::ue8m0_f32(scales & 255);
            dwb = mxmma::ue8m0_f32(scales >> 8);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t q0 = __ldg(p + j * 32), q1 = __ldg(p + j * 32 + 64);
                a0[2 * j]     = mxmma::e4m3x2_half2(q0);
                a0[2 * j + 1] = mxmma::e4m3x2_half2(q0 >> 16);
                a1[2 * j]     = mxmma::e4m3x2_half2(q1);
                a1[2 * j + 1] = mxmma::e4m3x2_half2(q1 >> 16);
            }
        } else if constexpr (TY == 46) {
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            // Keep the 4-byte UE8M0 header on read-only L1 (__ldg): 4 warps share each superblock's header.
            dwa = mxmma::ue8m0_f32(__ldg(ba + (u & 3)));
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                const uint32_t wb0 = ld_mx_u32<WPB>(qb);
                const uint32_t wb1 = ld_mx_u32<WPB>(qb + 16);
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(__ldg(bb + (u & 3)));
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else if constexpr (BF16_U4) {   // four lanes read 64 contiguous bytes via 16-byte streaming loads, then shuffle
            const uint4 qa = ld_cs_u4(wra + 64 * u + 16 * t);
            const uint32_t a0_lo_x = __shfl_sync(0xffffffffu, qa.x, src0);
            const uint32_t a0_lo_y = __shfl_sync(0xffffffffu, qa.y, src0);
            const uint32_t a0_hi_x = __shfl_sync(0xffffffffu, qa.z, src0);
            const uint32_t a0_hi_y = __shfl_sync(0xffffffffu, qa.w, src0);
            const uint32_t a1_lo_x = __shfl_sync(0xffffffffu, qa.x, src1);
            const uint32_t a1_lo_y = __shfl_sync(0xffffffffu, qa.y, src1);
            const uint32_t a1_hi_x = __shfl_sync(0xffffffffu, qa.z, src1);
            const uint32_t a1_hi_y = __shfl_sync(0xffffffffu, qa.w, src1);
            a0[0] = (t & 1) ? a0_hi_x : a0_lo_x; a0[2] = (t & 1) ? a0_hi_y : a0_lo_y;
            a1[0] = (t & 1) ? a1_hi_x : a1_lo_x; a1[2] = (t & 1) ? a1_hi_y : a1_lo_y;
            if constexpr (RPB == 16) {
                const uint4 qb = ld_cs_u4(wrb + 64 * u + 16 * t);
                const uint32_t b0_lo_x = __shfl_sync(0xffffffffu, qb.x, src0);
                const uint32_t b0_lo_y = __shfl_sync(0xffffffffu, qb.y, src0);
                const uint32_t b0_hi_x = __shfl_sync(0xffffffffu, qb.z, src0);
                const uint32_t b0_hi_y = __shfl_sync(0xffffffffu, qb.w, src0);
                const uint32_t b1_lo_x = __shfl_sync(0xffffffffu, qb.x, src1);
                const uint32_t b1_lo_y = __shfl_sync(0xffffffffu, qb.y, src1);
                const uint32_t b1_hi_x = __shfl_sync(0xffffffffu, qb.z, src1);
                const uint32_t b1_hi_y = __shfl_sync(0xffffffffu, qb.w, src1);
                a0[1] = (t & 1) ? b0_hi_x : b0_lo_x; a0[3] = (t & 1) ? b0_hi_y : b0_lo_y;
                a1[1] = (t & 1) ? b1_hi_x : b1_lo_x; a1[3] = (t & 1) ? b1_hi_y : b1_lo_y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        } else {   // values 4 t .. 4 t + 3 and 16 + 4 t .. as bf16 pairs
            const uint2 va0 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 4 * t)));
            const uint2 va1 = __ldg(reinterpret_cast<const uint2*>(wra + 2 * (32 * u + 16 + 4 * t)));
            a0[0] = va0.x; a0[2] = va0.y;
            a1[0] = va1.x; a1[2] = va1.y;
            if constexpr (RPB == 16) {
                const uint2 vb0 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 4 * t)));
                const uint2 vb1 = __ldg(reinterpret_cast<const uint2*>(wrb + 2 * (32 * u + 16 + 4 * t)));
                a0[1] = vb0.x; a0[3] = vb0.y;
                a1[1] = vb1.x; a1[3] = vb1.y;
            } else {
                a0[1] = 0u; a0[3] = 0u;
                a1[1] = 0u; a1[3] = 0u;
            }
        }
#pragma unroll
        for (int ct = 0; ct < CT; ++ct) {
            if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform: the column tiles past the call's columns
            const uint32_t q0 = (VERIFY || xg[ct]) ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 1 + t) : 0u;
            const uint32_t q1 = (VERIFY || xg[ct]) ? mx_input<COHERENT_X>(xg[ct] + 9 * u + 5 + t) : 0u;
            const float d0 = (VERIFY || x0[ct]) ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
            const float d1 = (VERIFY || x1[ct]) ? __half2float(__ushort_as_half(mx_input<COHERENT_X>(reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
            float c[4];
            if constexpr (TY == 46) {
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q0, b00, b01);
                mxmma::s8x4_half2(q1, b10, b11);
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][s][0] = __fmaf_rn(__fmul_rn(d0, dwa), c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(__fmul_rn(d1, dwa), c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(__fmul_rn(d0, dwb), c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(__fmul_rn(d1, dwb), c[3], acc[ct][s][3]);
                }
            } else {
                mxmma::mma_bf16_k16(c, a0, mxmma::s8x2_bf16x2(q0), mxmma::s8x2_bf16x2(q0 >> 16), kZero);
                mxmma::mma_bf16_k16(c, a1, mxmma::s8x2_bf16x2(q1), mxmma::s8x2_bf16x2(q1 >> 16), c);
                acc[ct][s][0] = __fmaf_rn(d0, c[0], acc[ct][s][0]);
                acc[ct][s][1] = __fmaf_rn(d1, c[1], acc[ct][s][1]);
                if constexpr (RPB == 16) {
                    acc[ct][s][2] = __fmaf_rn(d0, c[2], acc[ct][s][2]);
                    acc[ct][s][3] = __fmaf_rn(d1, c[3], acc[ct][s][3]);
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
        if (ct > 0 && col0 + 8 * ct >= ncols) break;   // block-uniform
        if (ct > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < kQ; ++q) {
            const int col = 2 * t + (q & 1), row = 8 * (q >> 1) + g;
            float val;
            if constexpr (WPB == 8) {
                const float u0 = __fadd_rn(acc[ct][0][q], acc[ct][2][q]);
                const float u1 = __fadd_rn(acc[ct][1][q], acc[ct][3][q]);
                val = __fadd_rn(u0, u1);
            } else if constexpr (WPB == 16) {
                val = __fadd_rn(acc[ct][0][q], acc[ct][1][q]);
            } else {
                val = acc[ct][0][q];
            }
            // Each emitting warp writes four columns two apart. Fold the column pair
            // into the bank index, leaving each adjacent pair of output columns contiguous.
            const int i = col * RPB + row;
            if constexpr (VERIFY) s_part[wp * 128 + (i ^ ((i >> 2) & 24))] = val;
            else s_part[i * (WPB + 1) + wp_hi * 8 + wp_lo] = val;
        }
        __syncthreads();
        // For activation codes each CTA holds two independent 16-row tiles. A full
        // warp reads a whole 32-value block, retaining the same FP32 reduction.
        static_assert(!CODES || (TY == 46 && CT == 1 && RPB == 16 && VERIFY && !GATHER && !PAIRS));
        for (int emit = CODES ? int(threadIdx.x) : tid;
             emit < (CODES ? ncols * 32 : 8 * RPB); emit += kThreads) {
            const int idx = CODES ? ((emit >> 5) * 16 + (emit & 15)) : emit;
            const int row = idx & (RPB - 1), col = idx / RPB;
            if (col0 + 8 * ct + col >= ncols) continue;
            constexpr int stride = VERIFY ? 128 : 1;
            // All emitting warps are in the first tile's subgroup, ncols <= 4.
            const float* tile = CODES ? s_part + ((emit >> 4) & 1) * (128 * WPB) : s_part;
            const float* p = tile + (VERIFY ? (idx ^ ((idx >> 2) & 24)) : idx * (WPB + 1));
            float wv[8];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if constexpr (WPB == 8) {
                    wv[w] = p[w * stride];
                } else if constexpr (WPB == 16) {
                    wv[w] = __fadd_rn(p[w * stride], p[(8 + w) * stride]);
                } else {
                    const float u0 = __fadd_rn(p[w * stride], p[(16 + w) * stride]);
                    const float u1 = __fadd_rn(p[(8 + w) * stride], p[(24 + w) * stride]);
                    wv[w] = __fadd_rn(u0, u1);
                }
            }
            const float r0 = __fadd_rn(__fadd_rn(wv[0], wv[4]), __fadd_rn(wv[2], wv[6]));
            const float r1 = __fadd_rn(__fadd_rn(wv[1], wv[5]), __fadd_rn(wv[3], wv[7]));
            const float total = __fadd_rn(r0, r1);
            if constexpr (CODES) {
                const float v = fmaxf(cap * tanhf(total / cap), 0.f);
                half2* ds = reinterpret_cast<half2*>(y_base) + 9 * ((col * y_col_stride + row0) / 32);
                q8_1_warp(v * v, ds, reinterpret_cast<int8_t*>(ds + 1), emit & 31);
            } else {
                y_base[(int64_t) (col0 + 8 * ct + col) * y_col_stride + row0 + row] = total;
            }
        }
    }
#else
    (void) w_base; (void) x_base; (void) y_base; (void) n_in; (void) ncols;
    (void) x_col_words; (void) y_col_stride; (void) row0; (void) col0; (void) tid; (void) s_part; (void) gather;
    __trap();
#endif
}

/// Rows [RPB * blockIdx.x, + RPB) times columns [8 CT blockIdx.y, + 8 CT) of the Q8_1 activations X (column c's blocks at
/// X + 9 c (n_in / 32) words). TY 46: block_mxfp8 rows; TY 30: BF16 rows.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool PAIRS = false, int Width = 0>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_kernel(const uint8_t* __restrict__ W, const uint32_t* X,
                                                           float* __restrict__ Y, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    if constexpr (Width == 1536) {
        // Each warp prefetches one short weight row while the producer finishes the activations.
        static_assert(TY == 46 && WPB == RPB);
        constexpr int bytes = (Width / 128) * kMxBlock;
        const int row = (int) blockIdx.x * RPB + (threadIdx.x >> 5);
        const int off = (threadIdx.x & 31) * 128;
        if (off < bytes)
            asm volatile("prefetch.global.L2 [%0];" :: "l"(W + (int64_t) row * bytes + off));
    }
    pdl_wait();
    if constexpr (Width) n_in = Width;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    constexpr bool verify = TY == 46 && CT == 1 && RPB == 16;
    mx_mmvq_stage<TY, CT, WPB, BF16_U4, RPB, false, verify, PAIRS, Width != 0>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                             (int) blockIdx.x * RPB, (int) blockIdx.y * 8 * CT, (int) threadIdx.x,
                                             s_part);
}

template <int WPB>
__global__ void __launch_bounds__(64 * WPB) mx_up_codes_kernel(const uint8_t* __restrict__ w, const uint32_t* x,
                                                               float* __restrict__ y, int rows, int cols, float cap) {
    __shared__ float planes[2 * 128 * WPB];
    const int part = int(threadIdx.x) / (32 * WPB);
    const int tid = int(threadIdx.x) % (32 * WPB);
    pdl_launch_dependents();
    pdl_wait();
    mx_mmvq_stage<46, 1, WPB, false, 16, false, true, false, true, true>(
        w, x, y, 3072, cols, 864, rows, int(blockIdx.x) * 32 + part * 16, 0, tid, planes + part * 128 * WPB, nullptr, cap);
}

/// Two equal-shape matrices sharing one Q8_1 input: blockIdx.y selects matrix 0 or 1, blockIdx.z the column tile.
template <int TY, int CT, int WPB, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_pair_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1, const uint32_t* __restrict__ X,
    float* __restrict__ Y0, float* __restrict__ Y1, int n_in, int n_out, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const uint8_t* W = blockIdx.y == 0 ? W0 : W1;
    float* Y = blockIdx.y == 0 ? Y0 : Y1;
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W, X, Y, n_in, ncols, x_col_words, (int64_t) n_out,
                                           (int) blockIdx.x * RPB, (int) blockIdx.z * 8 * CT, (int) threadIdx.x,
                                           s_part);
}

/// Block-diagonal grouped variant: group blockIdx.y, rows [RPB * blockIdx.x, + RPB), columns [8 CT blockIdx.z, + 8 CT).
template <int TY, int CT, int WPB = 8, int RPB = 16>
__global__ void __launch_bounds__(32 * WPB) mx_mmvq_grouped_kernel(const uint8_t* __restrict__ W,
                                                                   const uint32_t* __restrict__ X,
                                                                   float* __restrict__ Y, int n_in, int n_out,
                                                                   int n_groups, int ncols) {
    __shared__ float s_part[8 * RPB * (WPB + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int grp = (int) blockIdx.y;
    const int64_t rb = row_bytes<TY>(n_in);
    const int64_t group_x_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<TY, CT, WPB, false, RPB>(W + (int64_t) grp * n_out * rb, X + (int64_t) grp * group_x_words,
                                           Y + (int64_t) grp * n_out, n_in, ncols, (int64_t) n_groups * group_x_words,
                                           (int64_t) n_groups * n_out, (int) blockIdx.x * RPB,
                                           (int) blockIdx.z * 8 * CT, (int) threadIdx.x, s_part);
}

/// Listed rows: column blockIdx.y's rows list[c * cap + i] for i < count[c] (16 a block), their logits into
/// y[c * cap + i]. The list is padded with valid rows to a multiple of 16.
__global__ void __launch_bounds__(512) mx_mmvq_rows_kernel(const uint8_t* __restrict__ W, const uint32_t* __restrict__ X,
                                                           int n_in, const int* __restrict__ list,
                                                           const int* __restrict__ count, int cap, float* __restrict__ Y) {
    __shared__ float s_part[8 * 16 * (16 + 1)];
    pdl_launch_dependents();
    pdl_wait();
    const int c = (int) blockIdx.y, row0 = (int) blockIdx.x * 16;
    if (row0 >= count[c]) return;   // block-uniform
    const int64_t x_col_words = (int64_t) (n_in / 32) * 9;
    mx_mmvq_stage<46, 1, 16, false, 16, true>(W, X + (int64_t) c * x_col_words, Y + (int64_t) c * cap, n_in, 1,
                                              x_col_words, 0, row0, 0, (int) threadIdx.x, s_part, list + (int64_t) c * cap);
}

template <int TY>
void launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument(TY == 46 ? "native MXFP8 MMVQ requires n_in a positive multiple of 128"
                                             : "native BF16 MMVQ requires n_in a positive multiple of 32");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 / BF16 MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const dim3 grid((unsigned) row_blocks, (unsigned) y_tiles);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if constexpr (TY == 46) {
        const int sms = device_sms(s);
        const int blocks = row_blocks * y_tiles;
        // Wave-fit warp and row-block selection from SM count and K length:
        // - <= sms/4 blocks with long K (ct==1): 8 rows/block x 32 warps doubles active SM occupancy.
        // - <= sms blocks with long K: 32 warps/block fills a single wave at 1 block/SM.
        // - <= 2*sms blocks (nb>=48) or multi-wave rows of nb>=96: 16 warps/block fits 2 blocks/SM in one wave and
        //   widens contiguous per-row bursts without spilling into a partial 32-warp tail wave (a [18432 x 3072] at
        //   T=1: 41.0 -> 38.9 us; [3072 x 1536]: 8.2 -> 6.1 us; a [262144 x 3072] head: 537 -> 500 us).
        // The 512-row index and key projections also underfill a wave.
        // At K=3072 each of the 32 warps gets three complete steps.
        const bool index = n_in == 3072 && n_out == 512 && ncols <= 4;
        const bool narrow_32w = ct == 1 && (nb >= 128 || index) && sms > 0 && blocks <= sms / 4;
        const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
        const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
        if (ct == 1) {
            if (narrow_32w) {
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 8>, grid8, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_out == 3072 && n_in == 1536) {
                // Three full iterations for the short output projection.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, false, 1536>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_out == 3072 && (n_in == 12288 || (n_in == 4096 && ncols <= 4))) {
                // Spread longer rows over more blocks without changing which warps sum a row.
                const dim3 grid8((unsigned) (n_out / 8), (unsigned) y_tiles);
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 8>, grid8, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w && n_in == 3072) {
                // Six full iterations per warp. Keep the same two accumulation chains and reduction.
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, false, 3072>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 1, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else if (ct == 2) {
            if (wide_32w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 32, false, 16>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            } else if (mid_16w) {
                launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16>, grid, dim3(512), 0, s, w, x, y, n_in, n_out, ncols);
            } else {
                launch_pdl(mx_mmvq_kernel<46, 2, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            }
        } else {
            launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    } else {
        const bool aligned16 = (reinterpret_cast<uintptr_t>(weights) & 15) == 0;
        if (ct == 1) {
            if (aligned16 && nb >= 128)
                launch_pdl(mx_mmvq_kernel<30, 1, 32, true>, grid, dim3(1024), 0, s, w, x, y, n_in, n_out, ncols);
            else if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 1, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 1, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else if (ct == 2) {
            if (aligned16)
                launch_pdl(mx_mmvq_kernel<30, 2, 8, true>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
            else
                launch_pdl(mx_mmvq_kernel<30, 2, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        } else {
            launch_pdl(mx_mmvq_kernel<30, 4, 8, false>, grid, dim3(256), 0, s, w, x, y, n_in, n_out, ncols);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 / BF16 MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1, int n_in,
                 int n_out, int ncols, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ requires n_out a multiple of 16");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 paired MMVQ requires ncols > 0");
    if (!weights0 || !weights1 || !x_q8_1 || !y0 || !y1 || (reinterpret_cast<uintptr_t>(weights0) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(weights1) & 7) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(y0) & 3) != 0 || (reinterpret_cast<uintptr_t>(y1) & 3) != 0)
        throw std::invalid_argument("native MXFP8 paired MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const int row_blocks = n_out / kRowsPerBlock;
    const int y_tiles = (ncols + 8 * ct - 1) / (8 * ct);
    const int nb = n_in / 32;
    const auto s = static_cast<cudaStream_t>(stream);
    const int sms = device_sms(s);
    const int blocks = 2 * row_blocks * y_tiles;
    const bool wide_32w = ct <= 2 && nb >= 128 && sms > 0 && blocks <= sms;
    const bool mid_16w = ct <= 2 && sms > 0 && ((blocks <= 2 * sms && nb >= 48) || nb >= 96);
    const dim3 grid((unsigned) row_blocks, 2u, (unsigned) y_tiles);
    const auto* w0 = static_cast<const uint8_t*>(weights0);
    const auto* w1 = static_cast<const uint8_t*>(weights1);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    if (ct == 1) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 1, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else if (ct == 2) {
        if (wide_32w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 32>, grid, dim3(1024), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else if (mid_16w)
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 16>, grid, dim3(512), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
        else
            launch_pdl(mx_mmvq_pair_kernel<TY, 2, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    } else {
        launch_pdl(mx_mmvq_pair_kernel<TY, 4, 8>, grid, dim3(256), 0, s, w0, w1, x, y0, y1, n_in, n_out, ncols);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("native MXFP8 paired MMVQ launch: ") + cudaGetErrorString(e));
}

template <int TY>
void launch_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups, int ncols,
                    void* stream) {
    if (n_in <= 0 || n_in % (TY == 46 ? 128 : 32) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_in a positive multiple of 128");
    if (n_out <= 0 || n_out % kRowsPerBlock != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_out a multiple of 16");
    if (n_groups <= 0 || n_groups > 65535)
        throw std::invalid_argument("native MXFP8 grouped MMVQ requires n_groups in 1..65535");
    if (ncols <= 0) throw std::invalid_argument("native MXFP8 grouped MMVQ requires ncols > 0");
    if (!weights || !x_q8_1 || !y || (reinterpret_cast<uintptr_t>(weights) & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0 || (reinterpret_cast<uintptr_t>(y) & 3) != 0)
        throw std::invalid_argument("native MXFP8 grouped MMVQ: null or misaligned pointer");
    const int ct = ncols <= 8 ? 1 : ncols <= 16 ? 2 : 4;
    const dim3 grid((unsigned) (n_out / kRowsPerBlock), (unsigned) n_groups,
                    (unsigned) ((ncols + 8 * ct - 1) / (8 * ct)));
    const dim3 threads(256);
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const uint32_t*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ct == 1) launch_pdl(mx_mmvq_grouped_kernel<TY, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else if (ct == 2) launch_pdl(mx_mmvq_grouped_kernel<TY, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    else launch_pdl(mx_mmvq_grouped_kernel<TY, 4>, grid, threads, 0, s, w, x, y, n_in, n_out, n_groups, ncols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("native MXFP8 grouped MMVQ launch: ") + cudaGetErrorString(e));
}

}  // namespace

// Scratch is unused session storage during attachment. Flag a matrix as
// paired only after checking its codes and completing the in-place update.
bool native_mxfp8_pairs(uint8_t* weights, int n_in, void* scratch, size_t bytes, bool& packed) {
    packed = false;
    if (n_in != 4096 && n_in != 12288) return true;
    const size_t size = 3072ull * (n_in / 128) * kMxBlock;
    if (!scratch || bytes < size + sizeof(unsigned)) return true;
    auto* dst = static_cast<uint8_t*>(scratch);
    auto* flag = reinterpret_cast<unsigned*>(dst + size);
    if (cudaMemset(flag, 0, sizeof(unsigned)) != cudaSuccess) return false;
    pair_layout<<<dim3(192, n_in / 256), 256>>>(weights, dst, n_in, flag);
    unsigned invalid = 1;
    if (cudaGetLastError() != cudaSuccess || cudaMemcpy(&invalid, flag, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess)
        return false;
    if (invalid) return true;
    if (cudaMemcpy(weights, dst, size, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
    packed = true;
    return true;
}

void native_mxfp8_paired_mmvq(const uint8_t* w, const void* xq, float* y, int n_in, int ncols, void* stream) {
    if ((n_in != 12288 && n_in != 4096) || ncols < 1 || ncols > 32)
        throw std::invalid_argument("invalid paired MXFP8 window");
    const auto* x = static_cast<const uint32_t*>(xq);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols <= 4) {
        if (n_in == 12288) launch_pdl(pair_down<12288>, dim3(192), dim3(512), 0, s, w, x, y, ncols);
        else               launch_pdl(pair_down<4096>, dim3(192), dim3(512), 0, s, w, x, y, ncols);
    } else if (ncols <= 8) {
        launch_pdl(mx_mmvq_kernel<46, 1, 16, false, 16, true>, dim3(192), dim3(512), 0, s, w, x, y, n_in, 3072, ncols);
    } else if (ncols <= 16) {
        launch_pdl(mx_mmvq_kernel<46, 2, 16, false, 16, true>, dim3(192), dim3(512), 0, s, w, x, y, n_in, 3072, ncols);
    } else {
        launch_pdl(mx_mmvq_kernel<46, 4, 8, false, 16, true>, dim3(192), dim3(256), 0, s, w, x, y, n_in, 3072, ncols);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("paired MXFP8 MMVQ launch: ") + cudaGetErrorString(e));
}

namespace {
// 32 consecutive Q8_1 columns of length K. A warp writes exactly the
// two B fragments needed by one 16 x 8 x 32 dot and four pairs of scales.
template<int K> struct alignas(128) Set32 {
    uint2 values[K / 32][4][32];
    float2 scales[K / 32][4][4];
};
template<int K>
__global__ void __launch_bounds__(128) pack_columns(const uint32_t* __restrict__ X, Set32<K>* __restrict__ dst) {
    pdl_launch_dependents();
    pdl_wait();
    const int u = blockIdx.x, ct = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    constexpr int col = 9 * (K / 32);
    const uint32_t* x = X + 8 * ct * col + 9 * u;
    const uint32_t lo = x[g * col + 1 + t], hi = x[g * col + 5 + t];
    dst->values[u][ct][lane] = make_uint2(lo, hi);
    if (g == 0) {
        const float a = __half2float(__ushort_as_half(x[2 * t * col] & 65535u));
        const float b = __half2float(__ushort_as_half(x[(2 * t + 1) * col] & 65535u));
        dst->scales[u][ct][t] = make_float2(a, b);
    }
}

// Preserve the same four-chain and eight-warp reduction tree with one
// partial plane per tile. One barrier is enough for all 32 columns.
template<int K, bool PAIRS, int WPB>
__global__ void __launch_bounds__(WPB * 32, 16 / WPB) mx_packed32_kernel(
    const uint8_t* __restrict__ w, const Set32<K>* __restrict__ x, float* __restrict__ y, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16);
    constexpr int C = 32 / WPB, rb = (K / 128) * 132;
    __shared__ float partial[4 * WPB * 128];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 16;
    const uint8_t* w0 = w + (row0 + g) * rb;
    float sums[4][C][4] = {};
    constexpr float zero[4] = {};
    pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int k = 0; k < K / 32; k += 32) {
#pragma unroll
        for (int s = 0; s < C; s++) {
            const int u = k + s * WPB + wp;
            if constexpr (K % 1024 != 0) {
                if (u >= K / 32) break;
            }
            uint32_t a[2][4];
            float d0, d1;
            if constexpr (PAIRS) {
                const uint8_t* tile = w + row0 * rb;
                const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + u * 512) + t * 8 + g;
                const uint32_t h = __ldg(reinterpret_cast<const uint16_t*>(tile + 512 * (K / 32)) + u * 8 + g);
                d0 = mxmma::ue8m0_f32(h & 255);
                d1 = mxmma::ue8m0_f32(h >> 8);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lo = __ldg(p + j * 32), hi = __ldg(p + j * 32 + 64);
                    a[0][2 * j] = mxmma::e4m3x2_half2(lo);
                    a[0][2 * j + 1] = mxmma::e4m3x2_half2(lo >> 16);
                    a[1][2 * j] = mxmma::e4m3x2_half2(hi);
                    a[1][2 * j + 1] = mxmma::e4m3x2_half2(hi >> 16);
                }
            } else {
                const uint8_t* block = w0 + (u >> 2) * 132;
                const uint8_t* q = block + 4 + (u & 3) * 32 + 4 * t;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lo = ld_mx_u32<WPB>(q + 16 * j);
                    const uint32_t hi = ld_mx_u32<WPB>(q + 16 * j + 8 * rb);
                    a[j][0] = mxmma::e4m3x2_half2(lo);
                    a[j][2] = mxmma::e4m3x2_half2(lo >> 16);
                    a[j][1] = mxmma::e4m3x2_half2(hi);
                    a[j][3] = mxmma::e4m3x2_half2(hi >> 16);
                }
                d0 = mxmma::ue8m0_f32(__ldg(block + (u & 3)));
                d1 = mxmma::ue8m0_f32(__ldg(block + 8 * rb + (u & 3)));
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const float2 d = __ldg(&x->scales[u][ct][t]);
                uint4 b;
                const uint2 r = __ldg(&x->values[u][ct][lane]);
                mxmma::s8x4_half2(r.x, b.x, b.y);
                mxmma::s8x4_half2(r.y, b.z, b.w);
                float z[4];
                mxmma::mma_f16_k16(z, a[0], b.x, b.y, zero);
                mxmma::mma_f16_k16(z, a[1], b.z, b.w, z);
                sums[ct][s][0] = __fmaf_rn(__fmul_rn(d.x, d0), z[0], sums[ct][s][0]);
                sums[ct][s][1] = __fmaf_rn(__fmul_rn(d.y, d0), z[1], sums[ct][s][1]);
                sums[ct][s][2] = __fmaf_rn(__fmul_rn(d.x, d1), z[2], sums[ct][s][2]);
                sums[ct][s][3] = __fmaf_rn(__fmul_rn(d.y, d1), z[3], sums[ct][s][3]);
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = (2 * t + (j & 1)) * 16 + (j >> 1) * 8 + g;
            float l = sums[ct][0][j], h = sums[ct][1][j];
            if constexpr (WPB == 8) {
                l = __fadd_rn(l, sums[ct][2][j]);
                h = __fadd_rn(h, sums[ct][3][j]);
            }
            partial[(ct * WPB + wp) * 128 + (i ^ ((i >> 2) & 24))] = __fadd_rn(l, h);
        }
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 16 / WPB; ++step) {
        const int k = tid + step * 32 * WPB;
        const int i = k & 127;
        const float* p = partial + (k >> 7) * WPB * 128 + (i ^ ((i >> 2) & 24));
        float z[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (WPB == 8) z[j] = p[j * 128];
            else z[j] = __fadd_rn(p[j * 128], p[(j + 8) * 128]);
        }
        const float l = __fadd_rn(__fadd_rn(z[0], z[4]), __fadd_rn(z[2], z[6]));
        const float h = __fadd_rn(__fadd_rn(z[1], z[5]), __fadd_rn(z[3], z[7]));
        y[(k >> 4) * M + row0 + (k & 15)] = __fadd_rn(l, h);
    }
#else
    __trap();
#endif
}

template<int K, bool PAIRS, int WPB>
void product32(const uint8_t* w, const uint32_t* x, float* y, int rows, void* scratch, cudaStream_t s) {
    static_assert(sizeof(Set32<K>) == K * 36 && alignof(Set32<K>) == 128);
    auto* input = static_cast<Set32<K>*>(scratch);
    launch_pdl(pack_columns<K>, dim3(K / 32), dim3(128), 0, s, x, input);
    launch_pdl(mx_packed32_kernel<K, PAIRS, WPB>, dim3(rows / 16), dim3(32 * WPB), 0, s, w, input, y, rows);
}
}  // namespace

bool native_mxfp8_full32(const uint8_t* w, const void* xq, float* y, int K, int rows, bool paired,
                         void* scratch, std::size_t bytes, void* stream) {
    if (!w || !xq || !scratch || !y || rows % 16 || K <= 0 || bytes < (size_t) K * 36 ||
        (reinterpret_cast<uintptr_t>(scratch) & 127) || (reinterpret_cast<uintptr_t>(w) & 7) ||
        (reinterpret_cast<uintptr_t>(xq) & 3) || (reinterpret_cast<uintptr_t>(y) & 3)) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    const auto* x = static_cast<const uint32_t*>(xq);
    if (K == 3072 && !paired && rows >= 4096 && rows <= 262144) {
        product32<3072, false, 16>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 1536 && !paired) {
        product32<1536, false, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 4096 && !paired) {
        product32<4096, false, 16>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 4096 && paired) {
        product32<4096, true, 8>(w, x, y, rows, scratch, s);
    } else if (rows == 3072 && K == 12288 && paired) {
        product32<12288, true, 8>(w, x, y, rows, scratch, s);
    } else return false;
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("MXFP8 full window launch failed, ") + cudaGetErrorString(e));
    return true;
}

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<46>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mxfp8_relu_q8_1(const uint8_t* w, const void* xq, void* yq, int rows, int cols, float cap, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if ((rows != 4096 && rows != 12288) || cols < 1 || cols > 4 || !(cap > 0.f) || !w || !xq || !yq || xq == yq ||
        (reinterpret_cast<uintptr_t>(w) & 7) || (reinterpret_cast<uintptr_t>(xq) & 3) || (reinterpret_cast<uintptr_t>(yq) & 3)) return false;
    launch_pdl(mx_up_codes_kernel<16>, dim3(rows / 32), dim3(1024), 0, s, w, static_cast<const uint32_t*>(xq),
               static_cast<float*>(yq), rows, cols, cap);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("MXFP8 activation launch: ") + cudaGetErrorString(e));
    return true;
}

void native_mxfp8_mmvq_pair(const void* weights0, const void* weights1, const void* x_q8_1, float* y0, float* y1,
                            int n_in, int n_out, int ncols, void* stream) {
    launch_pair<46>(weights0, weights1, x_q8_1, y0, y1, n_in, n_out, ncols, stream);
}

void native_mxfp8_mmvq_grouped(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int n_groups,
                               int ncols, void* stream) {
    launch_grouped<46>(weights, x_q8_1, y, n_in, n_out, n_groups, ncols, stream);
}

void native_mxfp8_mmvq_rows(const void* weights, const void* x_q8_1, int n_in, const int* list, const int* count, int cap,
                            int ncols, float* y, void* stream) {
    if (n_in <= 0 || n_in % 128 != 0 || cap <= 0 || cap % 16 != 0 || ncols <= 0)
        throw std::invalid_argument("native_mxfp8_mmvq_rows: n_in a multiple of 128, cap a multiple of 16");
    launch_pdl(mx_mmvq_rows_kernel, dim3((unsigned) (cap / 16), (unsigned) ncols), dim3(512), 0, (cudaStream_t) stream,
               (const uint8_t*) weights, (const uint32_t*) x_q8_1, n_in, list, count, cap, y);
}

void native_bf16_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    launch<30>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

}  // namespace basalt::kernels
