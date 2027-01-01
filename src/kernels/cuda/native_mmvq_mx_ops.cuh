// src/kernels/cuda/native_mmvq_mx_ops.cuh - row-byte, load, and MX dot-loop helpers for native_mmvq_mx.cu.
// Included inside native_mmvq_mx.cu anonymous namespace.
#pragma once


constexpr int kRowsPerBlock = 16;

template <int TY>
__host__ __device__ constexpr int64_t row_bytes(int n_in) {
    return TY == 46 ? (int64_t) n_in / 128 * kMxBlock : (int64_t) n_in * 2;
}

using MxDeviceInfo = cuda_launch::DeviceAttrs;

MxDeviceInfo device_info(cudaStream_t stream) { return cuda_launch::device_attrs(stream); }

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

/// The main loop of the packed-activation product (TY 46). A step's weights and its activations are all requested before the
/// first of its MMAs waits for any of them, so a warp has a whole step of loads in flight, where one request at a time per column
/// tile left it idle for a memory latency between tiles. The MMAs and the order of every fp32 chain are the plain loop's (step m
/// adds to chain m mod kChains), so every output is bitwise the same.
template <int CT, int WPB, int RPB>
__device__ __forceinline__ void mx_pk_loop(const uint8_t* __restrict__ wra, const uint8_t* __restrict__ wrb,
                                           const uint32_t* __restrict__ x_base, int ncols, int col0, int nb, int wp, int t, int g,
                                           float (&acc)[CT][32 / WPB][RPB == 16 ? 4 : 2]) {
    constexpr int kChains = 32 / WPB;
    constexpr float kZero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ntile = (ncols + 7) >> 3;
    const int nct = min(CT, (ncols - col0 + 7) >> 3);   // block-uniform: the column tiles the call has here
    const int steps = wp < nb ? (nb - wp + WPB - 1) / WPB : 0;   // this warp's blocks u = wp + WPB m < nb
    for (int m0 = 0; m0 < steps; m0 += kChains) {
#pragma unroll
        for (int i = 0; i < kChains; ++i) {   // chain i of this group of steps
            const int m = m0 + i;
            if (m >= steps) break;   // warp-uniform
            const int u = wp + WPB * m;
            const uint8_t* ba = wra + (u >> 2) * kMxBlock;
            const uint8_t* qa = ba + 4 + 32 * (u & 3) + 4 * t;
            const uint32_t wa0 = ld_mx_u32<WPB>(qa);
            const uint32_t wa1 = ld_mx_u32<WPB>(qa + 16);
            const uint32_t ha = __ldg(ba + (u & 3));
            uint32_t wb0 = 0u, wb1 = 0u, hb = 0u;
            if constexpr (RPB == 16) {
                const uint8_t* bb = wrb + (u >> 2) * kMxBlock;
                const uint8_t* qb = bb + 4 + 32 * (u & 3) + 4 * t;
                wb0 = ld_mx_u32<WPB>(qb);
                wb1 = ld_mx_u32<WPB>(qb + 16);
                hb = __ldg(bb + (u & 3));
            }
            uint2 q[CT];
            float2 d[CT];
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct >= nct) break;
                const uint32_t* rec = x_base + ((int64_t) u * ntile + (col0 >> 3) + ct) * 72;
                q[ct] = __ldg(reinterpret_cast<const uint2*>(rec + (g * 4 + t) * 2));
                d[ct] = __ldg(reinterpret_cast<const float2*>(rec + 64 + 2 * t));
            }
            uint32_t a0[4], a1[4];
            a0[0] = mxmma::e4m3x2_half2(wa0);
            a0[2] = mxmma::e4m3x2_half2(wa0 >> 16);
            a1[0] = mxmma::e4m3x2_half2(wa1);
            a1[2] = mxmma::e4m3x2_half2(wa1 >> 16);
            const float dwa = mxmma::ue8m0_f32(ha);
            float dwb = 1.0f;
            if constexpr (RPB == 16) {
                a0[1] = mxmma::e4m3x2_half2(wb0);
                a0[3] = mxmma::e4m3x2_half2(wb0 >> 16);
                a1[1] = mxmma::e4m3x2_half2(wb1);
                a1[3] = mxmma::e4m3x2_half2(wb1 >> 16);
                dwb = mxmma::ue8m0_f32(hb);
            } else {
                a0[1] = 0u, a0[3] = 0u, a1[1] = 0u, a1[3] = 0u;
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct >= nct) break;
                uint32_t b00, b01, b10, b11;
                mxmma::s8x4_half2(q[ct].x, b00, b01);
                mxmma::s8x4_half2(q[ct].y, b10, b11);
                float c[4];
                mxmma::mma_f16_k16(c, a0, b00, b01, kZero);
                mxmma::mma_f16_k16(c, a1, b10, b11, c);
                acc[ct][i][0] = __fmaf_rn(__fmul_rn(d[ct].x, dwa), c[0], acc[ct][i][0]);
                acc[ct][i][1] = __fmaf_rn(__fmul_rn(d[ct].y, dwa), c[1], acc[ct][i][1]);
                if constexpr (RPB == 16) {
                    acc[ct][i][2] = __fmaf_rn(__fmul_rn(d[ct].x, dwb), c[2], acc[ct][i][2]);
                    acc[ct][i][3] = __fmaf_rn(__fmul_rn(d[ct].y, dwb), c[3], acc[ct][i][3]);
                }
            }
        }
    }
}
#endif

// Read-only loads can move before a grid dependency wait. Use coherent reads
// of the activations when an independent weight prefetch precedes the wait.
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
/// STAGE = 1 (MXFP8, 16 rows, non-gather, non-paired): stages the first iteration's read-only weight loads before
/// pdl_wait() using plain __ldg, then consumes them after pdl_wait() before entering the main loop at m = 1.
/// PK: the activations are the packed records of native_mxfp8_pack_act, read as two 8-byte loads a column tile.
template <int TY, int CT, int WPB, bool BF16_U4, int RPB = 16, bool GATHER = false, bool COHERENT_X = false,
          int STAGE = 0, bool PAIRS = false, bool PK = false>
