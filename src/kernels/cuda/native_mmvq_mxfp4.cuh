// MXFP4 operand stage for native_mmvq_mx.cu. Four lanes cover one block per row.
#pragma once

// Two low nibbles of adjacent bytes as doubled E2M1 in f16. The magnitudes
// 0,1,2,3,4,6,8,12 have a zero low byte. mxfp4_scale supplies the other factor of 1/2.
__device__ __forceinline__ uint32_t mx4_pair(uint32_t q) {
    const uint32_t mag = __byte_perm(0x42403c00u, 0x4a484644u, (q & 0x0707u) << 4);
    return mag | ((q & 8u) << 12) | ((q & 0x800u) << 20);
}

template <int WPB>
__device__ __forceinline__ float mx4_fragment(const uint8_t* row, int u, int t, uint32_t& lo0, uint32_t& lo1,
                                              uint32_t& hi0, uint32_t& hi1) {
    const uint8_t* block = row + 17 * u;
    // Each group of four blocks spans exactly 17 aligned words. The adjacent
    // loads stay in that group, including lane 3 of the last block (shift 32).
    const uint8_t* p = block - (u & 3) + 4 * t;
    const uint32_t q = __funnelshift_rc(ld_mx_u32<WPB>(p), ld_mx_u32<WPB>(p + 4), 8 * (1 + (u & 3)));
    lo0 = mx4_pair(q);
    lo1 = mx4_pair(q >> 16);
    hi0 = mx4_pair(q >> 4);
    hi1 = mx4_pair(q >> 20);
    const uint8_t e = __ldg(block);
    // Match OCP MX / prefill moe_mxfp8.cu: UE8M0 0xFF sentinel maps to 0.0f.
    return e == 0xFFu ? 0.0f : mxfp4_scale(e);
}

template <int CT, int WPB, int Chains>
__device__ __forceinline__ void mx4_tiles(const uint8_t* wra, const uint8_t* wrb, const uint32_t* const* xg,
                                          const uint32_t* const* x0, const uint32_t* const* x1, int wp, int t,
                                          int nb, int col0, int ncols, float (&acc)[CT][Chains][4]) {
    constexpr float zero[4] = {};
#pragma unroll 1
    for (int base = wp; base < nb; base += WPB * Chains) {
#pragma unroll
        for (int s = 0; s < Chains; ++s) {
            const int u = base + WPB * s;
            if (u >= nb) break;
            uint32_t lo[4], hi[4];
            const float da = mx4_fragment<WPB>(wra, u, t, lo[0], lo[2], hi[0], hi[2]);
            const float db = mx4_fragment<WPB>(wrb, u, t, lo[1], lo[3], hi[1], hi[3]);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                if (ct > 0 && col0 + 8 * ct >= ncols) break;
                const uint32_t* x = xg[ct];
                const uint32_t q0 = x ? mx_input<true>(x + 9 * u + 1 + t) : 0u;
                const uint32_t q1 = x ? mx_input<true>(x + 9 * u + 5 + t) : 0u;
                const float d0 = x0[ct] ? __half2float(__ushort_as_half(mx_input<true>(
                    reinterpret_cast<const uint16_t*>(x0[ct] + 9 * u)))) : 0.0f;
                const float d1 = x1[ct] ? __half2float(__ushort_as_half(mx_input<true>(
                    reinterpret_cast<const uint16_t*>(x1[ct] + 9 * u)))) : 0.0f;
                uint32_t b0, b1;
                float c[4];
                mxmma::s8x4_half2(q0, b0, b1);
                mxmma::mma_f16_k16(c, lo, b0, b1, zero);
                mxmma::s8x4_half2(q1, b0, b1);
                mxmma::mma_f16_k16(c, hi, b0, b1, c);
                auto& a = acc[ct][s];
                a[0] = __fmaf_rn(__fmul_rn(d0, da), c[0], a[0]);
                a[1] = __fmaf_rn(__fmul_rn(d1, da), c[1], a[1]);
                a[2] = __fmaf_rn(__fmul_rn(d0, db), c[2], a[2]);
                a[3] = __fmaf_rn(__fmul_rn(d1, db), c[3], a[3]);
            }
        }
    }
}
