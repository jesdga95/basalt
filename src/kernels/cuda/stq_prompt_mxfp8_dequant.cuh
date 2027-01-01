// Included inside stq_prompt_mxfp8.cu's private namespace.
#pragma once

// ---- Stage 2a: PAIR1 / dense EXL3 mul1 -> MXFP8 (E4M3 + UE8M0) strip dequantization --------------------------------

struct DequantArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    uint8_t* w_codes;
    uint8_t* w_scales;
    int K, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
    // Each matrix's codeword mask (0xFFFF for W16, 0x3FFFF for W18): a dual's two matrices may differ in window.
    uint32_t cw_mask, cw_mask1;
    int dst_m_off;   // first strip matrix of this launch (0; 1 for the up matrix of a mixed-rate dual)
    int dst_n_mat;   // matrices sharing the strip's rows and scale planes (a.n_mat; 2 for a mixed-rate dual)
    int cb;          // 0: PAIR1; 1: EXL3 mul1 (n is then rate_words = 8 k2)
};

template<int N>
struct StaticDqPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DequantArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.cw_mask, af);
    }
};

template<int KIND>
struct DynDqPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams& pp,
                                                uint32_t (&af)[4]) {
        lw.frag(w, pp.mult, pp.mask0, pp.mask1, pp.cw_mask, af);
    }
};

// Dense EXL3 mul1 codebook policy (KIND 1/2/3 by k2 = a.n / 8), no PAIR1 params.
template<int KIND>
struct Mul1DqPolicy {
    using LW = Mul1Win<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n / 8); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const PairParams&,
                                                uint32_t (&af)[4]) {
        mul1_frag<KIND>(lw, w, lw.k2, af);
    }
};

__device__ __forceinline__ void pack_row_mxfp8(uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3,
                                               uint8_t* dst32, uint8_t& sb_out, int tig) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    uint8_t sb;
    float inv;
    ue8m0_from_amax(amax, sb, inv);
    *reinterpret_cast<uint16_t*>(dst32 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 8 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 16 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint16_t*>(dst32 + 24 + 2 * tig) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3);
    if (tig == 0) sb_out = sb;
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_mxfp8_kernel(DequantArgs a) {
    alignas(16) __shared__ uint8_t smem_w[4][16][32];   // 2 KiB
    alignas(4) __shared__ uint8_t smem_s[32][4];        // 128 B
    // Wait for any prior strip's GEMM to finish reading w_pool before overwriting w_codes/w_scales.
    bk::pdl_wait();
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_strip = a.strip_rows / 32;
    const int m = (int) blockIdx.x / pb_strip;
    const PairParams pp{a.mult, a.mask0, a.mask1, (m == 0) ? a.cw_mask : a.cw_mask1};
    const int pb_local = (int) blockIdx.x % pb_strip;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int dst_m = a.dst_m_off + m;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = (m == 0 ? a.w0 : a.w1) + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
        lw.load_ldg(p0, w0);
        Policy::frag(lw, w0, pp, af0);
        lw.load_ldg(p1, w0);
        Policy::frag(lw, w0, pp, af1);

        pack_row_mxfp8(af0[0], af0[2], af1[0], af1[2], smem_w[warp][gid], smem_s[bd * 16 + gid][warp], tig);
        pack_row_mxfp8(af0[1], af0[3], af1[1], af1[3], smem_w[warp][gid + 8], smem_s[bd * 16 + gid + 8][warp], tig);
        __syncwarp();
        const int rl = lane >> 1, half16 = lane & 1;
        const size_t dst_row = (size_t) dst_m * (size_t) a.strip_rows + (size_t) (32 * pb_local + 16 * bd + rl);
        *reinterpret_cast<uint4*>(a.w_codes + dst_row * (size_t) a.K + (size_t) bk * 32 + (size_t) half16 * 16) =
            *reinterpret_cast<const uint4*>(&smem_w[warp][rl][half16 * 16]);
        __syncwarp();
    }
    __syncthreads();
    if (tx < 32) {
        const size_t dst_row = (size_t) dst_m * (size_t) a.strip_rows + (size_t) (32 * pb_local + tx);
        reinterpret_cast<uint32_t*>(a.w_scales)[(size_t) blockIdx.y * (size_t) (a.dst_n_mat * a.strip_rows) + dst_row] =
            *reinterpret_cast<const uint32_t*>(smem_s[tx]);
    }
    bk::pdl_launch_dependents();
}
