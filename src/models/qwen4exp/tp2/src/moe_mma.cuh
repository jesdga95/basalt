// The prompt path's routed experts on the tensor cores, as llama.cpp's CUDA backend runs a mul_mat_id of more than
// MMQ_DP4A_MAX_BATCH_SIZE rows on a V100: each expert's weights dequantized to f16 (the f32 product d * q - m rounded
// once), the activations as f16, the products f16 x f16 with fp32 accumulation (llama.cpp's cuBLAS call accumulates
// in f16). A block of 4 warps takes one BigJob (one expert, up to PF_JOB rows) and MM_BM of the expert's rows: per
// MM_KC columns the weight tile is dequantized into shared memory next to the job's activation rows, and each warp runs
// a 32-row x 32-token corner of the output on HMMA.884 (sm_70), HMMA.1688 (sm_75) or HMMA.16816 (sm_80+): each
// tile's operands are loaded without bank conflicts; shared-memory bandwidth is what limits these kernels on a V100. The
// next step's raw weights and
// activations are fetched into registers while the tensor cores run the current one. On random experts of the real
// shapes (tools/moe_mma_bench, 4,096 tokens) this takes gate|up 3.4 ms and down 2.2 ms per layer and card, against
// 4.8 and 4.0 ms for 8 warps of 16-row tiles at 128 columns.
#include <mma.h>   // HIP: src/hip/mma.h (gfx12 WMMA)

namespace {

// a k-step of MM_KC columns; a K-quant row takes MM_TPR threads (16 quant bytes, 32 weights each), so one pass of the
// block's threads fills MM_PASS rows; tile rows are padded to MM_LD halves (8: the fewest bank conflicts)
constexpr int MM_BM = 64, MM_KC = 64, MM_TPR = MM_KC / 32, MM_THREADS = 128, MM_PASS = MM_THREADS / MM_TPR, MM_LD = MM_KC + 8;
constexpr int MM_XV = PF_JOB * MM_KC / 8 / MM_THREADS;   // activation uint4s per thread and step, at most
// a K-quant tile's thread: its row and which half of the step's 64 columns (MM_TPR = 2). Eight threads in a row take 8
// rows at the same columns, so a quarter-warp's 16-byte stores hit 8 different bank groups (a 144-byte row stride); both
// halves of a row are still fetched by one warp (threads t and t + 8)
static_assert(MM_TPR == 2 && MM_THREADS == 128, "the K-quant thread layout");
__device__ __forceinline__ int mm_kq_row() { return (threadIdx.x & 7) | ((threadIdx.x >> 4) << 3); }
__device__ __forceinline__ int mm_kq_part() { return (threadIdx.x >> 3) & 1; }

// get_scale_min_k4 on a K-quant block's first 16 bytes (scales[0..11] are hd.y, hd.z, hd.w), by shifts: a byte index
// into a register would put it on the stack
__device__ __forceinline__ void mm_scale_min_k4(int j, const uint4& hd, int& d, int& m) {
    if (j < 4) {
        d = (hd.y >> (8 * j)) & 63;
        m = (hd.z >> (8 * j)) & 63;
    } else {
        const int s = 8 * (j - 4);
        d = ((hd.w >> s) & 0xF) | (((hd.y >> (s + 6)) & 3) << 4);
        m = ((hd.w >> (s + 4)) & 0xF) | (((hd.z >> (s + 6)) & 3) << 4);
    }
}
// the 4 bytes of w (each 0..255) as two half2 {b0, b1}, {b2, b3}: each byte under 0x64 is 1024 + b exactly; minus `bias`
__device__ __forceinline__ void mm_bytes_h2(uint32_t w, __half2 bias, __half2& a, __half2& b) {
    uint32_t x = __byte_perm(w, 0x64646464u, 0x4140), y = __byte_perm(w, 0x64646464u, 0x4342);
    a = __hsub2(*reinterpret_cast<__half2*>(&x), bias);
    b = __hsub2(*reinterpret_cast<__half2*>(&y), bias);
}
__device__ __forceinline__ __half2 mm_k1024() { return __half2half2(__ushort_as_half(0x6400)); }
// bit k of the low 4 bits of t to bit 4 of byte k
__device__ __forceinline__ uint32_t mm_spread4(uint32_t t) {
    return ((t & 1u) << 4) | ((t & 2u) << 11) | ((t & 4u) << 18) | ((t & 8u) << 25);
}
// 16 values (8 half2) to shared memory
__device__ __forceinline__ void mm_store8(__half* dst, const __half2* h) {
    reinterpret_cast<uint4*>(dst)[0] = *reinterpret_cast<const uint4*>(h);
    reinterpret_cast<uint4*>(dst)[1] = *reinterpret_cast<const uint4*>(h + 4);
}

// One k-step of the weight tile, MM_PASS rows x kc columns from column k0: fetch() reads this thread's raw bytes,
// put() writes their f16 values into shared memory, row stride MM_LD. The quants become f16 exactly (the 0x6400
// trick) and one half fma applies the scale: for Q5_1 and Q8_0 that is llama.cpp's dequantize_block_* value (its f32
// d * q + m is exact, rounded once to f16); for the K-quants the sub-block scale d * sc and min dmin * m are f16 here,
// rounded where llama.cpp keeps them f32 (at most an ulp of f16 per weight).
// The K-quants: 4 threads per row, each 16 bytes of the step's 64 quant bytes (one byte = a weight of sub-block 2j and
// one of 2j + 1). The 32-weight blocks: a block per thread (MM_TPR per row; those past a short last step idle).
template <int TYPE> struct MmTile;

// the K-quants' two sub-blocks 2j and 2j + 1 of one thread: lo / hi nibbles of the 16 quant bytes (plus, Q5_K, the
// high bits), scaled, into columns (i / 2) * 64 + l0 and + 32
template <bool Q5>
__device__ __forceinline__ void mm_put_k(const uint4& hd, const uint4& qv, const uint4& hv, bool live, int k0, __half* sw) {
    const int r = mm_kq_row(), i = mm_kq_part();
    const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
    __half2 lo[8], hi[8];
    if (live) {
        const float d = __half2float(__ushort_as_half((uint16_t) (hd.x & 0xFFFF))), dmin = __half2float(__ushort_as_half((uint16_t) (hd.x >> 16)));
        int sc, m;
        mm_scale_min_k4(2 * j, hd, sc, m);
        const __half2 d1 = __float2half2_rn(d * sc), nm1 = __float2half2_rn(-(dmin * m));
        mm_scale_min_k4(2 * j + 1, hd, sc, m);
        const __half2 d2 = __float2half2_rn(d * sc), nm2 = __float2half2_rn(-(dmin * m));
        const uint32_t q[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t h[4] = {hv.x, hv.y, hv.z, hv.w};
        const __half2 k = mm_k1024();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t a = q[w] & 0x0F0F0F0Fu, b = (q[w] >> 4) & 0x0F0F0F0Fu;
            if (Q5) {
                a |= ((h[w] >> (2 * j)) & 0x01010101u) << 4;
                b |= ((h[w] >> (2 * j + 1)) & 0x01010101u) << 4;
            }
            __half2 x0, x1;
            mm_bytes_h2(a, k, x0, x1);
            lo[2 * w] = __hfma2(x0, d1, nm1);
            lo[2 * w + 1] = __hfma2(x1, d1, nm1);
            mm_bytes_h2(b, k, x0, x1);
            hi[2 * w] = __hfma2(x0, d2, nm2);
            hi[2 * w + 1] = __hfma2(x1, d2, nm2);
        }
    } else {
#pragma unroll
        for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
    }
    __half* dst = sw + r * MM_LD + (i / 2) * 64 + l0;
    mm_store8(dst, lo);
    mm_store8(dst + 32, hi);
}

template <> struct MmTile<T_Q4_K> {
    uint4 hd, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 144;
            hd = *reinterpret_cast<const uint4*>(b);
            qv = *reinterpret_cast<const uint4*>(b + 16 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k<false>(hd, qv, qv, live, k0, sw); }
};
template <> struct MmTile<T_Q5_K> {
    uint4 hd, hv, qv;
    bool live;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int) {
        const int r = mm_kq_row(), i = mm_kq_part(), row = row0 + r;
        const int j = (k0 % 256) / 64 + i / 2, l0 = 16 * (i % 2);
        live = row < nrows;
        if (live) {
            const uint8_t* b = (const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 256) * 176;
            hd = *reinterpret_cast<const uint4*>(b);
            hv = *reinterpret_cast<const uint4*>(b + 16 + l0);
            qv = *reinterpret_cast<const uint4*>(b + 48 + 32 * j + l0);
        }
    }
    __device__ __forceinline__ void put(int k0, int, __half* sw) const { mm_put_k<true>(hd, qv, hv, live, k0, sw); }
};
template <> struct MmTile<T_Q5_1> {
    uint2 v[3];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint2* b = reinterpret_cast<const uint2*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 24);
            v[0] = b[0];
            v[1] = b[1];
            v[2] = b[2];
        }
    }
    // byte l of the 16 quant bytes: value l (low nibble, high bit qh bit l) and value l + 16 (high nibble, qh bit l + 16)
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 lo[8], hi[8];
        if (live) {
            const __half2 d = __half2half2(__ushort_as_half((uint16_t) (v[0].x & 0xFFFF))), m = __half2half2(__ushort_as_half((uint16_t) (v[0].x >> 16)));
            const uint32_t qh = v[0].y, q[4] = {v[1].x, v[1].y, v[2].x, v[2].y};
            const __half2 k = mm_k1024();
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t a = (q[w] & 0x0F0F0F0Fu) | mm_spread4(qh >> (4 * w));
                const uint32_t b = ((q[w] >> 4) & 0x0F0F0F0Fu) | mm_spread4(qh >> (16 + 4 * w));
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                lo[2 * w] = __hfma2(x0, d, m);
                lo[2 * w + 1] = __hfma2(x1, d, m);
                mm_bytes_h2(b, k, x0, x1);
                hi[2 * w] = __hfma2(x0, d, m);
                hi[2 * w + 1] = __hfma2(x1, d, m);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, lo);
        mm_store8(sw + r * MM_LD + u * 32 + 16, hi);
    }
};
template <> struct MmTile<T_Q8_0> {
    uint16_t v[17];
    bool live, item;
    __device__ __forceinline__ void fetch(const char* we, size_t row_a, int nrows, int row0, int k0, int kc) {
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR, row = row0 + r;
        item = u * 32 < kc;
        live = item && row < nrows;
        if (live) {
            const uint16_t* b = reinterpret_cast<const uint16_t*>((const uint8_t*) we + (size_t) row * row_a + (size_t) (k0 / 32 + u) * 34);
#pragma unroll
            for (int l = 0; l < 17; ++l) v[l] = b[l];
        }
    }
    // the signed quants offset by 128 (bytes 0..255), so the f16 is 1152 + q: minus 1152, times d
    __device__ __forceinline__ void put(int, int kc, __half* sw) const {
        if (!item) return;
        const int r = threadIdx.x / MM_TPR, u = threadIdx.x % MM_TPR;
        __half2 y[16];
        if (live) {
            const __half2 d = __half2half2(__ushort_as_half(v[0]));
            const __half2 k = __half2half2(__ushort_as_half(0x6480));   // 1152
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t a = ((uint32_t) v[1 + 2 * w] | ((uint32_t) v[2 + 2 * w] << 16)) ^ 0x80808080u;
                __half2 x0, x1;
                mm_bytes_h2(a, k, x0, x1);
                y[2 * w] = __hmul2(x0, d);
                y[2 * w + 1] = __hmul2(x1, d);
            }
        } else {
#pragma unroll
            for (int l = 0; l < 16; ++l) y[l] = __float2half2_rn(0.f);
        }
        mm_store8(sw + r * MM_LD + u * 32, y);
        mm_store8(sw + r * MM_LD + u * 32 + 16, y + 8);
    }
};

// the job's activation rows for one k-step: rows past n (up to the token tiles' 16 * nt) are zeros. A thread's rows and
// columns are the same at every step (element e = threadIdx.x + i * MM_THREADS is row e / MM_V8, 8 columns e % MM_V8)
constexpr int MM_V8 = MM_KC / 8;
struct MmX {
    uint4 v[MM_XV];
    int y[MM_XV];   // the row's token, -1 past the job's rows, -2 past its token tiles
    __device__ __forceinline__ void rows(const BigJob& jb, int nt) {
#pragma unroll
        for (int i = 0; i < MM_XV; ++i) {
            const int j = (threadIdx.x + i * MM_THREADS) / MM_V8;
            y[i] = j < jb.n ? jb.y[j] : j < nt * 16 ? -1 : -2;
        }
    }
    __device__ __forceinline__ void fetch(const __half* x, int ldx, int k0, int kc) {
        const int c = threadIdx.x % MM_V8 * 8;   // MM_THREADS is a multiple of MM_V8
#pragma unroll
        for (int i = 0; i < MM_XV; ++i) {
            v[i] = make_uint4(0, 0, 0, 0);
            if (y[i] >= 0 && c < kc) v[i] = *reinterpret_cast<const uint4*>(x + (size_t) y[i] * ldx + k0 + c);
        }
    }
    __device__ __forceinline__ void put(int kc, __half* sx) const {
        const int c = threadIdx.x % MM_V8 * 8;
#pragma unroll
        for (int i = 0; i < MM_XV; ++i)
            if (y[i] >= -1 && c < kc) *reinterpret_cast<uint4*>(sx + (threadIdx.x + i * MM_THREADS) / MM_V8 * MM_LD + c) = v[i];
    }
};

#if FNX_HIP
// gfx12 (RDNA4): v_wmma_f32_16x16x16_f16, wave32. A is 16 weight rows x 16 k (lane l: row l & 15, k 8 * (l >> 4) + 0..7), B is 16 k x
// 16 tokens (lane l: token l & 15, the same k), the accumulator lane l holds token l & 15 and rows 8 * (l >> 4) + 0..7. f16 products,
// fp32 accumulation, as the HMMA.884 did.
// gfx11 (RDNA3, FNX_WMMA_GFX11, not run on a card yet; hip/selftest.h checks it): an operand is 16 k a lane, the same in lanes l and l + 16; the accumulator lane l holds
// rows 2 j + (l >> 4) (hip/mma.h)
typedef nvcuda::wmma::fnx_hab mm_h8;   // an A or B operand: 8 (gfx12) or 16 (gfx11) halves
typedef float mm_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ mm_f8 mma_wmma12(const mm_h8& a, const mm_h8& b, const mm_f8& c) {
#if FNX_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();   // not a gfx12 device pass: the launcher never selects it
    return c;
#endif
}
#else
// d (each quad-pair's 8 x 8) += a (8 x 4, row-major: this lane's row, 4 halves in a0 a1) b (4 x 8, col-major: this
// lane's column), f16 products with f32 accumulation: Volta's HMMA.884
__device__ __forceinline__ void mma_884(float (&d)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

#if !FNX_HIP && FNX_ARCH >= 75 && FNX_ARCH < 80
// Turing's m16n8k8: d (16 x 8) += a (16 x 8, row-major) b (8 x 8, col-major). Lane (g = lane / 4, t = lane % 4)
// holds a0 = (row g, k 2t..2t+1), a1 = (row g + 8, same k), b0 = (k 2t..2t+1, column g), and
// d0 d1 = (row g, columns 2t, 2t + 1), d2 d3 = (row g + 8, the same columns).
__device__ __forceinline__ void mma_1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}
#endif

#if !FNX_HIP && FNX_ARCH >= 75
// ldmatrix m8n8.x4.b16: lanes 8m..8m+7 address the rows of matrix m; a lane receives (row gid, cols 2tig, 2tig+1)
// of each matrix (the lower column in the low half). One instruction loads the four 8 x 8 tiles of a 32-row or
// 32-token block.
__device__ __forceinline__ void mm_ldsm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
#endif

#if FNX_ARCH >= 80 && !FNX_HIP
// d (16 x 8) += a (16 x 16, row-major) b (16 x 8, col-major): Ampere's HMMA.16816, f16 products with f32 accumulation. Lane (g = lane / 4,
// t = lane % 4) holds a0 = (row g, k 2t..2t+1), a1 = (row g + 8, k 2t..), a2 = (row g, k 2t + 8..), a3 = (row g + 8, k 2t + 8..);
// b0 = (k 2t..2t+1, column g), b1 = (k 2t + 8.., column g); d0 d1 = (row g, columns 2t, 2t + 1), d2 d3 = (row g + 8, same columns)
__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// the output staging's row stride in floats (8 past the tile: fewer conflicts than none or 16)
template <int BM>
constexpr int MM_SLD = BM + 8;
// the block's shared memory: the weight and activation tiles, later the output staging over them
template <int BM>
constexpr size_t mm_smem() { return std::max(sizeof(__half) * (BM + PF_JOB) * MM_LD, PF_JOB * MM_SLD<BM> * sizeof(float)); }

// out[jb.out[j] * nrows + row] = sum_k W_e[row][k] * x[jb.y[j] * ldx + k] for the job's rows j, BM rows of the expert
// from row BM * blockIdx.x. Each warp holds a 32-row x (64 / WT)-token output (2 x TT WMMA tiles, so a fragment loaded
// from shared memory feeds TT or 2 products): warp w takes rows 32 (w % WR) and tokens (64 / WT) (w / WR). A job of at
// most TT token tiles runs on every warp anyway: the WT warps of a row group then take every WT-th 16 columns of each
// k-step, summed at the end.
template <int TYPE, int BM, bool USE_884 = false>
__global__ void __launch_bounds__(MM_THREADS) k_moe_mma(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const __half* __restrict__ x, int ldx, float* __restrict__ out) {
    using namespace nvcuda;
    constexpr int MM_NT = PF_JOB / 16;   // token tiles of a job
    constexpr int WR = BM / 32, WT = MM_THREADS / 32 / WR, TT = MM_NT / WT, NP = BM / MM_PASS, LO = 16 * TT;
    static_assert(WR * WT == MM_THREADS / 32 && TT * WT == MM_NT && NP * MM_PASS == BM, "warp layout");
#if FNX_ARCH < 80
#endif
#ifndef FNX_HIP
#define FNX_HIP 0
#endif
    constexpr bool HAS_1688 = !FNX_HIP && FNX_ARCH >= 75 && FNX_ARCH < 80;
    constexpr bool PATH_884 = !FNX_HIP && (FNX_ARCH < 75 || (HAS_1688 && USE_884));
    constexpr bool PATH_1688 = HAS_1688 && !USE_884;
    constexpr bool PATH_16816 = !FNX_HIP && FNX_ARCH >= 80;
    static_assert(!PATH_884 || PF_JOB == 64, "HMMA.884 requires PF_JOB == 64");
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    extern __shared__ __align__(32) __half smem[];   // the weight tile (BM rows), then the activation rows (PF_JOB)
    __half* sw = smem;
    __half* sx = smem + BM * MM_LD;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n, nt = (n + 15) / 16, warp = threadIdx.x >> 5, row0 = blockIdx.x * BM;
    const int rg = warp % WR, tg = warp / WR;
    const bool split = WT > 1 && nt <= TT;
    const int tb = split ? 0 : tg * TT;   // the warp's first token tile
    const int lane = threadIdx.x & 31;
#if FNX_HIP
    // the warp's 32 rows x 16 TT tokens: 2 x TT WMMA tiles of 16 x 16 (lane l loads weight row / token l & 15 of a tile, 8 k at
    // 8 * (l >> 4))
    const int ln = lane & 15, lh = lane >> 4;
    const int kq = FNX_WMMA_GFX11 ? 0 : 8 * lh;                              // gfx12: this lane's 8 k of 16; gfx11: all 16
    const __half* arow = sw + (rg * 32 + ln) * MM_LD + kq;                   // + 16 MM_LD for tile row 1
    const __half* bcol = sx + (tb * 16 + ln) * MM_LD + kq;                   // + 16 MM_LD per token tile
    mm_f8 acc[2][TT];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < TT; ++b)
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[a][b][j] = 0.f;
#else
    // Accumulators for HMMA.1688 / HMMA.16816 (acc16) and HMMA.884 (acc8).
    const int g = lane >> 2, t4 = lane & 3;
    [[maybe_unused]] const __half* arow16 = sw + (rg * 32 + g) * MM_LD + 2 * t4;
    [[maybe_unused]] const __half* bcol16 = sx + (tb * 16 + g) * MM_LD + 2 * t4;
    [[maybe_unused]] const __half* arow_l = sw + (rg * 32 + lane) * MM_LD;
    [[maybe_unused]] const __half* bcol_l = sx + (tb * 16 + lane) * MM_LD;
    float acc16[PATH_1688 || PATH_16816 ? 2 : 1][PATH_1688 || PATH_16816 ? 2 * TT : 1][4];
    if constexpr (PATH_1688 || PATH_16816) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2 * TT; ++b)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc16[a][b][j] = 0.f;
    }
    const int q = (lane >> 2) & 3, rl = (lane & 3) + ((lane >> 4) & 1) * 4;
    const __half* arow8 = sw + (rg * 32 + (q >> 1) * 16 + rl) * MM_LD;
    const int sw4 = (q & 1) << 2;
    const __half* bcol8 = sx + (tb * 16 + (q & 1) * 8 * TT + (rl ^ sw4)) * MM_LD;
    float acc8[PATH_884 ? 2 : 1][PATH_884 ? TT : 1][8];
    if constexpr (PATH_884) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < TT; ++b)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc8[a][b][j] = 0.f;
    }
#endif
    const char* we = moe_expert(w, jb.w);
    MmTile<TYPE> wt[NP];
    MmX xt;
    xt.rows(jb, nt);
#pragma unroll
    for (int p = 0; p < NP; ++p) wt[p].fetch(we, w.row_a, w.nrows, row0 + p * MM_PASS, 0, min(MM_KC, w.ncols));
    xt.fetch(x, ldx, 0, min(MM_KC, w.ncols));
    for (int k0 = 0; k0 < w.ncols; k0 += MM_KC) {
        const int kc = min(MM_KC, w.ncols - k0);
#pragma unroll
        for (int p = 0; p < NP; ++p) wt[p].put(k0, kc, sw + p * MM_PASS * MM_LD);
        xt.put(kc, sx);
        __syncthreads();
        if (k0 + MM_KC < w.ncols) {
            const int kn = min(MM_KC, w.ncols - k0 - MM_KC);
#pragma unroll
            for (int p = 0; p < NP; ++p) wt[p].fetch(we, w.row_a, w.nrows, row0 + p * MM_PASS, k0 + MM_KC, kn);
            xt.fetch(x, ldx, k0 + MM_KC, kn);
        }
        if (tb < nt) {
            const int kt0 = split ? tg : 0, kts = split ? WT : 1;
            constexpr int MK = PATH_1688 ? 8 : 16;
#pragma unroll
            for (int i = 0; i < MM_KC / MK; ++i) {
                const int kt = kt0 + i * kts, kk = kt * MK;
                if (kt >= kc / MK) break;
#if FNX_HIP
                mm_h8 a[2], b[TT];
#pragma unroll
                for (int r = 0; r < 2; ++r) a[r] = nvcuda::wmma::fnx_ld_ab(arow + r * 16 * MM_LD + kk);
#pragma unroll
                for (int t = 0; t < TT; ++t) b[t] = nvcuda::wmma::fnx_ld_ab(bcol + t * 16 * MM_LD + kk);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int t = 0; t < TT; ++t) acc[r][t] = mma_wmma12(a[r], b[t], acc[r][t]);
#else
                if constexpr (PATH_16816) {
#if FNX_ARCH >= 80
                    uint32_t fa[2][4], fb[2 * TT][2];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const __half* ap = arow16 + r * 16 * MM_LD + kk;
                        fa[r][0] = *reinterpret_cast<const uint32_t*>(ap);
                        fa[r][1] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LD);
                        fa[r][2] = *reinterpret_cast<const uint32_t*>(ap + 8);
                        fa[r][3] = *reinterpret_cast<const uint32_t*>(ap + 8 * MM_LD + 8);
                    }
#pragma unroll
                    for (int u = 0; u < 2 * TT; ++u) {
                        const __half* bp = bcol16 + u * 8 * MM_LD + kk;
                        fb[u][0] = *reinterpret_cast<const uint32_t*>(bp);
                        fb[u][1] = *reinterpret_cast<const uint32_t*>(bp + 8);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int u = 0; u < 2 * TT; ++u) mma_16816(acc16[r][u], fa[r][0], fa[r][1], fa[r][2], fa[r][3], fb[u][0], fb[u][1]);
#endif
                } else if constexpr (PATH_1688) {
#if FNX_ARCH >= 75 && FNX_ARCH < 80
                    uint32_t a4[4], b4[2 * TT];
                    mm_ldsm_x4(a4, arow_l + kk);
                    static_assert(TT == 2 || TT == 4, "HMMA.1688 ldmatrix expects TT == 2 or 4");
#pragma unroll
                    for (int h = 0; h < TT / 2; ++h) {
                        uint32_t bt[4];
                        mm_ldsm_x4(bt, bcol_l + h * 32 * MM_LD + kk);
                        b4[4 * h + 0] = bt[0];
                        b4[4 * h + 1] = bt[1];
                        b4[4 * h + 2] = bt[2];
                        b4[4 * h + 3] = bt[3];
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int u = 0; u < 2 * TT; ++u)
                            mma_1688(acc16[r][u], a4[2 * r], a4[2 * r + 1], b4[u]);
#endif
                } else {
                    uint4 a[2][2], b[TT][2];
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int h = 0; h < 2; ++h) a[r][h] = *reinterpret_cast<const uint4*>(arow8 + r * 8 * MM_LD + kk + h * 8);
#pragma unroll
                    for (int t = 0; t < TT; ++t)
#pragma unroll
                        for (int h = 0; h < 2; ++h) b[t][h] = *reinterpret_cast<const uint4*>(bcol8 + t * 8 * MM_LD + kk + h * 8);
#pragma unroll
                    for (int k4 = 0; k4 < 4; ++k4)
#pragma unroll
                        for (int r = 0; r < 2; ++r)
#pragma unroll
                            for (int t = 0; t < TT; ++t) {
                                const uint4& A = a[r][k4 >> 1];
                                const uint4& B = b[t][k4 >> 1];
                                mma_884(acc8[r][t], k4 & 1 ? A.z : A.x, k4 & 1 ? A.w : A.y, k4 & 1 ? B.z : B.x, k4 & 1 ? B.w : B.y);
                            }
                }
#endif
            }
        }
        __syncthreads();
    }
    // the output through shared memory over the tiles, token-major [token][row] with rows padded to MM_SLD<BM> floats,
    // so the read back below takes consecutive rows; a split's partial sums are one such [LO][row] block per tg
    float* so = reinterpret_cast<float*>(smem);
    constexpr int SLD = MM_SLD<BM>;
    static_assert(MM_LD % 8 == 0, "16-byte operand loads");
#if FNX_HIP
    // the accumulator lane l holds token ln and rows 8 lh + 0..7 of a tile (gfx12): eight consecutive floats of the staging's row; gfx11: rows 2 j + lh
    float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32 + (FNX_WMMA_GFX11 ? lh : 8 * lh);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            float* d = sob + (t * 16 + ln) * SLD + r * 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) d[FNX_WMMA_GFX11 ? 2 * j : j] = acc[r][t][j];
        }
#else
    if constexpr (PATH_1688 || PATH_16816) {
        float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int u = 0; u < 2 * TT; ++u)
#pragma unroll
                for (int j = 0; j < 4; ++j) sob[(u * 8 + 2 * t4 + (j & 1)) * SLD + r * 16 + g + (j >> 1) * 8] = acc16[r][u][j];
    } else {
        const int r0 = (lane & 1) + ((lane >> 4) & 1) * 4, cb = lane & 2;
        float* sob = so + (split ? tg * LO * SLD : tb * 16 * SLD) + rg * 32 + (q >> 1) * 16;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row = r * 8 + r0 + ((j >> 1) & 1) * 2;
                    const int tok = (q & 1) * 8 * TT + t * 8 + ((cb + (j & 1) + ((j >> 2) & 1) * 4) ^ sw4);
                    sob[tok * SLD + row] = acc8[r][t][j];
                }
    }
#endif
    __syncthreads();
    for (int e = threadIdx.x; e < n * BM; e += MM_THREADS) {
        const int j = e / BM, r = e % BM, row = row0 + r;
        if (row >= w.nrows) continue;
        float v = so[j * SLD + r];
        if (split) {
#pragma unroll
            for (int g = 1; g < WT; ++g) v += so[g * LO * SLD + j * SLD + r];
        }
        out[(size_t) jb.out[j] * w.nrows + row] = v;
    }
}

// h = silu(gate) * up of the stacked gate|up rows, rounded to f16 (llama.cpp's swiglu output, converted for cuBLAS)
__global__ void k_swiglu_h16(const float* __restrict__ gu, int ffs, int P, __half* __restrict__ h) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) P * ffs; e += (size_t) gridDim.x * blockDim.x) {
        const size_t r = e / ffs, i = e % ffs;
        const float g = gu[r * 2 * ffs + i];
        h[e] = __float2half(silu_(g) * gu[r * 2 * ffs + ffs + i]);
    }
}

__constant__ uint8_t c_iq4nl_u8[16] = {1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241};

#if !FNX_HIP && FNX_ARCH >= 75 && FNX_ARCH < 80
// Turing 128x64 HMMA.1688 tile for IQ4_XS, Q4_K, and Q4_0 (256 threads = 4 row groups x 2 token halves;
// reads each 64-token activation tile once for 128 weight rows instead of 64).
template <int TYPE>
__global__ void __launch_bounds__(256) k_moe_mma_128(
    MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
    const __half* __restrict__ x, int ldx, float* __restrict__ out) {
    static_assert(TYPE == T_IQ4_XS || TYPE == T_IQ4_NL || TYPE == T_Q4_K || TYPE == T_Q4_0, "k_moe_mma_128: IQ4_XS, IQ4_NL, Q4_K, or Q4_0 only");
    static_assert(PF_JOB == 64, "k_moe_mma_128: PF_JOB == 64");
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ __align__(32) __half smem[128 * MM_LD + PF_JOB * MM_LD];
    __shared__ uint32_t s_lut32[16];
    if constexpr (TYPE == T_IQ4_XS || TYPE == T_IQ4_NL)
        if (threadIdx.x < 16) s_lut32[threadIdx.x] = c_iq4nl_u8[threadIdx.x];
    __half* sw = smem;
    __half* sx = smem + 128 * MM_LD;
    load_bigjob(jb, jobs + ji);
    const int n = jb.n, nt = (n + 15) / 16, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 128;
    const int rg = warp & 3, tg = warp >> 2, tb = (nt <= 2) ? 0 : tg * 2;
    const bool split = (nt <= 2);
    const __half* arow_l = sw + (rg * 32 + lane) * MM_LD;
    const __half* bcol_l = sx + (tb * 16 + lane) * MM_LD;
    float acc16[2][4][4] = {};
    const char* we = moe_expert(w, jb.w);

    const int wr = threadIdx.x >> 1, wu = threadIdx.x & 1, wrow = row0 + wr;
    uint2 hd = make_uint2(0, 0), q0 = make_uint2(0, 0), q1 = make_uint2(0, 0);
    uint4 hd_k = make_uint4(0, 0, 0, 0), qv_k = make_uint4(0, 0, 0, 0);
    uint16_t q4_d = 0;
    uint32_t q4_q[4] = {};
    auto fetch_w = [&](int k0) {
        if (wrow >= w.nrows) return;
        if constexpr (TYPE == T_IQ4_XS) {
            const int ib = (k0 % 256) / 32 + wu;
            const uint8_t* b = (const uint8_t*) we + (size_t) wrow * w.row_a + (size_t) (k0 / 256) * 136;
            hd = *reinterpret_cast<const uint2*>(b);
            q0 = *reinterpret_cast<const uint2*>(b + 8 + 16 * ib);
            q1 = *reinterpret_cast<const uint2*>(b + 16 + 16 * ib);
        } else if constexpr (TYPE == T_IQ4_NL) {
            const uint8_t* b = (const uint8_t*) we + (size_t) wrow * w.row_a + (size_t) (k0 / 32 + wu) * 18;
            if (wu == 0) {
                const uint32_t w0 = *reinterpret_cast<const uint32_t*>(b);
                q4_d = (uint16_t) (w0 & 0xFFFFu);
                const uint32_t w1 = *reinterpret_cast<const uint32_t*>(b + 4);
                const uint32_t w2 = *reinterpret_cast<const uint32_t*>(b + 8);
                const uint32_t w3 = *reinterpret_cast<const uint32_t*>(b + 12);
                const uint16_t w4 = *reinterpret_cast<const uint16_t*>(b + 16);
                q4_q[0] = (w0 >> 16) | (w1 << 16);
                q4_q[1] = (w1 >> 16) | (w2 << 16);
                q4_q[2] = (w2 >> 16) | (w3 << 16);
                q4_q[3] = (w3 >> 16) | ((uint32_t) w4 << 16);
            } else {
                q4_d = *reinterpret_cast<const uint16_t*>(b);
                const uint32_t* qp = reinterpret_cast<const uint32_t*>(b + 2);
                q4_q[0] = qp[0];
                q4_q[1] = qp[1];
                q4_q[2] = qp[2];
                q4_q[3] = qp[3];
            }
        } else if constexpr (TYPE == T_Q4_K) {
            const int j = (k0 % 256) / 64;
            const uint8_t* b = (const uint8_t*) we + (size_t) wrow * w.row_a + (size_t) (k0 / 256) * 144;
            hd_k = *reinterpret_cast<const uint4*>(b);
            qv_k = *reinterpret_cast<const uint4*>(b + 16 + 32 * j + 16 * wu);
        } else {
            const uint8_t* b = (const uint8_t*) we + (size_t) wrow * w.row_a + (size_t) (k0 / 32 + wu) * 18;
            q4_d = *reinterpret_cast<const uint16_t*>(b);
#pragma unroll
            for (int l = 0; l < 4; ++l)
                q4_q[l] = (uint32_t) (*reinterpret_cast<const uint16_t*>(b + 2 + 4 * l)) |
                          ((uint32_t) (*reinterpret_cast<const uint16_t*>(b + 4 + 4 * l)) << 16);
        }
    };
    int xy[2];
    uint4 xv[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int j = (threadIdx.x + i * 256) / 8;
        xy[i] = j < n ? jb.y[j] : j < nt * 16 ? -1 : -2;
    }
    auto fetch_x = [&](int k0) {
        const int c = (threadIdx.x % 8) * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i)
            xv[i] = xy[i] >= 0 ? *reinterpret_cast<const uint4*>(x + (size_t) xy[i] * ldx + k0 + c) : make_uint4(0, 0, 0, 0);
    };
    fetch_w(0);
    fetch_x(0);
    for (int k0 = 0; k0 < w.ncols; k0 += MM_KC) {
        if constexpr (TYPE == T_IQ4_XS) {
            __half2 lo[8], hi[8];
            if (wrow < w.nrows) {
                const int ib = (k0 % 256) / 32 + wu;
                const uint32_t sh = hd.x >> 16, sl = (hd.y >> (8 * (ib / 2))) & 0xFF;
                const int ls = (int) (((sl >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4));
                const __half2 dh2 = __float2half2_rn(__half2float(__ushort_as_half((uint16_t) (hd.x & 0xFFFF))) * (float) (ls - 32));
                const __half2 k = __half2half2(__ushort_as_half(0x6480));
                const uint32_t qs[4] = {q0.x, q0.y, q1.x, q1.y};
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t b = qs[l];
                    const uint32_t a = s_lut32[(b >> 0) & 0xF] | (s_lut32[(b >> 8) & 0xF] << 8) |
                                       (s_lut32[(b >> 16) & 0xF] << 16) | (s_lut32[(b >> 24) & 0xF] << 24);
                    const uint32_t c = s_lut32[(b >> 4) & 0xF] | (s_lut32[(b >> 12) & 0xF] << 8) |
                                       (s_lut32[(b >> 20) & 0xF] << 16) | (s_lut32[(b >> 28) & 0xF] << 24);
                    __half2 x0, x1;
                    mm_bytes_h2(a, k, x0, x1);
                    lo[2 * l] = __hmul2(x0, dh2);
                    lo[2 * l + 1] = __hmul2(x1, dh2);
                    mm_bytes_h2(c, k, x0, x1);
                    hi[2 * l] = __hmul2(x0, dh2);
                    hi[2 * l + 1] = __hmul2(x1, dh2);
                }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
            }
            mm_store8(sw + wr * MM_LD + wu * 32, lo);
            mm_store8(sw + wr * MM_LD + wu * 32 + 16, hi);
        } else if constexpr (TYPE == T_Q4_K) {
            __half2 lo[8], hi[8];
            if (wrow < w.nrows) {
                const int j = (k0 % 256) / 64;
                const float d = __half2float(__ushort_as_half((uint16_t) (hd_k.x & 0xFFFF)));
                const float dmin = __half2float(__ushort_as_half((uint16_t) (hd_k.x >> 16)));
                int sc, m;
                mm_scale_min_k4(2 * j, hd_k, sc, m);
                const __half2 d1 = __float2half2_rn(d * sc), nm1 = __float2half2_rn(-(dmin * m));
                mm_scale_min_k4(2 * j + 1, hd_k, sc, m);
                const __half2 d2 = __float2half2_rn(d * sc), nm2 = __float2half2_rn(-(dmin * m));
                const uint32_t q[4] = {qv_k.x, qv_k.y, qv_k.z, qv_k.w};
                const __half2 k = mm_k1024();
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    __half2 x0, x1;
                    mm_bytes_h2(q[l] & 0x0F0F0F0Fu, k, x0, x1);
                    lo[2 * l] = __hfma2(x0, d1, nm1);
                    lo[2 * l + 1] = __hfma2(x1, d1, nm1);
                    mm_bytes_h2((q[l] >> 4) & 0x0F0F0F0Fu, k, x0, x1);
                    hi[2 * l] = __hfma2(x0, d2, nm2);
                    hi[2 * l + 1] = __hfma2(x1, d2, nm2);
                }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
            }
            mm_store8(sw + wr * MM_LD + wu * 16, lo);
            mm_store8(sw + wr * MM_LD + wu * 16 + 32, hi);
        } else if constexpr (TYPE == T_IQ4_NL) {
            __half2 lo[8], hi[8];
            if (wrow < w.nrows) {
                const __half2 sc = __half2half2(__ushort_as_half(q4_d)), k = __half2half2(__ushort_as_half(0x6480));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t b = q4_q[l];
                    const uint32_t a = s_lut32[(b >> 0) & 0xF] | (s_lut32[(b >> 8) & 0xF] << 8) |
                                       (s_lut32[(b >> 16) & 0xF] << 16) | (s_lut32[(b >> 24) & 0xF] << 24);
                    const uint32_t c = s_lut32[(b >> 4) & 0xF] | (s_lut32[(b >> 12) & 0xF] << 8) |
                                       (s_lut32[(b >> 20) & 0xF] << 16) | (s_lut32[(b >> 28) & 0xF] << 24);
                    __half2 x0, x1;
                    mm_bytes_h2(a, k, x0, x1);
                    lo[2 * l] = __hmul2(x0, sc);
                    lo[2 * l + 1] = __hmul2(x1, sc);
                    mm_bytes_h2(c, k, x0, x1);
                    hi[2 * l] = __hmul2(x0, sc);
                    hi[2 * l + 1] = __hmul2(x1, sc);
                }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
            }
            mm_store8(sw + wr * MM_LD + wu * 32, lo);
            mm_store8(sw + wr * MM_LD + wu * 32 + 16, hi);
        } else {
            __half2 lo[8], hi[8];
            if (wrow < w.nrows) {
                const __half2 sc = __half2half2(__ushort_as_half(q4_d)), k = __half2half2(__ushort_as_half(0x6408));
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    __half2 x0, x1;
                    mm_bytes_h2(q4_q[l] & 0x0F0F0F0Fu, k, x0, x1);
                    lo[2 * l] = __hmul2(x0, sc);
                    lo[2 * l + 1] = __hmul2(x1, sc);
                    mm_bytes_h2((q4_q[l] >> 4) & 0x0F0F0F0Fu, k, x0, x1);
                    hi[2 * l] = __hmul2(x0, sc);
                    hi[2 * l + 1] = __hmul2(x1, sc);
                }
            } else {
#pragma unroll
                for (int l = 0; l < 8; ++l) lo[l] = hi[l] = __float2half2_rn(0.f);
            }
            mm_store8(sw + wr * MM_LD + wu * 32, lo);
            mm_store8(sw + wr * MM_LD + wu * 32 + 16, hi);
        }
        {
            const int c = (threadIdx.x % 8) * 8;
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (xy[i] >= -1) *reinterpret_cast<uint4*>(sx + ((threadIdx.x + i * 256) / 8) * MM_LD + c) = xv[i];
        }
        __syncthreads();
        if (k0 + MM_KC < w.ncols) {
            fetch_w(k0 + MM_KC);
            fetch_x(k0 + MM_KC);
        }
        if (tb < nt) {
            const int kt0 = split ? tg : 0, kts = split ? 2 : 1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kt = kt0 + i * kts, kk = kt * 8;
                if (kt >= 8) break;
                uint32_t a4[4], b4[4];
                mm_ldsm_x4(a4, arow_l + kk);
                mm_ldsm_x4(b4, bcol_l + kk);
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int u = 0; u < 4; ++u) mma_1688(acc16[r][u], a4[2 * r], a4[2 * r + 1], b4[u]);
            }
        }
        __syncthreads();
    }
    float (*stg)[132] = reinterpret_cast<float(*)[132]>(smem);
    const int g = lane >> 2, t4 = lane & 3;
    for (int tg_id = 0; tg_id < 2; ++tg_id) {
        if (tg == tg_id && tb < nt) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int u = 0; u < 4; ++u)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int tok = u * 8 + 2 * t4 + (j & 1), rr = rg * 32 + r * 16 + g + (j >> 1) * 8;
                        if (split && tg_id == 1) stg[tok][rr] += acc16[r][u][j];
                        else stg[tok][rr] = acc16[r][u][j];
                    }
        }
        __syncthreads();
        if (!split) {
            const int t0 = tg_id * 32, tn = min(32, max(0, n - t0));
            for (int e = threadIdx.x; e < tn * 128; e += 256) {
                const int tk = e >> 7, r = e & 127, row = row0 + r;
                if (row < w.nrows) out[(size_t) jb.out[t0 + tk] * w.nrows + row] = stg[tk][r];
            }
            __syncthreads();
        }
    }
    if (split) {
        for (int e = threadIdx.x; e < n * 128; e += 256) {
            const int tk = e >> 7, r = e & 127, row = row0 + r;
            if (row < w.nrows) out[(size_t) jb.out[tk] * w.nrows + row] = stg[tk][r];
        }
    }
}
#endif

}  // namespace
