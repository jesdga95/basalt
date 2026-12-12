// src/models/qwen4exp/prefill/kernels_body.inc - the prompt-chunk kernels of kernels.cu, included once per shape: Q4_NS is the
// namespace the copy lives in and Q4_SHAPE the shape its constants come from (models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int N = Q4_SHAPE.embd, HC = 4, D = N * HC, LR = Q4_SHAPE.lr, FF = Q4_SHAPE.ff, NH = Q4_SHAPE.heads;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint16_t bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// The BF16 GEMMs' second operand (PREFILL_BF16X2): what the BF16 image `hi` left out of f, itself in BF16.
// W.hi + W.lo carries ~16 mantissa bits of the activation - the decode path's FP32 x to within ~1e-5.
__device__ __forceinline__ uint16_t bf_lo(float f, uint16_t hi) { return bf(f - __uint_as_float((uint32_t) hi << 16)); }
// the residual rows R: BF16 in the prompt path (FP32 in the drafter's own pass)
__device__ __forceinline__ float bfv(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }
__device__ __forceinline__ float rv(float x) { return x; }
__device__ __forceinline__ float rv(uint16_t x) { return bfv(x); }
__device__ __forceinline__ float2 rv2(const float* p) { return *reinterpret_cast<const float2*>(p); }
__device__ __forceinline__ float2 rv2(const uint16_t* p) {
    const uint32_t u = *reinterpret_cast<const uint32_t*>(p);
    return make_float2(bfv((uint16_t) (u & 0xffffu)), bfv((uint16_t) (u >> 16)));
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }
// A SwiGLU product for an FP16 GEMM: saturated, so a token with a massive activation cannot turn into inf and then
// NaN in the down projection (decode's q8_1 has room to ~8e6; FP16 ends at 65504).  A NaN stays NaN (fminf/fmaxf
// would make it -65504 and hide where it came from); finite values below 65504 round exactly as before.
__device__ __forceinline__ uint16_t hf_sat(float f) { return hf(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)); }
// block-wide sum for blockDim.x <= 1024, result broadcast
__device__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? sh[threadIdx.x] : 0.0f;
    if (w == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sh[0] = t;
    __syncthreads();
    return sh[0];
}
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "prefill %s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}
unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// ---------------------------------------------------------------- hyper-connection
__global__ void gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo) {
    __shared__ float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = bf(v);
        xn16[row * N + d] = h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
}
template <class RT>
__global__ void gr_mix_r_kernel(const RT* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = rv(R[j]) * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s /= (float) HC;
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// The up product and gr_mix_r in one pass (gr_up_mix): a block takes UM_BM tokens and UM_BD columns d of all HC
// streams (rows c * N + d of w_up), so the FP32 gate rows stay in registers.  Every gate value is one m16n8k16 chain
// over k in order from zero, the chain cuBLAS runs for this product, and the mix is gr_mix_r_kernel's arithmetic.
constexpr int UM_BM = 128, UM_BD = 32, UM_BN = HC * UM_BD, UM_BK = 32, UM_ST = 3, UM_KT = LR / UM_BK;
constexpr int UM_SMEM = UM_ST * (UM_BM + UM_BN) * UM_BK * 2;
static_assert(LR % UM_BK == 0 && N % UM_BD == 0 && UM_KT >= UM_ST - 1, "gr_up_mix tiles");

__device__ __forceinline__ void um_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void um_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void um_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
__device__ __forceinline__ void um_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// a tile row (UM_BK bf16) is four 16-byte chunks, the chunk index XORed with the row's bits 1-2 so that the eight rows
// of an ldmatrix read sit in distinct banks
__device__ __forceinline__ int um_at(int row, int chunk) { return row * UM_BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

template <class RT>
__device__ void gr_up_mix_block(const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ w_up,
                                const RT* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo, int64_t T, int bd,
                                int64_t bm, uint16_t* smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = bm * UM_BM;
    const int d0 = bd * UM_BD;
    uint16_t* As = smem;                              // [UM_ST][UM_BM][UM_BK]: lo16 rows
    uint16_t* Bs = smem + UM_ST * UM_BM * UM_BK;      // [UM_ST][UM_BN][UM_BK]: row c * UM_BD + j = w_up row c * N + d0 + j
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), lo16 + (ok ? (t0 + row) * LR : 0) + kt * UM_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t) (row / UM_BD) * N + d0 + row % UM_BD;
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w_up + wr * LR + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
    // the residual rows the mix reads, into L2 while the product runs
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int64_t t = t0 + (id >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    float acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0.0f;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s) load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UM_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UM_KT) load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else um_commit();
        const uint16_t* a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t* b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db) um_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    // the mix: a thread holds tokens g and g + 8 of each 16-token tile and columns 2q, 2q + 1 of each 8-column tile,
    // for every stream
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
            const float4 r4 = *reinterpret_cast<const float4*>(rs + t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float2 r = rv2(R + t * D + c * N + d);
                    const float2 wv = *reinterpret_cast<const float2*>(w + c * N + d);
                    const float x0 = r.x * rsc[c] * wv.x, x1 = r.y * rsc[c] * wv.y;   // gr_norm_kernel's value
                    s0 = fmaf(x0, sigm(acc[mt][c][db][rh * 2]), s0);
                    s1 = fmaf(x1, sigm(acc[mt][c][db][rh * 2 + 1]), s1);
                }
                s0 /= (float) HC;
                s1 /= (float) HC;
                const int64_t i = t * N + d;
                if (mixed) *reinterpret_cast<float2*>(mixed + i) = make_float2(s0, s1);
                if (mixed16) {
                    const uint16_t h0 = bf(s0), h1 = bf(s1);
                    *reinterpret_cast<uint32_t*>(mixed16 + i) = (uint32_t) h0 | ((uint32_t) h1 << 16);
                    if (mixed16_lo)
                        *reinterpret_cast<uint32_t*>(mixed16_lo + i) =
                            (uint32_t) bf_lo(s0, h0) | ((uint32_t) bf_lo(s1, h1) << 16);
                }
                if (mixed_h) *reinterpret_cast<uint32_t*>(mixed_h + i) = (uint32_t) hf(s0) | ((uint32_t) hf(s1) << 16);
            }
        }
}
template <class RT>
__global__ void __launch_bounds__(256, 2) gr_up_mix_kernel(const uint16_t* __restrict__ lo16,
                                                          const uint16_t* __restrict__ w_up, const RT* __restrict__ R,
                                                          const float* __restrict__ rs, const float* __restrict__ w,
                                                          float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                                          uint16_t* __restrict__ mixed_h,
                                                          uint16_t* __restrict__ mixed16_lo, int64_t T) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    gr_up_mix_block(lo16, w_up, R, rs, w, mixed, mixed16, mixed_h, mixed16_lo, T, (int) blockIdx.x,
                    (int64_t) blockIdx.y, um_smem);
}
// gr_up_mix on the int8 tensor cores (the pack's int8 hc up rows, prefill/i8_gemm.hpp's planes): the same tiles and
// smem layout with a 16-byte chunk holding 16 int8 values (an m16n8k32 s8 fragment reads what an m16n8k16 b16 one
// does), the gate value i8_gemm's epilogue, (float) sum * s_token * s_row, and the mix gr_mix_r_kernel's arithmetic -
// the bits of i8 gemm + gr_mix_r, without the FP32 gate rows in memory.
constexpr int UQ_KT = LR / 2 / UM_BK;
static_assert(LR % (2 * UM_BK) == 0 && UQ_KT >= UM_ST - 1, "gr_up_mix_q tiles");
__device__ __forceinline__ void uq_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void uq_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// F8: E4M3 codes on both sides (gr_silu_q_kernel<true>'s rows, the pack's hc_fp8 rows with their BF16 row scales ws)
template <bool F8>
__global__ void __launch_bounds__(256, 2) gr_up_mix_q_kernel(const int8_t* __restrict__ lq, const float* __restrict__ ls,
                                                            const int8_t* __restrict__ wq, const void* __restrict__ ws_,
                                                            const uint16_t* __restrict__ R, const float* __restrict__ rs,
                                                            const float* __restrict__ w, float* __restrict__ mixed,
                                                            uint16_t* __restrict__ mixed16,
                                                            uint16_t* __restrict__ mixed_h, int64_t T) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    constexpr int RW = LR / 2;                        // a row in 16-bit units
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2;          // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = (int64_t) blockIdx.y * UM_BM;
    const int d0 = (int) blockIdx.x * UM_BD;
    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(lq);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(wq);
    uint16_t* As = um_smem;
    uint16_t* Bs = um_smem + UM_ST * UM_BM * UM_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), a16 + (ok ? (t0 + row) * RW : 0) + kt * UM_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t) (row / UM_BD) * N + d0 + row % UM_BD;
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w16 + wr * RW + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int64_t t = t0 + (id >> 2);
        if (t < T) asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    using Acc = std::conditional_t<F8, float, int>;
    Acc acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[mt][c][db][e] = 0;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s) load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UQ_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UQ_KT) load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else um_commit();
        const uint16_t* a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t* b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db) uq_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
            const float sa = ls[t];
            const float4 r4 = *reinterpret_cast<const float4*>(rs + t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float2 r = rv2(R + t * D + c * N + d);
                    const float2 wv = *reinterpret_cast<const float2*>(w + c * N + d);
                    float2 sw;
                    if constexpr (F8) {
                        const uint32_t b2 = *reinterpret_cast<const uint32_t*>((const uint16_t*) ws_ + c * N + d);
                        sw = make_float2(__uint_as_float(b2 << 16), __uint_as_float(b2 & 0xffff0000u));
                    } else {
                        sw = *reinterpret_cast<const float2*>((const float*) ws_ + c * N + d);
                    }
                    const float g0 = (float) acc[mt][c][db][rh * 2] * sa * sw.x;
                    const float g1 = (float) acc[mt][c][db][rh * 2 + 1] * sa * sw.y;
                    const float x0 = r.x * rsc[c] * wv.x, x1 = r.y * rsc[c] * wv.y;
                    s0 = fmaf(x0, sigm(g0), s0);
                    s1 = fmaf(x1, sigm(g1), s1);
                }
                s0 /= (float) HC;
                s1 /= (float) HC;
                const int64_t i = t * N + d;
                if (mixed) *reinterpret_cast<float2*>(mixed + i) = make_float2(s0, s1);
                if (mixed16) *reinterpret_cast<uint32_t*>(mixed16 + i) = (uint32_t) bf(s0) | ((uint32_t) bf(s1) << 16);
                if (mixed_h) *reinterpret_cast<uint32_t*>(mixed_h + i) = (uint32_t) hf(s0) | ((uint32_t) hf(s1) << 16);
            }
        }
}
// gr_silu then i8::quantize of its BF16 rows (i8_rows.cuh: the same codes and scale): a warp per token
// F8: E4M3 codes of the FP32 values with the scale amax / 448 (fp8_a8_quantize's), in place of the int8 image of the
// BF16 rows
template <bool F8>
__global__ void gr_silu_q_kernel(const float* __restrict__ lo, int8_t* __restrict__ lq, float* __restrict__ ls, int64_t T) {
    constexpr int PER = LR / 32;
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    float v[PER];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const float x = lo[t * LR + i * 32 + lane] / (float) HC;
        const float y = x / (1.0f + __expf(-x));
        v[i] = F8 ? y : __uint_as_float((uint32_t) bf(y) << 16);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = basalt::prefill::i8::warp_amax(amax);
    if constexpr (F8) {
        const float scale = amax > 0.0f ? amax / 448.0f : 0.0f, inv = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i)
            lq[t * LR + i * 32 + lane] = (int8_t) __nv_cvt_float_to_fp8(v[i] * inv, __NV_SATFINITE, __NV_E4M3);
        if (lane == 0) ls[t] = scale;
    } else {
        const float inv = basalt::prefill::i8::row_inv(amax);
#pragma unroll
        for (int i = 0; i < PER; ++i) lq[t * LR + i * 32 + lane] = basalt::prefill::i8::code(v[i], inv);
        if (lane == 0) ls[t] = basalt::prefill::i8::row_scale(amax);
    }
}
// The hc read of one half for a token, all HC streams at once (a 256-thread group per stream, 8 adjacent values per
// access): with WRITE, first the previous half's write R[t, c, :] = bf16(R + bo[t, :] 2 sigmoid(inj[t, c] / hc)),
// stored back; then the row scales rs = 1 / rms of the BF16 rows, the normed rows z = x rs w (FP32), this half's
// injection logits inj[t, j] = sum_k wi[j, k] z[k] (wi the BF16 hc inject rows [HC][D]: the inject product, here
// instead of a GEMM over a BF16 copy of z), the BF16 image xn16 (null: none) and the int8 image for the hc down
// product (codes xq [T][D], one scale xs[t] over the D values; null: none; F8: E4M3 codes, the scale amax / 448).  The
// block reads inj (WRITE) before it writes it.  The structure is ninfer's combine_norm_encode (src/ops/gated_residual/mix/fp8/rtx5090/fused_prefill.cuh).
constexpr int HR_V = N / 8, HR_P = (HR_V + 255) / 256;
static_assert(N % 8 == 0 && HC * 8 == 32, "hc_read groups");
// COMB: bo is not stored but summed here, once per token into shared memory, from the routed experts' BF16 rows and
// the shared expert's gated output, element for element as moe_combine16_kernel sums them (the same bits).
template <bool WRITE, bool COMB, bool F8>
__global__ void __launch_bounds__(256 * HC) hc_read_kernel(uint16_t* __restrict__ R, const uint16_t* __restrict__ bo,
                                                           float* inj, const float* __restrict__ w,
                                                           const uint16_t* __restrict__ wi, float eps,
                                                           float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                           int8_t* __restrict__ xq, float* __restrict__ xs,
                                                           HcCombine cb) {
    __shared__ float sh_ss[32], sh_m[32], sh_d[HC][32];
    __shared__ __align__(16) float sh_bo[COMB ? N : 1];
    const int64_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, gt = threadIdx.x & 255, lane = threadIdx.x & 31, wg = threadIdx.x >> 5;
    const int64_t row = t * HC + c;
    uint16_t* r = R + row * N;
    // this thread's R chunks are read before the combine runs, so their latency overlaps the pick reads
    uint4 ur[HR_P];
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i < HR_V) ur[p] = *reinterpret_cast<const uint4*>(r + i * 8);
    }
    if (COMB) {
        // two values a thread (one 4-byte read of each pick's row), every pick's read in flight at once; the sum over
        // the picks in order, per element, as moe_combine16_kernel
        constexpr int KMAX = 16;
        const float gsh = sigm(cb.sg[t]);
        for (int d2 = threadIdx.x; d2 < N / 2; d2 += 256 * HC) {
            uint32_t raw[KMAX];
#pragma unroll
            for (int k = 0; k < KMAX; ++k)
                if (k < cb.k) raw[k] = reinterpret_cast<const uint32_t*>(cb.Dm + (int64_t) cb.slot[t * cb.k + k] * N)[d2];
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int k = 0; k < KMAX; ++k)
                if (k < cb.k) {
                    const float wk = cb.w[t * cb.k + k];
                    s0 = fmaf(wk, __uint_as_float(raw[k] << 16), s0);
                    s1 = fmaf(wk, __uint_as_float(raw[k] & 0xffff0000u), s1);
                }
            const uint32_t shw = reinterpret_cast<const uint32_t*>(cb.shared + t * N)[d2];
            // rounded to BF16 as moe_combine16_kernel stores it
            *reinterpret_cast<float2*>(sh_bo + d2 * 2) =
                make_float2(bfv(bf(s0 + __uint_as_float(shw << 16) * gsh)), bfv(bf(s1 + __uint_as_float(shw & 0xffff0000u) * gsh)));
        }
        __syncthreads();
    }
    float sc = 0.0f;
    if (WRITE) sc = 2.0f * sigm(inj[t * HC + c] / (float) HC);
    float v[HR_P][8];
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        const uint4 u = ur[p];
        const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) v[p][e] = bfv((uint16_t) (uw[e >> 1] >> ((e & 1) * 16)));
        if (WRITE) {
            float bb[8];
            if (COMB) {
                const float4 b0 = *reinterpret_cast<const float4*>(sh_bo + i * 8);
                const float4 b1 = *reinterpret_cast<const float4*>(sh_bo + i * 8 + 4);
                bb[0] = b0.x; bb[1] = b0.y; bb[2] = b0.z; bb[3] = b0.w; bb[4] = b1.x; bb[5] = b1.y; bb[6] = b1.z; bb[7] = b1.w;
            } else {
                const uint4 bu = *reinterpret_cast<const uint4*>(bo + t * N + i * 8);
                const uint32_t bw[4] = {bu.x, bu.y, bu.z, bu.w};
#pragma unroll
                for (int e = 0; e < 8; ++e) bb[e] = bfv((uint16_t) (bw[e >> 1] >> ((e & 1) * 16)));
            }
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint16_t h = bf(fmaf(bb[e], sc, v[p][e]));
                v[p][e] = bfv(h);
                o[e >> 1] |= (uint32_t) h << ((e & 1) * 16);
            }
            *reinterpret_cast<uint4*>(r + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) ss = fmaf(v[p][e], v[p][e], ss);
    }
    ss = warp_sum(ss);
    if (lane == 0) sh_ss[wg] = ss;
    __syncthreads();
    const float rs = rsqrtf(warp_sum(lane < 8 ? sh_ss[c * 8 + lane] : 0.0f) / (float) N + eps);
    if (gt == 0) rs_out[row] = rs;
    float amax = 0.0f, dot[HC];
#pragma unroll
    for (int j = 0; j < HC; ++j) dot[j] = 0.0f;
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        const int64_t k = (int64_t) c * N + i * 8;
        const float4 w0 = *reinterpret_cast<const float4*>(w + k);
        const float4 w1 = *reinterpret_cast<const float4*>(w + k + 4);
        const float ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            v[p][e] = v[p][e] * rs * ww[e];
            amax = fmaxf(amax, fabsf(v[p][e]));
        }
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const uint4 u = *reinterpret_cast<const uint4*>(wi + j * D + k);
            const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) dot[j] = fmaf(v[p][e], bfv((uint16_t) (uw[e >> 1] >> ((e & 1) * 16))), dot[j]);
        }
        if (xn16) {
            uint32_t o[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int e = 0; e < 8; ++e) o[e >> 1] |= (uint32_t) bf(v[p][e]) << ((e & 1) * 16);
            *reinterpret_cast<uint4*>(xn16 + row * N + i * 8) = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
    amax = warp_max(amax);
    if (lane == 0) sh_m[wg] = amax;
#pragma unroll
    for (int j = 0; j < HC; ++j) {
        const float d = warp_sum(dot[j]);
        if (lane == 0) sh_d[j][wg] = d;
    }
    __syncthreads();
    if (wg < HC) {
        const float d = warp_sum(sh_d[wg][lane]);
        if (lane == 0) inj[t * HC + wg] = d;
    }
    if (xq == nullptr) return;
    amax = basalt::prefill::i8::warp_amax(sh_m[lane]);
    if constexpr (F8) {
        const float scale = amax > 0.0f ? amax / 448.0f : 0.0f, inv = scale > 0.0f ? 1.0f / scale : 0.0f;
#pragma unroll
        for (int p = 0; p < HR_P; ++p) {
            const int i = gt + p * 256;
            if (i >= HR_V) continue;
            uint32_t o[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const __nv_fp8x2_storage_t lo2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[p][h * 4] * inv, v[p][h * 4 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                const __nv_fp8x2_storage_t hi2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(v[p][h * 4 + 2] * inv, v[p][h * 4 + 3] * inv), __NV_SATFINITE, __NV_E4M3);
                o[h] = (uint32_t) lo2 | ((uint32_t) hi2 << 16);
            }
            *reinterpret_cast<uint2*>(xq + t * D + (int64_t) c * N + i * 8) = make_uint2(o[0], o[1]);
        }
        if (threadIdx.x == 0) xs[t] = scale;
        return;
    }
    const float inv = basalt::prefill::i8::row_inv(amax);
#pragma unroll
    for (int p = 0; p < HR_P; ++p) {
        const int i = gt + p * 256;
        if (i >= HR_V) continue;
        int8_t* q = xq + t * D + (int64_t) c * N + i * 8;
        basalt::prefill::i8::codes4(q, v[p][0], v[p][1], v[p][2], v[p][3], inv);
        basalt::prefill::i8::codes4(q + 4, v[p][4], v[p][5], v[p][6], v[p][7], inv);
    }
    if (threadIdx.x == 0) xs[t] = basalt::prefill::i8::row_scale(amax);
}
__global__ void gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = lo[i] / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = bf(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s /= (float) HC;
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = bf(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// hc_read_kernel's write alone
__global__ void gr_write_kernel(uint16_t* __restrict__ R, const uint16_t* __restrict__ bo, const float* __restrict__ inj,
                                int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = bf(fmaf(bfv(bo[t * N + d]), 2.0f * sigm(inj[t * HC + c] / (float) HC), bfv(R[i])));
}
__global__ void gr_broadcast_kernel(const float* __restrict__ e, uint16_t* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = bf(e[t * N + d]);
}
// The rows between their BF16 form (the first half of the FP32 allocation) and FP32, in place: elements [a, b) with
// b <= 2a read and write disjoint bytes, so widening runs the ranges from the top down and narrowing from the bottom up.
__global__ void r_widen_kernel(uint16_t* R, int64_t a, int64_t b) {
    const int64_t i = a + (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    const float x = bfv(R[i]);
    reinterpret_cast<float*>(R)[i] = x;
}
__global__ void r_narrow_kernel(uint16_t* R, int64_t a, int64_t b) {
    const int64_t i = a + (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b) return;
    const uint16_t h = bf(reinterpret_cast<const float*>(R)[i]);
    R[i] = h;
}

// ---------------------------------------------------------------- MoE
template <int REG, int KT, bool NORM>
__global__ void route_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ wout,
                             int64_t T) {
    const int64_t t = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const float* lg = logits + t * (REG * 32);
    float v[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = lg[lane + i * 32];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) mx = fmaxf(mx, v[i]);
    mx = warp_max(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - mx); sum += v[i]; }
    const float rcp = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] *= rcp; if (isnan(v[i])) v[i] = -FLT_MAX; }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < KT; ++rank) {
        float best = v[0];
        int ex = lane;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m);
            const int oi = __shfl_xor_sync(0xffffffffu, ex, m);
            if (ob > best || (ob == best && oi < ex)) { best = ob; ex = oi; }
        }
        if ((ex & 31) == lane) { v[ex / 32] = -INFINITY; selected_sum += best; }
        if (lane == 0) ids[t * KT + rank] = ex;
        if (rank == lane) selected = best;
    }
    selected_sum = fmaxf(warp_sum(selected_sum), 6.103515625e-5f);
    if (lane < KT) wout[t * KT + lane] = NORM ? selected / selected_sum : selected;
}
// Pack blob: gate/up codes [1280][640 B], down codes [2560][160 B], gate/up scales [1280][40] f16, down scales [2560][10] f16
template <bool HALF>
__global__ void blob_dequant_kernel(const uint8_t* __restrict__ blob, uint16_t* __restrict__ gu16,
                                    uint16_t* __restrict__ d16) {
    constexpr size_t O_D_CODES = (size_t) 2 * FF * (N / 4), O_GU_SC = O_D_CODES + (size_t) N * (FF / 4),
                     O_D_SC = O_GU_SC + (size_t) 2 * FF * (N / 64) * 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one thread per 4 weights (one code byte)
    const int64_t n_gu = 2LL * FF * (N / 4), n_d = 1LL * N * (FF / 4);
    if (i < n_gu) {
        const int64_t row = i / (N / 4), byte = i % (N / 4);
        const uint8_t c = blob[row * (N / 4) + byte];
        const uint8_t* sp = blob + O_GU_SC + (size_t) (row * (N / 64) + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = gu16 + row * N + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    } else if (i < n_gu + n_d) {
        const int64_t j = i - n_gu, row = j / (FF / 4), byte = j % (FF / 4);
        const uint8_t c = blob[O_D_CODES + row * (FF / 4) + byte];
        const uint8_t* sp = blob + O_D_SC + (size_t) (row * (FF / 64) + (byte * 4) / 64) * 2;
        const float d = __half2float(__ushort_as_half((uint16_t) (sp[0] | (sp[1] << 8))));
        uint16_t* o = d16 + row * FF + byte * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float v = (float) (((c >> (2 * k)) & 3) - 1) * d; o[k] = HALF ? hf(v) : bf(v); }
    }
}
__global__ void swiglu_il_kernel(const float* __restrict__ gu, uint16_t* __restrict__ h16, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * FF) return;
    const int64_t r = i / FF, k = i % FF;
    const float g = gu[r * 2 * FF + 2 * k], u = gu[r * 2 * FF + 2 * k + 1];
    h16[i] = hf_sat(g / (1.0f + __expf(-g)) * u);
}
// fp16(silu(g) * u), saturated (hf_sat), of one row (a block of 128 threads), straight into the row of an int8 plane
// (prefill/i8_rows.cuh), as i8::quantize of those FP16 rows would write it
__global__ void __launch_bounds__(128) swiglu_pair_i8_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                                             int8_t* __restrict__ codes, float* __restrict__ scales,
                                                             int64_t width) {
    __shared__ float red[4];
    const int64_t r = blockIdx.x;
    const uint16_t* gr = g + r * width;
    const uint16_t* ur = u + r * width;
    auto four = [&](int64_t c, float (&v)[4]) {
        const uint2 a = *reinterpret_cast<const uint2*>(gr + c), b = *reinterpret_cast<const uint2*>(ur + c);
        const float ga[4] = {bfv((uint16_t) a.x), bfv((uint16_t) (a.x >> 16)), bfv((uint16_t) a.y), bfv((uint16_t) (a.y >> 16))};
        const float ub[4] = {bfv((uint16_t) b.x), bfv((uint16_t) (b.x >> 16)), bfv((uint16_t) b.y), bfv((uint16_t) (b.y >> 16))};
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(__ushort_as_half(hf_sat(ga[j] / (1.0f + __expf(-ga[j])) * ub[j])));
    };
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < width; c += 128 * 4) {
        float v[4];
        four(c, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    amax = i8::block_amax<128>(amax, red);
    const float inv = i8::row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < width; c += 128 * 4) {
        float v[4];
        four(c, v);
        i8::codes4(codes + r * width + c, v[0], v[1], v[2], v[3], inv);
    }
    if (threadIdx.x == 0) scales[r] = i8::row_scale(amax);
}
__global__ void gather_rows16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ src,
                                     uint16_t* __restrict__ dst, int64_t n, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // one uint4 (8 bf16)
    const int64_t per = width / 8;
    if (i >= n * per) return;
    const int64_t r = i / per, j = i % per;
    reinterpret_cast<uint4*>(dst)[r * per + j] = reinterpret_cast<const uint4*>(x)[(int64_t) src[r] * per + j];
}
template <int KT>
__global__ void moe_combine_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                   const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                   const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        const int32_t sl = slot[t * KT + k];
        if (sl >= 0) s = fmaf(w[t * KT + k], Dm[(int64_t) sl * N + d], s);
    }
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}
// moe_combine_kernel for a pick count it is not built for
__global__ void moe_combine_dyn_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                       const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                       const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T, int k) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int32_t sl = slot[t * k + j];
        if (sl >= 0) s = fmaf(w[t * k + j], Dm[(int64_t) sl * N + d], s);
    }
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}

// moe_combine_kernel over BF16 slot rows
template <int KT>
__global__ void moe_combine16_kernel(const uint16_t* __restrict__ Dm, const int32_t* __restrict__ slot,
                                     const float* __restrict__ w, const uint16_t* __restrict__ shared,
                                     const float* __restrict__ sg, uint16_t* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KT; ++k) {
        const int32_t sl = slot[t * KT + k];
        if (sl >= 0) s = fmaf(w[t * KT + k], __uint_as_float((uint32_t) Dm[(int64_t) sl * N + d] << 16), s);
    }
    bo[i] = bf(s + bfv(shared[i]) * sigm(sg[t]));
}

// ---------------------------------------------------------------- QSA helpers
__global__ void rms_rows_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t cols, int64_t ld, float eps) {
    __shared__ float sh[32];
    float* r = x + (int64_t) blockIdx.x * ld;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss += r[c] * r[c];
    const float s = rsqrtf(block_sum(ss, sh) / (float) cols + eps);
    __syncthreads();
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) r[c] = s * r[c] * w[c];
}
// TAB: the angles from the session's float64 table.  The host launches <false> whenever
// no table applies - the default - so the default kernel does not contain the table read (merely skipping it at run time
// would change the compiled default path's results).
template <bool TAB>
__global__ void rope_kernel(float* __restrict__ x, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
                            float theta_scale, float freq_scale, float corr_low, float corr_high,
                            float ext_factor, float mscale, const int32_t* __restrict__ mtab,
                            basalt::kernels::RopeTab rt) {
    const int64_t row = blockIdx.x;             // t * heads + h
    const int pair = threadIdx.x;               // 0..31
    const int64_t t = row / heads, h = row % heads;
    float* p = x + t * ld + h * dim;
    float c, s;
    if (!(TAB && basalt::kernels::rope_tab_cs(rt, basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, c,
                                              s))) {
        const float theta_extrap =
            (float) basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
        basalt::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                           pair, c, s);
    }
    const float a = p[pair], b = p[pair + 32];
    p[pair] = a * c - b * s;
    p[pair + 32] = a * s + b * c;
}
// rms_rows then rope (then split_q's copy, when src is q_full) in one pass: a block per (token, head) row of `dim` values,
// a thread per value, the row's sum through block_sum (a block of fewer warps adds the same partials: the second stage
// pads with zeros either way), the normed values through shared memory for the rotation.  The same expressions as the
// three kernels, so the same bits.
// one element of a row held as FP32 or BF16
__device__ __forceinline__ float ld_el(const float* p) { return *p; }
__device__ __forceinline__ float ld_el(const uint16_t* p) { return bfv(*p); }
__device__ __forceinline__ void st_el(float* p, float v) { *p = v; }
__device__ __forceinline__ void st_el(uint16_t* p, float v) { *p = bf(v); }
template <bool TAB, class ST, class DT>
__global__ void norm_rope_kernel(const ST* __restrict__ src, int64_t s_ld, int64_t s_hs, DT* dst, int64_t d_ld,
                                 int64_t d_hs, const float* __restrict__ w, int64_t heads, float eps, int64_t pos0,
                                 float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                                 float mscale, const int32_t* __restrict__ mtab, basalt::kernels::RopeTab rt) {
    __shared__ float sh[32];
    __shared__ float row[256];
    const int64_t r = blockIdx.x, t = r / heads, h = r % heads;
    const int c = threadIdx.x, cols = blockDim.x;
    const float x = ld_el(src + t * s_ld + h * s_hs + c);
    const float s = rsqrtf(block_sum(x * x, sh) / (float) cols + eps);
    const float y = s * x * w[c];
    row[c] = y;
    __syncthreads();
    DT* o = dst + t * d_ld + h * d_hs;
    if (c < 32) {
        const int pair = c;
        float cs, sn;
        if (!(TAB && basalt::kernels::rope_tab_cs(rt, basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair), pair, cs,
                                                  sn))) {
            const float theta_extrap =
                (float) basalt::kernels::mrope_pos(mtab, (int) (pos0 + t), pair) * powf(theta_scale, (float) pair);
            basalt::kernels::rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                               pair, cs, sn);
        }
        const float a = row[pair], b = row[pair + 32];
        st_el(o + pair, a * cs - b * sn);
        st_el(o + pair + 32, a * sn + b * cs);
    } else if (c >= 64) {
        st_el(o + c, y);
    }
}
__global__ void split_q_kernel(const float* __restrict__ qf, float* __restrict__ q, int64_t T, int64_t nh) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * nh * 256) return;
    const int64_t t = i / (nh * 256), h = (i / 256) % nh, d = i % 256;
    q[i] = qf[t * nh * 512 + h * 512 + d];
}
__global__ void gate_attn_kernel(const float* __restrict__ a, const float* __restrict__ qf, uint16_t* __restrict__ o16,
                                 int64_t T, int64_t nh) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * nh * 256) return;
    const int64_t t = i / (nh * 256), h = (i / 256) % nh, d = i % 256;
    o16[i] = hf(a[i] * (1.0f / (1.0f + expf(-qf[t * nh * 512 + h * 512 + 256 + d]))));
}

// one block per (token, kv head, 64-value group); 64 threads. KV streaming: the pool page only if the block is
// resident (table >= 0), and the host copy and the prompt path's staging pool (both identity layout) when given.
template <class KT>
__global__ void kv_append_kernel(const KT* __restrict__ K, const KT* __restrict__ V, int64_t pos0,
                                 const int32_t* __restrict__ table, int64_t page_size, uint16_t* k_pool,
                                 uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
                                 basalt::kernels::KvHostPools host, basalt::kernels::KvHostPools stage, int n_head_kv) {
    const int64_t t = blockIdx.x;
    const int kvh = blockIdx.y, g = blockIdx.z >> 1;
    const bool is_v = (blockIdx.z & 1) != 0;
    const int d = g * 64 + threadIdx.x;
    const float x = ld_el((is_v ? V : K) + t * (int64_t) (n_head_kv * 256) + kvh * 256 + d);
    const int64_t pos = pos0 + t;
    const int64_t page = table[pos / page_size];
    const int64_t row = (page * n_head_kv + kvh) * page_size + pos % page_size;
    const int64_t row_id = ((pos / page_size) * n_head_kv + kvh) * page_size + pos % page_size;
    if (k_pool != nullptr) {
        const uint16_t h = hf(basalt::kernels::q8_1_finite(x));   // past fp16's max it would store inf
        if (page >= 0) (is_v ? v_pool : k_pool)[row * 256 + d] = h;
        if (host.k_pool != nullptr) (is_v ? host.v_pool : host.k_pool)[row_id * 256 + d] = h;
        if (stage.k_pool != nullptr) (is_v ? stage.v_pool : stage.k_pool)[row_id * 256 + d] = h;
        return;
    }
    // as kv_q8's append: the value held to the finite half range, so no stored scale or dequantized value is inf
    const float xq = basalt::kernels::q8_1_finite(x);
    float a = fabsf(xq);
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    __shared__ float wm[2];
    if ((threadIdx.x & 31) == 0) wm[threadIdx.x >> 5] = a;
    __syncthreads();
    const float amax = fmaxf(wm[0], wm[1]);
    // the shared finite-scale quantization, as kv_q8's append
    const basalt::kernels::q8_group gs = basalt::kernels::q8_group_quant(amax);
    int q = 0;
    if (gs.sf > 0.0f) { q = __float2int_rn(xq / gs.sf); q = q < -gs.qcap ? -gs.qcap : (q > gs.qcap ? gs.qcap : q); }
    if (page >= 0) {
        (is_v ? v_q : k_q)[row * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? v_scale : k_scale)[row * 4 + g] = gs.sbits;
    }
    if (host.k_q != nullptr) {
        (is_v ? host.v_q : host.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? host.v_scale : host.k_scale)[row_id * 4 + g] = gs.sbits;
    }
    if (stage.k_q != nullptr) {
        (is_v ? stage.v_q : stage.k_q)[row_id * 256 + d] = (int8_t) q;
        if (threadIdx.x == 0) (is_v ? stage.v_scale : stage.k_scale)[row_id * 4 + g] = gs.sbits;
    }
}
__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = hf(x[i]);
}
__global__ void round_f16_kernel(const float* __restrict__ x, float* __restrict__ y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __half2float(__float2half_rn(x[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, uint16_t* __restrict__ ylo,
                               int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const uint16_t h = bf(x[i]);
        y[i] = h;
        if (ylo) ylo[i] = bf_lo(x[i], h);
    }
}

}  // namespace

template <class KT>
void kv_append_t(const KT* K, const KT* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const basalt::kernels::KvHostPools* host, const basalt::kernels::KvHostPools* stage,
               int n_head_kv) {
    if (T <= 0) return;
    kv_append_kernel<KT><<<dim3((unsigned) T, (unsigned) n_head_kv, 8), 64, 0, (cudaStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : basalt::kernels::KvHostPools{}, stage ? *stage : basalt::kernels::KvHostPools{}, n_head_kv);
    check("kv_append");
}
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const basalt::kernels::KvHostPools* host, const basalt::kernels::KvHostPools* stage,
               int n_head_kv) {
    kv_append_t(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage, n_head_kv);
}
void kv_append(const uint16_t* K, const uint16_t* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const basalt::kernels::KvHostPools* host, const basalt::kernels::KvHostPools* stage,
               int n_head_kv) {
    kv_append_t(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage, n_head_kv);
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("to_f16");
}
void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, n);
    check("round_f16");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (cudaStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo);
    check("gr_norm");
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (cudaStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo);
    check("gr_norm_rs");
}
template <class RT>
void gr_mix_r_t(const RT* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
                int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_kernel<RT><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                          mixed_h, mixed16_lo);
    check("gr_mix_r");
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_t(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
void gr_mix_r(const uint16_t* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_t(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
template <class RT>
bool gr_up_mix_t(const uint16_t* lo16, const uint16_t* w_up, const RT* R, const float* rs, const float* w_norm,
                 float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    const auto al = [](const void* p, uintptr_t a) { return ((uintptr_t) p & (a - 1)) == 0; };
    if (!al(lo16, 16) || !al(w_up, 16) || !al(R, 8) || !al(rs, 16) || !al(w_norm, 8) || !al(mixed, 8) ||
        !al(mixed16, 4) || !al(mixed_h, 4) || !al(mixed16_lo, 4))
        return false;
    if (T <= 0) return true;
    const dim3 grid(N / UM_BD, (unsigned) ((T + UM_BM - 1) / UM_BM));
    gr_up_mix_kernel<RT><<<grid, 256, UM_SMEM, (cudaStream_t) stream>>>(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h,
                                                                        mixed16_lo, T);
    check("gr_up_mix");
    return true;
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    return gr_up_mix_t(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const uint16_t* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    return gr_up_mix_t(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
}
template <bool F8>
void gr_up_mix_q_t(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const void* ws, const uint16_t* R,
                   const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
                   void* stream) {
    if (T <= 0) return;
    gr_silu_q_kernel<F8><<<(unsigned) ((T + 7) / 8), 256, 0, (cudaStream_t) stream>>>(lo, lq, ls, T);
    check("gr_silu_q");
    const dim3 grid(N / UM_BD, (unsigned) ((T + UM_BM - 1) / UM_BM));
    gr_up_mix_q_kernel<F8><<<grid, 256, UM_SMEM, (cudaStream_t) stream>>>(lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16,
                                                                          mixed_h, T);
    check("gr_up_mix_q");
}
void gr_up_mix_q(const float* lo, int8_t* lq, float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs,
                 const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    gr_up_mix_q_t<false>(lo, lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
}
void gr_up_mix_f8(const float* lo, uint8_t* lq, float* ls, const uint8_t* wq, const uint16_t* ws, const uint16_t* R,
                  const float* rs, const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
                  void* stream) {
    gr_up_mix_q_t<true>(lo, (int8_t*) lq, ls, (const int8_t*) wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream);
}
template <bool F8>
void hc_read_t(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs,
               uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    if (T <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (cb != nullptr)
        hc_read_kernel<true, true, F8><<<(unsigned) T, 256 * HC, 0, s>>>(R, nullptr, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, *cb);
    else if (bo != nullptr)
        hc_read_kernel<true, false, F8><<<(unsigned) T, 256 * HC, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, HcCombine{});
    else
        hc_read_kernel<false, false, F8><<<(unsigned) T, 256 * HC, 0, s>>>(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, HcCombine{});
    check("hc_read");
}
void hc_read(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps, float* rs,
             uint16_t* xn16, int8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    hc_read_t<false>(R, bo, inj, w_norm, w_inj, eps, rs, xn16, xq, xs, T, stream, cb);
}
void hc_read_f8(uint16_t* R, const uint16_t* bo, float* inj, const float* w_norm, const uint16_t* w_inj, float eps,
                float* rs, uint8_t* xq, float* xs, int64_t T, void* stream, const HcCombine* cb) {
    hc_read_t<true>(R, bo, inj, w_norm, w_inj, eps, rs, nullptr, (int8_t*) xq, xs, T, stream, cb);
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (cudaStream_t) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}
void gr_write(uint16_t* R, const uint16_t* bo, const float* inj, int64_t T, void* stream) {
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(R, bo, inj, T);
    check("gr_write");
}
void gr_broadcast(const float* e, uint16_t* R, int64_t T, void* stream) {
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (cudaStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}
void r_widen(uint16_t* R, int64_t n, void* stream) {
    if (n <= 0) return;
    int64_t b = n;
    for (; b > 1; b = (b + 1) / 2) r_widen_kernel<<<blocks_for(b - (b + 1) / 2), 256, 0, (cudaStream_t) stream>>>(R, (b + 1) / 2, b);
    r_widen_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(R, 0, 1);
    check("r_widen");
}
void r_narrow(uint16_t* R, int64_t n, void* stream) {
    if (n <= 0) return;
    r_narrow_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(R, 0, 1);
    for (int64_t a = 1; a < n; a *= 2) {
        const int64_t b = std::min(2 * a, n);
        r_narrow_kernel<<<blocks_for(b - a), 256, 0, (cudaStream_t) stream>>>(R, a, b);
    }
    check("r_narrow");
}
template <int KT>
static bool route_k(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream, bool norm) {
    const unsigned blocks = (unsigned) ((T + 7) / 8);
    if (n_expert == 512 && norm) route_kernel<16, KT, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 512) route_kernel<16, KT, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256 && norm) route_kernel<8, KT, true><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256) route_kernel<8, KT, false><<<blocks, 256, 0, (cudaStream_t) stream>>>(logits, ids, weights, T);
    else return false;
    return true;
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream, bool norm) {
    // the warp kernels for 512 or 256 experts and 10 or 8 picks; any other count takes the generic top-k kernel
    const bool warp = k == 10 ? route_k<10>(logits, ids, weights, T, n_expert, stream, norm)
                    : k == 8 ? route_k<8>(logits, ids, weights, T, n_expert, stream, norm) : false;
    if (!warp) basalt::kernels::router_top10(logits, (int) T, (int) n_expert, (int) k, ids, weights, stream, norm);
    check("route");
}
__global__ void route_count_kernel(const int32_t* __restrict__ ids, int64_t n, uint32_t* __restrict__ hist, int n_expert) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int32_t e = ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(hist + e, 1u);
    }
}
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    route_count_kernel<<<(unsigned) std::min<int64_t>(64, (n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ids, n, hist, n_expert);
    check("route_count");
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<false><<<blocks_for(2LL * FF * (N / 4) + 1LL * N * (FF / 4)), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<true><<<blocks_for(2LL * FF * (N / 4) + 1LL * N * (FF / 4)), 256, 0, (cudaStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * FF), 256, 0, (cudaStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}
void swiglu_pair_i8(const uint16_t* g, const uint16_t* u, void* plane, int64_t n, void* stream, int64_t width) {
    if (n <= 0) return;
    const int64_t w = width > 0 ? width : (int64_t) FF;
    swiglu_pair_i8_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(g, u, static_cast<int8_t*>(plane),
                                                                          i8::plane_scales(plane, n, w), w);
    check("swiglu_pair_i8");
}
namespace {
__global__ void copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
namespace {
__global__ void copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (cudaStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}
void moe_combine(const float* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo,
                 int64_t T, int64_t k, void* stream) {
    switch (k) {
        case 10: moe_combine_kernel<10><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        case 8: moe_combine_kernel<8><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        default: moe_combine_dyn_kernel<<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, (int) k);
    }
    check("moe_combine");
}
void moe_combine16(const uint16_t* Dm, const int32_t* slot, const float* w, const uint16_t* shared, const float* sg, uint16_t* bo,
                   int64_t T, int64_t k, void* stream) {
    switch (k) {
        case 10: moe_combine16_kernel<10><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        case 8: moe_combine16_kernel<8><<<blocks_for(T * N), 256, 0, (cudaStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T); break;
        default: basalt::log::error("basalt", "moe_combine16: %lld picks", (long long) k); std::exit(1);
    }
    check("moe_combine16");
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const basalt::kernels::RopeScaling& scaling, void* stream) {
    // The engine validates the resolved config at startup with the same rule (src/models/qwen4exp/load/model.cpp), so this only
    // fires for a caller that bypassed it; the prompt path has no error return here, so it stops the process.
    if (const char* why = basalt::kernels::rope_scaling_invalid(scaling)) {
        basalt::log::error("basalt", "prefill rope: invalid rope scaling: %s", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const basalt::kernels::RopeKernelArgs k = scaling.kernel_args(64);   // none: the identity constants
    const basalt::kernels::RopeTab rt = basalt::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            basalt::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (cudaStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            basalt::kernels::mrope_table(), rt);
    check("rope");
}
template <class ST, class DT>
void norm_rope_t(const ST* src, int64_t s_ld, int64_t s_hs, DT* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream) {
    if (T <= 0) return;
    if (const char* why = basalt::kernels::rope_scaling_invalid(scaling)) {
        basalt::log::error("basalt", "prefill rope: invalid rope scaling: %s", why);
        std::exit(1);
    }
    if (dim < 64 || dim > 256 || dim % 32 != 0) {
        basalt::log::error("basalt", "norm_rope: head width %lld", (long long) dim);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const basalt::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const basalt::kernels::RopeTab rt = basalt::kernels::rope_table_for(scaling);
    const unsigned rows = (unsigned) (T * heads);
    if (rt.cos != nullptr)
        norm_rope_kernel<true, ST, DT><<<rows, (unsigned) dim, 0, (cudaStream_t) stream>>>(
            src, s_ld, s_hs, dst, d_ld, d_hs, w, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, basalt::kernels::mrope_table(), rt);
    else
        norm_rope_kernel<false, ST, DT><<<rows, (unsigned) dim, 0, (cudaStream_t) stream>>>(
            src, s_ld, s_hs, dst, d_ld, d_hs, w, heads, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, basalt::kernels::mrope_table(), rt);
    check("norm_rope");
}
void norm_rope(const float* src, int64_t s_ld, int64_t s_hs, float* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream) {
    norm_rope_t(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
}
void norm_rope(const uint16_t* src, int64_t s_ld, int64_t s_hs, uint16_t* dst, int64_t d_ld, int64_t d_hs, const float* w,
               int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0, const basalt::kernels::RopeScaling& scaling,
               void* stream) {
    norm_rope_t(src, s_ld, s_hs, dst, d_ld, d_hs, w, T, heads, dim, eps, pos0, scaling, stream);
}
void split_q(const float* q_full, float* q, int64_t T, void* stream, int64_t nh) {
    const int64_t heads = nh > 0 ? nh : (int64_t) NH;
    split_q_kernel<<<blocks_for(T * heads * 256), 256, 0, (cudaStream_t) stream>>>(q_full, q, T, heads);
    check("split_q");
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t nh) {
    const int64_t heads = nh > 0 ? nh : (int64_t) NH;
    gate_attn_kernel<<<blocks_for(T * heads * 256), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out16, T, heads);
    check("gate_attn");
}

}  // namespace Q4_NS
