// src/models/qwen4exp/prefill/gemm_thin.cuh - thin-GEMM kernel and launch helpers extracted from gemm.cu.
#pragma once

__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1])
struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    int N[3], tile0[4];
    int64_t ldy[3];
    int n;
};
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                   int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    const int wm = warp >> 1, wn = warp & 1;   // the warp's 32 tokens and 32 rows of the block
    float acc[2][4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TH_ST - 2));
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) th_ldsm4(a[mt], a_s + th_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    th_mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (n >= N) continue;
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][rh * 2 + e] : acc[mt][nt][rh * 2 + e];
                }
        }
}
constexpr int64_t kThinMaxN = 256;
// the thin kernel's operands: K a whole number of steps, 16-byte aligned rows
bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) {
    return N <= kThinMaxN && K % TH_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s);
void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          float beta, cudaStream_t s) {
    ThinSegs sg{};
    sg.n = 1; sg.W[0] = W; sg.Y[0] = Y; sg.N[0] = (int) N; sg.ldy[0] = ldy; sg.tile0[0] = 0;
    thin_launch(f16, X, sg, T, K, beta, s);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s) {
    int tiles = 0;
    for (int i = 0; i < sg.n; ++i) { sg.tile0[i] = tiles; tiles += (sg.N[i] + TH_BN - 1) / TH_BN; }
    sg.tile0[sg.n] = tiles;
    const dim3 grid((unsigned) tiles, (unsigned) ((T + TH_BM - 1) / TH_BM));
    if (f16) thin_kernel<true><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  Some split-K 1 kernels still give a row other bits at another width, so the pick is the heuristic's first
// candidate that gives a row the same bits at every probed width up to that window, tested once on random data; when
// none does, or the card has no room for the test, the heuristic's first runs and says so.  A shape with no candidate
// valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct PinnedWidth {
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    bool ok = false;
    size_t need_ws = 0;
};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<std::pair<int, int64_t>, PinnedWidth> bc;   // (device, T) -> (X, Y, algo_check)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

