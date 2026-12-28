// src/models/flint/kernels/attn_mma.cu - the attention on the fp16 tensor cores, flash style: the prompt attention
// (basalt/models/flint/kernels.hpp) and the decode attention's chunks (attn_split.cuh). The m16n8k16 fragment use (the
// scores' accumulators reused as the probabilities' A fragments, keys and values through ldmatrix) follows
// FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT).
//
// A prompt block takes the query heads of one key/value head over a run of positions: its rows are (head, position)
// pairs, head-major, in groups of 16, a warp a group. A decode block takes one chunk of one row's keys for the query heads
// of one key/value head: one group of 16 rows, the heads first (the rest padding), its result the chunk's unnormalized
// output with its max and sum. Keys stream in tiles of kKeys on a fixed grid of positions, straight from the fp16 cache:
// the next tile loads while the current one is computed. The softmax is online, in fp32, base 2; a prompt row adds its
// head's sink at the end, a decode row at the chunks' merge.
#include "attn_split.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/flint/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::flint {
namespace {

namespace bk = basalt::kernels;

// What a launch reads: the prompt's rows at pos0.. of one conversation (pos null), or the decode rows at their own
// positions in their segments' caches (`out` then the scratch).
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    int64_t pos0 = 0;
    const float* sinks = nullptr;
    LayerShape sh;
    KvSegs kv;
    float* out = nullptr;
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw_runtime("flint %s: %s", what, cudaGetErrorString(e));
}

constexpr int kKeys = 16;                                    // keys a tile
constexpr int kLd = kHeadDim + 8;                            // a tile row in halves, padded: ldmatrix without bank conflicts
constexpr int kStage = 2 * kKeys * kLd;                      // a stage: K then V tiles, in halves
constexpr int KS = kHeadDim / 16, NT = kHeadDim / 8;         // a head row's 16-dim steps and 8-dim output tiles
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kScale = kLog2e * 0.08838834764831845f;      // log2(e) / sqrt(128)
constexpr int kPromptGroups = 8;                             // row groups (warps) of a prompt block

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}

template <int RG, bool DEC>
__global__ void __launch_bounds__(RG * 32, 1) attn_mma_kernel(MmaArgs a, int rows) {
    extern __shared__ __align__(16) __half sm[];   // [2][kStage]
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int g = lane >> 2, t = lane & 3;
    // the block's keys [kmin, kmax], its cache, and this thread's rows g and g + 8 of its group: (query head, row of the
    // call) and each one's keys [rlo, rhi]; a padding row reads a real one and is not stored
    int h, kmin, kmax, ch = 0;
    SegKv cache;
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
    if constexpr (DEC) {
        const int r = blockIdx.y / sh.n_kv;
        h = blockIdx.y % sh.n_kv;
        if (r >= rows) return;
        const Split sp = split_of(a.pos[r], W);
        ch = blockIdx.x;
        if (ch >= sp.chunks) return;
        kmin = (int) (sp.lo + ch * sp.len);
        kmax = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = g + 8 * e;
            rok[e] = rr < G;
            rrow[e] = r;
            rhead[e] = h * G + (rok[e] ? rr : 0);
            rlo[e] = kmin, rhi[e] = kmax;
        }
    } else {
        const int P = RG * 16 / G;
        h = blockIdx.y;
        const int first = (int) (gridDim.x - 1 - blockIdx.x) * P;   // the longest key runs start first
        const int last = min(first + P, rows) - 1;
        kmax = (int) a.pos0 + last;
        kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
        cache = a.kv.c[0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = rg * 16 + g + 8 * e;
            const int row = first + rr % P;
            rok[e] = row <= last;
            rrow[e] = rok[e] ? row : last;
            rhead[e] = h * G + rr / P;
            rhi[e] = (int) a.pos0 + rrow[e];
            rlo[e] = W > 0 ? rhi[e] - W + 1 : 0;
        }
    }
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    unsigned qf[KS][4];   // the queries as A fragments: 8 steps of 16 dims
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * kHeadDim + d);
            qf[ks][r] = rok[e] ? pack_h2(v.x, v.y) : 0u;
        }

    const auto stage = [&](int tile, int buf) {
        constexpr int per_row = kHeadDim / 8, n = 2 * kKeys * per_row;
        __half* kt = sm + buf * kStage;
        for (int i = tid; i < n; i += RG * 32) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const __half* src = static_cast<const __half*>(isv ? cache.v : cache.k) +
                                kv_elem(cache.cs, ok ? key % (int) cache.cap : 0, h) + 8 * c;
            cp16(kt + (isv ? kKeys * kLd : 0) + j * kLd + 8 * c, src, ok);
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    stage(t0, 0);
    cp_commit();
    for (int tile = t0; tile <= t1; ++tile) {
        const int buf = (tile - t0) & 1;
        cp_wait_all();
        __syncthreads();   // the tile's rows are in; every warp is done with the last tile
        if (tile < t1) stage(tile + 1, buf ^ 1);
        cp_commit();
        const __half* Kt = sm + buf * kStage;
        const __half* Vt = Kt + kKeys * kLd;
        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * kLd + ks * 16 + ((lane >> 3) & 1) * 8);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
        }
        float p[2][2][2];   // [row e][n-tile][key]
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    v[nt][c] = key >= rlo[e] && key <= rhi[e] ? s[nt][2 * e + c] * kScale : -INFINITY;
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = quad_max(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : exp2f(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : exp2f(v[nt][c] - mn);
                    sum += p[e][nt][c];
                }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                o[dt][2 * e] *= corr;
                o[dt][2 * e + 1] *= corr;
            }
        }
        const unsigned pa[4] = {pack_h2(p[0][0][0], p[0][0][1]), pack_h2(p[1][0][0], p[1][0][1]), pack_h2(p[0][1][0], p[0][1][1]),
                                pack_h2(p[1][1][0], p[1][1][1])};
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * kLd + dt * 8 + (lane >> 4) * 8);
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e]) continue;
        const size_t at = (size_t) rrow[e] * sh.n_head + rhead[e];
        if constexpr (DEC) {   // the chunk's unnormalized output, its max (natural log units) and sum
            float* out = a.out + (at * kMaxChunks + ch) * kPart;
            if (t == 0) {
                out[0] = m[e] * 0.6931471805599453f;
                out[1] = L;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + 2 + dt * 8 + 2 * t) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
        } else {
            const float sink = a.sinks[rhead[e]] * kLog2e, mn = fmaxf(m[e], sink);
            const float c = exp2f(m[e] - mn), f = c / (L * c + exp2f(sink - mn));
            float* out = a.out + at * kHeadDim + 2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * f, o[dt][2 * e + 1] * f);
        }
    }
}

template <int RG, bool DEC>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    constexpr size_t smem = 2 * kStage * sizeof(__half);
    cudaFuncSetAttribute(attn_mma_kernel<RG, DEC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(attn_mma_kernel<RG, DEC>, grid, dim3(RG * 32), smem, st, a, rows);
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    MmaArgs a;
    a.q = p.q, a.pos0 = p.pos0, a.sinks = p.sinks, a.sh = p.sh, a.out = p.out;
    a.kv.c[0] = p.kv;
    const int P = kPromptGroups * 16 / (p.sh.n_head / p.sh.n_kv);
    launch<kPromptGroups, false>(a, rows, dim3((unsigned) ((rows + P - 1) / P), (unsigned) p.sh.n_kv), (cudaStream_t) stream);
    check("attn_prompt");
}

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.out = d.scratch;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    launch<1, true>(a, rows, dim3((unsigned) chunk_bound(keys), (unsigned) (rows * d.sh.n_kv)), st);
    check("attn_chunks");
}

}  // namespace basalt::models::flint
