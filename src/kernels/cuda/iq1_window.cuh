// src/kernels/cuda/iq1_window.cuh - an IQ1_S expert's rows (gate/up of 5120 values, down of 2304) for a decode window's few tokens.
//
// native_gu2_kernel stages the 8 KB grid for every sixteen rows and adds the activations' 32-value sums up again for every row;
// native_down_sub8_kernel reads the grid from global memory, a gather of 32 lines a lookup. Here one block a SM stages the grid, the window's activations by
// word and call and their sums once and walks over the rows of all experts, two a warp; the down kernel keeps its layout, with the grid in shared memory and
// its rows asked for before the wait. The integers and the order of every float sum are native_gu2_kernel's and row_dot_sub8's, so the bits are the same.
// Included by iq_kernels_launch.cuh behind gu2.cuh.
#pragma once

namespace iq1w {

constexpr int kTok = 6, kCalls = 160;   // tokens a block stages, calls of 32 values a gate row
constexpr int kTokWide = 10;            // ... with more shared memory than a kernel gets unasked (a window that chats share)
constexpr int kWarps = 24;              // warps of the one block a SM

template<int TOK>
struct Acts {
    uint32_t w[TOK][8][kCalls];            // the activations: word j of call k
    float d[TOK][kCalls], y[TOK][kCalls];  // a call's scale, and the sum of its values (below 2^13: exact)
};

// the 128-byte lines of [a, a + bytes) asked for into L2, one a lane (bytes <= 31 lines)
__device__ __forceinline__ void ask(const uint8_t* a, int bytes, int lane) {
    const uint8_t* p = (const uint8_t*) ((uintptr_t) a & ~(uintptr_t) 127) + 128 * lane;
    if (p < a + bytes) asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
}

// gu2::rows2 with the staged activations: rows r, r + 1 for the entries e .. e + n - 1 (n <= NC)
template<int NC, int TOK>
__device__ __forceinline__ void rows2(const uint8_t* rowA, int rb, int r, int e, int n, const int32_t* __restrict__ ent_tok, const Acts<TOK>& sx,
                                      float* __restrict__ dst, int n_ff, const uint32_t* grid, int lane) {
    using F = gu2::Fmt2<19>;
    const uint8_t* rowB = rowA + rb;
    int tk[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) tk[c] = ent_tok[e + min(c, n - 1)];
    float sA[NC], sB[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) sA[c] = sB[c] = 0.0f;
#pragma unroll
    for (int it = 0; it < kCalls / 32; ++it) {
        const int k = lane + 32 * it;
        const typename F::W wa = F::load(rowA, k, grid), wb = F::load(rowB, k, grid);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < n) {
                int ia = 0, ib = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int u = (int) sx.w[tk[c]][j][k];
                    ia = ggml_cuda_dp4a(wa.g[j], u, ia);
                    ib = ggml_cuda_dp4a(wb.g[j], u, ib);
                }
                const float d = sx.d[tk[c]][k], y = sx.y[tk[c]][k];
                sA[c] = __fmaf_rn(__fmul_rn(wa.dw * wa.ls, d), __fmaf_rn(wa.delta, y, (float) ia), sA[c]);
                sB[c] = __fmaf_rn(__fmul_rn(wb.dw * wb.ls, d), __fmaf_rn(wb.delta, y, (float) ib), sB[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < n) {
            sA[c] = warp_sum(sA[c]);
            sB[c] = warp_sum(sB[c]);
            if (lane == 2 * c) dst[(size_t) (e + c) * n_ff + r] = sA[c];
            if (lane == 2 * c + 1) dst[(size_t) (e + c) * n_ff + r + 1] = sB[c];
        }
    }
}

template<int TOK>
__device__ __forceinline__ void gu_block(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                         const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, float* __restrict__ gate,
                                         float* __restrict__ up, uint32_t* grid, Acts<TOK>& sx) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n_ff = (int) L.n_ff, rb = (int) L.gu_row, ng = *n_groups;
    for (int i = tid; i < 1024; i += 32 * kWarps) ((uint2*) grid)[i] = ((const uint2*) iq1s_grid_gpu)[i];
    int T = 0;   // the window's tokens that some expert is asked for
    for (int e = lane, ne = grp_start[ng]; e < ne; e += 32) T = max(T, ent_tok[e] + 1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) T = max(T, __shfl_xor_sync(0xffffffffu, T, o));
    for (int i = tid; i < T * kCalls; i += 32 * kWarps) {
        const int t = i / kCalls, k = i - t * kCalls;
        int y = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int u = get_int_b4(xq[i].qs, j);
            sx.w[t][j][k] = (uint32_t) u;
            y = ggml_cuda_dp4a(u, 0x01010101, y);
        }
        sx.d[t][k] = __low2float(xq[i].ds);
        sx.y[t][k] = (float) y;
    }
    __syncthreads();
    for (int p = (int) blockIdx.x * kWarps + warp, total = ng * n_ff, step = (int) gridDim.x * kWarps; p < total; p += step) {   // p: a pair of rows
        const int g = p / n_ff, row = 2 * (p - g * n_ff), e1 = grp_start[g + 1];
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + (size_t) row * rb;   // the up rows follow the gate rows
        float* dst = row >= n_ff ? up : gate;
        const int r = row >= n_ff ? row - n_ff : row;
        for (int e = grp_start[g]; e < e1; e += 3) {
            const int n = min(3, e1 - e);
            if (n == 1) rows2<1, TOK>(wr, rb, r, e, 1, ent_tok, sx, dst, n_ff, grid, lane);
            else if (n == 2) rows2<2, TOK>(wr, rb, r, e, 2, ent_tok, sx, dst, n_ff, grid, lane);
            else rows2<3, TOK>(wr, rb, r, e, 3, ent_tok, sx, dst, n_ff, grid, lane);
        }
    }
}

__global__ void __launch_bounds__(32 * kWarps, 1) gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                                                            float* __restrict__ up) {
    pdl_launch_dependents();   // as native_gu2_kernel
    __shared__ alignas(16) uint32_t grid[2048];
    __shared__ Acts<kTok> sx;
    gu_block<kTok>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up, grid, sx);
}

struct alignas(16) Wide {
    uint32_t grid[2048];
    Acts<kTokWide> sx;
};
__global__ void __launch_bounds__(32 * kWarps, 1) gu_wide_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                                 const block_q8_1* __restrict__ xq, NativeExpertLayout L, float* __restrict__ gate,
                                                                 float* __restrict__ up) {
    pdl_launch_dependents();
    extern __shared__ Wide iq1w_wide[];
    Wide& s = iq1w_wide[0];
    gu_block<kTokWide>(grp_ptr, grp_start, n_groups, ent_tok, xq, L, gate, up, s.grid, s.sx);
}

// row_dot_sub8 of 72 calls with the grid in shared memory
template<int NC, bool EXACT_N>
__device__ __forceinline__ void sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n, int t, float (&s)[NC], const uint32_t* grid) {
    using F = Fmt<19>;
    using S = Split<19>;
    float a[4][NC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
#pragma unroll
        for (int k = t + 8 * i; k < kDownSub8Calls; k += 32) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::template load<true>(row, kbx, iqs, grid);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) a[i][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

template<bool DEP>
__global__ void __launch_bounds__(256, 3) down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                      const block_q8_1* __restrict__ hq, NativeExpertLayout L, float* __restrict__ out) {
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, t = lane & 7, rb = (int) L.d_row, hb = (int) (L.n_ff / 32);
    const int first = (int) blockIdx.x * kDownSub8Rows + 4 * warp, r = first + (lane >> 3);
    const size_t off_rows = L.down_off + (size_t) first * rb;
    ask((const uint8_t*) grp_ptr[blockIdx.y] + off_rows, 4 * rb, lane);
    __shared__ alignas(16) uint32_t s_grid[2048];
    const uint32_t* grid = stage_iq_grid<19, true>(s_grid, threadIdx.x, 256);
    if constexpr (DEP) {
        pdl_wait();
        pdl_launch_dependents();
    }
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_down_sub8_kernel
        const uint8_t* mine = (const uint8_t*) grp_ptr[g] + off_rows;
        if (g != (int) blockIdx.y) ask(mine, 4 * rb, lane);
        const uint8_t* wr = mine + (lane >> 3) * rb;
        for (int e = grp_start[g], e1 = grp_start[g + 1]; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {e * hb};
                float s1[1];
                sub8<1, true>(wr, hq, off1, 1, t, s1, grid);
                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {e * hb, (e + 1) * hb};
                float s2[2];
                sub8<2, true>(wr, hq, off2, 2, t, s2, grid);
                if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                sub8<GRP_NC, false>(wr, hq, off, n, t, s, grid);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}

// The device's SM count, per device (0: unknown)
inline int sms() {
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { (void) cudaGetLastError(); return 0; }
        known[dev].store(v, std::memory_order_release);
    }
    return v;
}
// May the current device's kernels take the wide one's shared memory? Asked once for each.
inline bool wide() {
    static std::atomic<int> known[64];   // 1: yes, 2: no
    int dev = 0, most = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        const bool ok = cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && most >= (int) sizeof(Wide) &&
                        cudaFuncSetAttribute(gu_wide_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(Wide)) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        known[dev].store(v = ok ? 1 : 2, std::memory_order_release);
    }
    return v == 1;
}
inline bool on() {   // lab: LAB_IQ1=0: Basalt's own
    static const bool v = [] { const char* e = std::getenv("LAB_IQ1"); return e == nullptr || e[0] != '0'; }();
    return v;
}
// whether L's gate and up rows are of the staged shape; `tokens`: the most a window has
inline bool gu_takes(const NativeExpertLayout& L, int tokens) {
    return on() && tokens >= 1 && (tokens <= kTok || (tokens <= kTokWide && wide())) && L.n_embd == 32 * kCalls && L.n_ff % 2 == 0 && L.up_row == L.gu_row && L.up_off == (size_t) L.n_ff * L.gu_row && sms() > 0;
}
inline bool down_takes(const NativeExpertLayout& L) { return on() && L.n_ff == 32 * kDownSub8Calls; }

}  // namespace iq1w
