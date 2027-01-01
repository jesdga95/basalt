// src/prefill/iq1s_tiles.cu - see include/basalt/prefill/iq1s_tiles.hpp.
//
// ggml's MMQ kernel fetches 128 weight rows, waits, decodes them into shared memory, waits, multiplies, waits: one block fits on a SM and stands still at every wait. Here a
// block owns 256 weight rows of an expert (eight warps, two fragments of sixteen rows each) and up to 64 activation rows and walks over 256 values a step. The raw weights (50
// bytes a row, IQ1_M 56) and the activations of the next step are on their way into one buffer of shared memory while the warps compute on the other one, and the weights a few steps on
// are asked for into L2, so that the device's memory has done its part when they are copied. A warp decodes its rows straight into the tensor cores' fragments and uses them for
// all its activation rows. The 32 values of a slice are permuted alike on both sides, so a thread needs one word of the grid a row; the integer sums stay the same.
//
// The numbers. A weight of a slice is d m (g - 1 + t / 8): d the block's scale (fp16), m = 1, 3 .. 15 and t = +-1 the slice's (IQ1_M: m of 16 weights, t of 8), g = 0, 1, 2 from
// the grid. m (8 g - 8 + t) is odd, and h = (m (8 g - 8 + t) - 1) / 2 + 68 = 4 m g + K(m, t) lies in 0 .. 135: an unsigned byte that holds the small scale too. With an activation row's bytes y (scale e a
// slice, sum Y) a block's product is d / 8 (sum over its slices of e (2 sum of h y - 135 Y)): the integer sums are exact, and the second part depends on the activation row
// only and comes with it, one number a block. A result costs one conversion and one fma a slice.
#include "basalt/prefill/iq1s_tiles.hpp"

#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::prefill::iq1s {
namespace {

constexpr int kWarps = 8, kPer = 2, kRows = 16 * kPer * kWarps, kThreads = 32 * kWarps;   // a product's block: warps, fragments a warp, weight rows
constexpr int kStepY = kTileRows * 256;    // bytes of a tile's values a step: [slice][row][32 values]
constexpr int kStepE = 9 * 4 * kTileRows;  // ... and of its scales, fp32: [slice][row] e / 4, then [row] -135 / 8 times the sum of e Y
constexpr int kAhead = 3;                  // steps between asking for a row's bytes and using them
constexpr int kRaw = 80;                   // bytes of shared memory for a row's 50 or 56: they lie in four aligned pieces of 16, and rows 80 bytes apart lie in different banks
constexpr int kCounters = 1024;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill iq1s: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ void mma(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void copy16(void* to, const void* from) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"((uint32_t) __cvta_generic_to_shared(to)), "l"(from) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void arrived() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void ask(const void* p) { asm volatile("prefetch.global.L2 [%0];" ::"l"(p)); }

// How a format keeps 256 weights: a block's bytes, and for the eight weights c of slice s their grid index and their four bits for Shared::scale; the block's scale, when all slices are read.
template<int TYPE>
struct Format;
template<>
struct Format<19> {   // IQ1_S: fp16 d; 32 bytes: the indices' low eight bits; 8 x 16 bits a slice: the four indices' high three bits, m's three, t's one
    static constexpr int kBytes = 50;
    __device__ __forceinline__ void read(const uint8_t* x, const int s, const int c, uint32_t& index, uint32_t& bits) {
        const uint32_t qs = x[2 + 4 * s + c], qh = *(const uint16_t*) (x + 34 + 2 * s);
        index = qs | (((qh >> (3 * c)) & 7) << 8);
        bits = qh >> 12;
    }
    __device__ __forceinline__ float d(const uint8_t* x) const { return __half2float(*(const half*) x); }
};
template<>
struct Format<29> {   // IQ1_M: 32 bytes: the indices' low eight bits; 16 bytes: a nibble an index, its high three bits and t; 4 x 16 bits: m's three bits for four times 16 weights, and a nibble of d
    static constexpr int kBytes = 56;
    uint32_t sc = 0, d16 = 0;
    __device__ __forceinline__ void read(const uint8_t* x, const int s, const int c, uint32_t& index, uint32_t& bits) {
        if (s % 2 == 0) {
            sc = *(const uint16_t*) (x + 48 + s);
            d16 |= (sc >> 12) << (2 * s);
        }
        const uint32_t qs = x[4 * s + c], qh = (uint32_t) x[32 + 2 * s + (c >> 1)] >> (4 * (c & 1));
        index = qs | ((qh & 7) << 8);
        bits = ((sc >> (6 * (s % 2) + 3 * (c >> 1))) & 7) | (qh & 8);
    }
    __device__ __forceinline__ float d(const uint8_t*) const { return __half2float(__ushort_as_half((uint16_t) d16)); }
};

struct alignas(16) Step {   // what a step of 256 values needs
    uint8_t raw[kRows][kRaw];
    uint8_t y[kChunkTiles * kStepY];                 // [slice][tile][row][32 values]
    float e[kChunkTiles * kStepE / sizeof(float)];   // [slice][tile][row], then [tile][row]
};
struct alignas(16) Shared {
    uint32_t grid[2048];   // eight weights a word: g of four in bits 0 and 1 of the bytes, of the next four in bits 2 and 3
    uint2 scale[16];       // by the slice's four bits (t's sign, (m - 1) / 2): m, K in every byte
    Step buf[2];
    int next;              // the block's next unit
};
struct Unit {   // 256 rows of an expert's weights times a chunk
    const uint8_t *w, *y;
    const float* e;
    float* dst;
    int ng, rows;
};

// the step b of a unit on its way into `to`
template<int S, int TYPE>
__device__ __forceinline__ void start(const Unit& u, const int b, Step& to, const int tid) {
    constexpr int bytes = Format<TYPE>::kBytes, rb = S / 8 * bytes, own = kThreads / 4;   // four threads a row
    static_assert(own * rb % 16 == 0);
    const uint8_t* from = (const uint8_t*) ((uintptr_t) (u.w + (tid >> 2) * rb + b * bytes) & ~(uintptr_t) 15) + 16 * (tid & 3);
    uint8_t* raw = to.raw[tid >> 2] + 16 * (tid & 3);
#pragma unroll
    for (int i = 0; i < kRows / own; ++i) copy16(raw + i * own * kRaw, from + i * own * rb);
    const int ny = u.ng * (kStepY / 16), ne = u.ng * (kStepE / 16);
    const uint4 *y = (const uint4*) u.y + b * ny, *e = (const uint4*) u.e + b * ne;
    for (int i = tid; i < ny; i += kThreads) copy16((uint4*) to.y + i, y + i);
    for (int i = tid; i < ne; i += kThreads) copy16((uint4*) to.e + i, e + i);
    commit();
}

// a warp's 32 rows (the block's rows from `first` on, their bytes `off` behind an aligned address) times NG tiles: one step
template<int TYPE, int NG>
__device__ __forceinline__ void step(const Step& in, const int off, const int first, float (&acc)[NG][4 * kPer], const uint32_t* __restrict__ grid,
                                     const uint2* __restrict__ scale, const int lane) {
    const int c = lane & 3, r = lane >> 2;   // this thread: word c of a slice, weight rows r + 8 k, activation rows r (operand) and 2c, 2c + 1 (result)
    const uint8_t* p = in.raw[first + r] + off;
    float t[NG][4 * kPer];
    Format<TYPE> weights[2 * kPer];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const float2 shift = ((const float2*) in.e)[8 * NG * 4 + g * 4 + c];
#pragma unroll
        for (int l = 0; l < 4 * kPer; ++l) t[g][l] = l % 2 ? shift.y : shift.x;
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t a0[2 * kPer], a1[2 * kPer];
#pragma unroll
        for (int k = 0; k < 2 * kPer; ++k) {
            uint32_t index, bits;
            weights[k].read(p + k * 8 * kRaw, s, c, index, bits);
            const uint32_t word = grid[index];
            const uint2 m = scale[bits];
            a0[k] = (word & 0x03030303) * (4 * m.x) + m.y;
            a1[k] = (word & 0x0C0C0C0C) * m.x + m.y;
        }
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint2 y = ((const uint2*) in.y)[(s * NG + g) * 32 + lane];
            const float2 e = ((const float2*) in.e)[(s * NG + g) * 4 + c];
#pragma unroll
            for (int n = 0; n < kPer; ++n) {
                int v[4];
                mma(v, a0[2 * n], a0[2 * n + 1], a1[2 * n], a1[2 * n + 1], y.x, y.y);
#pragma unroll
                for (int l = 0; l < 4; ++l) t[g][4 * n + l] = __fmaf_rn(l % 2 ? e.y : e.x, (float) v[l], t[g][4 * n + l]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 2 * kPer; ++k) {
        const float d = weights[k].d(p + k * 8 * kRaw);
#pragma unroll
        for (int g = 0; g < NG; ++g)
#pragma unroll
            for (int l = 0; l < 2; ++l) acc[g][2 * k + l] = __fmaf_rn(d, t[g][2 * k + l], acc[g][2 * k + l]);
    }
}

struct Launch {
    const uint8_t* const* w;
    const Chunk* chunks;
    int units, a_chunk;   // units of the launch, of a chunk
    const uint8_t* y;
    const float* e;
    float* dst;
    int64_t ld;
    int* next;            // the units given out beyond the blocks' first ones
};
template<int S, int TYPE>
__device__ __forceinline__ Unit unit(const Launch& a, const int u) {
    const int ci = u / a.a_chunk, t = u - ci * a.a_chunk;
    const Chunk k = a.chunks[ci];
    return {a.w[k.e] + (size_t) t * kRows * (S / 8 * Format<TYPE>::kBytes), a.y + (size_t) k.at * (S / 8) * kStepY, a.e + (size_t) k.at * (S / 8) * (kStepE / 4), a.dst + k.row * a.ld + t * kRows, k.ng, k.rows};
}

// one unit; `u` becomes the block's next one. false: that was the last
template<int S, int TYPE, int NG>
__device__ __forceinline__ bool run(const Launch& a, Unit& u, Shared& sh, int& turn, const int tid) {
    const int lane = tid & 31, first = (tid >> 5) * 16 * kPer, r = lane >> 2, c = lane & 3;
    constexpr int bytes = Format<TYPE>::kBytes, rb = S / 8 * bytes;
    float acc[NG][4 * kPer];
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int l = 0; l < 4 * kPer; ++l) acc[g][l] = 0.0f;
    int got = 0;
    if (tid == 0) got = atomicAdd(a.next, 1);   // every block's first unit is its number; the answer is read after the first step
    Unit next = u;
    bool more = false;
#pragma unroll 1
    for (int b = 0; b < S / 8; ++b) {
        arrived();
        __syncthreads();   // the step's bytes are there, and nobody reads the other buffer any more
        if (b == 2) {
            more = sh.next < a.units;
            if (more) next = unit<S, TYPE>(a, sh.next);
        }
        if (b + 1 < S / 8) start<S, TYPE>(u, b + 1, sh.buf[turn ^ 1], tid);
        else if (more) start<S, TYPE>(next, 0, sh.buf[turn ^ 1], tid);
        const int f = b + kAhead;   // one request a row and step is enough: a line holds two and a half steps of a row
        const uint8_t* at = f < S / 8 ? u.w + f * bytes : more ? next.w + (f - S / 8) * bytes : nullptr;
        if (at)
            for (int i = tid; i < kRows; i += kThreads) ask(at + i * rb);
        step<TYPE, NG>(sh.buf[turn], (int) ((uintptr_t) (u.w + (first + r) * rb + b * bytes) & 15), first, acc, sh.grid, sh.scale, lane);
        turn ^= 1;
        if (b == 0 && tid == 0) sh.next = got + (int) gridDim.x;
    }
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int l = 0; l < 4 * kPer; ++l) {
            const int col = kTileRows * g + 2 * c + l % 2;
            if (col < u.rows) u.dst[col * a.ld + first + r + 8 * (l / 2)] = acc[g][l];
        }
    u = next;
    return more;
}

template<int S, int TYPE>
__global__ void __launch_bounds__(kThreads, 1) product_kernel(const Launch a, const uint32_t* __restrict__ table) {
    static_assert(S / 8 > 2 + kAhead);
    extern __shared__ uint4 iq1s_shared[];
    Shared& sh = *(Shared*) iq1s_shared;
    const int tid = threadIdx.x;
    if ((int) blockIdx.x >= a.units) return;
    for (int i = tid; i < 1024; i += kThreads) ((uint2*) sh.grid)[i] = ((const uint2*) table)[i];
    if (tid < 16) sh.scale[tid] = make_uint2(2 * (tid & 7) + 1, 0x01010101u * (tid & 8 ? 63 - 9 * (tid & 7) : 64 - 7 * (tid & 7)));
    Unit u = unit<S, TYPE>(a, blockIdx.x);
    int turn = 0;
    start<S, TYPE>(u, 0, sh.buf[0], tid);
    for (bool more = true; more;) {
        switch (u.ng) {
            case 1: more = run<S, TYPE, 1>(a, u, sh, turn, tid); break;
            case 2: more = run<S, TYPE, 2>(a, u, sh, turn, tid); break;
            case 3: more = run<S, TYPE, 3>(a, u, sh, turn, tid); break;
            case 4: more = run<S, TYPE, 4>(a, u, sh, turn, tid); break;
            case 5: more = run<S, TYPE, 5>(a, u, sh, turn, tid); break;
            case 6: more = run<S, TYPE, 6>(a, u, sh, turn, tid); break;
            case 7: more = run<S, TYPE, 7>(a, u, sh, turn, tid); break;
            default: more = run<S, TYPE, 8>(a, u, sh, turn, tid); break;
        }
    }
}

// a tile's step: a warp a row, a lane eight values (four lanes a slice)
struct TileOut {
    uint2* y;
    float *e, *shift;
};
__device__ __forceinline__ TileOut tile_out(const Tile& k, const int steps, const int b, const int r, const int lane, uint8_t* y, float* e) {
    const size_t at = (size_t) k.at * steps + (size_t) b * k.ng;
    const int s = lane >> 2;
    float* const es = e + at * (kStepE / 4);
    return {(uint2*) (y + at * kStepY + (size_t) (s * k.ng + k.g) * 256 + 32 * r) + (lane & 3), es + (s * k.ng + k.g) * kTileRows + r, es + (8 * k.ng + k.g) * kTileRows + r};
}
// writes a slice's bytes, its scale (`d`, as the fp16 the q8_1 blocks keep) and the row's shift
__device__ __forceinline__ void put(const TileOut& out, const uint2 v, const float d, const int lane) {
    int sum = __dp4a((int) v.y, 0x01010101, __dp4a((int) v.x, 0x01010101, 0));
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    float all = d * (float) sum;
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
    *out.y = v;
    if ((lane & 3) == 0) *out.e = 0.25f * d;
    if (lane == 0) *out.shift = -16.875f * all;
}

struct Q8Block {   // ggml's block_q8_1_mmq with a scale and a sum for every 32 values
    half2 ds[4];
    uint2 q[16];
};
static_assert(sizeof(Q8Block) == 144);

__global__ void __launch_bounds__(256) gather_kernel(const Q8Block* __restrict__ xq, const int64_t src_rows, const int32_t* __restrict__ ids, const Tile* __restrict__ tiles,
                                                     const int steps, uint8_t* __restrict__ y, float* __restrict__ e) {
    if (steps == 0) return;
    const Tile k = tiles[blockIdx.x];
    const int b = blockIdx.y, r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint2 v = make_uint2(0, 0);
    float d = 0.0f;
    if (r < k.rows) {
        const Q8Block& x = xq[(int64_t) (2 * b + (lane >> 4)) * src_rows + ids[k.row + r]];
        v = x.q[lane & 15];
        d = __low2float(x.ds[(lane >> 2) & 3]);
    }
    put(tile_out(k, steps, b, r, lane, y, e), v, d, lane);
}

// swiglu_clamped_quantize_mmq_q8_1's expressions (src/prefill/mmq/quantize.cu), eight values a lane
__device__ __forceinline__ float gated(float g, float u, const float limit) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
    return __fdiv_rn(g, 1.0f + __expf(-g)) * u;
}
__device__ __forceinline__ uint32_t rounded(const float v) {
    const float r = roundf(v);
    return (uint32_t) (uint8_t) (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : isnan(r) ? 0.0f : r);
}
__global__ void __launch_bounds__(256) gate_kernel(const float* __restrict__ gu, const int64_t n_ff, const float limit, const Tile* __restrict__ tiles, const int steps,
                                                   uint8_t* __restrict__ y, float* __restrict__ e) {
    if (steps == 0) return;
    const Tile k = tiles[blockIdx.x];
    const int b = blockIdx.y, r = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float h[8], most = 0.0f;
    if (r < k.rows) {
        const float4* g = (const float4*) (gu + (size_t) (k.row + r) * 2 * n_ff + 256 * b) + 2 * lane;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float4 gv = g[j], uv = g[j + n_ff / 4];
            h[4 * j] = gated(gv.x, uv.x, limit), h[4 * j + 1] = gated(gv.y, uv.y, limit), h[4 * j + 2] = gated(gv.z, uv.z, limit), h[4 * j + 3] = gated(gv.w, uv.w, limit);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) h[j] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) most = fmaxf(most, fabsf(h[j]));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 1));
    most = fmaxf(most, __shfl_xor_sync(0xffffffffu, most, 2));
    float d = 0.0f;
    uint2 v = make_uint2(0, 0);
    if (most > 0.0f) {
        float inv = __fdividef(127.0f, most);
        d = __fdividef(1.0f, inv);
        if (d > basalt::kernels::kHalfMax) {
            d = basalt::kernels::kHalfMax;
            inv = __fdividef(1.0f, d);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v.x |= rounded(h[j] * inv) << (8 * j);
            v.y |= rounded(h[4 + j] * inv) << (8 * j);
        }
    }
    put(tile_out(k, steps, b, r, lane, y, e), v, __half2float(__float2half(basalt::kernels::q8_1_finite(d))), lane);
}

__global__ void table_kernel(uint32_t* out) {
    const int i = blockIdx.x * 32 + threadIdx.x;
    const uint32_t w = iq1s_grid_gpu[i];   // a nibble a weight: the next four in the high ones
    out[i] = (w & 0x03030303) | ((w >> 4) & 0x03030303) << 2;
}

float* scales(void* tiles, int64_t n, int64_t cols) { return (float*) ((uint8_t*) tiles + (size_t) n * (cols / 256) * kStepY); }
const float* scales(const void* tiles, int64_t n, int64_t cols) { return (const float*) ((const uint8_t*) tiles + (size_t) n * (cols / 256) * kStepY); }

}  // namespace

Plan plan(const int32_t* bounds, int n, void* mem) {
    Plan p;
    Chunk* const c = (Chunk*) mem;
    for (int e = 0; e < n; ++e) {
        const int J = bounds[e + 1] - bounds[e], ng = (J + kTileRows - 1) / kTileRows, parts = (ng + kChunkTiles - 1) / kChunkTiles;
        for (int k = 0, g = 0; k < parts; ++k) {   // of about the same size
            const int m = ng * (k + 1) / parts - ng * k / parts;
            c[p.chunks++] = {e, m, bounds[e] + kTileRows * g, std::min(kTileRows * m, J - kTileRows * g), p.tiles};
            g += m, p.tiles += m;
        }
    }
    p.tiles_at = (size_t) p.chunks * sizeof(Chunk);
    Tile* t = (Tile*) (c + p.chunks);
    for (int k = 0; k < p.chunks; ++k)
        for (int g = 0; g < c[k].ng; ++g) *t++ = {c[k].row + kTileRows * g, std::min(kTileRows, c[k].rows - kTileRows * g), c[k].at, g, c[k].ng};
    return p;
}

size_t tile_bytes(int64_t tiles, int64_t cols) { return (size_t) tiles * (size_t) (cols / 256) * (kStepY + kStepE); }

bool fits(int type, int64_t w_rows, int64_t w_cols) { return (type == 19 || type == 29) && w_rows % kRows == 0 && (w_cols == 5120 || w_cols == 2304); }

// f(the product's kernel for weights of `type` with `cols` values a row)
template<typename F>
static void pick(int type, int64_t cols, F&& f) {
    if (type == 19) cols == 5120 ? f(product_kernel<160, 19>) : f(product_kernel<72, 19>);
    else cols == 5120 ? f(product_kernel<160, 29>) : f(product_kernel<72, 29>);
}

struct Device {
    uint32_t* table = nullptr;
    int* next = nullptr;   // the launches' unit counters, one a launch
    int used = 0, sms = 0;
};

bool Context::reserve() {
    static Device devices[16];
    int id = 0;
    ck(cudaGetDevice(&id), "device");
    if (id >= 16) return false;
    Device& d = devices[id];
    if (d.table == nullptr) {
        uint32_t* table = nullptr;
        if (cudaMalloc((void**) &table, 8192) != cudaSuccess || cudaMalloc((void**) &d.next, kCounters * sizeof(int)) != cudaSuccess) {
            if (table) cudaFree(table);
            (void) cudaGetLastError();
            return false;
        }
        ck(cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, id), "processors");
        table_kernel<<<64, 32>>>(table);
        const Launch none{};   // no units: a kernel's first launch waits for the whole device, better now than in a prompt
        for (int type : {19, 29})
            for (int64_t cols : {5120, 2304})
                pick(type, cols, [&](auto kernel) {
                    ck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared)), "shared memory");
                    kernel<<<1, kThreads, sizeof(Shared)>>>(none, table);
                });
        gather_kernel<<<1, 256>>>(nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr);
        gate_kernel<<<1, 256>>>(nullptr, 0, 0.0f, nullptr, 0, nullptr, nullptr);
        ck(cudaGetLastError(), "first launches");
        ck(cudaMemset(d.next, 0, kCounters * sizeof(int)), "counters");
        d.table = table;
    }
    dev_ = &d;
    return true;
}

void Context::gather(const void* xq, int64_t src_rows, const int32_t* ids, const Plan& p, const void* plan_dev, int64_t cols, void* tiles, void* stream) {
    if (p.tiles <= 0) return;
    const int steps = (int) (cols / 256);
    gather_kernel<<<dim3(p.tiles, steps), 256, 0, (cudaStream_t) stream>>>((const Q8Block*) xq, src_rows, ids, (const Tile*) ((const uint8_t*) plan_dev + p.tiles_at), steps, (uint8_t*) tiles,
                                                                           scales(tiles, p.tiles, cols));
    ck(cudaGetLastError(), "gather");
}

void Context::gate(const float* gu, const Plan& p, const void* plan_dev, int64_t n_ff, float limit, void* tiles, void* stream) {
    if (p.tiles <= 0) return;
    const int steps = (int) (n_ff / 256);
    gate_kernel<<<dim3(p.tiles, steps), 256, 0, (cudaStream_t) stream>>>(gu, n_ff, limit, (const Tile*) ((const uint8_t*) plan_dev + p.tiles_at), steps, (uint8_t*) tiles, scales(tiles, p.tiles, n_ff));
    ck(cudaGetLastError(), "gate");
}

void Context::product(int type, const void* const* w, const Plan& p, const void* plan_dev, int64_t w_rows, int64_t w_cols, const void* tiles, float* dst, int64_t ld, void* stream) {
    if (p.chunks <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    Device& d = *dev_;
    if (d.used == kCounters) {   // the stream's order: the launches before have counted
        ck(cudaMemsetAsync(d.next, 0, kCounters * sizeof(int), s), "counters");
        d.used = 0;
    }
    Launch a{(const uint8_t* const*) w, (const Chunk*) plan_dev, 0, (int) (w_rows / kRows), (const uint8_t*) tiles, scales(tiles, p.tiles, w_cols), dst, ld, d.next + d.used++};
    a.units = p.chunks * a.a_chunk;
    const int blocks = std::min(a.units, d.sms);
    pick(type, w_cols, [&](auto kernel) { kernel<<<blocks, kThreads, sizeof(Shared), s>>>(a, d.table); });
    ck(cudaGetLastError(), "product");
}

}  // namespace basalt::prefill::iq1s
