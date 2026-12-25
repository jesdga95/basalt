// src/prefill/moe_iq1.cu - see include/basalt/prefill/moe_iq1.hpp.
//
// A block takes 256 weight rows of an expert and up to eight of its activation tiles and walks over 256 values a step.
// The next step's weights and activations are on their way into one buffer of shared memory while the warps compute on
// the other one, and the weights a few steps on are asked for into L2. A warp decodes its 32 rows straight into the
// tensor cores' fragments, once for all its tiles.
//
// A step is eight slices of 32 values, each with its own activation scale e. A weight of a slice is d m (g - 1 + t / 8):
// d the block's fp16 scale, m = 1, 3 .. 15 the small scale, t = +-1 the grid shift, g = 0, 1, 2 from the grid.
// m (8 g - 8 + t) is odd, and h = (m (8 g - 8 + t) - 1) / 2 + 68 = 4 m g + k(m, t) lies in 0 .. 135: an unsigned byte that
// holds the small scale too. With a row's codes y a step's product is d / 8 times the sum over its slices of
// e (2 sum(h y) - 135 sum(y)). The integer sums are exact, and the second part depends on the activation row alone:
// `gather` leaves it beside the tile, one number a row and step, so that a slice costs a value one conversion and one fma.
#include "basalt/prefill/moe_iq1.hpp"

#include "basalt/log.hpp"

#include "mmq/mmq.cuh"

#include <algorithm>
#include <cstdlib>

namespace basalt::prefill::iq1 {
namespace {

constexpr int kThreads = 256;     // eight warps a block
constexpr int kRows = 256;        // the weight rows of a block: 32 a warp, two fragments of 16
constexpr int kWarpRows = kRows * 32 / kThreads;
constexpr int kStep = 256;        // values a step: a block of the formats
constexpr int kTileRows = 8;      // activation rows a tile
constexpr int kSpanTiles = 8;     // the most tiles a block multiplies at once
constexpr int kAhead = 3;         // steps between the request for a row's bytes and their use
constexpr int kRaw = 80;          // shared memory a weight row: a block lies in four aligned pieces of 16 bytes, and rows
                                  // 80 bytes apart lie in different banks

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill iq1: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// a step of eight activation rows
struct alignas(16) Tile {
    int8_t y[8][kTileRows][32];   // [slice][row]
    float e[8][kTileRows];        // a quarter of the slice's scale
    float rest[kTileRows];        // -135 / 8 times the sum of e sum(y) over the row's slices
};
// what a step reads
struct Stage {
    uint8_t w[kRows][kRaw];
    Tile act[kSpanTiles];
};
struct Shared {
    Stage stage[2];
    uint32_t grid[2048];               // by index: g of its eight weights, the first four in bits 0 and 1 of the bytes
    uint2 scale[16];                   // by a slice's four bits (t's sign, (m - 1) / 2): m, and k(m, t) in every byte
    int32_t bounds[kMaxExperts + 1];
    int32_t spans[kMaxExperts];        // [e] the spans of the experts up to e
    int32_t next;                      // the block's next unit
};
static_assert(kSpanTiles * kTileRows == 64 && sizeof(Tile) == 2336 && sizeof(Shared) <= 99 * 1024);

// How a format's block keeps the eight weights c of slice s: their index into the grid, and their bits for Shared::scale.
template <int TYPE>
struct Format;
template <>
struct Format<GGML_TYPE_IQ1_S> {
    using Block = block_iq1_s;
    __device__ __forceinline__ void read(const Block& b, int s, int c, uint32_t& index, uint32_t& bits) {
        const uint32_t qh = b.qh[s];
        index = b.qs[4 * s + c] | ((qh >> (3 * c)) & 7) << 8;
        bits = qh >> 12;
    }
    __device__ __forceinline__ float d(const Block& b) const { return __half2float(b.d); }
};
template <>
struct Format<GGML_TYPE_IQ1_M> {   // a small scale per 16 weights, a grid shift per eight, d in four words' top nibbles
    using Block = block_iq1_m;
    uint32_t sc = 0, d16 = 0;
    __device__ __forceinline__ void read(const Block& b, int s, int c, uint32_t& index, uint32_t& bits) {
        if (s % 2 == 0) {
            sc = reinterpret_cast<const uint16_t*>(b.scales)[s / 2];
            d16 |= (sc >> 12) << (2 * s);
        }
        const uint32_t qh = (uint32_t) b.qh[2 * s + (c >> 1)] >> (4 * (c & 1));
        index = b.qs[4 * s + c] | (qh & 7) << 8;
        bits = ((sc >> (6 * (s % 2) + 3 * (c >> 1))) & 7) | (qh & 8);
    }
    __device__ __forceinline__ float d(const Block&) const { return __half2float(__ushort_as_half((uint16_t) d16)); }
};

// d = A (16 x 32 u8) B (32 x 8 s8)
__device__ __forceinline__ void mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void ask_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }

struct Args {
    const uint8_t* const* w;
    const int32_t* bounds;
    const Tile* tiles;   // [tile][step]
    float* dst;
    int64_t ld;
    int32_t* next;
    int n, row_units;    // experts, units a span: the weight rows / kRows
    int steps, row_bytes;
};
// 256 weight rows of an expert times a span of its tiles, the work a block takes at once
struct Unit {
    const uint8_t* w;
    const Tile* act;
    float* dst;
    int nt, rows;   // tiles, activation rows
};

// The block's tables, and the launch's units: every expert's rows in spans of at most kSpanTiles tiles, span by span.
__device__ __forceinline__ int setup(const Args& a, Shared& sh, const int tid) {
    for (int i = tid; i < 2048; i += kThreads) {
        const uint32_t g = iq1s_grid_gpu[i];   // a nibble a weight, the other four in the high ones
        sh.grid[i] = (g & 0x03030303u) | ((g >> 4) & 0x03030303u) << 2;
    }
    if (tid < 16) {
        const uint32_t q = tid & 7;
        sh.scale[tid] = make_uint2(2 * q + 1, 0x01010101u * (tid & 8 ? 63 - 9 * q : 64 - 7 * q));
    }
    if (tid < 32) {
        const int lo = a.bounds[min(tid, a.n)], hi = a.bounds[min(tid + 1, a.n)];
        int spans = (hi - lo + kSpanTiles * kTileRows - 1) / (kSpanTiles * kTileRows);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int before = __shfl_up_sync(0xffffffffu, spans, o);
            if (tid >= o) spans += before;
        }
        sh.bounds[tid] = lo;
        if (tid == 31) sh.bounds[32] = hi;
        sh.spans[tid] = spans;
    }
    __syncthreads();
    return sh.spans[kMaxExperts - 1] * a.row_units;
}

__device__ __forceinline__ Unit unit(const Args& a, const Shared& sh, const int u, const int lane) {
    const int span = u / a.row_units, part = u - span * a.row_units;
    const int e = __popc(__ballot_sync(0xffffffffu, sh.spans[lane] <= span));   // the experts whose spans all come before
    const int first = sh.bounds[e], rows = sh.bounds[e + 1] - first, k = span - (e > 0 ? sh.spans[e - 1] : 0);
    const int nt = (rows + kTileRows - 1) / kTileRows, of = (nt + kSpanTiles - 1) / kSpanTiles;
    const int t0 = nt * k / of, t1 = nt * (k + 1) / of;   // an expert's spans are of about the same size
    return {a.w[e] + (size_t) part * kRows * a.row_bytes, a.tiles + (size_t) (e + first / kTileRows + t0) * a.steps,
            a.dst + (first + t0 * kTileRows) * a.ld + part * kRows, t1 - t0,
            min(rows - t0 * kTileRows, (t1 - t0) * kTileRows)};
}

// Step k of `u` on its way into `to`: four threads a weight row, whose bytes begin anywhere in the first of their pieces.
template <int TYPE>
__device__ __forceinline__ void load(const Args& a, const Unit& u, const int k, Stage& to, const int tid) {
    constexpr int bytes = sizeof(typename Format<TYPE>::Block), own = kThreads / 4;
    static_assert(own * bytes % 16 == 0 && kRows % own == 0);   // rows `own` apart begin alike
    const uint8_t* at = u.w + (size_t) (tid >> 2) * a.row_bytes + k * bytes;
    const int piece = 16 * (tid & 3);
    const uint8_t* from = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(at) & ~(uintptr_t) 15) + piece;
#pragma unroll
    for (int i = 0; i < kRows; i += own) cp_async16(to.w[i + (tid >> 2)] + piece, from + (size_t) i * a.row_bytes);
    constexpr int pieces = sizeof(Tile) / 16;
    for (int i = tid; i < u.nt * pieces; i += kThreads) {
        const int t = i / pieces, p = i - t * pieces;
        cp_async16(reinterpret_cast<uint4*>(to.act + t) + p, reinterpret_cast<const uint4*>(u.act + t * a.steps + k) + p);
    }
    cp_commit();
}

// One step of a warp's rows, whose blocks begin at `w` (row r of eight, then eight rows on), times NT tiles.
template <int TYPE, int NT>
__device__ __forceinline__ void multiply(const uint8_t* w, const Tile* __restrict__ act, const uint32_t* __restrict__ grid,
                                         const uint2* __restrict__ scale, float (&acc)[NT][kWarpRows / 4], const int lane) {
    using Block = typename Format<TYPE>::Block;
    constexpr int nr = kWarpRows / 8;   // this lane's weight rows: every eighth
    const int c = lane & 3;             // its weights of a slice: 8 c .. 8 c + 7; its sums' activation rows: 2 c, 2 c + 1
    Format<TYPE> format[nr];
    float t[NT][2 * nr];
#pragma unroll
    for (int g = 0; g < NT; ++g)
#pragma unroll
        for (int l = 0; l < 2 * nr; ++l) t[g][l] = act[g].rest[2 * c + l % 2];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        uint32_t a0[nr], a1[nr];
#pragma unroll
        for (int k = 0; k < nr; ++k) {
            uint32_t index, bits;
            format[k].read(*reinterpret_cast<const Block*>(w + k * 8 * kRaw), s, c, index, bits);
            const uint32_t g = grid[index];
            const uint2 m = scale[bits];
            a0[k] = (g & 0x03030303u) * (4 * m.x) + m.y;
            a1[k] = (g & 0x0C0C0C0Cu) * m.x + m.y;
        }
#pragma unroll
        for (int g = 0; g < NT; ++g) {
            const uint2 y = reinterpret_cast<const uint2*>(act[g].y[s])[lane];
            const float2 e = reinterpret_cast<const float2*>(act[g].e[s])[c];
#pragma unroll
            for (int k = 0; k < nr; k += 2) {
                int v[4];
                mma(v, a0[k], a0[k + 1], a1[k], a1[k + 1], y.x, y.y);
#pragma unroll
                for (int l = 0; l < 4; ++l) t[g][2 * k + l] = __fmaf_rn(l % 2 ? e.y : e.x, (float) v[l], t[g][2 * k + l]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < nr; ++k) {
        const float d = format[k].d(*reinterpret_cast<const Block*>(w + k * 8 * kRaw));
#pragma unroll
        for (int g = 0; g < NT; ++g)
#pragma unroll
            for (int l = 0; l < 2; ++l) acc[g][2 * k + l] = __fmaf_rn(d, t[g][2 * k + l], acc[g][2 * k + l]);
    }
}

// One unit of NT tiles, whose first step is on its way into stage[turn]. `u` becomes the block's next unit; false: none.
template <int TYPE, int NT>
__device__ __forceinline__ bool run_unit(const Args& a, Unit& u, Shared& sh, int& turn, const int units, const int blocks,
                                         const int tid) {
    constexpr int bytes = sizeof(typename Format<TYPE>::Block);
    const int lane = tid & 31, r = lane >> 2, c = lane & 3, first = (tid >> 5) * kWarpRows;
    float acc[NT][kWarpRows / 4];
#pragma unroll
    for (int g = 0; g < NT; ++g)
#pragma unroll
        for (int l = 0; l < kWarpRows / 4; ++l) acc[g][l] = 0.0f;
    // a block's first unit is its own number, the others are given out; the answer is read after the first step
    const int got = tid == 0 ? atomicAdd(a.next, 1) : 0;
    Unit next = u;
    bool more = false;
#pragma unroll 1
    for (int k = 0; k < a.steps; ++k) {
        cp_wait();
        __syncthreads();   // the step's bytes are there, and nobody reads the other stage any more
        if (k == 1) {
            more = sh.next < units;
            if (more) next = unit(a, sh, sh.next, lane);
        }
        if (k + 1 < a.steps) load<TYPE>(a, u, k + 1, sh.stage[turn ^ 1], tid);
        else if (more) load<TYPE>(a, next, 0, sh.stage[turn ^ 1], tid);
        const int f = k + kAhead;   // one request a row and step: a line holds more than two steps of a row
        const uint8_t* at = f < a.steps ? u.w + f * bytes : more ? next.w + (f - a.steps) * bytes : nullptr;
        static_assert(kRows == kThreads);
        if (at) ask_l2(at + (size_t) tid * a.row_bytes);
        const int off = (int) (reinterpret_cast<uintptr_t>(u.w + (size_t) (first + r) * a.row_bytes + k * bytes) & 15);
        multiply<TYPE, NT>(sh.stage[turn].w[first + r] + off, sh.stage[turn].act, sh.grid, sh.scale, acc, lane);
        turn ^= 1;
        if (k == 0 && tid == 0) {
            sh.next = got + blocks;
            if (got == units - 1) *a.next = 0;   // every unit asks once: this was the last
        }
    }
#pragma unroll
    for (int g = 0; g < NT; ++g)
#pragma unroll
        for (int l = 0; l < kWarpRows / 4; ++l) {
            const int row = kTileRows * g + 2 * c + l % 2;
            if (row < u.rows) u.dst[row * a.ld + first + r + 8 * (l / 2)] = acc[g][l];
        }
    u = next;
    return more;
}

template <int TYPE>
__device__ __forceinline__ void product_stage(const Args& a, Shared& sh, const int block, const int blocks, const int tid) {
    const int units = setup(a, sh, tid);
    if (block >= units) return;
    Unit u = unit(a, sh, block, tid & 31);
    int turn = 0;
    load<TYPE>(a, u, 0, sh.stage[0], tid);
    for (bool more = true; more;) {
        switch (u.nt) {
            case 1: more = run_unit<TYPE, 1>(a, u, sh, turn, units, blocks, tid); break;
            case 2: more = run_unit<TYPE, 2>(a, u, sh, turn, units, blocks, tid); break;
            case 3: more = run_unit<TYPE, 3>(a, u, sh, turn, units, blocks, tid); break;
            case 4: more = run_unit<TYPE, 4>(a, u, sh, turn, units, blocks, tid); break;
            case 5: more = run_unit<TYPE, 5>(a, u, sh, turn, units, blocks, tid); break;
            case 6: more = run_unit<TYPE, 6>(a, u, sh, turn, units, blocks, tid); break;
            case 7: more = run_unit<TYPE, 7>(a, u, sh, turn, units, blocks, tid); break;
            default: more = run_unit<TYPE, 8>(a, u, sh, turn, units, blocks, tid); break;
        }
    }
}

template <int TYPE>
__global__ void __launch_bounds__(kThreads, 1) product_kernel(const Args a) {
    extern __shared__ uint4 smem[];
    product_stage<TYPE>(a, *reinterpret_cast<Shared*>(smem), blockIdx.x, gridDim.x, threadIdx.x);
}

// Step k of the launch's tile t: a warp a row, a lane eight values. Expert e's rows begin at tile
// e + bounds[e] / kTileRows, so that no table is needed; the tiles that this leaves over, one an expert at most, stay
// unwritten.
__device__ __forceinline__ void gather_stage(const block_q8_1_mmq* __restrict__ xq, const int64_t src_rows,
                                             const int32_t* __restrict__ ids, const int32_t* __restrict__ bounds,
                                             const int n, Tile* __restrict__ tiles, const int steps, const int t,
                                             const int k, const int r, const int lane) {
    const int end = lane < n ? bounds[lane + 1] : 0;
    const int e = __popc(__ballot_sync(0xffffffffu, lane < n && t > lane + end / kTileRows));
    if (e == n) return;
    const int first = bounds[e], stop = bounds[e + 1], row = first + (t - e - first / kTileRows) * kTileRows;
    if (row >= stop) return;
    uint2 y = make_uint2(0, 0);   // past the expert's last row
    float d = 0.0f;
    if (row + r < stop) {
        const block_q8_1_mmq& b = xq[(2 * k + (lane >> 4)) * src_rows + ids[row + r]];
        y = reinterpret_cast<const uint2*>(b.qs)[lane & 15];
        d = b.d4[(lane >> 2) & 3];
    }
    int sum = __dp4a((int) y.y, 0x01010101, __dp4a((int) y.x, 0x01010101, 0));
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    float all = d * (float) sum;   // a slice's in each of its four lanes
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
    Tile& out = tiles[(size_t) t * steps + k];
    reinterpret_cast<uint2*>(out.y[lane >> 2][r])[lane & 3] = y;
    if ((lane & 3) == 0) out.e[lane >> 2][r] = 0.25f * d;
    if (lane == 0) out.rest[r] = -16.875f * all;
}

__global__ void __launch_bounds__(256) gather_kernel(const block_q8_1_mmq* __restrict__ xq, const int64_t src_rows,
                                                     const int32_t* __restrict__ ids, const int32_t* __restrict__ bounds,
                                                     const int n, Tile* __restrict__ tiles, const int steps) {
    gather_stage(xq, src_rows, ids, bounds, n, tiles, steps, blockIdx.x, blockIdx.y, threadIdx.x >> 5, threadIdx.x & 31);
}

int64_t most_tiles(int64_t rows, int n) { return rows / kTileRows + n; }

}  // namespace

bool fits(int type, int64_t w_rows, int64_t w_cols) {
    // a unit's second step learns the next unit, whose bytes are asked for kAhead steps before this unit's end
    return (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) && w_rows > 0 && w_rows % kRows == 0 &&
           w_cols % kStep == 0 && w_cols / kStep > kAhead;
}

size_t tile_bytes(int64_t rows, int n, int64_t cols) {
    return (size_t) (most_tiles(rows, n) * (cols / kStep)) * sizeof(Tile);
}

Context::Context() {
    int dev = 0;
    ck(cudaGetDevice(&dev), "device");
    ck(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, dev), "SM count");
    ck(cudaMalloc(&next_, sizeof(*next_)), "unit counter");
    ck(cudaMemset(next_, 0, sizeof(*next_)), "unit counter");
    // a kernel's first launch would wait for the copies queued on the card
    for (auto kernel : {product_kernel<GGML_TYPE_IQ1_S>, product_kernel<GGML_TYPE_IQ1_M>}) {
        ggml_cuda_func_load((const void*) kernel);
        ck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Shared)), "shared memory");
    }
    ggml_cuda_func_load((const void*) gather_kernel);
}

Context::~Context() { cudaFree(next_); }

void Context::gather(const void* xq, int64_t src_rows, const int32_t* ids, const int32_t* bounds, int n, int64_t rows,
                     int64_t cols, void* tiles, void* stream) {
    if (rows <= 0) return;
    const int steps = (int) (cols / kStep);
    gather_kernel<<<dim3((unsigned) most_tiles(rows, n), (unsigned) steps), 256, 0, (cudaStream_t) stream>>>(
        (const block_q8_1_mmq*) xq, src_rows, ids, bounds, n, (Tile*) tiles, steps);
    ck(cudaGetLastError(), "gather");
}

void Context::run(const mmq::Product& p, void* stream) {
    if (p.n <= 0 || p.max_rows <= 0) return;
    if (!fits(p.type, p.w_rows, p.w_cols) || p.n > kMaxExperts || !p.w_ptrs) {
        basalt::log::error("basalt", "prefill iq1: no product for type %d, %lld x %lld, %d experts", p.type,
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    Args a;
    a.w = (const uint8_t* const*) p.w_ptrs;
    a.bounds = p.bounds;
    a.tiles = (const Tile*) p.xq;
    a.dst = p.dst;
    a.ld = p.ld_dst;
    a.next = next_;
    a.n = p.n;
    a.row_units = (int) (p.w_rows / kRows);
    a.steps = (int) (p.w_cols / kStep);
    a.row_bytes = (int) mmq::matrix_bytes(p.type, 1, p.w_cols);
    // a block an SM, which takes units until there are none; a launch of few has fewer
    const int64_t units = (p.total_rows / (kSpanTiles * kTileRows) + p.n) * a.row_units;
    const unsigned blocks = (unsigned) std::min<int64_t>(units, sms_);
    const auto kernel = p.type == GGML_TYPE_IQ1_S ? product_kernel<GGML_TYPE_IQ1_S> : product_kernel<GGML_TYPE_IQ1_M>;
    kernel<<<blocks, kThreads, sizeof(Shared), (cudaStream_t) stream>>>(a);
    ck(cudaGetLastError(), "product");
}

}  // namespace basalt::prefill::iq1
