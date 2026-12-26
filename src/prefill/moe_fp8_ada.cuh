// src/prefill/moe_fp8_ada.cuh - the flat NVFP4 batch of moe_fp4.cu on the FP8 tensor cores (sm_89).
// A weight is its E2M1 code times its block's UE4M3 scale, over 256, as one E4M3 value: exact but for a 1.5 mantissa
// under a scale with mantissa bits and for the smallest scales' subnormals, which are rounded to nearest.  Activations are E4M3 codes under one FP32 scale a row.
// The products sum in FP16, twice the rate of an FP32 accumulator here: the two sides' largest magnitudes, 10.5 and 3,
// keep a sum of kMaxK products inside FP16's range whatever the values.
// An NVFP4 block's nibbles hold values 0, 8, 1, 9, ... of its 16, so the activation rows are stored in that order.
#pragma once

namespace ada8 {

constexpr int kM = kAdaWide, kN = 128, kK = 64;  // a block's rows at most, weight rows and the values of one step
constexpr int kThreads = 512;                    // a warp: 64 rows by 32 weight rows
constexpr int kBlk = 36;                         // an NVFP4 k-block of 64 values: 4 scales, 32 bytes of codes
constexpr int kRun = 4, kRawRow = kRun * kBlk;   // k-blocks of a weight row read at once: whole 16-byte chunks
constexpr int kAStage = kM * kK, kBStage = kN * kK, kRawStage = kN * kRawRow;
constexpr int kSmem = 2 * (kAStage + kBStage + kRawStage);
constexpr float kWeightUnit = 256.0f;            // the E4M3 weights are the NVFP4 ones over 256
constexpr float kActMax = 3.0f;                  // a row's largest magnitude
constexpr int kMaxK = 2048;
static_assert(448.0f * 6.0f / kWeightUnit * kActMax * kMaxK < 65504.0f, "a sum of products stays inside FP16");

// chunk q (16 bytes) of row r of a plane of 64-byte rows: eight consecutive rows' chunk q lie in eight different banks
__device__ __forceinline__ int swz(int r, int q) { return r * kK + ((q ^ ((r >> 1) & 3)) << 4); }

__device__ __forceinline__ void cp_async4(void* d, const void* s) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(d)), "l"(s) : "memory");
}
__device__ __forceinline__ uint32_t prmt(uint32_t lo, uint32_t hi, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t e4m3_pair(float a, float b) {
    return (uint32_t) __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
// table() for a scale code under 80, 1/56 of the largest, whose products reach E4M3's subnormals, and for NaN (0).
__device__ __noinline__ void table_small(uint32_t c, uint32_t& lo, uint32_t& hi) {
    const float v = c < 8u ? (float) c * (1.0f / 512.0f) : __uint_as_float((((c >> 3) + 120u) << 23) | ((c & 7u) << 20));
    const float s = c == 127u ? 0.0f : v * (1.0f / 256.0f);
    lo = e4m3_pair(0.0f, 0.5f * s) | (e4m3_pair(s, 1.5f * s) << 16);
    hi = e4m3_pair(2.0f * s, 3.0f * s) | (e4m3_pair(4.0f * s, 6.0f * s) << 16);
}
// The E4M3 bytes of the eight E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6 times a UE4M3 scale (its code), over 256.
__device__ __forceinline__ void table(uint32_t code, uint32_t& lo, uint32_t& hi) {
    const uint32_t c = code & 127u;
    const uint32_t d = 4u + ((0x3Eu >> (c & 7u)) & 1u);          // 1.5 (1 + m / 8), rounded to even
    lo = c * 0x01010100u + (d << 24) - 0x40404800u;
    hi = c * 0x01010101u + d * 0x01000100u - 0x30303838u;
    if (c < 80u || c == 127u) table_small(c, lo, hi);
}
// four nibbles (bits 0-15) through a block's table
__device__ __forceinline__ uint32_t lookup(uint32_t n, uint32_t lo, uint32_t hi) {
    const uint32_t mag = prmt(lo, hi, n & 0x7777u);
    const uint32_t neg = prmt(0x80808080u, 0x80808080u, n);      // 0xFF where bit 3 is set, else 0x80
    return mag | ((neg << 1) & 0x80808080u);
}
__device__ __forceinline__ void mma_f16(uint32_t (&d)[2], const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A tile: up to kM rows of one expert (plan_blocks' map).
struct Tile { int32_t expert, row0, rows, pad; };
inline int64_t max_tiles(int64_t rows, int n) { return rows / kM + n; }

struct Args {
    const uint8_t* blob[kMaxBatch];
    size_t w_off, tail_off;
    const uint8_t* a;            // E4M3 rows of w_cols bytes
    const float* gs;             // a row's scale
    const int32_t *tiles, *ids;  // tiles[0..n]: the first tile of each expert
    const Tile* map;             // the layer's tiles
    uint16_t* dst;               // BF16 rows
    int64_t ld_dst;
    int n, first, w_cols, half;  // first: the expert of blob[0]
};

// What a block knows of an item (a tile by a group of kN weight rows), read while the item before it computes.
struct Meta {
    Tile tile;
    float4 tail;
    int32_t ids[kM];
    float gs[kM];
};

// One block a processor, each working through every gridDim.x-th item without draining: an item's reads start while the
// item before it computes.
template <bool SWIGLU>
__global__ __launch_bounds__(kThreads, 1) void gemm_kernel(const Args a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ __align__(16) Meta meta[2];

    const int groups = 2 * a.half / kN;
    const int tile0 = a.tiles[0], items = (a.tiles[a.n] - tile0) * groups, stride = gridDim.x;
    int item = blockIdx.x;
    if (item >= items) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, warp_m = warp >> 2, warp_n = warp & 3;
    const int nkt = a.w_cols / kK;
    const size_t row_bytes = (size_t) nkt * kBlk;
    constexpr int kRawChunks = kRawStage / 16, kShare = kRawChunks / kRun, kRowChunks = kRawRow / 16;

    uint8_t* const As = smem;
    uint8_t* const Bs = smem + 2 * kAStage;
    uint8_t* const Rs = Bs + 2 * kBStage;

    // an item's metadata in three reads, each needing the one before: its tile, the rows' tokens, their scales
    auto fetch_tile = [&](int it, int m) {
        if (tid == 0) cp_async16(&meta[m].tile, a.map + tile0 + it / groups);
    };
    auto fetch_ids = [&](int m) {
        const Tile& t = meta[m].tile;
        if (SWIGLU && tid < kM) cp_async4(&meta[m].ids[tid], a.ids + t.row0 + (tid < t.rows ? tid : 0));
        if (SWIGLU && tid == kM) cp_async16(&meta[m].tail, a.blob[t.expert - a.first] + a.tail_off);
    };
    auto fetch_gs = [&](int m) {
        const Tile& t = meta[m].tile;
        if (tid < kM) cp_async4(&meta[m].gs[tid], a.gs + (SWIGLU ? meta[m].ids[tid] : t.row0 + (tid < t.rows ? tid : 0)));
    };
    // where a thread reads an item's activations (two 16-byte chunks a step) and weights
    struct Src { const uint8_t *a[2], *w; bool on[2]; };
    auto source = [&](int it, int m) {
        const Tile& t = meta[m].tile;
        Src s;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * kThreads, r = c >> 2, q = c & 3;
            const int row = SWIGLU ? meta[m].ids[r] : t.row0 + (r < t.rows ? r : 0);
            s.a[i] = a.a + (size_t) row * (size_t) a.w_cols + 16 * q;
            s.on[i] = r < ((t.rows + 63) & ~63);
        }
        s.w = a.blob[t.expert - a.first] + a.w_off + (size_t) (it % groups) * (SWIGLU ? kN / 2 : kN) * row_bytes;
        return s;
    };
    auto load_a = [&](const Src& s, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * kThreads;
            if (s.on[i]) cp_async16(As + (kt & 1) * kAStage + swz(c >> 2, c & 3), s.a[i] + kt * kK);
        }
    };
    // a share of a run of k-blocks: whole weight rows' runs, kRowChunks chunks each
    auto load_w = [&](const Src& s, int run, int share) {
        if (tid >= kShare) return;
        const int c = share * kShare + tid, r = c / kRowChunks, q = c - r * kRowChunks;
        const int row = SWIGLU && r >= kN / 2 ? a.half + r - kN / 2 : r;
        cp_async16(Rs + (run & 1) * kRawStage + c * 16, s.w + (size_t) row * row_bytes + run * kRawRow + 16 * q);
    };
    // a thread: the 16 values of one block scale of one weight row
    const int u_row = tid >> 2, u_sb = tid & 3;
    auto unpack = [&](int kt) {
        const uint8_t* p = Rs + ((kt / kRun) & 1) * kRawStage + u_row * kRawRow + (kt % kRun) * kBlk;
        const uint32_t sc = *reinterpret_cast<const uint32_t*>(p) >> (8 * u_sb);
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p + 4 + 8 * u_sb);
        const uint32_t w0 = q[0], w1 = q[1];
        uint32_t tl, th;
        table(sc, tl, th);
        *reinterpret_cast<uint4*>(Bs + (kt & 1) * kBStage + swz(u_row, u_sb)) =
            make_uint4(lookup(w0, tl, th), lookup(w0 >> 16, tl, th), lookup(w1, tl, th), lookup(w1 >> 16, tl, th));
    };
    auto settle = [&]() { cp_commit(); cp_wait<0>(); __syncthreads(); };

    int m = 0;
    fetch_tile(item, m);
    settle();
    fetch_ids(m);
    settle();
    fetch_gs(m);
    Src cur = source(item, m), next = cur;
#pragma unroll
    for (int i = 0; i < kRun; ++i) load_w(cur, 0, i);
    load_a(cur, 0);
    load_w(cur, 1, 0);
    settle();
    unpack(0);

    uint32_t acc[4][4][2] = {};
    int rows = meta[m].tile.rows;
#pragma unroll 1
    for (int kt = 0;;) {
        cp_wait<0>();
        __syncthreads();
        const bool more = item + stride < items;
        if (more) {
            if (kt == 0) fetch_tile(item + stride, m ^ 1);
            if (kt == 1) fetch_ids(m ^ 1);
            if (kt == 2) fetch_gs(m ^ 1);
            if (kt == 2) next = source(item + stride, m ^ 1);
        }
        // the reads of the step after this one, an item's end running into the next item's start
        const int u = kt + 1, run = u / kRun + 1, share = u % kRun;
        if (u < nkt) load_a(cur, u); else if (more) load_a(next, 0);
        if (run * kRun < nkt) load_w(cur, run, share);
        else if (more) load_w(next, u < nkt ? 0 : 1, share);
        cp_commit();
        const bool live = warp_m * 64 < rows, early = (warp_m & 1) == 0 || !live, ahead = u < nkt || more;
        if (early && ahead) unpack(u);
        if (live) {
            const uint8_t* as = As + (kt & 1) * kAStage;
            const uint8_t* bs = Bs + (kt & 1) * kBStage;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                unsigned af[4][4], bf[2][4];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    const int r = warp_m * 64 + mt * 16 + (lane & 15);
                    ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3], smem_addr(as + swz(r, 2 * kk + (lane >> 4))));
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = ada_b_tile_row<SWIGLU>(warp_n, 2 * h) + (lane & 7) + ((lane >> 4) << 3);
                    ldmatrix_x4(bf[h][0], bf[h][1], bf[h][2], bf[h][3], smem_addr(bs + swz(r, 2 * kk + ((lane >> 3) & 1))));
                }
#pragma unroll
                for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                    for (int r = 0; r < 4; ++r)
                        mma_f16(acc[mt][r], af[mt], bf[r >> 1][2 * (r & 1)], bf[r >> 1][2 * (r & 1) + 1]);
            }
        }
        if (!early && ahead) unpack(u);
        if (++kt < nkt) continue;

        if (live) {
            const int group = lane >> 2, tig = lane & 3, rb = item % groups, brow0 = meta[m].tile.row0;
            const float4 tail = meta[m].tail;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lr = warp_m * 64 + mt * 16 + h * 8 + group;
                    float2 v[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        v[r] = __half22float2(*reinterpret_cast<const __half2*>(&acc[mt][r][h]));
                        acc[mt][r][h] = 0u;
                    }
                    if (lr >= rows) continue;
                    const float g = meta[m].gs[lr] * kWeightUnit;
                    uint16_t* out = a.dst + (int64_t) (brow0 + lr) * a.ld_dst;
                    if constexpr (SWIGLU) {
#pragma unroll
                        for (int r = 0; r < 2; ++r)
                            *reinterpret_cast<__nv_bfloat162*>(out + rb * 64 + warp_n * 16 + r * 8 + 2 * tig) = __floats2bfloat162_rn(
                                ada_swiglu_plain(v[r].x * g, v[r + 2].x * g, tail), ada_swiglu_plain(v[r].y * g, v[r + 2].y * g, tail));
                    } else {
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            *reinterpret_cast<__nv_bfloat162*>(out + rb * kN + warp_n * 32 + r * 8 + 2 * tig) =
                                __floats2bfloat162_rn(v[r].x * g, v[r].y * g);
                    }
                }
        }
        if (!more) return;
        kt = 0;
        item += stride;
        m ^= 1;
        cur = next;
        rows = meta[m].tile.rows;
    }
}

enum class In { F32, F16, BF16 };
template <In IN> __device__ __forceinline__ void read16(const void* x, int64_t at, float (&v)[16]) {
    if constexpr (IN == In::F32) {
        const float4* p = reinterpret_cast<const float4*>(static_cast<const float*>(x) + at);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = p[i];
            v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
        }
    } else {
        const uint4* p = reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(x) + at);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 u = p[i];
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                if constexpr (IN == In::F16) {
                    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w[e]));
                    v[8 * i + 2 * e] = f.x; v[8 * i + 2 * e + 1] = f.y;
                } else {
                    v[8 * i + 2 * e] = __uint_as_float(w[e] << 16);
                    v[8 * i + 2 * e + 1] = __uint_as_float(w[e] & 0xffff0000u);
                }
            }
        }
    }
}
// Rows of 16 * WARPS * 32 values to E4M3 rows in the nibbles' order: a row a block's WARPS warps.  Rows bounds[0] to
// bounds[n] (bounds null: 0 to `rows`), each at its own index.
template <In IN, int WARPS, int ROWS>
__global__ __launch_bounds__(32 * WARPS * ROWS) void quantize_kernel(const void* __restrict__ x, const int32_t* __restrict__ bounds,
                                                                     int n, int64_t rows, uint8_t* __restrict__ out,
                                                                     float* __restrict__ gs) {
    constexpr int COLS = 512 * WARPS;
    __shared__ float sm[ROWS][WARPS];
    const int lane = threadIdx.x & 31, w = (threadIdx.x >> 5) % WARPS, slot = (threadIdx.x >> 5) / WARPS;
    const int64_t r = (bounds ? bounds[0] : 0) + (int64_t) blockIdx.x * ROWS + slot;
    const bool on = r < (bounds ? (int64_t) bounds[n] : rows);
    float v[16];
    float m = 0.0f;
    const int64_t at = r * COLS + (w * 32 + lane) * 16;
    if (on) {
        read16<IN>(x, at, v);
#pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    if constexpr (WARPS > 1) {
        if (lane == 0) sm[slot][w] = m;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < WARPS; ++i) m = fmaxf(m, sm[slot][i]);
    }
    if (!on) return;
    if (w == 0 && lane == 0) gs[r] = m * (1.0f / kActMax);
    const float inv = m > 1e-30f ? kActMax / m : 0.0f;
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_fp8x2_storage_t a = __nv_cvt_float2_to_fp8x2(make_float2(v[2 * i] * inv, v[2 * i + 8] * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t b = __nv_cvt_float2_to_fp8x2(make_float2(v[2 * i + 1] * inv, v[2 * i + 9] * inv), __NV_SATFINITE, __NV_E4M3);
        o[i] = (uint32_t) a | ((uint32_t) b << 16);
    }
    *reinterpret_cast<uint4*>(out + at) = make_uint4(o[0], o[1], o[2], o[3]);
}

// `items` bounds the items of the launch (max_tiles times the weight-row groups)
template <bool SWIGLU> void launch(const Args& a, int64_t items, cudaStream_t s) {
    static std::atomic<bool> raised[64];
    static std::atomic<int> processors[64];
    int dev = 0, n = 0;
    ck(cudaGetDevice(&dev), "device");
    if (dev < 64 && raised[dev].load(std::memory_order_acquire)) {
        n = processors[dev].load();
    } else {
        ck(cudaFuncSetAttribute(gemm_kernel<SWIGLU>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem), "smem");
        ck(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev), "device");
        if (dev < 64) {
            processors[dev].store(n);
            raised[dev].store(true, std::memory_order_release);
        }
    }
    gemm_kernel<SWIGLU><<<(unsigned) std::min<int64_t>(items, n), kThreads, kSmem, s>>>(a);
    ck(cudaGetLastError(), "ada fp8 gemm");
}

template <In IN> void quantize_rows(const void* x, const int32_t* bounds, int n, int64_t rows, int cols, uint8_t* out,
                                    float* gs, cudaStream_t s) {
    switch (cols) {
        case 512: quantize_kernel<IN, 1, 8><<<(unsigned) ((rows + 7) / 8), 256, 0, s>>>(x, bounds, n, rows, out, gs); break;
        case 1024: quantize_kernel<IN, 2, 4><<<(unsigned) ((rows + 3) / 4), 256, 0, s>>>(x, bounds, n, rows, out, gs); break;
        case 2048: quantize_kernel<IN, 4, 2><<<(unsigned) ((rows + 1) / 2), 256, 0, s>>>(x, bounds, n, rows, out, gs); break;
        default: basalt::log::error("basalt", "prefill fp4: no E4M3 rows of %d values", cols); std::exit(1);
    }
    ck(cudaGetLastError(), "ada fp8 rows");
}
inline bool width_ok(int cols) { return cols == 512 || cols == 1024 || cols == 2048; }

}  // namespace ada8
