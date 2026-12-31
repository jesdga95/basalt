// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on the fp16 tensor cores, flash style, the
// warps specialized: a producer stages each tile of keys and values with tensor copies (cp.async.bulk.tensor, a tile's
// rows in a few copies) into a ring of stages, an mbarrier a stage full and one a stage free, and 7 consumer warps compute
// without a block barrier a tile. With 32 fp16 keys, 12 warps normally compute, three a scheduler, and
// the first lane issues the copies between its own tiles. Short prefetched reads have too few positions to fill those
// warps, so a producer feeds up to two groups of three warps. A block takes the query heads of one key/value head over a run of
// positions: its rows are (head, position) pairs, head-major, 16 a warp. Blocks are grouped by key/value head so concurrent
// blocks share the same cache stream in L2. Long global quantized prompts dequantize the layer's cache once into a stream-ordered contiguous
// fp16 buffer and run the direct fp16 tile path over the same tile width, giving the same bits as inline conversion.
// The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values through
// ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT). The softmax is online, in fp32,
// base 2 (the hardware's ex2). A global layer, whose cost grows with the text, sums on the fp16 accumulators, twice as fast
// on these cards as the fp32 ones: a score 32 channels at a time and a tile's values, each partial added in fp32; a window
// layer sums in fp32 throughout. A row's output is multiplied by sigmoid of its gate as it is stored.
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/throw.hpp"
#include "kv_fp4.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>

namespace basalt::models::museglimmer {
namespace {

namespace bk = basalt::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ unsigned su32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void ldsm4t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(su32(p)));
}
__device__ __forceinline__ void mma(float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_h(unsigned (&c)[2], const unsigned (&a)[4], unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float2 halves(unsigned v) { return __half22float2(*reinterpret_cast<const __half2*>(&v)); }
__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ void bar_init(uint64_t* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(su32(b)), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void bar_wait(uint64_t* b, unsigned parity) {
    asm volatile(
        "{\n .reg .pred p;\n W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W;\n}\n" ::"r"(su32(b)),
        "r"(parity)
        : "memory");
}
// a box of the map at (c0, c1, c2) into shared memory, its bytes counted on b
__device__ __forceinline__ void tma3(void* dst, const void* map, int c0, int c1, int c2, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void tma2(void* dst, const void* map, int c0, int c1, uint64_t* b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
                 " [%0], [%1, {%2, %3}], [%4];\n" ::"r"(su32(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(su32(b))
                 : "memory");
}

// A tensor map as a kernel argument (as fp4_dense.cu: the bytes at the alignment the hardware needs)
struct alignas(64) MapArg {
    unsigned long long w[16];
};
static_assert(sizeof(MapArg) == sizeof(CUtensorMap), "a map argument is the map's size");

// A tile of kKeys rows of HD halves in shared memory: two [kKeys][64] halves of the columns, each in the 128-byte swizzle
// the tensor copies write (a row's 16-byte pieces in the order of their index xor the row's index mod 8), so the
// ldmatrix reads of 8 rows find 8 different banks.
template <int kKeys> __device__ __forceinline__ int sw(int r, int c) {
    return (c >> 6) * kKeys * 64 + r * 64 + ((((c & 63) >> 3) ^ (r & 7)) << 3) + (c & 7);
}

// Decode one quantized global cache [0..cells-1] into contiguous [cells][n_kv][HD] fp16 cells, producing the exact fp16
// bits that attn_prompt_kernel's inline converter produces.
template <int KF>
__device__ __forceinline__ void stage_kv_to_fp16_body(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                                      const uint8_t* __restrict__ v_in, int64_t v_cs,
                                                      __half* __restrict__ k_out, __half* __restrict__ v_out, int cells,
                                                      int n_kv, int bx, int by, int tx) {
    const int64_t idx = (int64_t) bx * 256 + tx;
    const int g8 = (int) (idx & 15);
    const int64_t ch = idx >> 4;
    if (ch >= (int64_t) cells * n_kv) return;
    const int64_t cell = ch / n_kv;
    const int h = (int) (ch - cell * n_kv);
    const uint8_t* src = (by ? v_in : k_in) + cell * (by ? v_cs : k_cs);
    __half* dst = (by ? v_out : k_out) + ch * HD + 8 * g8;
    uint4 out;
    if constexpr (KF == (int) KvType::F16) {
        out = *reinterpret_cast<const uint4*>(src + h * HD * 2 + 16 * g8);
    } else if constexpr (KF == (int) KvType::N4) {
        constexpr int kRowB = HD / 2;
        const uint32_t codes = *reinterpret_cast<const uint32_t*>(src + h * kRowB + 4 * g8);
        const uint8_t sc = src[n_kv * kRowB + h * (HD / kKvGroup4) + (g8 >> 1)];
        out = kv4_decode8(codes, sc);
    } else if constexpr (KF == (int) KvType::F8) {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
        const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
        const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
        const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
        out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                         *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
    } else {
        const uint2 w2 = *reinterpret_cast<const uint2*>(src + h * HD + 8 * g8);
        const __half* scales = reinterpret_cast<const __half*>(src + n_kv * HD);
        const __half sc = scales[h * (HD / kKvGroup) + (8 * g8) / kKvGroup];
        const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
        const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
        unsigned q[4];
        q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
        q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
        q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
        q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
            q[k] = *reinterpret_cast<const unsigned*>(&v);
        }
        out = make_uint4(q[0], q[1], q[2], q[3]);
    }
    *reinterpret_cast<uint4*>(dst) = out;
}

template <int KF>
__global__ void __launch_bounds__(256) stage_kv_to_fp16_kernel(const uint8_t* __restrict__ k_in, int64_t k_cs,
                                                               const uint8_t* __restrict__ v_in, int64_t v_cs,
                                                               __half* __restrict__ k_out, __half* __restrict__ v_out,
                                                               int cells, int n_kv) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    stage_kv_to_fp16_body<KF>(k_in, k_cs, v_in, v_cs, k_out, v_out, cells, n_kv, (int) blockIdx.x, (int) blockIdx.y,
                              (int) threadIdx.x);
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    MapArg kmap, vmap;     // [cells][n_kv][HD] of the keys, of the values (fp16: halves, box 64 x 1 x kKeys; else bytes, 128)
    MapArg ksmap, vsmap;   // int8/nvfp4: [cells][16] bytes from the cell's scales on (box 16 x kKeys)
    // the blocks (blockIdx.x, grouped by kv head): the first `big` take 16 * kCons / G positions each from the
    // chunk's end down, the rest `small` positions each from row `split` down (shape(), so the last wave is not a few
    // full blocks on a card otherwise idle)
    int big, small, split;
    float* state;
    int key_begin, key_end;   // absolute keys in this stage, [begin, end)
};

constexpr int kConsumers = 7;   // a block's computing warps when a dedicated warp fetches and converts compressed KV
constexpr int kSelfWarps = 12;  // over fp16 tiles (direct or staged), every warp computes and lane 0 of warp 0 stages

// With few positions per block, one warp forms scores while a second advances
// the running softmax and a third accumulates the values for preceding tiles.
struct PromptTile {
    float4 scores[4][32];
    uint4 weights[2][32];
    float2 gain[32];
    float2 den[32];
};

// KF: the cache format (KvType); kKeys keys a tile, kStages fp16 tile stages, kRawStages raw ones (int8, E4M3, NVFP4)
template <int KF, int kKeys, int kStages, int kRawStages>
struct Cfg {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    // The four-stage fp16 tile leaves room for a score and weight slot per group and stage.
    static constexpr bool kPipe = kDirect && kKeys == 32 && kStages == 4;
    static constexpr bool kSelf = kDirect && !kPipe;
    static constexpr int kCons = kPipe ? 2 : kSelf ? kSelfWarps : kConsumers;
    static constexpr int kRoles = kPipe ? 3 : 1;
    static constexpr int kSlots = kPipe ? kCons * kStages : 0;
    static constexpr int kThreads = (kRoles * kCons + (kSelf ? 0 : 1)) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    // a raw stage (int8, E4M3): the keys' codes, the values' codes, then (int8) each row's 16 bytes of scales
    // (NVFP4: a row's codes are HD / 2 bytes, and like int8 each row takes 16 bytes of scales: 8 a head)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr int kRawCodes = 2 * kKeys * kRowB;
    static constexpr int kRaw = kRawCodes + (KF == (int) KvType::I8 || KF == (int) KvType::N4 ? 2 * kKeys * 16 : 0);
    static constexpr int kRawAt = kStages * kStage;
    static constexpr int kTileAt = kRawAt + (kDirect ? 0 : kRawStages * kRaw);
    static constexpr int kBarAt = kTileAt + kSlots * sizeof(PromptTile);
    static constexpr size_t smem() { return (size_t) kBarAt + (2 * kStages + kRawStages + 2 * kSlots) * 8; }   // then the barriers
};

// kHalf: a global layer (fp16 partial sums, in every path alike, so that a row has the same bits in any of them)
template <int KF, int kKeys, int kStages, int kRawStages, bool kSlabs, bool kHalf>
__global__ void __launch_bounds__(Cfg<KF, kKeys, kStages, kRawStages>::kThreads, 1)
    attn_prompt_kernel(const __grid_constant__ PromptArgs a, int rows) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static constexpr bool kPipe = C::kPipe;
    static_assert(!kSlabs || (C::kDirect && !kPipe));
    static constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;   // static: read inside lambdas (MSVC)
    extern __shared__ __align__(1024) uint8_t sm[];   // 1024: the swizzle's pattern is of the address
    uint64_t* full = reinterpret_cast<uint64_t*>(sm + C::kBarAt);   // a stage's tile in
    uint64_t* empty = full + kStages;                                 // a stage read by every consumer
    uint64_t* rfull = empty + kStages;                                // a raw stage's rows in
    uint64_t* scored = rfull + kRawStages;
    uint64_t* weighted = scored + C::kSlots;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wp = (tid >> 5) / C::kRoles;   // one group owns the same rows throughout
    // the block's positions [first, last], grouped by kv head with the longest key runs first
    const int b = blockIdx.x, n_kv = sh.n_kv;
    const bool big = b < a.big;
    int h, j;
    if (big) {
        const int big_per_h = a.big / n_kv;
        h = b / big_per_h;
        j = b - h * big_per_h;
    } else {
        const int small_per_h = (a.split + a.small - 1) / a.small;
        const int rem = b - a.big;
        h = rem / small_per_h;
        j = rem - h * small_per_h;
    }
    const int top = big ? rows : a.split, per = big ? 16 * C::kCons / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;                   // positions a block
    const int active = (P * G + 15) / 16;             // its consumers holding rows
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int begin = kSlabs ? a.key_begin : 0;
    if (kSlabs && kmax < begin) return;
    const SegKv cache = a.kv;
    const int t0 = (kSlabs ? begin : kmin) / kKeys, t1 = (kSlabs ? min(kmax, a.key_end - 1) : kmax) / kKeys;
    if (tid == 0) {
        for (int s = 0; s < kStages; ++s) {
            bar_init(full + s, C::kDirect ? 1 : 32);
            bar_init(empty + s, kPipe ? active * 32 : active);
        }
        for (int s = 0; s < kRawStages; ++s) bar_init(rfull + s, 1);
        for (int s = 0; s < C::kSlots; ++s) bar_init(scored + s, 32), bar_init(weighted + s, 32);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // a tile's first cell: a block's keys span less than a ring and a ring is whole tiles, so a tile is consecutive cells;
    // keys past the map's cells (the chunk's end) come in as zeros, keys of a tile outside [kmin, kmax] are written cells
    const int cap = (int) cache.cap, kbase = kSlabs ? begin : kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    const auto stage_tile = [&](int i) {   // tile i into stage i % kStages once its last use is released
        const int s = i % kStages, c0 = cell0(t0 + i);
        if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
        uint8_t* st = sm + s * C::kStage;
        bar_expect(full + s, C::kStage);
        tma3(st, &a.kmap, 0, h, c0, full + s);
        tma3(st + kKeys * 128, &a.kmap, 64, h, c0, full + s);
        tma3(st + kKeys * HD * 2, &a.vmap, 0, h, c0, full + s);
        tma3(st + kKeys * HD * 2 + kKeys * 128, &a.vmap, 64, h, c0, full + s);
    };
    if constexpr (C::kSelf) {
        if (tid == 0)
            for (int i = 0; i < kStages && t0 + i <= t1; ++i) stage_tile(i);
    } else if (wp == C::kCons && C::kPipe) {
        if (lane != 0) return;   // the pipeline's producer
        for (int i = 0; t0 + i <= t1; ++i) stage_tile(i);
        return;
    }
    if constexpr (!C::kDirect) if (wp == kConsumers) {   // int8, E4M3, NVFP4: tile i's raw rows into raw stage i % kRawStages
                                                       // (lane 0), converted into stage i % kStages by the warp
        const auto fetch = [&](int i) {
            if (lane != 0) return;
            const int r = i % kRawStages, c0 = cell0(t0 + i);
            uint8_t* raw = sm + C::kRawAt + r * C::kRaw;
            bar_expect(rfull + r, C::kRaw);
            tma3(raw, &a.kmap, 0, h, c0, rfull + r);
            tma3(raw + kKeys * C::kRowB, &a.vmap, 0, h, c0, rfull + r);
            if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
                tma2(raw + C::kRawCodes, &a.ksmap, 0, c0, rfull + r);
                tma2(raw + C::kRawCodes + kKeys * 16, &a.vsmap, 0, c0, rfull + r);
            }
        };
        const auto convert = [&](const uint8_t* raw, __half* kt, int x0, int step) {
            constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;   // 8-code pieces
#pragma unroll 4
            for (int x = x0; x < n; x += step) {
                const int row = x / per_row, c = x - row * per_row;   // key rows then value rows
                uint4 out;
                if constexpr (KF == (int) KvType::N4) {   // the row's 4 code bytes of piece c, its group's scale byte
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(raw + row * C::kRowB + 4 * c),
                                      raw[C::kRawCodes + row * 16 + h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(raw + row * HD + 8 * c);
                    // code c exactly as fp16 (0x6400 | (c ^ 0x80) is 1024 + c + 128), times the scale rounded once: the
                    // product of an int8 and an fp16 is exact in fp32, so this is (float) c * scale rounded to fp16
                    const __half* scales = reinterpret_cast<const __half*>(raw + C::kRawCodes + row * 16);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
                const int part = row >= kKeys, rr = row - part * kKeys;
                *reinterpret_cast<uint4*>(kt + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
            }
        };
        for (int i = 0; i < kRawStages && t0 + i <= t1; ++i) fetch(i);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, r = i % kRawStages;
            bar_wait(rfull + r, (unsigned) ((i / kRawStages) & 1));
            if (i >= kStages) bar_wait(empty + s, (unsigned) ((i / kStages - 1) & 1));
            convert(sm + C::kRawAt + r * C::kRaw, reinterpret_cast<__half*>(sm + s * C::kStage), lane, 32);
            bar_arrive(full + s);   // every lane: its rows written
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // its reads of the raw stage before the refill
            __syncwarp();
            if (t0 + i + kRawStages <= t1) fetch(i + kRawStages);
        }
        return;
    }
    if (wp >= active) return;   // no rows: off the tensor pipe
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int rr = wp * 16 + g + 8 * e;
        rok[e] = rr < P * G;
        rrow[e] = rok[e] ? first + rr % P : last;
        rhead[e] = h * G + (rok[e] ? rr / P : 0);
        const int p = (int) a.pos0 + rrow[e];
        rhi[e] = p;
        rlo[e] = W > 0 ? p - W + 1 : 0;
    }
    unsigned qf[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            qf[ks][r] = h2(v.x, v.y);
        }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    // The same block owns the same rows on every slab. Resume the four lane sums separately, before qsum.
    if (begin > 0) {
#pragma unroll
        for (int e = 0; e < 2; ++e)
            if (rok[e] && rhi[e] >= begin) {
                const size_t row = (size_t) rrow[e] * sh.n_head + rhead[e];
                const float2 ml = *reinterpret_cast<const float2*>(a.state + (row * 4 + t) * 2);
                m[e] = ml.x, l[e] = ml.y;
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    const float2 v = *reinterpret_cast<const float2*>(a.out + row * HD + dt * 8 + 2 * t);
                    o[dt][2 * e] = v.x, o[dt][2 * e + 1] = v.y;
                }
            }
    }
    const auto keys_of = [&](int s) { return reinterpret_cast<const __half*>(sm + s * C::kStage); };
    const auto qk = [&](const __half* Kt, float (&s)[NK][4]) {
        if constexpr (kHalf) {
            constexpr int kPart = 32 / 16;
#pragma unroll
            for (int part = 0; part < KS / kPart; ++part) {
                if constexpr (kKeys > 32) {
#pragma unroll
                    for (int kb = 0; kb < kKeys / 16; ++kb) {
                        unsigned d0[2] = {}, d1[2] = {};
#pragma unroll
                        for (int ks = part * kPart; ks < (part + 1) * kPart; ++ks) {
                            unsigned b0, b1, b2, b3;
                            ldsm4(b0, b1, b2, b3,
                                  Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                            mma_h(d0, qf[ks], b0, b1);
                            mma_h(d1, qf[ks], b2, b3);
                        }
                        const float2 x0 = halves(d0[0]), y0 = halves(d0[1]);
                        s[2 * kb][0] += x0.x, s[2 * kb][1] += x0.y, s[2 * kb][2] += y0.x, s[2 * kb][3] += y0.y;
                        const float2 x1 = halves(d1[0]), y1 = halves(d1[1]);
                        s[2 * kb + 1][0] += x1.x, s[2 * kb + 1][1] += x1.y, s[2 * kb + 1][2] += y1.x, s[2 * kb + 1][3] += y1.y;
                    }
                } else {
                    unsigned d[NK][2] = {};
#pragma unroll
                    for (int ks = part * kPart; ks < (part + 1) * kPart; ++ks)
#pragma unroll
                        for (int kb = 0; kb < kKeys / 16; ++kb) {
                            unsigned b0, b1, b2, b3;
                            ldsm4(b0, b1, b2, b3,
                                  Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                            mma_h(d[2 * kb], qf[ks], b0, b1);
                            mma_h(d[2 * kb + 1], qf[ks], b2, b3);
                        }
#pragma unroll
                    for (int n = 0; n < NK; ++n) {
                        const float2 x = halves(d[n][0]), y = halves(d[n][1]);
                        s[n][0] += x.x, s[n][1] += x.y, s[n][2] += y.x, s[n][3] += y.y;
                    }
                }
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks)
#pragma unroll
                for (int kb = 0; kb < kKeys / 16; ++kb) {   // the chains of every key tile in turn
                    unsigned b0, b1, b2, b3;
                    ldsm4(b0, b1, b2, b3,
                          Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                    mma(s[2 * kb], qf[ks], b0, b1);
                    mma(s[2 * kb + 1], qf[ks], b2, b3);
                }
        }
    };
    const auto values = [&](int kb, const unsigned (&pa)[4], const __half* Vt) {
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned b0, b1, b2, b3;
            ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
            mma(o[dt], pa, b0, b1);
            mma(o[dt + 1], pa, b2, b3);
        }
    };
    // kHalf: a tile's P V in fp16, added to the fp32 rows as they are rescaled
    const auto tile_values = [&](const unsigned (&pa)[kKeys / 16][4], const __half* Vt, const float (&gain)[2]) {
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned d0[2] = {}, d1[2] = {};
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma_h(d0, pa[kb], b0, b1);
                mma_h(d1, pa[kb], b2, b3);
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const float2 x = halves(d0[e]), y = halves(d1[e]);
                o[dt][2 * e] = fmaf(o[dt][2 * e], gain[e], x.x);
                o[dt][2 * e + 1] = fmaf(o[dt][2 * e + 1], gain[e], x.y);
                o[dt + 1][2 * e] = fmaf(o[dt + 1][2 * e], gain[e], y.x);
                o[dt + 1][2 * e + 1] = fmaf(o[dt + 1][2 * e + 1], gain[e], y.y);
            }
        }
    };
    const auto rescale = [&](int e, float corr) {
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][2 * e] *= corr;
            o[dt][2 * e + 1] *= corr;
        }
    };
    const auto soft_pv = [&](int tile, const float (&s)[NK][4], const __half* Vt, PromptTile* result) {
        static constexpr bool kCompact = kHalf && !kPipe && kKeys > 32;
        float gain[2] = {};
        [[maybe_unused]] unsigned pa[kKeys / 16][4];
        [[maybe_unused]] float p[2][NK][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) v[nt][c] = s[nt][2 * e + c] * kLog2e;
            // Only a tile touching a boundary of the block's positions can need a mask.
            if (tile * kKeys + kKeys - 1 > (int) a.pos0 + first || (W > 0 && tile * kKeys < kmax - W + 1)) {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int key = tile * kKeys + nt * 8 + 2 * t + c;
                        if (key < rlo[e] || key > rhi[e]) v[nt][c] = -INFINITY;
                    }
            }
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) mx = fmaxf(mx, v[nt][c]);
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx);
            const float corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
            if constexpr (kCompact) {
#pragma unroll
                for (int kb = 0; kb < kKeys / 16; ++kb) {
                    const float p00 = v[2 * kb][0] == -INFINITY ? 0.f : ex2(v[2 * kb][0] - mn);
                    const float p01 = v[2 * kb][1] == -INFINITY ? 0.f : ex2(v[2 * kb][1] - mn);
                    const float p10 = v[2 * kb + 1][0] == -INFINITY ? 0.f : ex2(v[2 * kb + 1][0] - mn);
                    const float p11 = v[2 * kb + 1][1] == -INFINITY ? 0.f : ex2(v[2 * kb + 1][1] - mn);
                    sum += p00;
                    sum += p01;
                    sum += p10;
                    sum += p11;
                    pa[kb][e] = h2(p00, p01);
                    pa[kb][2 + e] = h2(p10, p11);
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        p[e][nt][c] = v[nt][c] == -INFINITY ? 0.f : ex2(v[nt][c] - mn);
                        sum += p[e][nt][c];
                    }
            }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
            if constexpr (kPipe || kHalf) gain[e] = corr;
            else rescale(e, corr);
        }
        if constexpr (kPipe) {
            result->gain[lane] = make_float2(gain[0], gain[1]);
            if (tile == t1) result->den[lane] = make_float2(l[0], l[1]);
        }
        if constexpr (kCompact) {
            tile_values(pa, Vt, gain);
        } else if constexpr (kHalf && !kPipe) {
            unsigned pa32[kKeys / 16][4];
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                pa32[kb][0] = h2(p[0][2 * kb][0], p[0][2 * kb][1]), pa32[kb][1] = h2(p[1][2 * kb][0], p[1][2 * kb][1]);
                pa32[kb][2] = h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]);
                pa32[kb][3] = h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1]);
            }
            tile_values(pa32, Vt, gain);
        } else {
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                const unsigned pa1[4] = {h2(p[0][2 * kb][0], p[0][2 * kb][1]), h2(p[1][2 * kb][0], p[1][2 * kb][1]),
                                         h2(p[0][2 * kb + 1][0], p[0][2 * kb + 1][1]), h2(p[1][2 * kb + 1][0], p[1][2 * kb + 1][1])};
                if constexpr (kPipe) result->weights[kb][lane] = make_uint4(pa1[0], pa1[1], pa1[2], pa1[3]);
                else values(kb, pa1, Vt);
            }
        }
    };
    if constexpr (kPipe) {
        // Each intermediate has the lifetime of its KV stage. Refill waits for the last
        // value consumer, which in turn waits for the softmax and the score producer.
        const int role = (tid >> 5) % C::kRoles;
        auto* tiles = reinterpret_cast<PromptTile*>(sm + C::kTileAt);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, ix = s * C::kCons + wp;
            const unsigned parity = (i / kStages) & 1;
            PromptTile& slot = tiles[ix];
            if (role == 0) {
                bar_wait(full + s, parity);
                float scores[NK][4] = {};
                qk(keys_of(s), scores);
#pragma unroll
                for (int j = 0; j < NK; ++j)
                    slot.scores[j][lane] = make_float4(scores[j][0], scores[j][1], scores[j][2], scores[j][3]);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                bar_arrive(scored + ix);
            } else if (role == 1) {
                bar_wait(scored + ix, parity);
                float scores[NK][4];
#pragma unroll
                for (int j = 0; j < NK; ++j) {
                    const float4 v = slot.scores[j][lane];
                    scores[j][0] = v.x, scores[j][1] = v.y, scores[j][2] = v.z, scores[j][3] = v.w;
                }
                soft_pv(t0 + i, scores, nullptr, &slot);
                bar_arrive(weighted + ix);
            } else {
                bar_wait(full + s, parity);
                bar_wait(weighted + ix, parity);
                const float2 gain = slot.gain[lane];
                if constexpr (!kHalf) rescale(0, gain.x), rescale(1, gain.y);
                if (t0 + i == t1) {
                    const float2 sums = slot.den[lane];
                    l[0] = sums.x, l[1] = sums.y;
                }
                unsigned pa[kKeys / 16][4];
#pragma unroll
                for (int kb = 0; kb < kKeys / 16; ++kb) {
                    const uint4 v = slot.weights[kb][lane];
                    pa[kb][0] = v.x, pa[kb][1] = v.y, pa[kb][2] = v.z, pa[kb][3] = v.w;
                    if constexpr (!kHalf) values(kb, pa[kb], keys_of(s) + kKeys * HD);
                }
                if constexpr (kHalf) tile_values(pa, keys_of(s) + kKeys * HD, {gain.x, gain.y});
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                bar_arrive(empty + s);
            }
        }
        if (role != 2) return;
    } else {
        float sc[NK][4] = {};
        bar_wait(full, 0);
        qk(keys_of(0), sc);
        for (int i = 0; t0 + i <= t1; ++i) {
            const int s = i % kStages, tile = t0 + i;
            // the stage of the tile before the last one, which every warp has long left
            if constexpr (C::kSelf)
                if (tid == 0 && i >= 2 && tile + kStages - 2 <= t1) stage_tile(i + kStages - 2);
            float sn[NK][4] = {};
            if (tile < t1) {
                const int s1 = (i + 1) % kStages;
                bar_wait(full + s1, (unsigned) (((i + 1) / kStages) & 1));
                qk(keys_of(s1), sn);
            }
            soft_pv(tile, sc, keys_of(s) + kKeys * HD, nullptr);
            if constexpr (C::kDirect) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // reads before the refill
            __syncwarp();
            if (lane == 0) bar_arrive(empty + s);
#pragma unroll
            for (int x = 0; x < NK; ++x)
#pragma unroll
                for (int y = 0; y < 4; ++y) sc[x][y] = sn[x][y];
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);   // the shuffle is warp-wide, including rows done in a prior slab
        if (!rok[e] || (kSlabs && rhi[e] < begin)) continue;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        if (kSlabs && rhi[e] >= a.key_end) {
            const size_t row = (size_t) rrow[e] * sh.n_head + rhead[e];
            *reinterpret_cast<float2*>(a.state + (row * 4 + t) * 2) = make_float2(m[e], l[e]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
            continue;
        }
        const float inv = 1.f / L;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

MapArg encode(CUtensorMapDataType type, int rank, const void* base, const cuuint64_t* dim, const cuuint64_t* stride,
              const cuuint32_t* box, CUtensorMapSwizzle swz) {
    const EncodeFn f = encode_fn();
    if (f == nullptr) basalt::throw_runtime("museglimmer attn_prompt: cuTensorMapEncodeTiled is unavailable");
    const cuuint32_t es[3] = {1, 1, 1};
    CUtensorMap m;
    if (f(&m, type, (cuuint32_t) rank, const_cast<void*>(base), dim, stride, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
          CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        basalt::throw_runtime("museglimmer attn_prompt: a cache's tensor map failed");
    MapArg d;
    std::memcpy(&d, &m, sizeof d);
    return d;
}

int device_sms() {
    int dev = 0, sms = 1;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms;
}

// The blocks of a chunk: full ones while they fill whole waves of the card's SMs (one block an SM), then the remaining
// positions in at most one wave of smaller blocks, so the last wave's positions spread over every SM (a consumer alone on
// its scheduler runs faster than two sharing one).  Every row's arithmetic is the same in any block.
int shape(PromptArgs& a, int rows, int G, int warps) {
    const int sms = device_sms();   // the card it runs on (a split's cards differ)
    const int n_kv = a.sh.n_kv, per = 16 * warps / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;   // whole waves, whole kv heads
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template <int KF, int kKeys, int kStages, int kRawStages = 0, bool kSlabs = false, bool kPipe = false>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = Cfg<KF, kKeys, kStages, kRawStages>;
    static_assert(C::smem() <= 99 * 1024, "one block an SM");
    static_assert(kPipe == C::kPipe, "only a short read can use the four-stage fp16 tile");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        basalt::throw_runtime("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const cuuint64_t cells = (cuuint64_t) std::min<int64_t>(kv.cap, a.pos0 + rows), nkv = (cuuint64_t) a.sh.n_kv;
    if constexpr (C::kDirect) {
        const cuuint64_t dim[3] = {HD, nkv, cells};
        const cuuint32_t box[3] = {64, 1, kKeys};
        const cuuint64_t ks[2] = {HD * 2, (cuuint64_t) kv.cs}, vs[2] = {HD * 2, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_128B);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
        const cuuint64_t rb = C::kRowB;   // a head's bytes of a row
        const cuuint64_t dim[3] = {rb, nkv, cells};
        const cuuint32_t box[3] = {(cuuint32_t) rb, 1, kKeys};
        const cuuint64_t ks[2] = {rb, (cuuint64_t) kv.cs}, vs[2] = {rb, (cuuint64_t) kv.vcs};
        a.kmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.k, dim, ks, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        a.vmap = encode(CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, kv.v, dim, vs, box, CU_TENSOR_MAP_SWIZZLE_NONE);
        if constexpr (KF == (int) KvType::I8 || KF == (int) KvType::N4) {
            const cuuint64_t sdim[2] = {16, cells}, kss[1] = {(cuuint64_t) kv.cs}, vss[1] = {(cuuint64_t) kv.vcs};
            const cuuint32_t sbox[2] = {16, kKeys};
            const int64_t at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes
            const auto u8 = CU_TENSOR_MAP_DATA_TYPE_UINT8;
            a.ksmap = encode(u8, 2, static_cast<const uint8_t*>(kv.k) + at, sdim, kss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
            a.vsmap = encode(u8, 2, static_cast<const uint8_t*>(kv.v) + at, sdim, vss, sbox, CU_TENSOR_MAP_SWIZZLE_NONE);
        }
    }
    const dim3 grid((unsigned) shape(a, rows, G, C::kCons));
    auto kernel = attn_prompt_kernel<KF, kKeys, kStages, kRawStages, kSlabs, true>;
    if constexpr (!kSlabs && !kPipe) {   // the slabs and the short read's tile serve global layers alone
        if (a.sh.window > 0) kernel = attn_prompt_kernel<KF, kKeys, kStages, kRawStages, kSlabs, false>;
    }
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    bk::launch_pdl(kernel, grid, dim3(C::kThreads), C::smem(), st, a, rows);
}

template <int KF, int kKeys, int kStages, bool kPipe = false>
bool try_launch_staged(const AttnPrompt& p, PromptArgs a, int rows, int G, cudaStream_t st) {
    const int64_t cells = std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    if (cells <= 0) return false;
    const int n_kv = a.sh.n_kv;
    const size_t cell_bytes = (size_t) n_kv * HD * sizeof(__half);
    const size_t half_bytes = (size_t) cells * cell_bytes;
    // The caller lends two equal-sized planes until the attention on this stream finishes.
    if (!p.stage_k || !p.stage_v) return false;
    auto* k_out = static_cast<__half*>(p.stage_k);
    auto* v_out = static_cast<__half*>(p.stage_v);
    const int64_t cb = kv_cell_bytes((KvType) KF, n_kv, HD);
    const int64_t k_cs = a.kv.cs ? a.kv.cs : cb;
    const int64_t v_cs = a.kv.vcs ? a.kv.vcs : cb;
    int64_t stage_cells = (int64_t) (p.stage_bytes / cell_bytes);
    const bool slabbed = half_bytes > p.stage_bytes;
    if (!slabbed) stage_cells = cells;
    else {
        if constexpr (KF == (int) KvType::F16 || kPipe) return false;
        const size_t need = (size_t) rows * a.sh.n_head * 4 * 2 * sizeof(float);
        stage_cells = stage_cells / kKeys * kKeys;
        if (a.sh.window > 0 || cells != a.pos0 + rows || stage_cells < kKeys || !p.stage_state || p.stage_state_bytes < need)
            return false;
        a.state = static_cast<float*>(p.stage_state);
    }
    const SegKv source = a.kv;
    for (int64_t begin = 0; begin < cells; begin += stage_cells) {
        const int count = (int) std::min<int64_t>(stage_cells, cells - begin);
        const int64_t total_g8 = (int64_t) count * n_kv * (HD / 8);
        const dim3 sgrid((unsigned) ((total_g8 + 255) / 256), 2);
        bk::launch_pdl(stage_kv_to_fp16_kernel<KF>, sgrid, dim3(256), 0, st,
                       static_cast<const uint8_t*>(source.k) + begin * k_cs, k_cs,
                       static_cast<const uint8_t*>(source.v) + begin * v_cs, v_cs, k_out, v_out, count, n_kv);
        a.kv.k = k_out, a.kv.v = v_out;
        // A partial read of a sliding ring still uses its physical capacity.
        a.kv.cs = a.kv.vcs = (int64_t) cell_bytes;
        // Keep the continuation bookkeeping out of calls that fit one plane.
        if constexpr (KF != (int) KvType::F16 && !kPipe) {
            if (slabbed) {
                a.kv.cap = count, a.key_begin = (int) begin, a.key_end = (int) begin + count;
                launch<(int) KvType::F16, kKeys, kStages, 0, true>(a, rows, G, st);
                continue;
            }
        }
        launch<(int) KvType::F16, kKeys, kStages, 0, false, kPipe>(a, rows, G, st);
    }
    return true;
}

template <int KF, int kKeys, int kStages, int kRawStages = 0>
bool try_launch_raw_staged(const AttnPrompt& p, PromptArgs a, int rows, int G, cudaStream_t st) {
    if (!p.stage_k || !p.stage_v) return false;
    const int64_t cells = std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    if (cells <= 0) return false;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);
    if ((a.kv.cs && a.kv.cs != cb) || (a.kv.vcs && a.kv.vcs != cb)) return false;
    const size_t raw_bytes = (size_t) cells * (size_t) cb;
    if (raw_bytes > p.stage_bytes) return false;
    StageHostKv sk;
    sk.k_src = a.kv.k;
    sk.v_src = a.kv.v;
    sk.k_dst = p.stage_k;
    sk.v_dst = p.stage_v;
    sk.cell_bytes = cb;
    sk.max_cells = cells;
    sk.mode = StageHostMode::Full;
    stage_host_kv(sk, st);
    a.kv.k = p.stage_k;
    a.kv.v = p.stage_v;
    a.kv.cs = a.kv.vcs = cb;
    launch<KF, kKeys, kStages, kRawStages>(a, rows, G, st);
    return true;
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    // a block's 16 * kConsumers rows are whole positions' heads
    // an int8 cell's scales of every head in the 16 bytes a row stages
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kConsumers) % G || (16 * kSelfWarps) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        basalt::throw_invalid("museglimmer attn_prompt: unsupported shape");
    PromptArgs a{};
    a.q = p.q, a.pos0 = p.pos0, a.gate = p.gate, a.ld_gate = p.ld_gate, a.sh = p.sh, a.kv = p.kv, a.out = p.out;
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    const bool expand_fp16 = rows >= 128 && p.pos0 + rows >= 4096;
    if (p.kv_type == KvType::F16) {
        if (!try_launch_staged<F16, 48, 4>(p, a, rows, G, st)) launch<F16, 48, 4>(a, rows, G, st);
    } else if (p.kv_type == KvType::I8) {
        // A pair of positions needs one block per KV head, even for a final unpaired position.
        // The pipeline fits in a single wave only when both heads fit for every pair.
        const int64_t cell = kv_cell_bytes(KvType::I8, p.sh.n_kv, HD);
        const bool short_read = p.prefetched && !p.host_vmm && !p.sh.window && p.sh.n_kv == 2 && G == 16 &&
                                p.pos0 + rows >= 4096 && p.kv.cap == p.pos0 + rows && p.kv.cs == cell && p.kv.vcs == cell &&
                                p.stage_bytes / (2 * HD * sizeof(__half)) >= (size_t) p.kv.cap &&
                                rows <= 2 * (device_sms() / p.sh.n_kv);
        if (short_read) {
            if (!try_launch_staged<I8, 32, 4, true>(p, a, rows, G, st)) launch<I8, 32, 4, 3>(a, rows, G, st);
        } else if (expand_fp16) {
            if (!try_launch_staged<I8, 32, 5>(p, a, rows, G, st)) launch<I8, 32, 4, 3>(a, rows, G, st);
        } else if (!p.host_vmm || !try_launch_raw_staged<I8, 32, 4, 3>(p, a, rows, G, st)) {
            if (!p.host_vmm || !try_launch_staged<I8, 32, 5>(p, a, rows, G, st)) launch<I8, 32, 4, 3>(a, rows, G, st);
        }
    } else if (p.kv_type == KvType::N4) {
        if (expand_fp16) {
            if (!try_launch_staged<N4, 32, 5>(p, a, rows, G, st)) launch<N4, 32, 4, 3>(a, rows, G, st);
        } else if (!p.host_vmm || !try_launch_raw_staged<N4, 32, 4, 3>(p, a, rows, G, st)) {
            if (!p.host_vmm || !try_launch_staged<N4, 32, 5>(p, a, rows, G, st)) launch<N4, 32, 4, 3>(a, rows, G, st);
        }
    } else {
        if (expand_fp16) {
            if (!try_launch_staged<F8, 48, 4>(p, a, rows, G, st)) launch<F8, 48, 3, 2>(a, rows, G, st);
        } else if (!p.host_vmm || !try_launch_raw_staged<F8, 48, 3, 2>(p, a, rows, G, st)) {
            if (!p.host_vmm || !try_launch_staged<F8, 48, 4>(p, a, rows, G, st)) launch<F8, 48, 3, 2>(a, rows, G, st);
        }
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("museglimmer attn_prompt: %s", cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
