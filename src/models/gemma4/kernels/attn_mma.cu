// src/models/gemma4/kernels/attn_mma.cu - the attention on the fp16 tensor cores, flash style: the prompt attention
// (basalt/models/gemma4/kernels.hpp) and the decode attention's chunks (attn_split.cuh). The m16n8k16 fragment use (the
// scores' accumulators reused as the probabilities' A fragments, keys and values through ldmatrix) follows
// FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT).
//
// A prompt block takes the query heads of one key/value head over a run of positions: its rows are (head, position)
// pairs, head-major, in groups of 16. A decode block takes one chunk of one row's keys for the query heads of one key/value
// head: one group of 16 rows, the heads first (the rest padding), its result the chunk's unnormalized output with its
// max and sum. A row group's head width is split in slices (of 128 dims, or the whole 256 for a prompt), a warp a
// (group, slice): each
// warp holds its rows' queries and outputs for its slice only, so the scores of a key tile are the sum of the slices'
// partial products, exchanged through shared memory and added in slice order (every slice of a group gets the same
// bits). Keys stream in tiles of kKeys on a fixed grid of positions: the raw cache rows of the next tile load while the
// current one is computed, and each tile is converted to fp16 key and value tiles first (a full layer whose keys are its
// values derives K = rope(V * k_norm) there). The softmax is online, in fp32, base 2.
//
// That derivation is the same for every block of a prompt chunk. So a chunk with room for it (AttnPrompt::planes) derives
// its keys once, as many at a time as the room holds, and runs a pass of the blocks over them (SEG): a block walks the
// pass's part of its tiles, straight from the planes, and leaves its rows' sums to the next pass. Its tiles and their
// order are those of one walk, so the bits are too.
#include "basalt/backend/cuda/turing/turing_copy.cuh"
#include "basalt/backend/cuda/turing/turing_fp_cvt.cuh"
#include "basalt/backend/cuda/turing/turing_mma.cuh"
#include "attn_split.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <type_traits>

namespace basalt::models::gemma4 {
namespace {

namespace bk = basalt::kernels;
namespace bt = basalt::backend::cuda::turing;

#if defined(BASALT_TURING) || (defined(BASALT_CUDA_CC) && BASALT_CUDA_CC == 75)
inline constexpr bool kIsTuring = true;
inline constexpr int kStageBufs = 1;
#else
inline constexpr bool kIsTuring = false;
inline constexpr int kStageBufs = 2;
#endif

// What a launch reads: the prompt's rows at pos0.. of one conversation (pos null), or the decode rows at their own
// positions in their segments' caches (`out` then the scratch). span_end > 0: the prompt's rows are one picture's, and a
// window layer's row sees every key up to span_end - 1.
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    int64_t pos0 = 0;
    int64_t span_end = 0;
    const float* k_norm = nullptr;
    RopeTab rope;
    LayerShape sh;
    KvType kv_type = KvType::F16;
    KvSegs kv;
    float* out = nullptr;
    // a pass over planes (SEG): its keys [seg0, seg1), whole tiles from the planes' first cell on, and what the rows keep
    // between passes ([rows][n_head][kPassCarry]; their unnormalized outputs are in `out`)
    int seg0 = 0, seg1 = 0;
    float* carry = nullptr;
    int tiles_per_seg = 1;
    int max_chunks = kMaxChunks;
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("gemma4 %s: %s", what, cudaGetErrorString(e));
}

constexpr int kKeys = 16;                  // keys a tile
constexpr float kLog2e = 1.4426950408889634f;

template <int HD, int RG, int NS = HD / 128>
struct Cfg {
    static constexpr int DS = NS;                    // slices of a head row
    static constexpr int SW = HD / DS;               // dims a slice
    static constexpr int kThreads = RG * DS * 32;
    static constexpr int kRows = 16 * RG;            // rows a block
    static constexpr int kLd = HD + 8;               // a tile row in halves, padded: ldmatrix without bank conflicts
    static constexpr int kSLd = kKeys + 4;           // a row of exchanged scores in floats
    // DIRECT: kStageBufs stages of fp16 key and value tiles; else kStageBufs stages of raw rows (0 on Turing when
    // F16 one=true stages V straight into Vt) and one of converted tiles (and, `lo`, the derived keys' second fp16 term)
    static size_t smem(int raw_stage, bool direct, bool lo) {
        return (direct ? 0 : (size_t) kStageBufs * (size_t) raw_stage) +
               (size_t) (direct ? 2 * kStageBufs : lo ? 3 : 2) * (size_t) kKeys * kLd * 2 +
               (size_t) RG * DS * 16 * kSLd * 4;
    }
};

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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    bt::mma_m16n8k16_f32_f16_emu(c, a, b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if (ok) bt::sync_copy_16(dst, src);
    else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(ok ? 16 : 0));
#endif
}
__device__ __forceinline__ void cp_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_wait_all() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
__device__ __forceinline__ uint4 kv4_decode8_local(uint32_t codes, uint32_t sc_code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    const __half2 k16384 = __half2half2(__ushort_as_half(0x7400u));
    const __half sc_h = __ushort_as_half(bt::e4m3_to_f16_bits(static_cast<uint8_t>(sc_code & 0xFFu)));
    const __half2 sc = __half2half2(sc_h);
    uint32_t d[4];
    bt::e2m1x8_to_f16x2_bits(codes, d);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 h = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&d[i]), k16384), sc);
        d[i] = *reinterpret_cast<const uint32_t*>(&h);
    }
    return make_uint4(d[0], d[1], d[2], d[3]);
#else
    return bk::kv4_decode8(codes, sc_code);
#endif
}
__device__ __forceinline__ void bar_sync(int id, int threads) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(threads)); }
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
// value i of a raw cache row (fp16 or E4M3)
__device__ __forceinline__ float raw_at(const uint8_t* row, int i, bool f8) {
    return f8 ? float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i]) : __half2float(reinterpret_cast<const __half*>(row)[i]);
}
// consecutive pair (i, i + 1) of a raw cache row (fp16, E4M3 or NVFP4; bitwise the same decode as derive_keys_kernel)
__device__ __forceinline__ void raw_pair(const uint8_t* row, int hd, int i, KvType t, float& v0, float& v1) {
    if (t == KvType::F4) {
        const uint32_t b = row[i >> 1];
        const float s = bk::kv4_e4m3_value(row[(hd >> 1) + (i >> 4)]) * 16384.0f;
        v0 = bk::kv4_e2m1_value14(b & 15u) * s;
        v1 = bk::kv4_e2m1_value14(b >> 4) * s;
    } else if (t == KvType::F8) {
        v0 = float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i]);
        v1 = float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i + 1]);
    } else {
        v0 = __half2float(reinterpret_cast<const __half*>(row)[i]);
        v1 = __half2float(reinterpret_cast<const __half*>(row)[i + 1]);
    }
}

// Vectorized NVFP4-to-FP16 helpers (matching inkling2/kernels/attn_common.cuh):
// do NOT fold k16384 * sc in fp16 because 448 * 16384 overflows fp16.
__device__ __forceinline__ void nvfp4_sc2_h2(uint32_t sc2, unsigned& s0_h2, unsigned& s1_h2) {
    const __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (sc2 & 0xFFFFu), __NV_E4M3);
    const unsigned sh_u = *reinterpret_cast<const unsigned*>(&sh);
    s0_h2 = __byte_perm(sh_u, sh_u, 0x1010u);
    s1_h2 = __byte_perm(sh_u, sh_u, 0x3232u);
}
__device__ __forceinline__ uint4 decode8_nvfp4_h2(uint32_t codes, unsigned sc_h2) {
    const __half2 k16384 = __half2half2(__ushort_as_half(0x7400u));
    const __half2 sc = *reinterpret_cast<const __half2*>(&sc_h2);
    uint32_t r[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t b = (codes >> (8 * e)) & 0xffu;
        const uint32_t h14 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) |
                             ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
        const __half2 v = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h14), k16384), sc);
        r[e] = *reinterpret_cast<const uint32_t*>(&v);
    }
    return make_uint4(r[0], r[1], r[2], r[3]);
}
__device__ __forceinline__ uint4 mul_kn8_f32(uint4 v, float4 k0, float4 k1) {
    const __half2* vh = reinterpret_cast<const __half2*>(&v);
    const float2 f0 = __half22float2(vh[0]), f1 = __half22float2(vh[1]);
    const float2 f2 = __half22float2(vh[2]), f3 = __half22float2(vh[3]);
    __half2 out[4];
    out[0] = __floats2half2_rn(f0.x * k0.x, f0.y * k0.y);
    out[1] = __floats2half2_rn(f1.x * k0.z, f1.y * k0.w);
    out[2] = __floats2half2_rn(f2.x * k1.x, f2.y * k1.y);
    out[3] = __floats2half2_rn(f3.x * k1.z, f3.y * k1.w);
    return *reinterpret_cast<const uint4*>(out);
}
__device__ __forceinline__ void rot_kn8(uint4 vx, uint4 vy, float4 wx0, float4 wx1, float4 wy0, float4 wy1,
                                        const float2* __restrict__ hi, const float2* __restrict__ lo, int d_off, int rot,
                                        uint4& kx_out, uint4& ky_out) {
    const __half2* vxh = reinterpret_cast<const __half2*>(&vx);
    const __half2* vyh = reinterpret_cast<const __half2*>(&vy);
    __half2 ox[4], oy[4];
    const auto do_pair = [&](int e, float xw0, float xw1, float yw0, float yw1) {
        const float2 fx = __half22float2(vxh[e]), fy = __half22float2(vyh[e]);
        float rx[2] = {fx.x * xw0, fx.y * xw1}, ry[2] = {fy.x * yw0, fy.y * yw1};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            if (d_off + 2 * e + c < rot) {
                const float2 a = __ldg(hi + 2 * e + c), b = __ldg(lo + 2 * e + c);
                const float co = a.x * b.x - a.y * b.y, si = a.y * b.x + a.x * b.y;
                const float kx = rx[c], ky = ry[c];
                rx[c] = kx * co - ky * si;
                ry[c] = ky * co + kx * si;
            }
        }
        ox[e] = __floats2half2_rn(rx[0], rx[1]);
        oy[e] = __floats2half2_rn(ry[0], ry[1]);
    };
    do_pair(0, wx0.x, wx0.y, wy0.x, wy0.y);
    do_pair(1, wx0.z, wx0.w, wy0.z, wy0.w);
    do_pair(2, wx1.x, wx1.y, wy1.x, wy1.y);
    do_pair(3, wx1.z, wx1.w, wy1.z, wy1.w);
    kx_out = *reinterpret_cast<const uint4*>(ox);
    ky_out = *reinterpret_cast<const uint4*>(oy);
}

// DIRECT (an fp16 cache whose keys are stored): the cache rows go straight into the tiles, no conversion.
// TWO_TERM: split decode Q and derived K into hi+lo fp16 pairs (kept for fp16 caches; quantized fp8/nvfp4 use single-term fp16 QK).
// SEG (a prompt's full layer, DIRECT): one pass over planes of its keys.
template <int HD, int RG, int NS, bool DEC, bool DIRECT, bool TWO_TERM = DEC, int MIN_BLKS = 1, bool SEG = false>
__global__ void __launch_bounds__(Cfg<HD, RG, NS>::kThreads, MIN_BLKS) attn_mma_kernel(MmaArgs a, int rows) {
    static_assert(!SEG || (DIRECT && !DEC), "gemma4 attention: a pass over planes is a prompt's, its tiles fp16");
    using C = Cfg<HD, RG, NS>;
    constexpr int KS = C::SW / 16, NT = C::SW / 8;   // a slice's 16-dim steps and 8-dim output tiles
    constexpr bool kTwo = DEC && TWO_TERM;
    extern __shared__ __align__(16) uint8_t sm[];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv;
    const KvType kt = a.kv_type;
    const bool one = sh.one;
    const int raw_row = kv_row_bytes(HD, kt);                 // bytes of a key's head row
    const bool v_in_vt = kIsTuring && !DIRECT && one && kt == KvType::F16;
    const int raw_stage = v_in_vt ? 0 : kKeys * raw_row * (one ? 1 : 2);    // a tile's V rows, then its K rows
    uint8_t* raw = sm;
    // a decode row's derived keys as two fp16 terms (the rounding and what it leaves), so fp16 caches keep fp32 keys
    const bool klo = kTwo && !DIRECT && one;
    __half* Kt = reinterpret_cast<__half*>(sm + (DIRECT ? 0 : kStageBufs * raw_stage));   // DIRECT: [kStageBufs] stages
    __half* Vt = Kt + kKeys * C::kLd;
    __half* Kl = Vt + kKeys * C::kLd;                                                     // klo: the keys' second terms
    float* Sx = reinterpret_cast<float*>(Kt + (DIRECT ? 2 * kStageBufs : klo ? 3 : 2) * kKeys * C::kLd);   // [RG][DS][16][kSLd]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int rg = warp / C::DS, ds = warp % C::DS;
    const int g = lane >> 2, t = lane & 3;
    const int W = sh.window;
    // the block's keys [kmin, kmax], its cache, and this thread's rows g and g + 8 of its group: (query head, row of the
    // call) and each one's keys [rlo, rhi]; a padding row reads a real one and is not stored
    int h, kmin, kmax, ch = 0;
    SegKv cache;
    int rlo[2], rhi[2], rrow[2], rhead[2];
    bool rok[2];
    [[maybe_unused]] bool ends = true;   // SEG: this pass holds the block's last key
    if constexpr (DEC) {
        const int P = C::kRows / G;
        h = blockIdx.y % sh.n_kv;
        const int tb = blockIdx.y / sh.n_kv;
        const int seg = tb / a.tiles_per_seg;
        const int sub = tb % a.tiles_per_seg;
        const int seg_r0 = a.kv.at.n > 0 ? a.kv.at.row0[seg] : 0;
        const int seg_r1 = a.kv.at.n > 0 ? a.kv.at.row0[seg + 1] : rows;
        const int first = seg_r0 + sub * P;
        if (first >= seg_r1) return;
        const int last = min(first + P, seg_r1) - 1;
        cache = a.kv.c[seg];
        ch = blockIdx.x;
        kmin = INT32_MAX;
        kmax = -1;
        for (int r = first; r <= last; ++r) {
            const Split sp = split_of(a.pos[r], W, a.max_chunks);
            if (ch < sp.chunks) {
                const int lo = (int) (sp.lo + ch * sp.len);
                const int hi = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
                kmin = min(kmin, lo);
                kmax = max(kmax, hi);
            }
        }
        if (kmin > kmax) return;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = rg * 16 + g + 8 * e;
            const int row = first + rr / G;
            rhead[e] = h * G + (rr % G);
            if (row <= last) {
                const Split sp = split_of(a.pos[row], W, a.max_chunks);
                rok[e] = ch < sp.chunks;
                rrow[e] = row;
                if (rok[e]) {
                    rlo[e] = (int) (sp.lo + ch * sp.len);
                    rhi[e] = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
                } else {
                    rlo[e] = 1;
                    rhi[e] = 0;
                }
            } else {
                rok[e] = false;
                rrow[e] = last;
                rlo[e] = 1;
                rhi[e] = 0;
            }
        }
    } else {
        const int P = C::kRows / G;
        h = blockIdx.y;
        const int first = (int) (gridDim.x - 1 - blockIdx.x) * P;   // the longest key runs start first
        const int last = min(first + P, rows) - 1;
        const bool span = W > 0 && a.span_end > 0;
        kmax = span ? (int) a.span_end - 1 : (int) a.pos0 + last;
        kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
        if constexpr (SEG) {   // the pass's part of the block's keys (a full layer's: no window, no span)
            if (kmax < a.seg0) return;   // an earlier pass ended the block
            ends = kmax < a.seg1;
            kmin = max(kmin, a.seg0);
            kmax = min(kmax, a.seg1 - 1);
        }
        cache = a.kv.c[0];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = rg * 16 + g + 8 * e;
            const int row = first + rr % P;
            rok[e] = row <= last;
            rrow[e] = rok[e] ? row : last;
            rhead[e] = h * G + rr / P;
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = span ? kmax : p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
    }
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    // the queries of this warp's slice as A fragments: 8 steps of 16 dims; a decode row's as two fp16 terms (the rounding
    // and what it leaves), so its scores keep the fp32 queries' precision
    unsigned qf[KS][4], ql[kTwo ? KS : 1][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks)
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int e = r & 1, d = ds * C::SW + ks * 16 + 2 * t + (r >> 1) * 8;
            const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
            const __half2 hi = __floats2half2_rn(v.x, v.y);
            qf[ks][r] = rok[e] || !DEC ? *reinterpret_cast<const unsigned*>(&hi) : 0u;
            if constexpr (kTwo) {
                const float2 h = __half22float2(hi);
                ql[ks][r] = rok[e] ? pack_h2(v.x - h.x, v.y - h.y) : 0u;
            }
        }

    const int cap_i = (int) cache.cap;
    const int64_t k_stride = cache.cs ? cache.cs : (int64_t) sh.n_kv * raw_row;
    const int64_t v_stride = cache.vcs ? cache.vcs : (int64_t) sh.n_kv * raw_row;
    const uint8_t* k_hbase = static_cast<const uint8_t*>(cache.k) + (int64_t) h * raw_row;
    const uint8_t* v_hbase = static_cast<const uint8_t*>(cache.v) + (int64_t) h * raw_row;

    const auto stage_raw_pr = [&](int tile, int buf, auto pr_tag) {
        constexpr int PR = decltype(pr_tag)::value;
        constexpr int per_mat = kKeys * PR;
        constexpr int raw_r = PR * 16;
        const int n = one ? per_mat : 2 * per_mat;
        uint8_t* dst_base = raw + buf * raw_stage;
        for (int i = tid; i < n; i += C::kThreads) {
            const int which = one ? 0 : (i >= per_mat);
            const int rem = which ? i - per_mat : i;
            const int j = rem / PR, c = rem - j * PR;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const int64_t cell = ok ? (W > 0 ? (int64_t) (key % cap_i) : (int64_t) key) : 0;
            const bool use_v = which == 0 && !one;
            const uint8_t* src = (use_v ? v_hbase : k_hbase) + cell * (use_v ? v_stride : k_stride) + 16 * c;
            cp16(dst_base + which * per_mat * 16 + j * raw_r + 16 * c, src, ok);
        }
    };
    const auto stage_raw = [&](int tile, int buf) {
        if (v_in_vt) {
            constexpr int per_row = HD / 8, n = kKeys * per_row;
            for (int i = tid; i < n; i += C::kThreads) {
                const int j = i / per_row, c = i - j * per_row;
                const int key = tile * kKeys + j;
                const bool ok = key >= kmin && key <= kmax;
                const int64_t cell = ok ? (W > 0 ? (int64_t) (key % cap_i) : (int64_t) key) : 0;
                const uint8_t* src = k_hbase + cell * k_stride + 16 * c;
                cp16(Vt + j * C::kLd + 8 * c, src, ok);
            }
            return;
        }
        if (kt == KvType::F4) stage_raw_pr(tile, buf, std::integral_constant<int, HD == 256 ? 9 : 18>{});
        else if (kt == KvType::F8) stage_raw_pr(tile, buf, std::integral_constant<int, HD == 256 ? 16 : 32>{});
        else stage_raw_pr(tile, buf, std::integral_constant<int, HD == 256 ? 32 : 64>{});
    };
    const auto stage_tiles = [&](int tile, int buf) {   // DIRECT
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        __half* kt = reinterpret_cast<__half*>(sm) + buf * 2 * kKeys * C::kLd;
        for (int i = tid; i < n; i += C::kThreads) {
            const int isv = i >= kKeys * per_row, rem = isv ? i - kKeys * per_row : i, j = rem / per_row, c = rem - j * per_row;
            const int key = tile * kKeys + j;
            const bool ok = key >= kmin && key <= kmax;
            const int64_t cell = !ok ? 0 : SEG ? (int64_t) (key - a.seg0) : (W > 0 ? (int64_t) (key % cap_i) : (int64_t) key);
            const __half* src = reinterpret_cast<const __half*>(
                (isv ? v_hbase : k_hbase) + cell * (isv ? v_stride : k_stride)) + 8 * c;
            cp16(kt + (isv ? kKeys * C::kLd : 0) + j * C::kLd + 8 * c, src, ok);
        }
    };

    constexpr int H = HD / 2;
    constexpr int kPairs = HD / 4;
    static_assert(C::kThreads % kPairs == 0);
    const int cvt_i = (tid & (kPairs - 1)) * 2;
    const int cvt_j0 = tid / kPairs;
    constexpr int cvt_dj = C::kThreads / kPairs;
    float2 kn_x = make_float2(0.f, 0.f), kn_y = make_float2(0.f, 0.f);
    const bool rot0 = cvt_i < sh.rot, rot1 = cvt_i + 1 < sh.rot;
    int hi_blk = -1;
    float2 hi0 = make_float2(0.f, 0.f), hi1 = make_float2(0.f, 0.f);
    if (!DIRECT && one && !(HD == 512 && DEC && !TWO_TERM && kt == KvType::F4)) {
        kn_x = make_float2(a.k_norm[cvt_i], a.k_norm[cvt_i + 1]);
        kn_y = make_float2(a.k_norm[cvt_i + H], a.k_norm[cvt_i + H + 1]);
    }

    const auto convert = [&](int tile, int buf) {
        const uint8_t* rv = raw + buf * raw_stage;
        if (one) {   // V as stored; K = rope(V * k_norm): two pairs (cvt_i, cvt_i + HD / 2) an item
            if constexpr (HD == 512 && DEC && !TWO_TERM) {
                if (kt == KvType::F4) {
                    constexpr int kGroups8 = H / 8;
                    constexpr int kStrideJ = C::kThreads / kGroups8;
                    const int blk8 = tid / kStrideJ, j0 = tid & (kStrideJ - 1), i = blk8 * 8;
                    const float4 knx0 = __ldg(reinterpret_cast<const float4*>(a.k_norm + i));
                    const float4 knx1 = __ldg(reinterpret_cast<const float4*>(a.k_norm + i + 4));
                    const float4 kny0 = __ldg(reinterpret_cast<const float4*>(a.k_norm + i + H));
                    const float4 kny1 = __ldg(reinterpret_cast<const float4*>(a.k_norm + i + H + 4));
                    if (i >= sh.rot) {
                        for (int j = j0; j < kKeys; j += kStrideJ) {
                            const uint8_t* row = rv + j * raw_row;
                            const uint32_t cx = *reinterpret_cast<const uint32_t*>(row + (i >> 1));
                            const uint32_t cy = *reinterpret_cast<const uint32_t*>(row + 128 + (i >> 1));
                            const uint32_t sc2 = (uint32_t) row[256 + (i >> 4)] | ((uint32_t) row[272 + (i >> 4)] << 8);
                            unsigned sx_h2, sy_h2;
                            nvfp4_sc2_h2(sc2, sx_h2, sy_h2);
                            const uint4 vx = decode8_nvfp4_h2(cx, sx_h2);
                            const uint4 vy = decode8_nvfp4_h2(cy, sy_h2);
                            *reinterpret_cast<uint4*>(Vt + j * C::kLd + i) = vx;
                            *reinterpret_cast<uint4*>(Vt + j * C::kLd + i + H) = vy;
                            *reinterpret_cast<uint4*>(Kt + j * C::kLd + i) = mul_kn8_f32(vx, knx0, knx1);
                            *reinterpret_cast<uint4*>(Kt + j * C::kLd + i + H) = mul_kn8_f32(vy, kny0, kny1);
                        }
                    } else {
                        const float2* hi_row = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) (tile >> 4) * H + i;
                        const float2* lo_tile = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) ((tile * kKeys) & 255) * H + i;
                        for (int j = j0; j < kKeys; j += kStrideJ) {
                            const uint8_t* row = rv + j * raw_row;
                            const uint32_t cx = *reinterpret_cast<const uint32_t*>(row + (i >> 1));
                            const uint32_t cy = *reinterpret_cast<const uint32_t*>(row + 128 + (i >> 1));
                            const uint32_t sc2 = (uint32_t) row[256 + (i >> 4)] | ((uint32_t) row[272 + (i >> 4)] << 8);
                            unsigned sx_h2, sy_h2;
                            nvfp4_sc2_h2(sc2, sx_h2, sy_h2);
                            const uint4 vx = decode8_nvfp4_h2(cx, sx_h2);
                            const uint4 vy = decode8_nvfp4_h2(cy, sy_h2);
                            *reinterpret_cast<uint4*>(Vt + j * C::kLd + i) = vx;
                            *reinterpret_cast<uint4*>(Vt + j * C::kLd + i + H) = vy;
                            uint4 kx, ky;
                            rot_kn8(vx, vy, knx0, knx1, kny0, kny1, hi_row, lo_tile + (size_t) j * H, i, sh.rot, kx, ky);
                            *reinterpret_cast<uint4*>(Kt + j * C::kLd + i) = kx;
                            *reinterpret_cast<uint4*>(Kt + j * C::kLd + i + H) = ky;
                        }
                    }
                    return;
                }
            }
            const int blk = tile >> 4;
            if ((rot0 || rot1) && blk != hi_blk) {
                const float2* hi = reinterpret_cast<const float2*>(a.rope.hi) + (size_t) blk * H + cvt_i;
                if (rot0) hi0 = hi[0];
                if (rot1) hi1 = hi[1];
                hi_blk = blk;
            }
            const float2* lo_base = reinterpret_cast<const float2*>(a.rope.lo) + (size_t) ((tile * kKeys) & 255) * H + cvt_i;
            for (int j = cvt_j0; j < kKeys; j += cvt_dj) {
                const uint8_t* row = rv + j * raw_row;
                float x[2], y[2];
                if (v_in_vt) {
                    const float2 fx = __half22float2(*reinterpret_cast<const __half2*>(Vt + j * C::kLd + cvt_i));
                    const float2 fy = __half22float2(*reinterpret_cast<const __half2*>(Vt + j * C::kLd + cvt_i + H));
                    x[0] = fx.x; x[1] = fx.y;
                    y[0] = fy.x; y[1] = fy.y;
                } else {
                    raw_pair(row, HD, cvt_i, kt, x[0], x[1]);
                    raw_pair(row, HD, cvt_i + H, kt, y[0], y[1]);
                    *reinterpret_cast<__half2*>(Vt + j * C::kLd + cvt_i) = __floats2half2_rn(x[0], x[1]);
                    *reinterpret_cast<__half2*>(Vt + j * C::kLd + cvt_i + H) = __floats2half2_rn(y[0], y[1]);
                }
                const float kx0 = x[0] * kn_x.x, ky0 = y[0] * kn_y.x;
                const float kx1 = x[1] * kn_x.y, ky1 = y[1] * kn_y.y;
                if (rot0) {
                    const float2 q0 = lo_base[(size_t) j * H];
                    const float co = hi0.x * q0.x - hi0.y * q0.y, si = hi0.y * q0.x + hi0.x * q0.y;
                    x[0] = kx0 * co - ky0 * si;
                    y[0] = ky0 * co + kx0 * si;
                } else {
                    x[0] = kx0;
                    y[0] = ky0;
                }
                if (rot1) {
                    const float2 q1 = lo_base[(size_t) j * H + 1];
                    const float co = hi1.x * q1.x - hi1.y * q1.y, si = hi1.y * q1.x + hi1.x * q1.y;
                    x[1] = kx1 * co - ky1 * si;
                    y[1] = ky1 * co + kx1 * si;
                } else {
                    x[1] = kx1;
                    y[1] = ky1;
                }
                const __half2 kx2 = __floats2half2_rn(x[0], x[1]), ky2 = __floats2half2_rn(y[0], y[1]);
                *reinterpret_cast<__half2*>(Kt + j * C::kLd + cvt_i) = kx2;
                *reinterpret_cast<__half2*>(Kt + j * C::kLd + cvt_i + H) = ky2;
                if (klo) {
                    const float2 hx = __half22float2(kx2), hy = __half22float2(ky2);
                    *reinterpret_cast<__half2*>(Kl + j * C::kLd + cvt_i) = __floats2half2_rn(x[0] - hx.x, x[1] - hx.y);
                    *reinterpret_cast<__half2*>(Kl + j * C::kLd + cvt_i + H) = __floats2half2_rn(y[0] - hy.x, y[1] - hy.y);
                }
            }
        } else {     // V and K as stored, 8 values an item
            const uint8_t* rk = rv + kKeys * raw_row;
            for (int it = tid; it < 2 * kKeys * HD / 8; it += C::kThreads) {
                const int isk = it >= kKeys * HD / 8, r = isk ? it - kKeys * HD / 8 : it;
                const int j = r / (HD / 8), d = (r - j * (HD / 8)) * 8;
                const uint8_t* row = (isk ? rk : rv) + j * raw_row;
                __half* dst = (isk ? Kt : Vt) + j * C::kLd + d;
                if (kt == KvType::F4) {
                    const uint32_t codes = *reinterpret_cast<const uint32_t*>(row + (d >> 1));
                    const uint32_t sc = row[(HD >> 1) + (d >> 4)];
                    *reinterpret_cast<uint4*>(dst) = kv4_decode8_local(codes, sc);
                } else if (kt == KvType::F8) {
                    __half2 o[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) o[c] = __floats2half2_rn(raw_at(row, d + 2 * c, true), raw_at(row, d + 2 * c + 1, true));
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(o);
                } else {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(row + 2 * d);
                }
            }
        }
    };

    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float* sx_own = Sx + (size_t) (rg * C::DS + ds) * 16 * C::kSLd;
    const float* sx_grp = Sx + (size_t) rg * C::DS * 16 * C::kSLd;
    if constexpr (SEG) {
        if (a.seg0 > 0) {   // the rows as the pass before left them (all read before the block's first barrier, so before
                            // any of its stores: a padding row reads a real one's)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const size_t at = (size_t) rrow[e] * sh.n_head + rhead[e];
                const float* kept = a.carry + at * kPassCarry;
                const float* part = a.out + at * HD + ds * C::SW + 2 * t;
                m[e] = kept[0];
                l[e] = kept[1 + t];
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    const float2 v = *reinterpret_cast<const float2*>(part + dt * 8);
                    o[dt][2 * e] = v.x;
                    o[dt][2 * e + 1] = v.y;
                }
            }
        }
    }

    if constexpr (kStageBufs == 2) {
        if constexpr (DIRECT) stage_tiles(t0, 0);
        else stage_raw(t0, 0);
        cp_commit();
    }
    for (int tile = t0; tile <= t1; ++tile) {
        if constexpr (kStageBufs == 1) {
            if constexpr (DIRECT) {
                stage_tiles(tile, 0);
                __syncthreads();
                Kt = reinterpret_cast<__half*>(sm);
                Vt = Kt + kKeys * C::kLd;
            } else {
                stage_raw(tile, 0);
                __syncthreads();
                convert(tile, 0);
                __syncthreads();
            }
        } else {
            const int buf = (int) ((tile - t0) & 1);
            cp_wait_all();
            __syncthreads();   // the tile's rows are in; every warp is done with the last tile's K, V and scores
            if constexpr (DIRECT) {
                if (tile < t1) stage_tiles(tile + 1, buf ^ 1);
                cp_commit();
                Kt = reinterpret_cast<__half*>(sm) + buf * 2 * kKeys * C::kLd;
                Vt = Kt + kKeys * C::kLd;
            } else {
                if (tile < t1) {
                    stage_raw(tile + 1, buf ^ 1);
                    cp_commit();
                }
                convert(tile, buf);
                __syncthreads();
            }
        }
        // this slice's partial scores of the group's 16 rows against the tile's keys
        float s[2][4] = {};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            unsigned b0, b1, b2, b3;
            ldsm_x4(b0, b1, b2, b3, Kt + ((lane & 7) + ((lane >> 4) << 3)) * C::kLd + ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8);
            mma16816(s[0], qf[ks], b0, b1);
            mma16816(s[1], qf[ks], b2, b3);
            if constexpr (kTwo) {
                mma16816(s[0], ql[ks], b0, b1);
                mma16816(s[1], ql[ks], b2, b3);
                if (klo) {
                    ldsm_x4(b0, b1, b2, b3, Kl + ((lane & 7) + ((lane >> 4) << 3)) * C::kLd + ds * C::SW + ks * 16 + ((lane >> 3) & 1) * 8);
                    mma16816(s[0], qf[ks], b0, b1);
                    mma16816(s[1], qf[ks], b2, b3);
                }
            }
        }
        if constexpr (C::DS > 1) {   // the slices' partial scores to the group
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                *reinterpret_cast<float2*>(sx_own + g * C::kSLd + nt * 8 + 2 * t) = make_float2(s[nt][0], s[nt][1]);
                *reinterpret_cast<float2*>(sx_own + (g + 8) * C::kSLd + nt * 8 + 2 * t) = make_float2(s[nt][2], s[nt][3]);
            }
            bar_sync(1 + rg, C::DS * 32);
        }
        float p[2][2][2];   // [row e][n-tile][key]
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[2][2], mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float x = s[nt][2 * e + c];
                    if constexpr (C::DS > 1) {
                        const int off = (g + 8 * e) * C::kSLd + nt * 8 + 2 * t + c;
                        x = sx_grp[off];
#pragma unroll
                        for (int d = 1; d < C::DS; ++d) x += sx_grp[d * 16 * C::kSLd + off];
                    }
                    const int key = tile * kKeys + nt * 8 + 2 * t + c;
                    const bool ok = key >= rlo[e] && key <= rhi[e];
                    v[nt][c] = ok ? x * kLog2e : -INFINITY;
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
            ldsm_x4_t(b0, b1, b2, b3, Vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * C::kLd + ds * C::SW + dt * 8 + (lane >> 4) * 8);
            mma16816(o[dt], pa, b0, b1);
            mma16816(o[dt + 1], pa, b2, b3);
        }
        if constexpr (kStageBufs == 1) {
            if (tile < t1) __syncthreads();   // finish reading single stage (Kt/Vt/Kl/Sx) before next tile overwrites it
        }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = quad_sum(l[e]);
        if (!rok[e]) continue;
        if constexpr (DEC) {   // the chunk's unnormalized output, its max (natural log units) and sum
            float* out = a.out + (((size_t) rrow[e] * sh.n_head + rhead[e]) * kMaxChunks + ch) * (HD + 2);
            if (ds == 0 && t == 0) {
                out[0] = m[e] * 0.6931471805599453f;
                out[1] = L;
            }
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                out[2 + ds * C::SW + dt * 8 + 2 * t] = o[dt][2 * e];
                out[3 + ds * C::SW + dt * 8 + 2 * t] = o[dt][2 * e + 1];
            }
        } else {
            if constexpr (SEG) {
                if (!ends) {   // the next pass goes on from the row's sums (every slice of a group holds the same m and l)
                    const size_t at = (size_t) rrow[e] * sh.n_head + rhead[e];
                    float* part = a.out + at * HD + ds * C::SW + 2 * t;
#pragma unroll
                    for (int dt = 0; dt < NT; ++dt)
                        *reinterpret_cast<float2*>(part + dt * 8) = make_float2(o[dt][2 * e], o[dt][2 * e + 1]);
                    if (ds == 0) {
                        float* kept = a.carry + at * kPassCarry;
                        if (t == 0) kept[0] = m[e];
                        kept[1 + t] = l[e];
                    }
                    continue;
                }
            }
            const float inv = 1.f / L;
            float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + ds * C::SW + 2 * t;
#pragma unroll
            for (int dt = 0; dt < NT; ++dt)
                *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv, o[dt][2 * e + 1] * inv);
        }
    }
}

template <int HD, int RG, int NS, bool DEC, bool SEG = false>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    using C = Cfg<HD, RG, NS>;
    const bool direct = a.kv_type == KvType::F16 && !a.sh.one;
    const bool v_in_vt = kIsTuring && !direct && a.sh.one && a.kv_type == KvType::F16;
    const int raw_stage = v_in_vt ? 0 : kKeys * kv_row_bytes(HD, a.kv_type) * (a.sh.one ? 1 : 2);
    const bool two_term = DEC && a.kv_type == KvType::F16;
    const size_t smem = C::smem(raw_stage, direct, two_term && !direct && a.sh.one);
    const auto run = [&](auto kernel) {
        if (smem > 48 * 1024) {
            if (const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
                e != cudaSuccess)
                basalt::throw_runtime("gemma4 attn_mma smem opt-in (%zu B): %s", smem, cudaGetErrorString(e));
        }
        bk::launch_pdl(kernel, grid, dim3(C::kThreads), smem, st, a, rows);
    };
    if constexpr (SEG) {
        if (!direct) basalt::throw_invalid("gemma4 attention: a pass over planes that are not fp16 keys and values");
        run(attn_mma_kernel<HD, RG, NS, false, true, false, 1, true>);
    } else if constexpr (!DEC) {
        if (direct) run(attn_mma_kernel<HD, RG, NS, false, true, false, 1, false>);
        else run(attn_mma_kernel<HD, RG, NS, false, false, false, 1, false>);
    } else if (two_term) {
        if (direct) run(attn_mma_kernel<HD, RG, NS, true, true, true, 1, false>);
        else run(attn_mma_kernel<HD, RG, NS, true, false, true, 1, false>);
    } else {
        constexpr int kMinBlks = RG == 1 ? 2 : 1;
        run(attn_mma_kernel<HD, RG, NS, true, false, false, kMinBlks, false>);
    }
}

void check_shape(const LayerShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if ((sh.hd != 256 && sh.hd != 512) || G < 1 || sh.n_head % sh.n_kv || G > kMaxGroup || (G & (G - 1)) || sh.rot < 0 ||
        sh.rot > sh.hd / 2)
        basalt::throw_invalid("gemma4 attention: unsupported shape");
}

// The keys a pass over the call's planes holds, whole tiles of them; 0: the call runs without planes (it has none or no
// room for a tile, its keys are stored, or its cache is fp16, whose values a pass would have to copy for nothing).
int64_t pass_keys(const AttnPrompt& p, int rows) {
    if (!p.planes || !p.sh.one || p.sh.hd != 512 || p.sh.window > 0 || p.kv_type != KvType::F8) return 0;
    const size_t kept = key_plane_bytes(p.sh, rows, 0), tile = key_plane_bytes(p.sh, 0, kKeys);
    return p.plane_bytes > kept ? (int64_t) ((p.plane_bytes - kept) / tile) * kKeys : 0;
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    MmaArgs a;
    a.q = p.q, a.pos0 = p.pos0, a.k_norm = p.k_norm, a.rope = p.rope, a.sh = p.sh, a.kv_type = p.kv_type, a.out = p.out;
    a.span_end = p.span ? p.pos0 + rows : 0;
    a.kv.c[0] = p.kv;
    const int G = p.sh.n_head / p.sh.n_kv;
    const auto grid = [&](int block_rows) { return dim3((unsigned) ((rows + block_rows / G - 1) / (block_rows / G)), (unsigned) p.sh.n_kv); };
    if (const int64_t room = pass_keys(p, rows); room > 0) {
        if (reinterpret_cast<uintptr_t>(p.planes) & 15) basalt::throw_invalid("gemma4 attention: planes not 16-byte aligned");
        const int64_t keys = p.pos0 + rows;
        a.carry = static_cast<float*>(p.planes);
        __half* k16 = reinterpret_cast<__half*>(static_cast<uint8_t*>(p.planes) + key_plane_bytes(p.sh, rows, 0));
        __half* v16 = k16 + (size_t) room * p.sh.n_kv * p.sh.hd;
        a.sh.one = false, a.kv_type = KvType::F16;
        a.kv.c[0] = SegKv{k16, v16, room};
        for (int64_t k0 = 0; k0 < keys; k0 += room) {
            const int64_t n = std::min(room, keys - k0);
            derive_keys(p.kv, p.k_norm, p.rope, p.sh, p.kv_type, n, k16, v16, stream, k0);
            a.seg0 = (int) k0, a.seg1 = (int) (k0 + n);
            // Three row groups leave registers for the carry across passes. The four slices of each row stay together.
            launch<512, 3, 4, false, true>(a, rows, grid(Cfg<512, 3, 4>::kRows), (cudaStream_t) stream);
        }
        check("attn_prompt");
        return;
    }
    if (p.sh.hd == 256) launch<256, 8, 1, false>(a, rows, grid(Cfg<256, 8, 1>::kRows), (cudaStream_t) stream);
    else if (kIsTuring && p.kv_type != KvType::F16 && !p.sh.one)
        launch<512, 2, 4, false>(a, rows, grid(Cfg<512, 2, 4>::kRows), (cudaStream_t) stream);
    else launch<512, 4, 4, false>(a, rows, grid(Cfg<512, 4, 4>::kRows), (cudaStream_t) stream);
    check("attn_prompt");
}

void attn_chunks(const Attn& d, int rows, int max_chunks, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.k_norm = d.k_norm, a.rope = d.rope, a.sh = d.sh, a.kv_type = d.kv_type, a.kv = d.kv;
    a.out = d.scratch;
    a.max_chunks = max_chunks;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    const int n_seg = d.kv.at.n > 0 ? d.kv.at.n : 1;
    int max_seg_rows = rows;
    if (d.kv.at.n > 0) {
        max_seg_rows = 0;
        for (int s = 0; s < n_seg; ++s) max_seg_rows = std::max(max_seg_rows, d.kv.at.row0[s + 1] - d.kv.at.row0[s]);
    }
    const int G = d.sh.n_head / d.sh.n_kv;
    const int need_rows = max_seg_rows * G;
    const int chunks = (int) chunk_bound(keys, max_chunks);
    const auto go = [&](auto launch_fn, int rg) {
        const int P = (16 * rg) / G;
        a.tiles_per_seg = (max_seg_rows + P - 1) / P;
        launch_fn(a, rows, dim3((unsigned) chunks, (unsigned) (n_seg * a.tiles_per_seg * d.sh.n_kv)), st);
    };
    if (d.sh.hd == 256) {
        if (need_rows <= 16) go(launch<256, 1, 2, true>, 1);
        else go(launch<256, 2, 2, true>, 2);
    } else {
        const bool f16_one = d.kv_type == KvType::F16 && d.sh.one;   // two-term Kl + raw stages exceed dynamic shared memory limit at RG=4
        const bool turing_cap_rg2 = kIsTuring && d.kv_type != KvType::F16 && !d.sh.one;
        if (need_rows <= 16) go(launch<512, 1, 4, true>, 1);
        else if (need_rows <= 32 || f16_one || turing_cap_rg2) go(launch<512, 2, 4, true>, 2);
        else go(launch<512, 4, 4, true>, 4);
    }
    check("attn_chunks");
}

}  // namespace basalt::models::gemma4
