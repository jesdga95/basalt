// src/models/gemma4/kernels/attn.cu - the attention's preparation, the rotary tables and the decode attention's merge
// (basalt/models/gemma4/kernels.hpp; the chunks in attn_mma.cu).
//
// A warp holds one head row: lane L the dims [L * hd / 32, (L + 1) * hd / 32), so dim i and its rotary partner i + hd / 2
// sit in lanes L and L + 16. A rotation's cos and sin come from the rotary tables (RopeTab).
#include "basalt/models/gemma4/kernels.hpp"

#include "attn_split.cuh"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::gemma4 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("gemma4 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ const SegKv& seg_kv(const KvSegs& kv, int row) {
    return kv.c[kv.at.n > 0 ? bk::seg_of(kv.at, row) : 0];
}

template <int D>
__device__ __forceinline__ void store_cell(uint8_t* row, KvType t, int lane, const float (&v)[D]) {
    if (t == KvType::F4) {
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < D; ++i) amax = fmaxf(amax, fabsf(v[i]));
        if constexpr (D == 8) {   // hd = 256: two lanes share one 16-value group
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const uint32_t sc = bk::kv4_group_scale(amax);
            const float s = bk::kv4_e4m3_value(sc);
            uint32_t w = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = bk::kv4_group_code(v[2 * i], s);
                const uint32_t hi = bk::kv4_group_code(v[2 * i + 1], s);
                w |= (lo | (hi << 4)) << (8 * i);
            }
            reinterpret_cast<uint32_t*>(row)[lane] = w;
            if ((lane & 1) == 0) row[128 + (lane >> 1)] = (uint8_t) sc;
        } else {   // D == 16, hd = 512: one lane holds one 16-value group
            const uint32_t sc = bk::kv4_group_scale(amax);
            const float s = bk::kv4_e4m3_value(sc);
            uint32_t w0 = 0, w1 = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = bk::kv4_group_code(v[2 * i], s);
                const uint32_t hi = bk::kv4_group_code(v[2 * i + 1], s);
                w0 |= (lo | (hi << 4)) << (8 * i);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t lo = bk::kv4_group_code(v[8 + 2 * i], s);
                const uint32_t hi = bk::kv4_group_code(v[8 + 2 * i + 1], s);
                w1 |= (lo | (hi << 4)) << (8 * i);
            }
            reinterpret_cast<uint2*>(row)[lane] = make_uint2(w0, w1);
            row[256 + lane] = (uint8_t) sc;
        }
    } else if (t == KvType::F8) {
        auto* p = reinterpret_cast<__nv_fp8_e4m3*>(row) + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) p[i] = __nv_fp8_e4m3(v[i]);
    } else {
        auto* p = reinterpret_cast<__half*>(row) + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) p[i] = __float2half_rn(v[i]);
    }
}

// Normalized 256-point Walsh-Hadamard transform over one warp (lane L holds dims 8*L..8*L+7).
// Orthonormal and its own inverse; zero shared memory, 3 register butterflies + 5 warp shuffles.
__device__ __forceinline__ void hadamard256_warp(float (&v)[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float a = v[i] + v[i + 1], b = v[i] - v[i + 1];
        v[i] = a;
        v[i + 1] = b;
    }
#pragma unroll
    for (int base = 0; base < 8; base += 4) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float a = v[base + j] + v[base + j + 2], b = v[base + j] - v[base + j + 2];
            v[base + j] = a;
            v[base + j + 2] = b;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j] + v[j + 4], b = v[j] - v[j + 4];
        v[j] = a;
        v[j + 4] = b;
    }
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], off);
            v[i] = hi ? (other - v[i]) : (v[i] + other);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
}

// The rotation of a head row held across the warp: lanes 0..15 hold the first half's dims, 16..31 their partners. Dim i
// (i < rot) becomes x_i cos - x_{i+h} sin, its partner x_{i+h} cos + x_i sin, the angle's cos and sin from the tables.
template <int D>
__device__ __forceinline__ void rotate(float (&x)[D], int lane, int hd, int rot, int pos, const RopeTab& t) {
    float other[D];
#pragma unroll
    for (int i = 0; i < D; ++i) other[i] = __shfl_xor_sync(0xffffffffu, x[i], 16);
    const bool hi = lane >= 16;
    const float2* lo_row = reinterpret_cast<const float2*>(t.lo) + (size_t) (pos & 255) * (hd / 2);
    const float2* hi_row = reinterpret_cast<const float2*>(t.hi) + (size_t) (pos >> 8) * (hd / 2);
#pragma unroll
    for (int i = 0; i < D; ++i) {
        const int d = (lane & 15) * D + i;   // the pair's first dim
        if (d >= rot) continue;
        const float2 a = hi_row[d], b = lo_row[d];
        const float c = a.x * b.x - a.y * b.y, s = a.y * b.x + a.x * b.y;
        x[i] = hi ? x[i] * c + other[i] * s : x[i] * c - other[i] * s;
    }
}

// ---- preparation: one warp per (row, item); items are the q heads, then the k heads, then the v heads
template <int D>
__global__ void __launch_bounds__(128) prep_kernel(Prep p, int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int lane = threadIdx.x & 31;
    const int item = blockIdx.x * 4 + (threadIdx.x >> 5), r = blockIdx.y;
    const LayerShape& sh = p.sh;
    const int nv = sh.one ? 0 : sh.n_kv;
    if (item >= (p.q_only ? sh.n_head : sh.n_head + sh.n_kv + nv) || r >= rows) return;
    const int hd = sh.hd;
    const int pos = p.pos[r];
    const SegKv& c = seg_kv(p.kv, r);
    const int64_t cell = (int64_t) pos % c.cap;
    float x[D];
    const float* src;
    const float* w = nullptr;
    int kind;   // 0 q, 1 k, 2 v
    int head;
    if (item < sh.n_head) {
        kind = 0, head = item, src = p.q + (size_t) r * p.ldq + (size_t) head * hd, w = p.q_norm;
    } else if (item < sh.n_head + sh.n_kv) {
        kind = 1, head = item - sh.n_head, src = p.k + (size_t) r * p.ldk + (size_t) head * hd, w = sh.one ? nullptr : p.k_norm;
    } else {
        kind = 2, head = item - sh.n_head - sh.n_kv, src = p.v + (size_t) r * p.ldv + (size_t) head * hd;
    }
#pragma unroll
    for (int i = 0; i < D; ++i) x[i] = src[lane * D + i];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < D; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) hd + p.eps);
#pragma unroll
    for (int i = 0; i < D; ++i) x[i] = w ? x[i] * inv * w[lane * D + i] : x[i] * inv;
    if (kind == 0 || (kind == 1 && !sh.one)) rotate<D>(x, lane, hd, sh.rot, pos, p.rope);
    if constexpr (D == 8) {
        if (p.kv_type == KvType::F4 && !sh.one && (kind == 0 || kind == 1)) hadamard256_warp(x, lane);
    }
    const int rb = kv_row_bytes(hd, p.kv_type);
    if (kind == 0) {
        float* o = p.q_out + ((size_t) r * sh.n_head + head) * hd + lane * D;
#pragma unroll
        for (int i = 0; i < D; ++i) o[i] = x[i];
    } else if (kind == 1) {
        uint8_t* dst = static_cast<uint8_t*>(c.k) + kv_row_off(c.cs, cell, sh.n_kv, head, rb);
        store_cell<D>(dst, p.kv_type, lane, x);
    } else {
        uint8_t* dst = static_cast<uint8_t*>(c.v) + kv_row_off(c.vcs, cell, sh.n_kv, head, rb);
        store_cell<D>(dst, p.kv_type, lane, x);
    }
}

// ---- decode attention: the chunks on the tensor cores (attn_mma.cu), then their merge

// grid (row * n_head): the row's chunks merged in chunk order, each chunk's weight exp(max - M) computed once.
__global__ void __launch_bounds__(128) attn_merge_kernel(Attn a, int rows, int max_chunks) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ float wt[kMaxChunks];
    __shared__ float inv_l;
    const LayerShape& sh = a.sh;
    const int hd = sh.hd;
    const int r = blockIdx.x / sh.n_head, head = blockIdx.x % sh.n_head;
    if (r >= rows) return;
    const SegKv& c = seg_kv(a.kv, r);
    const Split sp = split_of(a.pos[r], sh.window, max_chunks, c.swa_skip_lo, c.swa_skip_hi);
    const float* part = a.scratch + ((size_t) r * sh.n_head + head) * kMaxChunks * (hd + 2);
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int c = 0; c < sp.chunks; ++c) M = fmaxf(M, part[(size_t) c * (hd + 2)]);
        float L = 0.f;
        for (int c = 0; c < sp.chunks; ++c) {
            const float mc = part[(size_t) c * (hd + 2)];
            wt[c] = (mc == -INFINITY || M == -INFINITY) ? 0.f : expf(mc - M);
            L += part[(size_t) c * (hd + 2) + 1] * wt[c];
        }
        inv_l = L > 0.f ? (1.0f / L) : 0.f;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float A = 0.f;
        for (int c = 0; c < sp.chunks; ++c) A += part[(size_t) c * (hd + 2) + 2 + d] * wt[c];
        const size_t at = ((size_t) r * sh.n_head + head) * hd + d;
        if (a.act) static_cast<uint16_t*>(a.act)[at] = bk::bf16_from_f32(A * inv_l);
        else a.out[at] = A * inv_l;
    }
}

// grid (key - key0, kv head), a thread two rotary pairs: V widened, K = rope(V * k_norm), both rounded to fp16.
template <int HD>
__global__ void __launch_bounds__(HD / 4) derive_keys_kernel(SegKv kv, const float* __restrict__ k_norm, RopeTab rope, int n_kv,
                                                             int rot, KvType kv_type, __half* __restrict__ k16, __half* __restrict__ v16,
                                                             int key0) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    constexpr int H = HD / 2;
    const int key = key0 + (int) blockIdx.x, h = blockIdx.y, i = threadIdx.x * 2;
    const int rb = kv_row_bytes(HD, kv_type);
    const uint8_t* row = static_cast<const uint8_t*>(kv.k) + kv_row_off(kv.cs, key % kv.cap, n_kv, h, rb);   // the cache's cell
    const size_t od = ((size_t) blockIdx.x * n_kv + h) * HD;                                                  // k16's and v16's, end to end
    const float2* lo = reinterpret_cast<const float2*>(rope.lo) + (size_t) (key & 255) * H;
    const float2* hi = reinterpret_cast<const float2*>(rope.hi) + (size_t) (key >> 8) * H;
    float x[2], y[2];
    if (kv_type == KvType::F4) {
        const uint32_t bx = row[i >> 1];
        const float sx = bk::kv4_e4m3_value(row[H + (i >> 4)]) * 16384.0f;
        x[0] = bk::kv4_e2m1_value14(bx & 15u) * sx;
        x[1] = bk::kv4_e2m1_value14(bx >> 4) * sx;
        const int iy = i + H;
        const uint32_t by = row[iy >> 1];
        const float sy = bk::kv4_e4m3_value(row[H + (iy >> 4)]) * 16384.0f;
        y[0] = bk::kv4_e2m1_value14(by & 15u) * sy;
        y[1] = bk::kv4_e2m1_value14(by >> 4) * sy;
    } else if (kv_type == KvType::F8) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            x[c] = float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i + c]);
            y[c] = float(reinterpret_cast<const __nv_fp8_e4m3*>(row)[i + H + c]);
        }
    } else {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            x[c] = __half2float(reinterpret_cast<const __half*>(row)[i + c]);
            y[c] = __half2float(reinterpret_cast<const __half*>(row)[i + H + c]);
        }
    }
    if (v16) {
        *reinterpret_cast<__half2*>(v16 + od + i) = __floats2half2_rn(x[0], x[1]);
        *reinterpret_cast<__half2*>(v16 + od + i + H) = __floats2half2_rn(y[0], y[1]);
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const float kx = x[c] * k_norm[i + c], ky = y[c] * k_norm[i + H + c];
        if (i + c < rot) {
            const float2 p = hi[i + c], q = lo[i + c];
            const float co = p.x * q.x - p.y * q.y, si = p.y * q.x + p.x * q.y;
            x[c] = kx * co - ky * si;
            y[c] = ky * co + kx * si;
        } else {
            x[c] = kx;
            y[c] = ky;
        }
    }
    *reinterpret_cast<__half2*>(k16 + od + i) = __floats2half2_rn(x[0], x[1]);
    *reinterpret_cast<__half2*>(k16 + od + i + H) = __floats2half2_rn(y[0], y[1]);
}

void check_shape(const LayerShape& sh) {
    if ((sh.hd != 256 && sh.hd != 512) || sh.n_kv < 1 || sh.n_head % sh.n_kv || sh.n_head > kMaxHeads ||
        sh.n_head / sh.n_kv > kMaxGroup || sh.rot < 0 || sh.rot > sh.hd / 2)
        basalt::throw_invalid("gemma4 attention: unsupported shape");
}

}  // namespace

void attn_prep(const Prep& p, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(p.sh);
    const int items = p.q_only ? p.sh.n_head : p.sh.n_head + p.sh.n_kv + (p.sh.one ? 0 : p.sh.n_kv);
    const dim3 grid((unsigned) ((items + 3) / 4), (unsigned) rows);
    if (p.sh.hd == 256) bk::launch_pdl(prep_kernel<8>, grid, dim3(128), 0, (cudaStream_t) stream, p, rows);
    else bk::launch_pdl(prep_kernel<16>, grid, dim3(128), 0, (cudaStream_t) stream, p, rows);
    check("attn_prep");
}

void rope_tables(int hd, int rot, double base, int64_t positions, float* lo, float* hi) {
    const int h = hd / 2;
    for (int i = 0; i < h; ++i) {
        const double f = i < rot ? std::pow(base, -2.0 * i / hd) : 0.0;
        for (int b = 0; b < 256; ++b) {
            lo[((size_t) b * h + i) * 2] = (float) std::cos(b * f);
            lo[((size_t) b * h + i) * 2 + 1] = (float) std::sin(b * f);
        }
        for (int64_t a = 0; a < (positions + 255) / 256; ++a) {
            hi[((size_t) a * h + i) * 2] = (float) std::cos((double) (a * 256) * f);
            hi[((size_t) a * h + i) * 2 + 1] = (float) std::sin((double) (a * 256) * f);
        }
    }
}

size_t attn_scratch_floats(int rows, int n_head, int hd) { return (size_t) rows * n_head * kMaxChunks * (hd + 2); }

void derive_keys(const SegKv& kv, const float* k_norm, RopeTab rope, const LayerShape& sh, KvType kv_type, int64_t n,
                 void* k16, void* v16, void* stream, int64_t key0) {
    if (n <= 0) return;
    check_shape(sh);
    if (!sh.one || (kv_type != KvType::F16) != (v16 != nullptr)) basalt::throw_invalid("gemma4 derive_keys: not a layer whose keys are its values, or v16 against the cache type");
    if (key0 < 0 || n > kv.cap) basalt::throw_invalid("gemma4 derive_keys: keys the cache does not hold");
    const dim3 grid((unsigned) n, (unsigned) sh.n_kv);
    if (sh.hd == 256)
        bk::launch_pdl(derive_keys_kernel<256>, grid, dim3(64), 0, (cudaStream_t) stream, kv, k_norm, rope, sh.n_kv, sh.rot, kv_type,
                       (__half*) k16, (__half*) v16, (int) key0);
    else
        bk::launch_pdl(derive_keys_kernel<512>, grid, dim3(128), 0, (cudaStream_t) stream, kv, k_norm, rope, sh.n_kv, sh.rot, kv_type,
                       (__half*) k16, (__half*) v16, (int) key0);
    check("derive_keys");
}

void attn_decode(const Attn& a, int rows, void* stream) {
    if (rows <= 0) return;
    check_shape(a.sh);
    cudaStream_t st = (cudaStream_t) stream;
    const int mc = a.sh.window > 0 ? 64 : dec_max_chunks(a.sh.n_kv);
    attn_chunks(a, rows, mc, st);
    bk::launch_pdl(attn_merge_kernel, dim3((unsigned) (rows * a.sh.n_head)), dim3(128), 0, st, a, rows, mc);
    check("attn_merge");
}

}  // namespace basalt::models::gemma4
