// src/models/inkling2/kernels/attn_split.cuh - the split-slice decode kernel of attn.cu: a block takes one row, one
// key/value head and one slice, a lane a key.
#pragma once

#include "attn_common.cuh"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

template <bool FP8, bool INT8, bool SkipDeep = false, bool NVFP4 = false>
__global__ void __launch_bounds__(kWarps * 32, 2) attn_split_kernel(AttnArgs a, int z, float* __restrict__ part_ml,
                                                                 float* __restrict__ part_acc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
    const int r = blockIdx.x, g = blockIdx.y, s = blockIdx.z;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    int p, lo, n;
    row_keys(a, r, p, lo, n);
    if constexpr (SkipDeep) {
        if (n >= kMmaMinKeys) return;
    }
    const int span = span_of(n, INT8 ? c_slices : kMaxSplits);
    if (s * span >= n) return;   // past this row's slices
    const int s_lo = lo + s * span, s_hi = min(p + 1, s_lo + span);
    constexpr int kRowBytes = NVFP4 ? kKvNvfp4RowBytes : FP8 ? kHeadDim : INT8 ? kKvInt8RowBytes : kHeadDim * 2;
    constexpr int kLoads = NVFP4 ? kHeadDim / 32 : (FP8 || INT8) ? kHeadDim / 16 : kHeadDim / 8;
    const bk::WindowSegs& at = seg_table(a.seg);
    const SegCaches& sc = a.seg.c[bk::seg_of(at, r)];   // a batch window's row: its conversation's caches
    const uint8_t* kbase = static_cast<const uint8_t*>(at.n > 0 ? sc.k : a.k_cache) + (size_t) g * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(at.n > 0 ? sc.v : a.v_cache) + (size_t) g * kRowBytes;
    const bool cap_pow2 = a.cap > 0 && (a.cap & (a.cap - 1)) == 0;
    uint32_t* vrow = sm.v[w][lane];
    constexpr int kVRegs = (NVFP4 || FP8 || INT8) ? kLoads : 1;
    const auto load_k_and_v = [&](int t0, uint4 (&kr)[kLoads], uint4 (&vr)[kVRegs], float (&ks)[2], float (&vs)[2],
                                  uint2& ks4, uint2& vs4) {
        const int key = t0 + lane;
        const bool valid = key < s_hi;
        ks[0] = ks[1] = vs[0] = vs[1] = 1.f;
        ks4 = make_uint2(0, 0);
        vs4 = make_uint2(0, 0);
        const size_t cell = valid ? (size_t) wrap_cap(key, a.cap, cap_pow2) * kKvHeads * kRowBytes : 0;
        const uint4* kp = reinterpret_cast<const uint4*>(kbase + cell);
        const uint4* vp = reinterpret_cast<const uint4*>(vbase + cell);
        if (valid) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) kr[i] = __ldg(kp + i);
            if constexpr (!FP8 && !INT8 && !NVFP4) {
#pragma unroll
                for (int i = 0; i < kLoads; ++i) attn_cp16(vrow + 4 * i, vp + i, true);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            } else {
#pragma unroll
                for (int i = 0; i < kLoads; ++i) vr[i] = __ldg(vp + i);
                if constexpr (INT8) {
                    row_scales(kbase + cell, ks);
                    row_scales(vbase + cell, vs);
                } else if constexpr (NVFP4) {
                    ks4 = __ldg(reinterpret_cast<const uint2*>(kbase + cell + kHeadDim / 2));
                    vs4 = __ldg(reinterpret_cast<const uint2*>(vbase + cell + kHeadDim / 2));
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) kr[i] = make_uint4(0, 0, 0, 0);
            if constexpr (!FP8 && !INT8 && !NVFP4) {
#pragma unroll
                for (int i = 0; i < kLoads; ++i) attn_cp16(vrow + 4 * i, vbase, false);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            } else {
#pragma unroll
                for (int i = 0; i < kLoads; ++i) vr[i] = make_uint4(0, 0, 0, 0);
            }
        }
    };
    const int t_first = s_lo + w * kTile;
    uint4 kr[kLoads];
    uint4 vr[kVRegs];
    float ks[2], vs[2];
    uint2 ks4 = make_uint2(0, 0), vs4 = make_uint2(0, 0);
    if (t_first < s_hi) load_k_and_v(t_first, kr, vr, ks, vs, ks4, vs4);
    for (int i = threadIdx.x; i < kGroup * kHeadDim; i += blockDim.x)
        sm.q[i / kHeadDim][i % kHeadDim] = a.q[((size_t) r * kHeads + g * kGroup) * kHeadDim + i];
    for (int i = threadIdx.x; i < kGroup * kRel; i += blockDim.x)
        sm.rs[i / kRel][i % kRel] = a.r[((size_t) r * kHeads + g * kGroup) * kRel + i];
    __syncthreads();
    float m[kGroup], l[kGroup], acc[kGroup][4];
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.f;
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[h][u] = 0.f;
    }
    for (int t0 = t_first; t0 < s_hi; t0 += kUnit) {
        const int key = t0 + lane;
        const bool valid = key < s_hi;
        if (t0 != t_first) load_k_and_v(t0, kr, vr, ks, vs, ks4, vs4);
        float sc[kGroup] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            if constexpr (NVFP4) {
                float f[32];
                unpack32_nvfp4(kr[i], nvfp4_sc2(ks4, i), f);
#pragma unroll
                for (int d = 0; d < 32; ++d)
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][32 * i + d], f[d], sc[h]);
            } else if constexpr (FP8 || INT8) {
                float f[16];
                if constexpr (FP8) unpack16_fp8(kr[i], f);
                else unpack16_int8(kr[i], ks[i / 4], f);
#pragma unroll
                for (int d = 0; d < 16; ++d)
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][16 * i + d], f[d], sc[h]);
            } else {
                float f[8];
                unpack8_f16(kr[i], f);
#pragma unroll
                for (int d = 0; d < 8; ++d)
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[h][8 * i + d], f[d], sc[h]);
            }
        }
        const int dist = p - key;
        const bool has_rel = valid && dist < kExtent;
        float b_acc[kGroup] = {0.f, 0.f, 0.f};
        if (has_rel) {
#pragma unroll
            for (int i = 0; i < kRel; ++i) {
                const float tv = __ldg(a.rel_table + i * kExtent + dist);
#pragma unroll
                for (int h = 0; h < kGroup; ++h) b_acc[h] = fmaf(sm.rs[h][i], tv, b_acc[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < kGroup; ++h) sc[h] = valid ? sc[h] * a.scale + b_acc[h] : -INFINITY;
        // NVFP4, INT8 and FP8 convert V into sm.v[w][lane]; FP16 V is already streaming via cp.async
        if constexpr (NVFP4) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                unsigned s0_h2, s1_h2;
                nvfp4_sc2_h2(nvfp4_sc2(vs4, i), s0_h2, s1_h2);
                *reinterpret_cast<uint4*>(vrow + 16 * i + 0) = decode8_nvfp4_h2(vr[i].x, s0_h2);
                *reinterpret_cast<uint4*>(vrow + 16 * i + 4) = decode8_nvfp4_h2(vr[i].y, s0_h2);
                *reinterpret_cast<uint4*>(vrow + 16 * i + 8) = decode8_nvfp4_h2(vr[i].z, s1_h2);
                *reinterpret_cast<uint4*>(vrow + 16 * i + 12) = decode8_nvfp4_h2(vr[i].w, s1_h2);
            }
        } else if constexpr (INT8) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                uint32_t h[8];
                unpack16_int8_h2(vr[i], __float2half2_rn(vs[i / 4]), h);
#pragma unroll
                for (int d = 0; d < 8; ++d) vrow[8 * i + d] = h[d];
            }
        } else if constexpr (FP8) {
#pragma unroll
            for (int i = 0; i < kLoads; ++i) {
                const uint4 u = vr[i];
                const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (ww[j] & 0xFFFFu), __NV_E4M3);
                    const __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (ww[j] >> 16), __NV_E4M3);
                    vrow[8 * i + 2 * j + 0] = (uint32_t) h0.x | ((uint32_t) h0.y << 16);
                    vrow[8 * i + 2 * j + 1] = (uint32_t) h1.x | ((uint32_t) h1.y << 16);
                }
            }
        }
        // the online softmax over the tile (overlaps with in-flight FP16 V cp.async)
        float pr[kGroup];
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            const float mt = warp_max(sc[h]);
            const float mn = fmaxf(m[h], mt);
            const float corr = m[h] == -INFINITY ? 0.f : expf(m[h] - mn);
            pr[h] = sc[h] == -INFINITY ? 0.f : expf(sc[h] - mn);
            l[h] = l[h] * corr + warp_sum(pr[h]);
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[h][u] *= corr;
            m[h] = mn;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (!FP8 && !INT8 && !NVFP4) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        __syncwarp();
        for (int j = 0; j < kTile; ++j) {
            const uint2 u = *reinterpret_cast<const uint2*>(&sm.v[w][j][lane * 2]);
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
            const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float pj = __shfl_sync(0xffffffffu, pr[h], j);
                acc[h][0] = fmaf(pj, v01.x, acc[h][0]);
                acc[h][1] = fmaf(pj, v01.y, acc[h][1]);
                acc[h][2] = fmaf(pj, v23.x, acc[h][2]);
                acc[h][3] = fmaf(pj, v23.y, acc[h][3]);
            }
        }
        __syncwarp();
    }
    // the four warps' parts of this slice, merged in warp order
#pragma unroll
    for (int h = 0; h < kGroup; ++h) {
        if (lane == 0) {
            sm.m[w][h] = m[h];
            sm.l[w][h] = l[h];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) sm.acc[w][h][lane * 4 + u] = acc[h][u];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kGroup * kHeadDim; i += blockDim.x) {
        const int h = i / kHeadDim, d = i % kHeadDim;
        float mm = -INFINITY;
        for (int ww = 0; ww < kWarps; ++ww) mm = fmaxf(mm, sm.m[ww][h]);
        float ll = 0.f, aa = 0.f;
        for (int ww = 0; ww < kWarps; ++ww) {
            if (sm.m[ww][h] == -INFINITY) continue;
            const float f = expf(sm.m[ww][h] - mm);
            ll = fmaf(sm.l[ww][h], f, ll);
            aa = fmaf(sm.acc[ww][h][d], f, aa);
        }
        const size_t slot = ((size_t) r * kHeads + g * kGroup + h) * z + s;
        part_acc[slot * kHeadDim + d] = aa;
        if (d == 0) {
            part_ml[slot * 2] = mm;
            part_ml[slot * 2 + 1] = ll;
        }
    }
}

}  // namespace
}  // namespace basalt::models::inkling2
