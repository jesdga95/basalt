// src/kernels/cuda/mxfp4_cpasync.cuh - cp.async shared-memory MXFP4 grouped expert decode kernels.
//
// Gate/up double-buffers 32-block (544-byte) weight slices with a 16-block (272-byte) tail alongside shared-memory
// q8_1 activations across 2 rows per warp. Down stages 16 contiguous weight rows and a chunk of q8_1 activations per
// block, then scores 2 rows per warp. Every lane executes the same call indices and warp reduction tree as
// row_dot_multi, preserving bitwise identity.
#pragma once

#include "iq_kernels_down.cuh"

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

// a plain copy where async copies are unavailable; the buffers are per warp, so a warp barrier waits for them
__device__ __forceinline__ void mxfp4_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint4*>(smem_ptr) = *static_cast<const uint4*>(glob_ptr);
#else
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(glob_ptr));
#endif
}

__device__ __forceinline__ void mxfp4_cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N>
__device__ __forceinline__ void mxfp4_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    __syncwarp();
#else
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

struct Mxfp4Q8Half {
    int q0, q1, q4, q5;
    float d;
};

__device__ __forceinline__ Mxfp4Q8Half mxfp4_load_q8_half(const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    Mxfp4Q8Half r;
    r.q0 = __ldg(q8 + 0);
    r.q1 = __ldg(q8 + 1);
    r.q4 = __ldg(q8 + 4);
    r.q5 = __ldg(q8 + 5);
    r.d = __low2float(__ldg(&bq8_1->ds));
    return r;
}

__device__ __forceinline__ Mxfp4Q8Half mxfp4_load_q8_half_smem(const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    Mxfp4Q8Half r;
    r.q0 = q8[0];
    r.q1 = q8[1];
    r.q4 = q8[4];
    r.q5 = q8[5];
    r.d = __low2float(bq8_1->ds);
    return r;
}

__device__ __forceinline__ float mxfp4_apply_q8_half(const Split<39>::W& w, const Mxfp4Q8Half& x) {
    int sumi = 0;
    sumi = ggml_cuda_dp4a(w.v[0].x, x.q0, sumi);
    sumi = ggml_cuda_dp4a(w.v[0].y, x.q4, sumi);
    sumi = ggml_cuda_dp4a(w.v[1].x, x.q1, sumi);
    sumi = ggml_cuda_dp4a(w.v[1].y, x.q5, sumi);
    return (w.dw * x.d) * sumi;
}

template<bool Staged = false, bool Paired = false>
__device__ __forceinline__ Split<39>::W mxfp4_load_smem(const uint8_t* __restrict__ s_base, int kbx_local, int iqs) {
    const int blk_off = kbx_local * 17;
    const uint8_t e = s_base[blk_off];
    const int p_off = blk_off + 1 + 4 * iqs;
    const unsigned rem = static_cast<unsigned>(p_off & 3);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_base + (p_off & ~3));
    int q0, q1;
    if constexpr (Staged) {
        // Every pair takes the same two shifts; guard wp[2] so an aligned final pair never reads past the row.
        const uint32_t sh = rem * 8u;
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = rem ? wp[2] : 0u;
        q0 = static_cast<int>(__funnelshift_r(w0, w1, sh));
        q1 = static_cast<int>(__funnelshift_r(w1, w2, sh));
    } else if (rem == 0u) {
        q0 = static_cast<int>(wp[0]);
        q1 = static_cast<int>(wp[1]);
    } else {
        const uint32_t sh = rem * 8u;
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        q0 = static_cast<int>(__funnelshift_r(w0, w1, sh));
        q1 = static_cast<int>(__funnelshift_r(w1, w2, sh));
    }
    Split<39>::W r;
    if constexpr (Paired) {
        r.v[0] = mx4_signed_pair(static_cast<uint32_t>(q0));
        r.v[1] = mx4_signed_pair(static_cast<uint32_t>(q1));
    } else {
        r.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
        r.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    }
    r.dw = mxfp4_scale(e);
    return r;
}

constexpr int kGuEnt = GRP_NC;
static_assert(GU_ROWS == 8);
static_assert(kGuEnt <= 8);

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_gu_rows2_pass32(const uint8_t* __restrict__ wr0, const uint8_t* __restrict__ wr1,
                                                      bool valid_warp, uint8_t* __restrict__ sw_w,
                                                      block_q8_1* __restrict__ sxq, int xb,
                                                      const block_q8_1* __restrict__ xq, int my_x_off, int n,
                                                      int warp, int lane, float* __restrict__ dst, int e,
                                                      int64_t n_ff, int r0) {
    constexpr int kXqPassU4 = (32 * static_cast<int>(sizeof(block_q8_1))) / 16;   // 72
    constexpr int kXqHalfU4 = (16 * static_cast<int>(sizeof(block_q8_1))) / 16;   // 36
    const int kbx_l = lane >> 1;
    const int iqs = (lane & 1) << 1;
    const int n_passes32 = xb >> 5;
    const bool has_tail16 = (xb & 16) != 0;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s0[c] = 0.0f;
        s1[c] = 0.0f;
    }

    auto issue32 = [&](int stage, int p) {
        if (valid_warp) {
            uint8_t* ds = sw_w + stage * 1088;
            const size_t po = static_cast<size_t>(p) * 544;
            mxfp4_cp_async_ca_16(ds + lane * 16, wr0 + po + lane * 16);
            if (lane < 2) mxfp4_cp_async_ca_16(ds + (lane + 32) * 16, wr0 + po + (lane + 32) * 16);
            mxfp4_cp_async_ca_16(ds + 544 + lane * 16, wr1 + po + lane * 16);
            if (lane < 2) mxfp4_cp_async_ca_16(ds + 544 + (lane + 32) * 16, wr1 + po + (lane + 32) * 16);
        }
        if (warp < n) {
            const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(xq + my_x_off + p * 32);
            uint8_t* xdst = reinterpret_cast<uint8_t*>(sxq + (stage * kGuEnt + warp) * 32);
            mxfp4_cp_async_ca_16(xdst + lane * 16, xsrc + lane * 16);
            mxfp4_cp_async_ca_16(xdst + (lane + 32) * 16, xsrc + (lane + 32) * 16);
            if (lane < kXqPassU4 - 64) mxfp4_cp_async_ca_16(xdst + (lane + 64) * 16, xsrc + (lane + 64) * 16);
        }
        mxfp4_cp_async_commit();
    };

    auto apply16 = [&](const uint8_t* ss0, const uint8_t* ss1, const block_q8_1* sx_base) {
        const Split<39>::W w0 = mxfp4_load_smem<true, true>(ss0, kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem<true, true>(ss1, kbx_l, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = mxfp4_load_q8_half_smem(sx_base + c * 32 + kbx_l, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    };

    if (n_passes32 > 0) {
        issue32(0, 0);
#pragma unroll 1
        for (int p = 0; p < n_passes32; ++p) {
            const int cur = p & 1;
            const int nxt = cur ^ 1;
            if (p + 1 < n_passes32) {
                issue32(nxt, p + 1);
                mxfp4_cp_async_wait<1>();
            } else {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
            if (valid_warp) {
                const uint8_t* ss = sw_w + cur * 1088;
                const block_q8_1* sx = sxq + cur * kGuEnt * 32;
                apply16(ss, ss + 544, sx);
                apply16(ss + 272, ss + 544 + 272, sx + 16);
            }
            __syncthreads();
        }
    }
    if (has_tail16) {
        const int p16 = n_passes32 * 2;
        if (valid_warp) {
            const size_t po = static_cast<size_t>(p16) * 272;
            if (lane < 17) mxfp4_cp_async_ca_16(sw_w + lane * 16, wr0 + po + lane * 16);
            if (lane < 17) mxfp4_cp_async_ca_16(sw_w + 544 + lane * 16, wr1 + po + lane * 16);
        }
        if (warp < n) {
            const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(xq + my_x_off + p16 * 16);
            uint8_t* xdst = reinterpret_cast<uint8_t*>(sxq + warp * 32);
            mxfp4_cp_async_ca_16(xdst + lane * 16, xsrc + lane * 16);
            if (lane < kXqHalfU4 - 32) mxfp4_cp_async_ca_16(xdst + (lane + 32) * 16, xsrc + (lane + 32) * 16);
        }
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();
        if (valid_warp) apply16(sw_w, sw_w + 544, sxq);
        __syncthreads();
    }
    if (valid_warp) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const float v0 = warp_sum(s0[c]);
                const float v1 = warp_sum(s1[c]);
                if (lane == 0) dst[static_cast<size_t>(e + c) * n_ff + r0 + 0] = v0;
                if (lane == 1) dst[static_cast<size_t>(e + c) * n_ff + r0 + 1] = v1;
            }
        }
    }
}

__device__ __forceinline__ void mxfp4_gu_cpasync_stage(int bx, int by, int gy, int warp, int lane,
                                                       uint8_t* __restrict__ sw, block_q8_1* __restrict__ sxq,
                                                       const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                       float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (ng <= gy) pdl_launch_dependents();
    if (by >= ng) return;
    const int blk_row0 = bx * 2 * GU_ROWS;
    if (blk_row0 >= 2 * L.n_ff) return;
    const int row0 = blk_row0 + warp * 2;
    const bool valid_warp = row0 < 2 * L.n_ff;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - static_cast<int>(L.n_ff) : row0;
    const size_t w_off = valid_warp ? ((is_up ? L.up_off : 0) + static_cast<size_t>(r0) * L.gu_row) : 0;
    const int xb = static_cast<int>(L.n_embd / 32);
    uint8_t* sw_w = sw + warp * 2176;
    float* dst = is_up ? up : gate;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr0 = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        const uint8_t* wr1 = wr0 + L.gu_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += kGuEnt) {
            const int n = min(kGuEnt, e1 - e);
            const int my_x_off = warp < n ? ent_tok[e + warp] * xb : 0;
            if (n == 1) {
                mxfp4_gu_rows2_pass32<1, true>(wr0, wr1, valid_warp, sw_w, sxq, xb, xq, my_x_off, 1, warp, lane,
                                               dst, e, L.n_ff, r0);
            } else if (n == 2) {
                mxfp4_gu_rows2_pass32<2, true>(wr0, wr1, valid_warp, sw_w, sxq, xb, xq, my_x_off, 2, warp, lane,
                                               dst, e, L.n_ff, r0);
            } else {
                mxfp4_gu_rows2_pass32<kGuEnt, false>(wr0, wr1, valid_warp, sw_w, sxq, xb, xq, my_x_off, n, warp,
                                                     lane, dst, e, L.n_ff, r0);
            }
        }
    }
}

constexpr int kDownEnt = 4;

template<int NFF_BLKS, int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_down_rows2_smem(const uint8_t* __restrict__ s_row0,
                                                      const uint8_t* __restrict__ s_row1,
                                                      const block_q8_1* __restrict__ shq, int n, int lane,
                                                      const int32_t* __restrict__ ent_dst, int e, int64_t n_embd,
                                                      int r0, float* __restrict__ out) {
    constexpr int kFullPasses = NFF_BLKS / 16;
    constexpr int kRemBlks = NFF_BLKS % 16;
    const int kbx0 = lane >> 1;
    const int iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s0[c] = 0.0f;
        s1[c] = 0.0f;
    }
    auto step = [&](int kbx) {
        const Split<39>::W w0 = mxfp4_load_smem<true, true>(s_row0, kbx, iqs);
        const Split<39>::W w1 = mxfp4_load_smem<true, true>(s_row1, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = mxfp4_load_q8_half_smem(shq + c * NFF_BLKS + kbx, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    };
#pragma unroll 1
    for (int p = 0; p < kFullPasses; ++p) step(p * 16 + kbx0);
    if constexpr (kRemBlks > 0) {
        if (kbx0 < kRemBlks) step(kFullPasses * 16 + kbx0);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            const size_t dst_base = static_cast<size_t>(ent_dst[e + c]) * n_embd + r0;
            if (lane == 0) out[dst_base + 0] = v0;
            if (lane == 1) out[dst_base + 1] = v1;
        }
    }
}

template<int NFF_BLKS, bool DEP>
__device__ __forceinline__ void mxfp4_down_cpasync_stage(int bx, int by, int gy, int warp, int lane,
                                                         uint8_t* __restrict__ sw, block_q8_1* __restrict__ shq,
                                                         const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_dst,
                                                         const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                         float* __restrict__ out) {
    static_assert(NFF_BLKS % 8 == 0);
    constexpr int kRowB = NFF_BLKS * 17;
    constexpr int kBlkU4 = (16 * kRowB) / 16;
    constexpr int kHqEntU4 = (NFF_BLKS * static_cast<int>(sizeof(block_q8_1))) / 16;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int tid = warp * 32 + lane;
    const int blk_row0 = bx * 16;
    const int nr = min(16, static_cast<int>(L.n_embd) - blk_row0);
    const size_t blk_w_off = L.down_off + static_cast<size_t>(blk_row0) * L.d_row;

    auto issue_weights = [&](const uint8_t* src) {
        if (nr == 16) {
            constexpr int kFull = kBlkU4 / 256;
            constexpr int kRem = kBlkU4 % 256;
#pragma unroll
            for (int i = 0; i < kFull; ++i) {
                const int u = i * 256 + tid;
                mxfp4_cp_async_ca_16(sw + u * 16, src + u * 16);
            }
            if constexpr (kRem > 0) {
                if (tid < kRem) {
                    const int u = kFull * 256 + tid;
                    mxfp4_cp_async_ca_16(sw + u * 16, src + u * 16);
                }
            }
        } else {
            const int nu4 = (nr * kRowB) / 16;
            for (int u = tid; u < nu4; u += 256) mxfp4_cp_async_ca_16(sw + u * 16, src + u * 16);
        }
        mxfp4_cp_async_commit();
    };

    auto issue_hq = [&](int e, int n) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(hq + static_cast<size_t>(e) * NFF_BLKS);
        uint8_t* dst = reinterpret_cast<uint8_t*>(shq);
        const int nu4 = n * kHqEntU4;
        for (int u = tid; u < nu4; u += 256) mxfp4_cp_async_ca_16(dst + u * 16, src + u * 16);
        mxfp4_cp_async_commit();
    };

    if constexpr (DEP) {
        if (nr > 0) issue_weights(reinterpret_cast<const uint8_t*>(grp_ptr[by]) + blk_w_off);
        pdl_wait();
        pdl_launch_dependents();
    }
    if (nr <= 0) return;
    const int r0 = blk_row0 + warp * 2;
    const bool valid_warp = r0 < L.n_embd;
    const uint8_t* s_row0 = sw + (warp * 2 + 0) * kRowB;
    const uint8_t* s_row1 = sw + (warp * 2 + 1) * kRowB;

    for (int g = by; g < ng; g += gy) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) {
            if constexpr (DEP) {
                if (g == by) {
                    mxfp4_cp_async_wait<0>();
                    __syncthreads();
                }
            }
            continue;
        }
        if (!DEP || g != by) {
            issue_weights(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + blk_w_off);
        }
        for (int e = e0; e < e1; e += kDownEnt) {
            const int n = min(kDownEnt, e1 - e);
            if (e > e0) __syncthreads();
            issue_hq(e, n);
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if (valid_warp) {
                if (n == 1) {
                    mxfp4_down_rows2_smem<NFF_BLKS, 1, true>(s_row0, s_row1, shq, 1, lane, ent_dst, e, L.n_embd, r0, out);
                } else if (n == 2) {
                    mxfp4_down_rows2_smem<NFF_BLKS, 2, true>(s_row0, s_row1, shq, 2, lane, ent_dst, e, L.n_embd, r0, out);
                } else {
                    mxfp4_down_rows2_smem<NFF_BLKS, kDownEnt, false>(s_row0, s_row1, shq, n, lane, ent_dst, e, L.n_embd, r0, out);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 3) native_gu_mxfp4_cpasync_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[8 * 2 * 1088];
    __shared__ alignas(16) block_q8_1 sxq[2 * kGuEnt * 32];
    mxfp4_gu_cpasync_stage(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(gridDim.y),
                           static_cast<int>(threadIdx.x >> 5), static_cast<int>(threadIdx.x & 31), sw, sxq, grp_ptr,
                           grp_start, n_groups, ent_tok, xq, L, gate, up);
}

template<int NFF_BLKS, bool DEP = false>
__global__ void __launch_bounds__(256, 3) native_down_mxfp4_cpasync_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    NativeExpertLayout L, float* __restrict__ out) {
    __shared__ alignas(16) uint8_t sw[16 * NFF_BLKS * 17];
    __shared__ alignas(16) block_q8_1 shq[kDownEnt * NFF_BLKS];
    mxfp4_down_cpasync_stage<NFF_BLKS, DEP>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                            static_cast<int>(gridDim.y), static_cast<int>(threadIdx.x >> 5),
                                            static_cast<int>(threadIdx.x & 31), sw, shq, grp_ptr, grp_start, n_groups,
                                            ent_dst, hq, L, out);
}

// MXFP4 gate/up rows of 24 blocks (n_embd 768): a row is 408 bytes, so an even row and the next are 816 bytes from a
// 16-byte boundary (51 cp.async copies). Lane l takes calls l and l + 32 of each row (blocks l / 2 and 16 + l / 2, the
// second for l < 16), in row_dot_multi's order and warp tree, so the bits are native_gu_multi_kernel's.
__device__ __forceinline__ void mxfp4_pair24_copy(const uint8_t* __restrict__ wpair, uint8_t* __restrict__ sw, int lane) {
    for (int u = lane; u < 51; u += 32) mxfp4_cp_async_ca_16(sw + u * 16, wpair + u * 16);
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_gu_pair24(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xq,
                                                const int (&off)[NC], int n, int lane, float* __restrict__ dst, int e,
                                                int64_t n_ff, int r0) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int kbx = p * 16 + kbx_l;
        if (kbx < 24) {
            const Split<39>::W w0 = mxfp4_load_smem(sw, kbx, iqs);
            const Split<39>::W w1 = mxfp4_load_smem(sw + 408, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (EXACT_N || c < n) {
                    const Mxfp4Q8Half xh = mxfp4_load_q8_half(xq + off[c] + kbx, iqs);
                    s0[c] += mxfp4_apply_q8_half(w0, xh);
                    s1[c] += mxfp4_apply_q8_half(w1, xh);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            if (lane == 0) dst[static_cast<size_t>(e + c) * n_ff + r0 + 0] = v0;
            if (lane == 1) dst[static_cast<size_t>(e + c) * n_ff + r0 + 1] = v1;
        }
    }
}

// A warp a pair of rows (GU_ROWS pairs a block), the groups strided by gridDim.y as native_gu_mxfp4_cpasync_kernel.
__global__ void __launch_bounds__(256) native_gu_mxfp4_pair24_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[GU_ROWS * 816];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int ng = *n_groups;
    if (ng <= (int) gridDim.y) pdl_launch_dependents();   // one pass of groups, as native_gu_multi_kernel<.., KC>
    if ((int) blockIdx.y >= ng) return;
    const int row0 = 2 * ((int) blockIdx.x * GU_ROWS + warp);
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - static_cast<int>(L.n_ff) : row0;
    const size_t w_off = (is_up ? L.up_off : 0) + static_cast<size_t>(r0) * L.gu_row;
    const int xb = static_cast<int>(L.n_embd / 32);
    uint8_t* sw_w = sw + warp * 816;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncwarp();
        mxfp4_pair24_copy(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off, sw_w, lane);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncwarp();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                mxfp4_gu_pair24<1, true>(sw_w, xq, off1, 1, lane, dst, e, L.n_ff, r0);
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                mxfp4_gu_pair24<GRP_NC, false>(sw_w, xq, off, n, lane, dst, e, L.n_ff, r0);
            }
        }
    }
}

inline bool mxfp4_gu_pair24_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd == 768 && L.gu_row == 408 && L.n_ff % 2 == 0 &&
           L.up_off % 16 == 0 && L.bytes % 16 == 0;
}

inline bool mxfp4_gu_cpasync_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd >= 512 && L.n_embd % 512 == 0 && L.n_ff % 2 == 0 &&
           L.gu_row % 16 == 0 && L.up_off % 16 == 0 && L.bytes % 16 == 0;
}

inline bool mxfp4_down_cpasync_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && (L.n_ff == 2304 || L.n_ff == 2048) && L.n_embd % 2 == 0 && L.down_off % 16 == 0 &&
           L.bytes % 16 == 0;
}

}  // namespace
}  // namespace basalt::kernels
