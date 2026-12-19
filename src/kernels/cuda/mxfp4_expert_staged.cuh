// src/kernels/cuda/mxfp4_expert_staged.cuh - the MXFP4 expert kernels of the latent 768, n_ff 4096 shape
// that stage their weight rows in shared memory by cp.async.
//
// The arithmetic is mxfp4_gu_pair24's and row_dot_multi's, in the same order, so the bits are those of the kernels they
// replace: gate/up stages four rows per warp and the block's q8_1 activations with branchless padded shared loads, and
// down double-buffers per-warp row slices across slices and groups while reading q8_1 activations through L1.
#pragma once

#include "mxfp4_cpasync.cuh"
#include "iq_kernels_quant.cuh"

namespace basalt::kernels {
namespace {

constexpr int kStNff = 4096;                    // the down row's inputs
constexpr int kStDnBytes = (kStNff / 32) * 17;  // a down row: 128 blocks of 17 bytes
constexpr int kStDown2rNc = 4;                  // columns per pass in the two-row down kernel

// mxfp4_gu_pair24 with the activation blocks in shared memory (plain loads: __ldg is for global memory).
__device__ __forceinline__ Mxfp4Q8Half st_load_q8_half(const block_q8_1* __restrict__ bq8_1, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(bq8_1->qs) + iqs;
    Mxfp4Q8Half r;
    r.q0 = q8[0];
    r.q1 = q8[1];
    r.q4 = q8[4];
    r.q5 = q8[5];
    r.d = __low2float(bq8_1->ds);
    return r;
}

// Branchless MXFP4 block decode from a shared-memory slice that has at least 4 zeroed pad bytes past its end.
__device__ __forceinline__ Split<39>::W mxfp4_load_smem_padded(const uint8_t* __restrict__ s_base, int kbx_local,
                                                               int iqs) {
    const int blk_off = kbx_local * 17;
    const uint8_t e = s_base[blk_off];
    const int p_off = blk_off + 1 + 4 * iqs;
    const unsigned sh = static_cast<unsigned>(p_off & 3) * 8u;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_base + (p_off & ~3));
    const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
    const int q0 = static_cast<int>(__funnelshift_r(w0, w1, sh));
    const int q1 = static_cast<int>(__funnelshift_r(w1, w2, sh));
    Split<39>::W r;
    r.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
    r.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    r.dw = mxfp4_scale(e);
    return r;
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_gu_pair24(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xs, int n,
                                             int lane, float* __restrict__ dst, int stride, int row) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
    {
        const Split<39>::W w0 = mxfp4_load_smem_padded(sw, kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem_padded(sw + 408, kbx_l, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx_l, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    }
    if (kbx_l < 8) {
        const int kbx = 16 + kbx_l;
        const Split<39>::W w0 = mxfp4_load_smem_padded(sw, kbx, iqs);
        const Split<39>::W w1 = mxfp4_load_smem_padded(sw + 408, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            const float v0 = warp_sum(s0[c]);
            const float v1 = warp_sum(s1[c]);
            if (lane == 0) dst[(size_t) c * stride + row + 0] = v0;
            if (lane == 1) dst[(size_t) c * stride + row + 1] = v1;
        }
    }
}

// The up rows alone as native_gu_mxfp4_pair24_kernel (Lg: a gateless expert's two halves), a warp four rows (two pairs,
// both copies in flight) and the block's entries' activations staged in parallel without division.
__global__ void __launch_bounds__(256) native_gu_staged_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    static_assert(GRP_NC <= 8);
    constexpr int kSlot = 1648;   // 4 * 408 + 16 pad for branchless funnelshift on the last block
    __shared__ alignas(16) uint8_t sw[8 * kSlot];
    __shared__ alignas(16) uint8_t sx[GRP_NC * 24 * 36];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int R0 = 32 * (int) blockIdx.x + 4 * warp;   // the warp's first row of the 2 * n_ff
    const bool is_up = R0 >= L.n_ff;
    const int r0 = is_up ? R0 - (int) L.n_ff : R0;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    float* dst = is_up ? up : gate;
    uint8_t* sw_w = sw + warp * kSlot;
    if (lane == 0) *reinterpret_cast<uint32_t*>(sw_w + 1632) = 0u;
    const int x_slot = static_cast<int>(threadIdx.x >> 6);
    const int x_u = static_cast<int>(threadIdx.x & 63);
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;
        if (g != (int) blockIdx.y) __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        mxfp4_cp_async_ca_16(sw_w + (0 * 32 + lane) * 16, src + (0 * 32 + lane) * 16);
        mxfp4_cp_async_ca_16(sw_w + (1 * 32 + lane) * 16, src + (1 * 32 + lane) * 16);
        mxfp4_cp_async_ca_16(sw_w + (2 * 32 + lane) * 16, src + (2 * 32 + lane) * 16);
        if (lane < 6) mxfp4_cp_async_ca_16(sw_w + (96 + lane) * 16, src + (96 + lane) * 16);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (e != e0) __syncthreads();
            if (x_u < 54) {
                if (x_slot < n) {
                    const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + x_slot] * 24);
                    mxfp4_cp_async_ca_16(sx + x_slot * 864 + x_u * 16, xp + x_u * 16);
                }
                if (x_slot + 4 < n) {
                    const uint8_t* xp = reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + x_slot + 4] * 24);
                    mxfp4_cp_async_ca_16(sx + (x_slot + 4) * 864 + x_u * 16, xp + x_u * 16);
                }
            }
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(sx);
            float* d = dst + (size_t) e * L.n_ff + r0;
            if (n == 1) {
                st_gu_pair24<1, true>(sw_w, xs, 1, lane, d, (int) L.n_ff, 0);
                st_gu_pair24<1, true>(sw_w + 816, xs, 1, lane, d, (int) L.n_ff, 2);
            } else if (n == 2) {
                st_gu_pair24<2, true>(sw_w, xs, 2, lane, d, (int) L.n_ff, 0);
                st_gu_pair24<2, true>(sw_w + 816, xs, 2, lane, d, (int) L.n_ff, 2);
            } else {
#pragma unroll 1
                for (int pi = 0; pi < 2; ++pi)
                    st_gu_pair24<GRP_NC, false>(sw_w + pi * 816, xs, n, lane, d, (int) L.n_ff, 2 * pi);
            }
        }
    }
}

__device__ __forceinline__ void st_down_2r_copy32(uint8_t* d, const uint8_t* p0, const uint8_t* p1, int lane) {
    constexpr int kRowS = 32 * 17 + 16;   // 560 bytes per row slice (544 + 16 pad)
    mxfp4_cp_async_ca_16(d + lane * 16, p0 + lane * 16);
    mxfp4_cp_async_ca_16(d + kRowS + lane * 16, p1 + lane * 16);
    if (lane < 4) {
        const int u = 32 + (lane & 1);
        const uint8_t* sp = (lane < 2) ? (p0 + u * 16) : (p1 + u * 16);
        uint8_t* dp = (lane < 2) ? (d + u * 16) : (d + kRowS + u * 16);
        mxfp4_cp_async_ca_16(dp, sp);
    }
    mxfp4_cp_async_commit();
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_down_2r_dot32(const uint8_t* __restrict__ src0, const uint8_t* __restrict__ src1,
                                                 uint8_t* __restrict__ sw_w, const block_q8_1* __restrict__ hq, int e,
                                                 int n, int lane, float (&s0)[NC], float (&s1)[NC], bool preloaded,
                                                 const uint8_t* __restrict__ next0, const uint8_t* __restrict__ next1) {
    constexpr int kRowB = 32 * 17;
    constexpr int kRowS = kRowB + 16;
    constexpr int kSlot = 2 * kRowS;
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
    if (!preloaded) st_down_2r_copy32(sw_w, src0, src1, lane);

    auto run_pass = [&](int p) {
        const int cur = p & 1;
        const int nxt = cur ^ 1;
        if (p + 1 < 4) {
            st_down_2r_copy32(sw_w + nxt * kSlot, src0 + (p + 1) * kRowB, src1 + (p + 1) * kRowB, lane);
            mxfp4_cp_async_wait<1>();
        } else if (next0 != nullptr) {
            st_down_2r_copy32(sw_w, next0, next1, lane);
            mxfp4_cp_async_wait<1>();
        } else {
            mxfp4_cp_async_wait<0>();
        }
        __syncwarp();
        const uint8_t* ss = sw_w + cur * kSlot;
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int kbx_loc = sub * 16 + kbx_l;
            const int kbx = p * 32 + kbx_loc;
            const Split<39>::W w0 = mxfp4_load_smem_padded(ss, kbx_loc, iqs);
            const Split<39>::W w1 = mxfp4_load_smem_padded(ss + kRowS, kbx_loc, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (EXACT_N || c < n) {
                    const Mxfp4Q8Half xh = mxfp4_load_q8_half(hq + (size_t) (e + c) * 128 + kbx, iqs);
                    s0[c] += mxfp4_apply_q8_half(w0, xh);
                    s1[c] += mxfp4_apply_q8_half(w1, xh);
                }
            }
        }
        __syncwarp();
    };

    if constexpr (EXACT_N) {
#pragma unroll
        for (int p = 0; p < 4; ++p) run_pass(p);
    } else {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) run_pass(p);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s0[c] = warp_sum(s0[c]);
            s1[c] = warp_sum(s1[c]);
        }
    }
}

// Two-rows-per-warp sliced down kernel (n_ff 4096, four 32-block slices double-buffered per warp), pipelining weight
// copies across slices and groups while sharing each L1-cached q8_1 activation block across two adjacent output rows.
template<bool DEP>
__global__ void __launch_bounds__(256) native_down_staged_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_dst,
                                                                 const block_q8_1* __restrict__ hq,
                                                                 NativeExpertLayout L, float* __restrict__ out) {
    constexpr int kRowB = 32 * 17;
    constexpr int kRowS = kRowB + 16;
    constexpr int kSlot = 2 * kRowS;
    __shared__ alignas(16) uint8_t sw[8 * 2 * kSlot];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = 2 * ((int) blockIdx.x * 8 + warp);
    if constexpr (DEP) {
        pdl_wait();
        pdl_launch_dependents();
    }
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng || r0 >= L.n_embd) return;
    uint8_t* sw_w = sw + warp * (2 * kSlot);
    if (lane < 4) *reinterpret_cast<uint32_t*>(sw_w + (lane >> 1) * kSlot + (lane & 1) * kRowS + kRowB) = 0u;
    const size_t w_off0 = L.down_off + (size_t) r0 * L.d_row;

    {
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(grp_ptr[blockIdx.y]) + w_off0;
        st_down_2r_copy32(sw_w, p0, p0 + L.d_row, lane);
    }
    bool pre = true;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) {
            if (pre) {
                mxfp4_cp_async_wait<0>();
                pre = false;
            }
            continue;
        }
        const uint8_t* src0 = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off0;
        const uint8_t* src1 = src0 + L.d_row;
        const int gn = g + (int) gridDim.y;
        const uint8_t* n0 = gn < ng ? (reinterpret_cast<const uint8_t*>(grp_ptr[gn]) + w_off0) : nullptr;
        const uint8_t* n1 = gn < ng ? (n0 + L.d_row) : nullptr;
        for (int e = e0; e < e1; e += kStDown2rNc) {
            const int n = min(kStDown2rNc, e1 - e);
            const bool last_e = (e + kStDown2rNc >= e1);
            const uint8_t* nx0 = last_e ? n0 : nullptr;
            const uint8_t* nx1 = last_e ? n1 : nullptr;
            if (n == 1) {
                float s0[1], s1[1];
                st_down_2r_dot32<1, true>(src0, src1, sw_w, hq, e, 1, lane, s0, s1, pre, nx0, nx1);
                if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r0 + 0] = s0[0];
                if (lane == 1) out[(size_t) ent_dst[e] * L.n_embd + r0 + 1] = s1[0];
            } else if (n == 2) {
                float s0[2], s1[2];
                st_down_2r_dot32<2, true>(src0, src1, sw_w, hq, e, 2, lane, s0, s1, pre, nx0, nx1);
                if (lane == 0) out[(size_t) ent_dst[e + 0] * L.n_embd + r0 + 0] = s0[0];
                if (lane == 1) out[(size_t) ent_dst[e + 0] * L.n_embd + r0 + 1] = s1[0];
                if (lane == 2) out[(size_t) ent_dst[e + 1] * L.n_embd + r0 + 0] = s0[1];
                if (lane == 3) out[(size_t) ent_dst[e + 1] * L.n_embd + r0 + 1] = s1[1];
            } else {
                float s0[kStDown2rNc], s1[kStDown2rNc];
                st_down_2r_dot32<kStDown2rNc, false>(src0, src1, sw_w, hq, e, n, lane, s0, s1, pre, nx0, nx1);
#pragma unroll
                for (int c = 0; c < kStDown2rNc; ++c) {
                    if (c < n) {
                        if (lane == 2 * c) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 0] = s0[c];
                        if (lane == 2 * c + 1) out[(size_t) ent_dst[e + c] * L.n_embd + r0 + 1] = s1[c];
                    }
                }
            }
            pre = (nx0 != nullptr);
        }
    }
}

inline bool mxfp4_gu_staged_usable(const NativeExpertLayout& L) {
    return mxfp4_gu_pair24_usable(L) && L.n_ff % 16 == 0;
}

inline bool mxfp4_down_staged_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && L.n_ff == kStNff && L.d_row == kStDnBytes && L.n_embd % 8 == 0 && L.down_off % 16 == 0 &&
           L.bytes % 16 == 0;
}

}  // namespace
}  // namespace basalt::kernels
