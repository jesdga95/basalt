// src/kernels/cuda/mxfp4_expert_staged.cuh - the MXFP4 expert kernels of the latent 768, n_ff 4096 shape
// that stage their weight rows and the block's activations in shared memory by cp.async.
//
// The arithmetic is mxfp4_gu_pair24's and row_dot_multi's, in the same order, so the bits are those of the kernels they
// replace; only where the operands come from changes: a row's bytes are in flight in one burst before the block needs
// them, and the q8_1 activations of a group's entries are read from global memory once a block instead of once a warp.
#pragma once

#include "mxfp4_cpasync.cuh"
#include "iq_kernels_quant.cuh"

namespace basalt::kernels {
namespace {

constexpr int kStNff = 4096;                    // the down row's inputs
constexpr int kStDnBytes = (kStNff / 32) * 17;  // a down row: 128 blocks of 17 bytes
constexpr int kStBuf = 8 * kStDnBytes;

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

template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_gu_pair24(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xs, int n, int lane,
                                             float* __restrict__ dst, int stride, int row) {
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
                    const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx, iqs);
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
            if (lane == 0) dst[(size_t) c * stride + row + 0] = v0;
            if (lane == 1) dst[(size_t) c * stride + row + 1] = v1;
        }
    }
}

// The up rows alone as native_gu_mxfp4_pair24_kernel (Lg: a gateless expert's two halves), a warp four rows (two pairs, both
// copies in flight) and the block's entries' activations staged once in shared memory.
__global__ void __launch_bounds__(256) native_gu_staged_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[8 * 1632];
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
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        for (int u = lane; u < 102; u += 32) mxfp4_cp_async_ca_16(sw + warp * 1632 + u * 16, src + u * 16);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (e != e0) __syncthreads();
            for (int u = threadIdx.x; u < n * 54; u += 256) {
                const int c = u / 54, k = u % 54;
                mxfp4_cp_async_ca_16(sx + c * 864 + k * 16, reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + c] * 24) + k * 16);
            }
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(sx);
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
                const uint8_t* w = sw + warp * 1632 + pi * 816;
                float* d = dst + (size_t) e * L.n_ff + r0 + 2 * pi;
                if (n == 1) st_gu_pair24<1, true>(w, xs, 1, lane, d, (int) L.n_ff, 0);
                else st_gu_pair24<GRP_NC, false>(w, xs, n, lane, d, (int) L.n_ff, 0);
            }
        }
    }
}

// The sums of the M (2, 4, 8 or 16) values over the 32 lanes in warp_sum's tree (xor 16, 8, 4, 2, 1, each add of the same two operands as
// there), but each stage exchanges only the half a lane gives away. Lane l ends with the sum of value idx; the lanes whose bits below
// `low` differ hold the same one, and the one with them zero writes it. The bits are warp_sum's.
template<int M>
__device__ __forceinline__ float sum_lanes_t(float (&v)[M], int lane, int& idx, int& low) {
    constexpr int LG = M == 2 ? 1 : (M == 4 ? 2 : (M == 8 ? 3 : 4));
    idx = 0;
#pragma unroll
    for (int st = 0; st < LG; ++st) {
        const int h = M >> (st + 1), o = 16 >> st;
        const bool hi = (lane & o) != 0;
        idx += hi ? h : 0;
#pragma unroll
        for (int i = 0; i < M / 2; ++i) {
            if (i < h) {
                const float send = hi ? v[i] : v[i + h];
                const float keep = hi ? v[i + h] : v[i];
                v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
            }
        }
    }
    constexpr int O0 = 16 >> LG;
    low = 2 * O0 - 1;
    float r = v[0];
#pragma unroll
    for (int o = O0; o >= 1; o >>= 1) r += __shfl_xor_sync(0xffffffffu, r, o);
    return r;
}

// st_gu_pair24 with the lane's alignment settled up front (the 17-byte blocks put each lane's words at one offset modulo 4 in both
// calls and both rows, so the lanes of a warp need not take two paths: three words are read and one funnel shift drops what is not
// the lane's) and the lane sums done by sum_lanes_t. The products and their order are st_gu_pair24's, so the bits are the same.
// sw has 16 spare bytes after the last row: the third word of the last call reads 4 bytes past it.
template<int NC, bool EXACT_N>
__device__ __forceinline__ void st_gu_pair24_tr(const uint8_t* __restrict__ sw, const block_q8_1* __restrict__ xs, int n, int lane,
                                                float* __restrict__ dst, int stride) {
    const int kbx_l = lane >> 1, iqs = (lane & 1) << 1;
    const int base = 17 * kbx_l + 1 + 4 * iqs;
    const uint32_t sh = (uint32_t) (base & 3) * 8u;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(sw + (base & ~3));
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) s0[c] = s1[c] = 0.0f;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int kbx = p * 16 + kbx_l;
        if (kbx < 24) {
            const uint32_t* pw = wp + 68 * p;
            Split<39>::W w0, w1;
            w0.v[0] = get_int_from_table_16((int) __funnelshift_r(pw[0], pw[1], sh), kvalues_mxfp4);
            w0.v[1] = get_int_from_table_16((int) __funnelshift_r(pw[1], pw[2], sh), kvalues_mxfp4);
            w0.dw = mxfp4_scale(sw[17 * kbx]);
            w1.v[0] = get_int_from_table_16((int) __funnelshift_r(pw[102], pw[103], sh), kvalues_mxfp4);
            w1.v[1] = get_int_from_table_16((int) __funnelshift_r(pw[103], pw[104], sh), kvalues_mxfp4);
            w1.dw = mxfp4_scale(sw[408 + 17 * kbx]);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (EXACT_N || c < n) {
                    const Mxfp4Q8Half xh = st_load_q8_half(xs + c * 24 + kbx, iqs);
                    s0[c] += mxfp4_apply_q8_half(w0, xh);
                    s1[c] += mxfp4_apply_q8_half(w1, xh);
                }
            }
        }
    }
    constexpr int M = 2 * NC <= 2 ? 2 : (2 * NC <= 8 ? 8 : 16);
    float v[M];
#pragma unroll
    for (int i = 0; i < M; ++i) v[i] = i < 2 * NC ? ((i & 1) ? s1[i >> 1] : s0[i >> 1]) : 0.0f;
    int idx, low;
    const float r = sum_lanes_t<M>(v, lane, idx, low);
    const int c = idx >> 1;
    if ((lane & low) == 0 && c < NC && (EXACT_N || c < n)) dst[(size_t) c * stride + (idx & 1)] = r;
}

// native_gu_staged_kernel with a warp's two row pairs in two cp.async groups, the second in flight while the first is multiplied, and
// st_gu_pair24_tr for the arithmetic: the same bits. The bound asks for four blocks an SM (64 registers, no spill); left to itself the
// compiler takes 82, which holds two, and the arithmetic is issue-bound enough that the lost blocks cost more than the saved shuffles gain.
__global__ void __launch_bounds__(256, 4) native_gu_staged_ov_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[8 * 1632 + 16];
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
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            const bool first = e == e0;
            if (!first) __syncthreads();
            if (first)
                for (int u = lane; u < 51; u += 32) mxfp4_cp_async_ca_16(sw + warp * 1632 + u * 16, src + u * 16);
            for (int u = threadIdx.x; u < n * 54; u += 256) {
                const int c = u / 54, k = u % 54;
                mxfp4_cp_async_ca_16(sx + c * 864 + k * 16, reinterpret_cast<const uint8_t*>(xq + (size_t) ent_tok[e + c] * 24) + k * 16);
            }
            mxfp4_cp_async_commit();
            if (first) {
                for (int u = lane; u < 51; u += 32) mxfp4_cp_async_ca_16(sw + warp * 1632 + 816 + u * 16, src + 816 + u * 16);
                mxfp4_cp_async_commit();
                mxfp4_cp_async_wait<1>();
            } else {
                mxfp4_cp_async_wait<0>();
            }
            __syncthreads();
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(sx);
#pragma unroll
            for (int pi = 0; pi < 2; ++pi) {
                if (pi == 1 && first) {
                    mxfp4_cp_async_wait<0>();
                    __syncthreads();
                }
                const uint8_t* w = sw + warp * 1632 + pi * 816;
                float* d = dst + (size_t) e * L.n_ff + r0 + 2 * pi;
                if (n == 1) st_gu_pair24_tr<1, true>(w, xs, 1, lane, d, (int) L.n_ff);
                else if (n <= 4) st_gu_pair24_tr<4, false>(w, xs, n, lane, d, (int) L.n_ff);
                else st_gu_pair24_tr<GRP_NC, false>(w, xs, n, lane, d, (int) L.n_ff);
            }
        }
    }
}

// The down rows alone (n_ff 4096) as native_down_multi_kernel's generic path, each warp's row staged in shared memory by
// cp.async first.
template<bool DEP>
__global__ void __launch_bounds__(256) native_down_staged_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_dst,
                                                                 const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                 float* __restrict__ out) {
    // Staging three entries alongside eight weight rows takes 31,232 bytes.
    // Three blocks can share an SM. Each row stays staged across all its entries.
    constexpr int entries = 3;
    __shared__ alignas(16) uint8_t buf[kStBuf];
    __shared__ alignas(16) uint8_t shq[entries * (kStNff / 32) * 36];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    uint8_t* wr = buf + warp * kStDnBytes;
    pdl_wait();
    const int ng = *n_groups;
    constexpr int hb = kStNff / 32;
    constexpr int kEntBytes = hb * 36;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (size_t) r * L.d_row;
        for (int u = lane; u < kStDnBytes / 16; u += 32) mxfp4_cp_async_ca_16(wr + u * 16, src + u * 16);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
            if (e != e0) __syncthreads();   // every warp is done with the entries in shared memory
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(hq) + (size_t) e * kEntBytes;
            for (int u = threadIdx.x; u < n * kEntBytes / 16; u += 256) mxfp4_cp_async_ca_16(shq + u * 16, hs + u * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(shq);
            if (n == 1) {
                const int off1[1] = {0};
                float s1[1];
                row_dot_multi<39, 1, true, false, 0>(wr, xs, off1, 1, hb, lane, s1);
                if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {0, hb};
                float s2[2];
                row_dot_multi<39, 2, true, false, 0>(wr, xs, off2, 2, hb, lane, s2);
                if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
            } else {
                const int off3[3] = {0, hb, 2 * hb};
                float s3[3];
                row_dot_multi<39, 3, true>(wr, xs, off3, 3, hb, lane, s3);
                if (lane < 3) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s3[lane];
            }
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
