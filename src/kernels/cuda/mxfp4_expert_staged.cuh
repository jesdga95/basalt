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

// The down rows alone (n_ff 4096) as native_down_multi_kernel's generic path, each warp's row staged in shared memory by
// cp.async first.
template<bool DEP>
__global__ void __launch_bounds__(256) native_down_staged_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_dst,
                                                                 const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                 float* __restrict__ out) {
    __shared__ alignas(16) uint8_t buf[kStBuf];
    __shared__ alignas(16) uint8_t shq[GRP_NC * (kStNff / 32) * 36];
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
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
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
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * hb;
                float s[GRP_NC];
                row_dot_multi<39, GRP_NC, false, false, 0>(wr, xs, off, n, hb, lane, s);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}

// The down row's dot product over the calls j0..j1-1 of a lane's 8 (blocks 16 j + lane / 2 of the row's 128), the weight words
// read from the row in shared memory with the lane's alignment case settled up front: the 17-byte blocks put each lane's words at
// one offset modulo 4 in every call, so the funnel shift is one amount and the three words are always read (a shift of 0 leaves
// the first two). The calls and their order are native_down_staged_kernel's (row_dot_multi's), so the bits are the same.
template<int NC, bool EXACT_N, int J0, int J1>
__device__ __forceinline__ void st_down_calls(const uint8_t* __restrict__ wr, const block_q8_1* __restrict__ xs, int n, int lane,
                                              float (&s)[NC]) {
    const int kb = lane >> 1, iqs = (lane & 1) << 1;
    const int base = 17 * kb + 1 + 4 * iqs;
    const uint32_t sh = (uint32_t) (base & 3) * 8u;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(wr + (base & ~3));
#pragma unroll
    for (int j = J0; j < J1; ++j) {
        const uint32_t w0 = wp[68 * j], w1 = wp[68 * j + 1], w2 = wp[68 * j + 2];
        Split<39>::W w;
        w.v[0] = get_int_from_table_16((int) __funnelshift_r(w0, w1, sh), kvalues_mxfp4);
        w.v[1] = get_int_from_table_16((int) __funnelshift_r(w1, w2, sh), kvalues_mxfp4);
        w.dw = mxfp4_scale(wr[17 * kb + 272 * j]);
        const int kbx = kb + 16 * j;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += mxfp4_apply_q8_half(w, st_load_q8_half(xs + c * 128 + kbx, iqs));
    }
}

// native_down_staged_kernel with the row and the entries' activations staged in two halves (blocks 0..63, then 64..127), the second
// half in flight while the first is multiplied, and st_down_calls for the arithmetic: each lane adds its calls 0..3 and then 4..7, as
// before, so the bits are the same. The row buffer has 16 spare bytes: the third word of the last call reads 4 bytes past the row.
// The same word of the first half's last call reads 4 bytes of the second half, which may still be arriving; every byte a call uses
// lies inside its own block, and the funnel shift drops the rest, so what arrives there does not reach the result.
template<bool DEP>
__global__ void __launch_bounds__(256) native_down_staged_ov_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                    const int32_t* __restrict__ grp_start,
                                                                    const int32_t* __restrict__ n_groups,
                                                                    const int32_t* __restrict__ ent_dst,
                                                                    const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                    float* __restrict__ out) {
    __shared__ alignas(16) uint8_t buf[kStBuf + 16];
    __shared__ alignas(16) uint8_t shq[GRP_NC * (kStNff / 32) * 36];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    uint8_t* wr = buf + warp * kStDnBytes;
    pdl_wait();
    const int ng = *n_groups;
    constexpr int hb = kStNff / 32;
    constexpr int kEntBytes = hb * 36;
    constexpr int kHalfRow = (hb / 2) * 17;    // 1088: whole 16-byte chunks
    constexpr int kHalfEnt = (hb / 2) * 36;    // 2304
    constexpr int kHalfEntChunks = kHalfEnt / 16;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (size_t) r * L.d_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (e != e0) __syncthreads();   // every warp is done with the entries in shared memory
            const uint8_t* hs = reinterpret_cast<const uint8_t*>(hq) + (size_t) e * kEntBytes;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if (e == e0)
                    for (int u = lane; u < kHalfRow / 16; u += 32)
                        mxfp4_cp_async_ca_16(wr + h * kHalfRow + u * 16, src + h * kHalfRow + u * 16);
                for (int u = threadIdx.x; u < n * kHalfEntChunks; u += 256) {
                    const int c = u / kHalfEntChunks, k = u - c * kHalfEntChunks;
                    mxfp4_cp_async_ca_16(shq + c * kEntBytes + h * kHalfEnt + k * 16, hs + c * kEntBytes + h * kHalfEnt + k * 16);
                }
                mxfp4_cp_async_commit();
            }
            mxfp4_cp_async_wait<1>();   // the first halves have landed; the second are still in flight
            __syncthreads();
            const block_q8_1* xs = reinterpret_cast<const block_q8_1*>(shq);
            if (n == 1) {
                float s1[1] = {0.0f};
                st_down_calls<1, true, 0, 4>(wr, xs, 1, lane, s1);
                mxfp4_cp_async_wait<0>();
                __syncthreads();
                st_down_calls<1, true, 4, 8>(wr, xs, 1, lane, s1);
                s1[0] = warp_sum(s1[0]);
                if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                float s2[2] = {0.0f, 0.0f};
                st_down_calls<2, true, 0, 4>(wr, xs, 2, lane, s2);
                mxfp4_cp_async_wait<0>();
                __syncthreads();
                st_down_calls<2, true, 4, 8>(wr, xs, 2, lane, s2);
                s2[0] = warp_sum(s2[0]);
                s2[1] = warp_sum(s2[1]);
                if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) s[c] = 0.0f;
                st_down_calls<GRP_NC, false, 0, 4>(wr, xs, n, lane, s);
                mxfp4_cp_async_wait<0>();
                __syncthreads();
                st_down_calls<GRP_NC, false, 4, 8>(wr, xs, n, lane, s);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) s[c] = warp_sum(s[c]);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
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
