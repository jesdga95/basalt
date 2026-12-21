// src/kernels/cuda/mxfp4_expert_staged.cuh - the MXFP4 expert kernels of the latent 768, n_ff 4096 shape
// that stage their weight rows and the block's activations in shared memory by cp.async, and the gateless experts'
// fused up + squared ReLU + q8_1 kernel of that latent width.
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
    constexpr int entries = 4;
    __shared__ alignas(16) uint8_t sw[8 * 1632];
    __shared__ alignas(16) uint8_t sx[entries * 24 * 36];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    pdl_wait();
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int R0 = 32 * (int) blockIdx.x + 4 * warp;   // the warp's first row of the 2 * n_ff
    const bool is_up = R0 >= L.n_ff;
    const int r0 = is_up ? R0 - (int) L.n_ff : R0;
    // A half block covers 16 contiguous rows, even when the up rows start in the middle of a block.
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) (r0 & ~15) * L.gu_row;
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        __syncthreads();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;   // only the entry loop commits and waits for the weight copies
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        for (int u = threadIdx.x & 127; u < 4 * 102; u += 128)
            mxfp4_cp_async_ca_16(sw + (warp / 4) * 4 * 1632 + u * 16, src + u * 16);
        for (int e = e0; e < e1; e += entries) {
            const int n = min(entries, e1 - e);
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
                else st_gu_pair24<entries, false>(w, xs, n, lane, d, (int) L.n_ff, 0);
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
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if (e0 >= e1) continue;   // only the entry loop commits and waits for the weight copies
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (size_t) blockIdx.x * kStBuf;
        for (int u = threadIdx.x; u < kStBuf / 16; u += 256) mxfp4_cp_async_ca_16(buf + u * 16, src + u * 16);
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

// A gateless expert's MXFP4 up rows (n_embd 768), squared ReLU and q8_1 blocks in one kernel, plus with MASK the
// nonzero-code words of the column-major sparse down (relu2_q8_1_entries_kernel's act_mask). A block owns 32 up rows
// (one q8_1 block of h an entry); a half-warp takes two rows, its 16 lanes reading the 24 blocks in three passes of
// eight with the prmt.b32 unpack. Blocks 0..7 and 16..23 add first and blocks 8..15 last, which is st_gu_pair24's sum
// after warp_sum's xor-16 step; the xor 8, 4, 2, 1 steps follow. So u, and h, are the bits of the staged gate/up
// kernel followed by relu2_q8_1_entries_kernel.
template<bool MASK>
__global__ void __launch_bounds__(256, 4)
native_gu_relu2_halfwarp_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                const block_q8_1* __restrict__ xq, NativeExpertLayout L, block_q8_1* __restrict__ hq,
                                uint32_t* __restrict__ act_mask) {
    __shared__ float tile[2 * 32];
    __shared__ alignas(16) uint8_t stage[32 * 408];
    __shared__ alignas(16) uint8_t sx[2 * 864];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, l = lane & 15, pair = (lane >> 4) * 2;
    pdl_wait();
    const int ngrp = *n_groups;
    if (ngrp <= (int) gridDim.y) pdl_launch_dependents();
    for (int g = blockIdx.y; g < ngrp; g += gridDim.y) {
        const auto* data = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.up_off + (size_t) blockIdx.x * 13056;
        const int start = grp_start[g], end = grp_start[g + 1];
        if (start >= end) continue;
        const int tok = warp < 2 && start + warp < end ? ent_tok[start + warp] : 0;
        if (g != (int) blockIdx.y) __syncthreads();
        const uint8_t* weights = stage + warp * 1632 + pair * 408;
#pragma unroll
        for (int i = threadIdx.x; i < 816; i += 256) mxfp4_cp_async_ca_16(stage + i * 16, data + i * 16);
        for (int e = start; e < end; e += 2) {
            const int n = min(2, end - e);
            if (e != start) __syncthreads();
            if (warp < n) {
                const uint8_t* x = reinterpret_cast<const uint8_t*>(xq + (size_t) (e == start ? tok : ent_tok[e + warp]) * 24);
                mxfp4_cp_async_ca_16(sx + warp * 864 + lane * 16, x + lane * 16);
                if (lane < 22) mxfp4_cp_async_ca_16(sx + warp * 864 + (lane + 32) * 16, x + (lane + 32) * 16);
            }
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            auto apply = [&]<int N>() {
                float acc[N][2] = {};
#pragma unroll
                for (int pass = 0; pass < 3; pass++) {
                    // Accumulate blocks 0..7 + 16..23 first, then __fadd_rn blocks 8..15 to match the original XOR-16 step.
                    const int p = pass == 0 ? 0 : 3 - pass;
                    Mxfp4Q8Half x[N];
#pragma unroll
                    for (int c = 0; c < N; c++)
                        x[c] = st_load_q8_half(reinterpret_cast<const block_q8_1*>(sx) + 24 * c + (l >> 1) + 8 * p, (l & 1) << 1);
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        const auto w = mxfp4_load_smem<true, true>(weights + r * 408, (l >> 1) + 8 * p, (l & 1) << 1);
#pragma unroll
                        for (int c = 0; c < N; c++) {
                            const float product = mxfp4_apply_q8_half(w, x[c]);
                            if (pass == 2) acc[c][r] = __fadd_rn(acc[c][r], product);
                            else acc[c][r] += product;
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < N; c++) {
#pragma unroll
                    for (int r = 0; r < 2; r++) {
                        float v = acc[c][r];
#pragma unroll
                        for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                        if (l == r) tile[32 * c + warp * 4 + pair + r] = v;
                    }
                }
            };
            if (n == 1) apply.template operator()<1>();
            else apply.template operator()<2>();
            __syncthreads();
            if (warp < n) {
                const float u = tile[32 * warp + lane];
                const float r = u <= 0.0f ? 0.0f : fmaxf(L.relu2_cap * tanhf(u / L.relu2_cap), 0.0f);
                const long long i = (long long) (e + warp) * L.n_ff + 32 * (long long) blockIdx.x + lane;
                if constexpr (MASK) {
                    const int8_t q = q8_1_store_code(__fmul_rn(r, r), hq, i);
                    const uint32_t b = __ballot_sync(0xffffffffu, q != 0);
                    if (lane == 0) act_mask[i >> 5] = b;
                } else {
                    q8_1_store(__fmul_rn(r, r), hq, i);
                }
            }
        }
    }
}

inline bool mxfp4_gu_relu2_halfwarp_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd == 768 && L.up_row == 408 && L.n_ff % 32 == 0 &&
           L.up_off % 16 == 0 && L.bytes % 16 == 0;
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
