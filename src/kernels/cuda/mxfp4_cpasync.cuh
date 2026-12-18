// src/kernels/cuda/mxfp4_cpasync.cuh - cp.async shared-memory MXFP4 grouped expert decode kernels.
//
// Each 16-block MXFP4 slice is 272 bytes (17 x 16 bytes), so any row whose length is a multiple of 512 elements
// streams into per-warp shared memory via 16-byte cp.async.ca copies while q8_1 activations stay in L1 and registers.
// Every lane executes the same call indices and warp reduction tree as row_dot_multi, preserving bitwise identity.
#pragma once

#include "iq_kernels_down.cuh"

#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void mxfp4_cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void mxfp4_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int N>
__device__ __forceinline__ void mxfp4_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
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

__device__ __forceinline__ float mxfp4_apply_q8_half(const Split<39>::W& w, const Mxfp4Q8Half& x) {
    int sumi = 0;
    sumi = ggml_cuda_dp4a(w.v[0].x, x.q0, sumi);
    sumi = ggml_cuda_dp4a(w.v[0].y, x.q4, sumi);
    sumi = ggml_cuda_dp4a(w.v[1].x, x.q1, sumi);
    sumi = ggml_cuda_dp4a(w.v[1].y, x.q5, sumi);
    return (w.dw * x.d) * sumi;
}

__device__ __forceinline__ Split<39>::W mxfp4_load_smem(const uint8_t* __restrict__ s_base, int kbx_local, int iqs) {
    const int blk_off = kbx_local * 17;
    const uint8_t e = s_base[blk_off];
    const int p_off = blk_off + 1 + 4 * iqs;
    const unsigned rem = static_cast<unsigned>(p_off & 3);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_base + (p_off & ~3));
    int q0, q1;
    if (rem == 0u) {
        q0 = static_cast<int>(wp[0]);
        q1 = static_cast<int>(wp[1]);
    } else {
        const uint32_t sh = rem * 8u;
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        q0 = static_cast<int>(__funnelshift_r(w0, w1, sh));
        q1 = static_cast<int>(__funnelshift_r(w1, w2, sh));
    }
    Split<39>::W r;
    r.v[0] = get_int_from_table_16(q0, kvalues_mxfp4);
    r.v[1] = get_int_from_table_16(q1, kvalues_mxfp4);
    r.dw = mxfp4_scale(e);
    return r;
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_gu_rows2_pass(const uint8_t* __restrict__ wr0, const uint8_t* __restrict__ wr1,
                                                    uint8_t* __restrict__ sw_w, int n_passes,
                                                    const block_q8_1* __restrict__ xq, const int (&off)[NC], int n,
                                                    int lane, float* __restrict__ dst, int e, int64_t n_ff, int r0) {
    const int kbx_l = lane >> 1;
    const int iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s0[c] = 0.0f;
        s1[c] = 0.0f;
    }
    __syncwarp();
    if (lane < 17) mxfp4_cp_async_ca_16(sw_w + lane * 16, wr0 + lane * 16);
    if (lane < 17) mxfp4_cp_async_ca_16(sw_w + 272 + lane * 16, wr1 + lane * 16);
    mxfp4_cp_async_commit();
    for (int p = 0; p < n_passes; ++p) {
        const int cur = p & 1;
        const int nxt = cur ^ 1;
        if (p + 1 < n_passes) {
            uint8_t* ds = sw_w + nxt * 544;
            const size_t po = static_cast<size_t>(p + 1) * 272;
            if (lane < 17) mxfp4_cp_async_ca_16(ds + lane * 16, wr0 + po + lane * 16);
            if (lane < 17) mxfp4_cp_async_ca_16(ds + 272 + lane * 16, wr1 + po + lane * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<1>();
        } else {
            mxfp4_cp_async_wait<0>();
        }
        __syncwarp();
        const uint8_t* ss = sw_w + cur * 544;
        const Split<39>::W w0 = mxfp4_load_smem(ss, kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem(ss + 272, kbx_l, iqs);
        __syncwarp();
        const int kbx = p * 16 + kbx_l;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = mxfp4_load_q8_half(xq + off[c] + kbx, iqs);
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
            if (lane == 0) dst[static_cast<size_t>(e + c) * n_ff + r0 + 0] = v0;
            if (lane == 1) dst[static_cast<size_t>(e + c) * n_ff + r0 + 1] = v1;
        }
    }
}

__device__ __forceinline__ void mxfp4_gu_cpasync_stage(int bx, int by, int gy, int warp, int lane,
                                                       uint8_t* __restrict__ sw,
                                                       const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                       float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (ng <= gy) pdl_launch_dependents();
    if (by >= ng) return;
    const int row0 = 2 * (bx * GU_ROWS + warp);
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - static_cast<int>(L.n_ff) : row0;
    const size_t w_off = (is_up ? L.up_off : 0) + static_cast<size_t>(r0) * L.gu_row;
    const int xb = static_cast<int>(L.n_embd / 32);
    const int n_passes = xb / 16;
    uint8_t* sw_w = sw + warp * 1088;
    float* dst = is_up ? up : gate;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* wr0 = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        const uint8_t* wr1 = wr0 + L.gu_row;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                mxfp4_gu_rows2_pass<1, true>(wr0, wr1, sw_w, n_passes, xq, off1, 1, lane, dst, e, L.n_ff, r0);
            } else if (n == 2) {
                const int off2[2] = {ent_tok[e] * xb, ent_tok[e + 1] * xb};
                mxfp4_gu_rows2_pass<2, true>(wr0, wr1, sw_w, n_passes, xq, off2, 2, lane, dst, e, L.n_ff, r0);
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                mxfp4_gu_rows2_pass<GRP_NC, false>(wr0, wr1, sw_w, n_passes, xq, off, n, lane, dst, e, L.n_ff, r0);
            }
        }
    }
}

template<int NFF_BLKS, int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_down_sub16_dot(const uint8_t* __restrict__ s_row,
                                                     const block_q8_1* __restrict__ hq, const int (&off)[NC], int n,
                                                     int t, float (&s)[NC]) {
    constexpr int kPasses0 = (NFF_BLKS + 15) / 16;
    constexpr int kPasses1 = NFF_BLKS / 16;
    float a0[NC], a1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        a0[c] = 0.0f;
        a1[c] = 0.0f;
    }
    const int kbx0 = t >> 1;
    const int iqs = (t & 1) << 1;
    for (int p = 0; p < kPasses0; ++p) {
        const int kbx = p * 16 + kbx0;
        const Split<39>::W w = mxfp4_load_smem(s_row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) a0[c] += mxfp4_apply_q8_half(w, mxfp4_load_q8_half(hq + off[c] + kbx, iqs));
    }
    for (int p = 0; p < kPasses1; ++p) {
        const int kbx = p * 16 + 8 + kbx0;
        const Split<39>::W w = mxfp4_load_smem(s_row, kbx, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) a1[c] += mxfp4_apply_q8_half(w, mxfp4_load_q8_half(hq + off[c] + kbx, iqs));
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(a0[c], a1[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

template<int NFF_BLKS, bool DEP>
__device__ __forceinline__ void mxfp4_down_cpasync_stage(int bx, int by, int gy, int warp, int lane,
                                                         uint8_t* __restrict__ sw,
                                                         const unsigned long long* __restrict__ grp_ptr,
                                                         const int32_t* __restrict__ grp_start,
                                                         const int32_t* __restrict__ n_groups,
                                                         const int32_t* __restrict__ ent_dst,
                                                         const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                         float* __restrict__ out) {
    static_assert(NFF_BLKS % 8 == 0);
    constexpr int kRowB = NFF_BLKS * 17;
    constexpr int kPairB = 2 * kRowB;
    constexpr int kPairU4 = kPairB / 16;
    const int ng = *n_groups;
    if (by >= ng) return;
    const int row0 = bx * 16 + warp * 2;
    const int half = lane >> 4;
    const int t = lane & 15;
    const int r = row0 + half;
    uint8_t* sw_w = sw + warp * kPairB;
    const size_t w_off0 = L.down_off + static_cast<size_t>(row0) * L.d_row;

    auto issue_pair = [&](const uint8_t* src) {
        constexpr int kFull = kPairU4 / 32;
        constexpr int kRem = kPairU4 % 32;
#pragma unroll
        for (int i = 0; i < kFull; ++i) {
            const int u = i * 32 + lane;
            mxfp4_cp_async_ca_16(sw_w + u * 16, src + u * 16);
        }
        if constexpr (kRem > 0) {
            if (lane < kRem) {
                const int u = kFull * 32 + lane;
                mxfp4_cp_async_ca_16(sw_w + u * 16, src + u * 16);
            }
        }
        mxfp4_cp_async_commit();
    };

    if constexpr (DEP) {
        if (row0 < L.n_embd) issue_pair(reinterpret_cast<const uint8_t*>(grp_ptr[by]) + w_off0);
        pdl_wait();
        pdl_launch_dependents();
    }
    if (row0 >= L.n_embd) return;
    const uint8_t* s_my_row = sw_w + half * kRowB;
    for (int g = by; g < ng; g += gy) {
        if (!DEP || g != by) {
            __syncwarp();
            issue_pair(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off0);
        }
        mxfp4_cp_async_wait<0>();
        __syncwarp();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {e * NFF_BLKS};
                float s1[1];
                mxfp4_down_sub16_dot<NFF_BLKS, 1, true>(s_my_row, hq, off1, 1, t, s1);
                if (t == 0) out[static_cast<size_t>(ent_dst[e]) * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = {e * NFF_BLKS, (e + 1) * NFF_BLKS};
                float s2[2];
                mxfp4_down_sub16_dot<NFF_BLKS, 2, true>(s_my_row, hq, off2, 2, t, s2);
                if (t < 2) out[static_cast<size_t>(ent_dst[e + t]) * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * NFF_BLKS;
                float s[GRP_NC];
                mxfp4_down_sub16_dot<NFF_BLKS, GRP_NC, false>(s_my_row, hq, off, n, t, s);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[static_cast<size_t>(ent_dst[e + c]) * L.n_embd + r] = s[c];
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4) native_gu_mxfp4_cpasync_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[8 * 2 * 544];
    mxfp4_gu_cpasync_stage(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), static_cast<int>(gridDim.y),
                           static_cast<int>(threadIdx.x >> 5), static_cast<int>(threadIdx.x & 31), sw, grp_ptr,
                           grp_start, n_groups, ent_tok, xq, L, gate, up);
}

template<int NFF_BLKS, bool DEP = false>
__global__ void __launch_bounds__(256, 4) native_down_mxfp4_cpasync_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    NativeExpertLayout L, float* __restrict__ out) {
    __shared__ alignas(16) uint8_t sw[8 * 2 * NFF_BLKS * 17];
    mxfp4_down_cpasync_stage<NFF_BLKS, DEP>(static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y),
                                            static_cast<int>(gridDim.y), static_cast<int>(threadIdx.x >> 5),
                                            static_cast<int>(threadIdx.x & 31), sw, grp_ptr, grp_start, n_groups,
                                            ent_dst, hq, L, out);
}

// The down kernel with the activations of an entry chunk staged in shared memory a slab at a time. A down row is
// NFF_BLKS q8_1 blocks of every entry, more than L1 keeps for the chunks of several groups at once; staging a slab of
// 32 blocks of the chunk's (up to GRP_NC) entries once for the CTA's warps puts every activation read on shared memory.
// A lane keeps native_down_mxfp4_cpasync_kernel's calls and sums (slab s holds passes 2s and 2s + 1 of both halves of
// the lane's calls, in order), so each value is bit-identical to it.
constexpr int kXsSlabBlks = 32, kXsSlabB = kXsSlabBlks * 36;

__device__ __forceinline__ Mxfp4Q8Half mxfp4_load_q8_half_smem(const uint8_t* __restrict__ blk, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(blk + 4) + iqs;
    Mxfp4Q8Half r;
    r.q0 = q8[0];
    r.q1 = q8[1];
    r.q4 = q8[4];
    r.q5 = q8[5];
    r.d = __low2float(*reinterpret_cast<const __half2*>(blk));
    return r;
}

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_down_xs_slab(const uint8_t* __restrict__ s_row, const uint8_t* __restrict__ sx,
                                                   int slab, int n, int t, float (&a0)[NC], float (&a1)[NC]) {
    const int kbx0 = t >> 1;
    const int iqs = (t & 1) << 1;
#pragma unroll
    for (int pl = 0; pl < 2; ++pl) {
        const int kb = pl * 16 + kbx0;
        const Split<39>::W w = mxfp4_load_smem(s_row, slab * kXsSlabBlks + kb, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) a0[c] += mxfp4_apply_q8_half(w, mxfp4_load_q8_half_smem(sx + c * kXsSlabB + kb * 36, iqs));
    }
#pragma unroll
    for (int pl = 0; pl < 2; ++pl) {
        const int kb = pl * 16 + 8 + kbx0;
        const Split<39>::W w = mxfp4_load_smem(s_row, slab * kXsSlabBlks + kb, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) a1[c] += mxfp4_apply_q8_half(w, mxfp4_load_q8_half_smem(sx + c * kXsSlabB + kb * 36, iqs));
    }
}

// One chunk of n entries (e .. e + n - 1) of the group whose rows this warp holds in s_row.
template<int NFF_BLKS, int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_down_xs_chunk(const uint8_t* __restrict__ s_row, uint8_t* __restrict__ sx,
                                                    const block_q8_1* __restrict__ hq, const int32_t* __restrict__ ent_dst,
                                                    int e, int n, bool active, int t, int r, int64_t n_embd,
                                                    float* __restrict__ out) {
    float a0[NC], a1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        a0[c] = 0.0f;
        a1[c] = 0.0f;
    }
    constexpr int kSlabs = NFF_BLKS / kXsSlabBlks;
    constexpr int kSlabU4 = kXsSlabB / 16;
    for (int sl = 0; sl < kSlabs; ++sl) {
        __syncthreads();
        for (int i = static_cast<int>(threadIdx.x); i < n * kSlabU4; i += 256) {
            const int c = i / kSlabU4, u = i - c * kSlabU4;
            mxfp4_cp_async_ca_16(sx + c * kXsSlabB + u * 16,
                                 reinterpret_cast<const uint8_t*>(hq + static_cast<size_t>(e + c) * NFF_BLKS) +
                                     sl * kXsSlabB + u * 16);
        }
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncthreads();
        if (active) mxfp4_down_xs_slab<NC, EXACT_N>(s_row, sx, sl, n, t, a0, a1);
    }
    if (!active) return;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            float v = __fadd_rn(a0[c], a1[c]);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            a0[c] = v;
        }
    }
    // lane c of the row's sixteen holds column c's sum, as native_down_mxfp4_cpasync_kernel's stores
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if ((EXACT_N || c < n) && t == (NC == 1 ? 0 : c)) out[static_cast<size_t>(ent_dst[e + c]) * n_embd + r] = a0[c];
}

template<int NFF_BLKS, bool DEP>
__global__ void __launch_bounds__(256, 2) native_down_mxfp4_xs_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst, const block_q8_1* __restrict__ hq,
    NativeExpertLayout L, float* __restrict__ out) {
    static_assert(NFF_BLKS % kXsSlabBlks == 0);
    constexpr int kRowB = NFF_BLKS * 17;
    constexpr int kPairB = 2 * kRowB;
    constexpr int kPairU4 = kPairB / 16;
    __shared__ alignas(16) uint8_t sw[8 * kPairB];
    __shared__ alignas(16) uint8_t sx[GRP_NC * kXsSlabB];
    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;
    const int gy = static_cast<int>(gridDim.y), warp = static_cast<int>(threadIdx.x >> 5),
              lane = static_cast<int>(threadIdx.x & 31);
    const int row0 = static_cast<int>(blockIdx.x) * 16 + warp * 2;
    const int half = lane >> 4, t = lane & 15, r = row0 + half;
    const bool active = row0 < L.n_embd;
    uint8_t* sw_w = sw + warp * kPairB;
    const size_t w_off0 = L.down_off + static_cast<size_t>(row0) * L.d_row;
    auto issue_pair = [&](const uint8_t* src) {
        if (active) {
            for (int u = lane; u < kPairU4; u += 32) mxfp4_cp_async_ca_16(sw_w + u * 16, src + u * 16);
        }
        mxfp4_cp_async_commit();
    };
    if constexpr (DEP) {
        issue_pair(reinterpret_cast<const uint8_t*>(grp_ptr[blockIdx.y]) + w_off0);
        pdl_wait();
        pdl_launch_dependents();
    }
    const uint8_t* s_my_row = sw_w + half * kRowB;
    for (int g = static_cast<int>(blockIdx.y); g < ng; g += gy) {
        if (!DEP || g != static_cast<int>(blockIdx.y)) {
            __syncwarp();
            issue_pair(reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off0);
        }
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n <= 2) {   // one or two entries' activations stay in L1: read them in place, no slabs
                mxfp4_cp_async_wait<0>();
                __syncwarp();
                if (!active) continue;
                if (n == 1) {
                    const int off1[1] = {e * NFF_BLKS};
                    float s1[1];
                    mxfp4_down_sub16_dot<NFF_BLKS, 1, true>(s_my_row, hq, off1, 1, t, s1);
                    if (t == 0) out[static_cast<size_t>(ent_dst[e]) * L.n_embd + r] = s1[0];
                } else {
                    const int off2[2] = {e * NFF_BLKS, (e + 1) * NFF_BLKS};
                    float s2[2];
                    mxfp4_down_sub16_dot<NFF_BLKS, 2, true>(s_my_row, hq, off2, 2, t, s2);
                    if (t < 2) out[static_cast<size_t>(ent_dst[e + t]) * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                }
            } else {
                mxfp4_down_xs_chunk<NFF_BLKS, GRP_NC, false>(s_my_row, sx, hq, ent_dst, e, n, active, t, r, L.n_embd, out);
            }
        }
        __syncthreads();
    }
}

// n_embd 768: a row is 24 q8_1 blocks (408 bytes), a pass of 16 and a tail of 8, and the rows are not 16 bytes apart. A
// warp takes two adjacent rows, which are one 816 byte span on a 16 byte boundary: it stages the span once for a group and
// every chunk of entries reads it from shared memory. A lane keeps the generic kernel's order, its call of the pass and
// then, for lanes 0 to 15, its call of the tail, and the same warp sum, so each value is bit-identical to it.
constexpr int kGu768RowB = 408, kGu768PairB = 2 * kGu768RowB, kGu768WarpB = kGu768PairB + 16;   // the slack: a funnel shift's last word

template<int NC, bool EXACT_N>
__device__ __forceinline__ void mxfp4_gu768_pass(const uint8_t* __restrict__ sw_w, const block_q8_1* __restrict__ xq,
                                                 const int (&off)[NC], int n, int lane, float* __restrict__ dst, int e,
                                                 int64_t n_ff, int r0) {
    const int kbx_l = lane >> 1;
    const int iqs = (lane & 1) << 1;
    float s0[NC], s1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        s0[c] = 0.0f;
        s1[c] = 0.0f;
    }
    {
        const Split<39>::W w0 = mxfp4_load_smem(sw_w, kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem(sw_w + kGu768RowB, kbx_l, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = mxfp4_load_q8_half(xq + off[c] + kbx_l, iqs);
                s0[c] += mxfp4_apply_q8_half(w0, xh);
                s1[c] += mxfp4_apply_q8_half(w1, xh);
            }
        }
    }
    if (lane < 16) {   // the tail, blocks 16 to 23
        const Split<39>::W w0 = mxfp4_load_smem(sw_w, 16 + kbx_l, iqs);
        const Split<39>::W w1 = mxfp4_load_smem(sw_w + kGu768RowB, 16 + kbx_l, iqs);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
                const Mxfp4Q8Half xh = mxfp4_load_q8_half(xq + off[c] + 16 + kbx_l, iqs);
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
            if (lane == 0) dst[static_cast<size_t>(e + c) * n_ff + r0 + 0] = v0;
            if (lane == 1) dst[static_cast<size_t>(e + c) * n_ff + r0 + 1] = v1;
        }
    }
}

__global__ void __launch_bounds__(256, 4) native_gu_mxfp4_cpasync768_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok, const block_q8_1* __restrict__ xq,
    NativeExpertLayout L, float* __restrict__ gate, float* __restrict__ up) {
    __shared__ alignas(16) uint8_t sw[8 * kGu768WarpB];
    const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
    const int ng = *n_groups, by = static_cast<int>(blockIdx.y), gy = static_cast<int>(gridDim.y);
    if (ng <= gy) pdl_launch_dependents();
    if (by >= ng) return;
    const int row0 = 2 * (static_cast<int>(blockIdx.x) * GU_ROWS + warp);
    if (row0 >= 2 * L.n_ff) return;
    const bool is_up = row0 >= L.n_ff;
    const int r0 = is_up ? row0 - static_cast<int>(L.n_ff) : row0;
    const size_t w_off = (is_up ? L.up_off : 0) + static_cast<size_t>(r0) * L.gu_row;
    const int xb = 24;
    uint8_t* sw_w = sw + warp * kGu768WarpB;
    float* dst = is_up ? up : gate;
    for (int g = by; g < ng; g += gy) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + w_off;
        __syncwarp();
        mxfp4_cp_async_ca_16(sw_w + lane * 16, src + lane * 16);
        if (lane < kGu768PairB / 16 - 32) mxfp4_cp_async_ca_16(sw_w + (32 + lane) * 16, src + (32 + lane) * 16);
        mxfp4_cp_async_commit();
        mxfp4_cp_async_wait<0>();
        __syncwarp();
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = {ent_tok[e] * xb};
                mxfp4_gu768_pass<1, true>(sw_w, xq, off1, 1, lane, dst, e, L.n_ff, r0);
            } else if (n == 2) {
                const int off2[2] = {ent_tok[e] * xb, ent_tok[e + 1] * xb};
                mxfp4_gu768_pass<2, true>(sw_w, xq, off2, 2, lane, dst, e, L.n_ff, r0);
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                mxfp4_gu768_pass<GRP_NC, false>(sw_w, xq, off, n, lane, dst, e, L.n_ff, r0);
            }
        }
    }
}

inline bool mxfp4_gu_cpasync768_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd == 768 && L.n_ff % 2 == 0 && L.gu_row == (size_t) kGu768RowB &&
           L.up_off % 16 == 0 && L.bytes % 16 == 0;
}

inline bool mxfp4_gu_cpasync_usable(const NativeExpertLayout& L) {
    return L.gu_type == 39 && L.up_type == 39 && L.n_embd >= 512 && L.n_embd % 512 == 0 && L.n_ff % 2 == 0 &&
           L.gu_row % 16 == 0 && L.up_off % 16 == 0 && L.bytes % 16 == 0;
}

inline bool mxfp4_down_cpasync_usable(const NativeExpertLayout& L) {
    return L.d_type == 39 && (L.n_ff == 2304 || L.n_ff == 2048 || L.n_ff == 4096) && L.n_embd % 2 == 0 && L.down_off % 16 == 0 &&
           L.bytes % 16 == 0;
}

}  // namespace
}  // namespace basalt::kernels
