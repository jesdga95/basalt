// src/models/deepseek41/dspark_moe.cu - grouped routed experts for the DSpark drafter
// (see dspark_kernels.hpp).
#include "models/deepseek41/dspark_kernels.hpp"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kMaxGroupPairs = 256;
constexpr int kDownBlks2304 = 2304 / kMxfp4BlockElems;   // 72

struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

struct MoeGroupWs {
    int32_t n_groups;
    int32_t n_dead;
    int32_t grp_exp[kMaxGroupPairs];
    int32_t grp_start[kMaxGroupPairs + 1];
    int32_t ent_pair[kMaxGroupPairs];
    int32_t ent_tok[kMaxGroupPairs];
    int32_t dead_pair[kMaxGroupPairs];
    unsigned long long grp_ptr[kMaxGroupPairs];   // filled only by the native path
};

// E2M1 values doubled to signed bytes via register prmt.b32, matching e2m1x4 bit-for-bit.
__device__ __forceinline__ uint32_t mx4_four(uint32_t x) {
    uint32_t a, b;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(a) : "r"(0x8281807fu), "r"(0x8b878583u), "r"(x));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(b) : "r"(0x7d7e7f7fu), "r"(0x74787a7cu), "r"(x ^ 0x8888u));
    return a + b - 0x7f7f7f7fu;
}

__device__ __forceinline__ int2 mx4_signed_pair(uint32_t word) {
    const uint32_t a = mx4_four(word), b = mx4_four(word >> 16);
    return make_int2((int) __byte_perm(a, b, 0x6420), (int) __byte_perm(a, b, 0x7531));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* glob_ptr) {
    const unsigned smem_addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(glob_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Single-warp expert grouping for pairs <= 32 via hardware match_any.
__global__ void __launch_bounds__(32) k_moe_group_warp(const int32_t* ids, int pairs, int k,
                                                       const int32_t* live, int live_stride,
                                                       MoeGroupWs* __restrict__ ws) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ int32_t s_start[33];
    const int p = (int) threadIdx.x;
    const uint32_t active_mask = pairs == 32 ? 0xffffffffu : ((1u << pairs) - 1u);
    bool is_live = false;
    int e = -1;
    if (p < pairs) {
        is_live = true;
        if (live) {
            const int t = p / k;
            const int lim = live_stride > 0 ? live[t / live_stride] : *live;
            const int loc = live_stride > 0 ? (t % live_stride) : t;
            is_live = loc < lim;
        }
        if (is_live) e = ids[p];
    }
    const uint32_t live_mask = __ballot_sync(0xffffffffu, is_live);
    const uint32_t dead_mask = active_mask & ~live_mask;
    if (p < pairs && !is_live) {
        ws->dead_pair[__popc(dead_mask & ((1u << p) - 1u))] = p;
    }
    int g = 0, rank = 0;
    bool is_leader = false;
    if (is_live) {
        const uint32_t eq = __match_any_sync(live_mask, e);
        const int leader = __ffs(eq) - 1;
        const uint32_t leaders = __ballot_sync(live_mask, p == leader);
        g = __popc(leaders & ((1u << leader) - 1u));
        rank = __popc(eq & ((1u << p) - 1u));
        is_leader = p == leader;
        if (is_leader) {
            ws->grp_exp[g] = e;
            s_start[g] = __popc(eq);
        }
    }
    const int ng = __popc(__ballot_sync(0xffffffffu, is_leader));
    __syncwarp();
    const int my_cnt = p < ng ? s_start[p] : 0;
    int val = my_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, val, off);
        if (p >= off) val += up;
    }
    const int excl = val - my_cnt;
    if (p < ng) {
        s_start[p] = excl;
        ws->grp_start[p] = excl;
    }
    if (p == 0) {
        ws->n_groups = ng;
        ws->n_dead = __popc(dead_mask);
        ws->grp_start[ng] = __popc(live_mask);
    }
    __syncwarp();
    if (is_live) {
        const int dst = s_start[g] + rank;
        ws->ent_pair[dst] = p;
        ws->ent_tok[dst] = p / k;
    }
}

// Single-block expert grouping for pairs <= kMaxGroupPairs via bitonic sort in shared memory.
__global__ void __launch_bounds__(256) k_moe_group_block(const int32_t* ids, int pairs, int k,
                                                         const int32_t* live, int live_stride,
                                                         MoeGroupWs* __restrict__ ws) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    __shared__ uint64_t keys[kMaxGroupPairs];
    __shared__ int32_t s_n_live, s_n_dead;
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        int nl = 0, nd = 0;
        for (int p = 0; p < pairs; ++p) {
            bool ok = true;
            if (live) {
                const int t = p / k;
                const int lim = live_stride > 0 ? live[t / live_stride] : *live;
                const int loc = live_stride > 0 ? (t % live_stride) : t;
                ok = loc < lim;
            }
            if (ok) {
                keys[nl++] = (uint64_t(uint32_t(ids[p])) << 32) | uint32_t(p);
            } else {
                ws->dead_pair[nd++] = p;
            }
        }
        s_n_live = nl;
        s_n_dead = nd;
    }
    __syncthreads();
    const int nl = s_n_live;
    int pow2 = 1;
    while (pow2 < nl) pow2 <<= 1;
    if (tid >= nl && tid < pow2) keys[tid] = ~uint64_t(0);
    __syncthreads();
    for (int sz = 2; sz <= pow2; sz <<= 1) {
        for (int stride = sz >> 1; stride > 0; stride >>= 1) {
            if (tid < pow2) {
                const int partner = tid ^ stride;
                if (partner > tid) {
                    const bool asc = (tid & sz) == 0;
                    const uint64_t a = keys[tid], b = keys[partner];
                    if ((a > b) == asc) {
                        keys[tid] = b;
                        keys[partner] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid < nl) {
        const int p = int(uint32_t(keys[tid]));
        ws->ent_pair[tid] = p;
        ws->ent_tok[tid] = p / k;
    }
    if (tid == 0) {
        int ng = 0, prev_e = -1;
        for (int i = 0; i < nl; ++i) {
            const int e = int(uint32_t(keys[i] >> 32));
            if (i == 0 || e != prev_e) {
                ws->grp_exp[ng] = e;
                ws->grp_start[ng] = i;
                ++ng;
                prev_e = e;
            }
        }
        ws->grp_start[ng] = nl;
        ws->n_groups = ng;
        ws->n_dead = s_n_dead;
    }
}

// Unpacks one MXFP4 block from shared memory into non-interleaved (lo, hi) int8x4 quads so q8_1 activations dot
// without per-token byte permutations. Exact integer sum matches row_dot bit-for-bit.
__device__ __forceinline__ void unpack_mxfp4_block_smem(const uint8_t* __restrict__ s_slice, int b_local,
                                                        float& scale, int (&w_lo)[4], int (&w_hi)[4]) {
    const int off = b_local * kMxfp4BlockBytes;
    const int sh = (b_local & 3) * 8;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(s_slice + (off & ~3));
    const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2], w3 = wp[3], w4 = wp[4];
    scale = mxfp4_scale((uint8_t) ((w0 >> sh) & 0xff));
    const uint32_t ns[4] = {
        __funnelshift_rc(w0, w1, sh + 8),
        __funnelshift_rc(w1, w2, sh + 8),
        __funnelshift_rc(w2, w3, sh + 8),
        __funnelshift_rc(w3, w4, sh + 8),
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int2 p = mx4_signed_pair(ns[k]);
        w_lo[k] = p.x;
        w_hi[k] = p.y;
    }
}

template <int WARPS, int NC>
__device__ __forceinline__ void gu_paired_chunk(const uint8_t* __restrict__ gw_row0,
                                                const uint8_t* __restrict__ uw_row0, size_t step_bytes, int n_passes,
                                                int nb, uint8_t* __restrict__ sw_w, const Q81* __restrict__ x,
                                                const int (&tok)[NC], float clamp, int warp, int lane,
                                                float (&h_smem)[5][32]) {
    constexpr int kRowGroups = 32 / WARPS;
    auto issue_slice = [&](int q, int it, int buf) {
        uint8_t* dst = sw_w + buf * 1088;
        const size_t off = (size_t) q * step_bytes + (size_t) it * 544;
        const uint8_t* gp = gw_row0 + off;
        const uint8_t* up = uw_row0 + off;
        cp_async_ca_16(dst + lane * 16, gp + lane * 16);
        if (lane < 2) cp_async_ca_16(dst + (32 + lane) * 16, gp + (32 + lane) * 16);
        cp_async_ca_16(dst + 544 + lane * 16, up + lane * 16);
        if (lane < 2) cp_async_ca_16(dst + 544 + (32 + lane) * 16, up + (32 + lane) * 16);
        cp_async_commit();
    };
    const int total_steps = kRowGroups * n_passes;
    issue_slice(0, 0, 0);
    float acc_g[NC], acc_u[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        acc_g[c] = 0.f;
        acc_u[c] = 0.f;
    }

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        const int q = step / n_passes, it = step % n_passes;
        if (step + 1 < total_steps) {
            issue_slice((step + 1) / n_passes, (step + 1) % n_passes, nxt);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        const uint8_t* s_g = sw_w + cur * 1088;
        const uint8_t* s_u = s_g + 544;
        float sg, su;
        int wg_lo[4], wg_hi[4], wu_lo[4], wu_hi[4];
        unpack_mxfp4_block_smem(s_g, lane, sg, wg_lo, wg_hi);
        unpack_mxfp4_block_smem(s_u, lane, su, wu_lo, wu_hi);
        const int b = lane + 32 * it;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81* xb = x + (size_t) tok[c] * nb + b;
            const int* qp = reinterpret_cast<const int*>(xb->qs);
            int qv[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) qv[k] = __ldg(qp + k);
            const float xd = __low2float(__ldg(&xb->ds));
            int dg = 0, du = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                dg = __dp4a(wg_lo[k], qv[k], dg);
                dg = __dp4a(wg_hi[k], qv[k + 4], dg);
                du = __dp4a(wu_lo[k], qv[k], du);
                du = __dp4a(wu_hi[k], qv[k + 4], du);
            }
            acc_g[c] += sg * (xd * (float) dg);
            acc_u[c] += su * (xd * (float) du);
        }
        if (it == n_passes - 1) {
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const float vg = warp_sum(acc_g[c]);
                const float vu = warp_sum(acc_u[c]);
                if (lane == 0) {
                    const float g_val = fminf(vg, clamp);
                    const float u_val = fminf(fmaxf(vu, -clamp), clamp);
                    h_smem[c][q * WARPS + warp] = g_val / (1.f + __expf(-g_val)) * u_val;
                }
                acc_g[c] = 0.f;
                acc_u[c] = 0.f;
            }
        }
    }
}

// Grid (n_ff / 32, max_pairs): 16 warps process 32 rows (2 row-groups) of paired gate+up for one distinct expert group,
// streaming 32-block (544-byte) slices via double-buffered 16-byte cp.async.ca and quantizing up to 5 tokens in parallel.
__global__ void __launch_bounds__(512, 2) k_gate_up_cpasync(const uint8_t* __restrict__ gw,
                                                            const uint8_t* __restrict__ uw, int n_in, int n_ff,
                                                            const Q81* x, const MoeGroupWs* ws, float clamp,
                                                            kernels::Q81Fm* __restrict__ h_q8) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    constexpr int kWarps = 16;
    __shared__ alignas(16) uint8_t sw[kWarps * 2 * 1088];
    __shared__ float h_smem[5][32];
    const int ng = ws->n_groups;
    const int g = (int) blockIdx.y;
    if (g >= ng) return;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nb = n_in / kMxfp4BlockElems;
    const int n_passes = nb / 32;
    const size_t row_bytes = (size_t) nb * kMxfp4BlockBytes;
    const int e = ws->grp_exp[g];
    const int r0 = (int) blockIdx.x * 32 + warp;
    const uint8_t* gw_row0 = gw + ((size_t) e * n_ff + r0) * row_bytes;
    const uint8_t* uw_row0 = uw + ((size_t) e * n_ff + r0) * row_bytes;
    const size_t step_bytes = (size_t) kWarps * row_bytes;
    uint8_t* sw_w = sw + warp * (2 * 1088);

    const int e0 = ws->grp_start[g], e1 = ws->grp_start[g + 1];
    for (int ei = e0; ei < e1; ei += 5) {
        const int n = min(5, e1 - ei);
        if (n == 1) {
            const int tok[1] = {ws->ent_tok[ei]};
            gu_paired_chunk<kWarps, 1>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, tok, clamp, warp, lane,
                                       h_smem);
        } else if (n == 2) {
            const int tok[2] = {ws->ent_tok[ei], ws->ent_tok[ei + 1]};
            gu_paired_chunk<kWarps, 2>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, tok, clamp, warp, lane,
                                       h_smem);
        } else if (n == 3) {
            const int tok[3] = {ws->ent_tok[ei], ws->ent_tok[ei + 1], ws->ent_tok[ei + 2]};
            gu_paired_chunk<kWarps, 3>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, tok, clamp, warp, lane,
                                       h_smem);
        } else if (n == 4) {
            const int tok[4] = {ws->ent_tok[ei], ws->ent_tok[ei + 1], ws->ent_tok[ei + 2], ws->ent_tok[ei + 3]};
            gu_paired_chunk<kWarps, 4>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, tok, clamp, warp, lane,
                                       h_smem);
        } else {
            const int tok[5] = {ws->ent_tok[ei], ws->ent_tok[ei + 1], ws->ent_tok[ei + 2], ws->ent_tok[ei + 3],
                                ws->ent_tok[ei + 4]};
            gu_paired_chunk<kWarps, 5>(gw_row0, uw_row0, step_bytes, n_passes, nb, sw_w, x, tok, clamp, warp, lane,
                                       h_smem);
        }
        __syncthreads();
        if (warp < n) {
            const int pair = ws->ent_pair[ei + warp];
            kernels::q8_1_store_fm(h_smem[warp][lane], h_q8,
                                   (size_t) pair * (size_t) (n_ff / 32) + (size_t) blockIdx.x, lane);
        }
        __syncthreads();
    }
}

template <int NFF_BLKS, int NC>
__device__ __forceinline__ void down_pair_dot(const uint8_t* __restrict__ sw_w, const Q81* __restrict__ h,
                                              const int (&pair)[NC], int lane, int n_out, int r0,
                                              float* __restrict__ d) {
    constexpr int kRowB = NFF_BLKS * kMxfp4BlockBytes;
    constexpr int kIters = (NFF_BLKS + 31) / 32;
    const uint8_t* sr0 = sw_w;
    const uint8_t* sr1 = sw_w + kRowB;
    float a0[NC], a1[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        a0[c] = 0.f;
        a1[c] = 0.f;
    }
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int b = lane + 32 * it;
        if (b < NFF_BLKS) {
            float sc0, sc1;
            int w0_lo[4], w0_hi[4], w1_lo[4], w1_hi[4];
            unpack_mxfp4_block_smem(sr0, b, sc0, w0_lo, w0_hi);
            unpack_mxfp4_block_smem(sr1, b, sc1, w1_lo, w1_hi);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81* hb = h + (size_t) pair[c] * NFF_BLKS + b;
                const int* qp = reinterpret_cast<const int*>(hb->qs);
                int qv[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) qv[k] = __ldg(qp + k);
                const float xd = __low2float(__ldg(&hb->ds));
                int s0 = 0, s1 = 0;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    s0 = __dp4a(w0_lo[k], qv[k], s0);
                    s0 = __dp4a(w0_hi[k], qv[k + 4], s0);
                    s1 = __dp4a(w1_lo[k], qv[k], s1);
                    s1 = __dp4a(w1_hi[k], qv[k + 4], s1);
                }
                a0[c] += sc0 * (xd * (float) s0);
                a1[c] += sc1 * (xd * (float) s1);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float o0 = warp_sum(a0[c]);
        const float o1 = warp_sum(a1[c]);
        if (lane == 0) {
            d[(size_t) pair[c] * n_out + r0 + 0] = o0;
            d[(size_t) pair[c] * n_out + r0 + 1] = o1;
        }
    }
}

// Grid (n_out / 16, max_pairs): 16 contiguous rows streamed via cooperative 256-thread cp.async.ca; weights are
// preloaded ahead of pdl_wait() (ws was written before k_gate_up_cpasync released its dependents).
// Inactive pairs (when has_live is true) are zeroed in the trailing y-slots [n_groups, n_groups + n_dead).
template <int NFF_BLKS>
__global__ void __launch_bounds__(256, 4) k_down_cpasync(const uint8_t* __restrict__ dw, int n_out, const Q81* h,
                                                         const MoeGroupWs* ws, bool has_live,
                                                         float* __restrict__ d) {
    constexpr int kRowB = NFF_BLKS * kMxfp4BlockBytes;
    constexpr int kPairB = 2 * kRowB;
    constexpr int kBlkU4 = (16 * kRowB) / 16;
    __shared__ alignas(16) uint8_t sw[8 * kPairB];
    const int ng = ws->n_groups;
    const int by = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int blk_r0 = (int) blockIdx.x * 16;
    const int r0 = blk_r0 + warp * 2;
    if (by >= ng) {
        kernels::pdl_wait();
        kernels::pdl_launch_dependents();
        if (has_live && by < ng + ws->n_dead) {
            const int dp = ws->dead_pair[by - ng];
            if (lane < 2) d[(size_t) dp * n_out + r0 + lane] = 0.f;
        }
        return;
    }
    const int e = ws->grp_exp[by];
    const uint8_t* blk_src = dw + ((size_t) e * n_out + blk_r0) * kRowB;
    constexpr int kFull = kBlkU4 / 256, kRem = kBlkU4 % 256;
#pragma unroll
    for (int i = 0; i < kFull; ++i) {
        const int u = i * 256 + tid;
        cp_async_ca_16(sw + u * 16, blk_src + u * 16);
    }
    if constexpr (kRem > 0) {
        if (tid < kRem) {
            const int u = kFull * 256 + tid;
            cp_async_ca_16(sw + u * 16, blk_src + u * 16);
        }
    }
    cp_async_commit();
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    cp_async_wait<0>();
    __syncthreads();
    uint8_t* sw_w = sw + warp * kPairB;

    const int e0 = ws->grp_start[by], e1 = ws->grp_start[by + 1];
    for (int ei = e0; ei < e1; ei += 5) {
        const int n = min(5, e1 - ei);
        if (n == 1) {
            const int ps[1] = {ws->ent_pair[ei]};
            down_pair_dot<NFF_BLKS, 1>(sw_w, h, ps, lane, n_out, r0, d);
        } else if (n == 2) {
            const int ps[2] = {ws->ent_pair[ei], ws->ent_pair[ei + 1]};
            down_pair_dot<NFF_BLKS, 2>(sw_w, h, ps, lane, n_out, r0, d);
        } else if (n == 3) {
            const int ps[3] = {ws->ent_pair[ei], ws->ent_pair[ei + 1], ws->ent_pair[ei + 2]};
            down_pair_dot<NFF_BLKS, 3>(sw_w, h, ps, lane, n_out, r0, d);
        } else if (n == 4) {
            const int ps[4] = {ws->ent_pair[ei], ws->ent_pair[ei + 1], ws->ent_pair[ei + 2], ws->ent_pair[ei + 3]};
            down_pair_dot<NFF_BLKS, 4>(sw_w, h, ps, lane, n_out, r0, d);
        } else {
            const int ps[5] = {ws->ent_pair[ei], ws->ent_pair[ei + 1], ws->ent_pair[ei + 2], ws->ent_pair[ei + 3],
                               ws->ent_pair[ei + 4]};
            down_pair_dot<NFF_BLKS, 5>(sw_w, h, ps, lane, n_out, r0, d);
        }
    }
}

__device__ __forceinline__ void moe_native_prepare_stage(int block, int thread, const uint8_t* __restrict__ experts,
                                                        size_t expert_bytes, MoeGroupWs* __restrict__ ws,
                                                        int64_t n_out, bool has_live, float* __restrict__ d) {
    // Block zero resolves expert addresses. Each block also clears one masked pair when present.
    if (block == 0 && thread < ws->n_groups) {
        const uint8_t* blob = experts + (size_t) ws->grp_exp[thread] * expert_bytes;
        ws->grp_ptr[thread] = reinterpret_cast<unsigned long long>(blob);
    }
    if (has_live && block < ws->n_dead) {
        float* row = d + (size_t) ws->dead_pair[block] * n_out;
        for (int64_t i = thread; i < n_out; i += kMaxGroupPairs) row[i] = 0.f;
    }
}

__global__ void __launch_bounds__(kMaxGroupPairs) k_moe_native_prepare(const uint8_t* __restrict__ experts,
                                                                     size_t expert_bytes, MoeGroupWs* __restrict__ ws,
                                                                     int64_t n_out, bool has_live, float* __restrict__ d) {
    moe_native_prepare_stage((int) blockIdx.x, (int) threadIdx.x, experts, expert_bytes, ws, n_out, has_live, d);
}

}  // namespace

size_t dspark_moe_group_workspace_bytes() { return sizeof(MoeGroupWs); }

void dspark_moe_group(const int32_t* ids, int n_tokens, int k, const int32_t* live_rows, int live_stride,
                      void* workspace, void* stream) {
    const int pairs = n_tokens * k;
    if (n_tokens <= 0 || k <= 0 || pairs > kMaxGroupPairs)
        throw std::invalid_argument("dspark_moe_group: pairs out of range");
    auto* ws = static_cast<MoeGroupWs*>(workspace);
    if (pairs <= 32) {
        kernels::launch_pdl(k_moe_group_warp, dim3(1), dim3(32), 0, (cudaStream_t) stream, ids, pairs, k, live_rows,
                            live_stride, ws);
    } else {
        kernels::launch_pdl(k_moe_group_block, dim3(1), dim3(256), 0, (cudaStream_t) stream, ids, pairs, k, live_rows,
                            live_stride, ws);
    }
    check_cuda("dspark_moe_group");
}

void dspark_moe_gate_up_grouped(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1,
                                const void* group_ws, int max_pairs, float clamp, void* h_q8_1, void* stream) {
    if (n_in < 1024 || n_in % 1024 != 0 || n_ff <= 0 || n_ff % 32 != 0 || max_pairs <= 0 ||
        max_pairs > kMaxGroupPairs || (reinterpret_cast<uintptr_t>(gate_w) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(up_w) & 15u) != 0u) {
        throw std::invalid_argument("dspark_moe_gate_up_grouped: shape or alignment");
    }
    const dim3 grid((unsigned) (n_ff / 32), (unsigned) max_pairs);
    kernels::launch_pdl(k_gate_up_cpasync, grid, dim3(512), 0, (cudaStream_t) stream,
                        static_cast<const uint8_t*>(gate_w), static_cast<const uint8_t*>(up_w), n_in, n_ff,
                        static_cast<const Q81*>(x_q8_1), static_cast<const MoeGroupWs*>(group_ws), clamp,
                        static_cast<kernels::Q81Fm*>(h_q8_1));
    check_cuda("dspark_moe_gate_up_grouped");
}

void dspark_moe_down_grouped(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const void* group_ws,
                             int max_pairs, bool has_live, float* d, void* stream) {
    if (n_ff != 2304 || n_out <= 0 || n_out % 16 != 0 || max_pairs <= 0 || max_pairs > kMaxGroupPairs ||
        (reinterpret_cast<uintptr_t>(down_w) & 15u) != 0u) {
        throw std::invalid_argument("dspark_moe_down_grouped: shape or alignment");
    }
    const dim3 grid((unsigned) (n_out / 16), (unsigned) max_pairs);
    kernels::launch_pdl(k_down_cpasync<kDownBlks2304>, grid, dim3(256), 0, (cudaStream_t) stream,
                        static_cast<const uint8_t*>(down_w), n_out, static_cast<const Q81*>(h_q8_1),
                        static_cast<const MoeGroupWs*>(group_ws), has_live, d);
    check_cuda("dspark_moe_down_grouped");
}

void dspark_moe_native_grouped(const kernels::NativeExpertLayout& layout, const void* experts, const void* x_q8_1,
                              void* group_ws, int max_pairs, bool has_live, void* scratch, float* d, void* stream) {
    if (max_pairs <= 0 || max_pairs > kMaxGroupPairs)
        throw std::invalid_argument("dspark_moe_native_grouped: pairs out of range");
    auto* ws = static_cast<MoeGroupWs*>(group_ws);
    k_moe_native_prepare<<<has_live ? max_pairs : 1, kMaxGroupPairs, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(experts), layout.bytes, ws, layout.n_embd, has_live, d);
    check_cuda("dspark_moe_native_grouped/prepare");
    kernels::native_expert_grouped(layout, ws->grp_ptr, ws->grp_start, &ws->n_groups, ws->ent_pair, ws->ent_tok,
                                   max_pairs, max_pairs, x_q8_1, scratch, d, stream);
}

}  // namespace basalt::models::deepseek41
