// src/kernels/cuda/iq_kernels_launch.cuh - the launch helpers of iq_kernels.cu: the format predicates, the mmvq
// and gate/up launches (with the tensor-core gate and the grid size) and the down launches.
#pragma once

#include "gu2.cuh"
#include "iq_kernels_down.cuh"
#include "iq_kernels_quant.cuh"

#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace basalt::kernels {
namespace {

// the types dq_dispatch dequantizes; every host entry point accepts them for every role, and a down-only format
// (e.g. IQ4_NL, Q5_1) is refused as gate/up by native_expert_supported's gu_qk, not here
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 19 || t == 22 || t == 23 || t == 29 || t == 42 || t == 10 || t == 11 ||
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 8 || t == 39 || t == 40 || t == 46;
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define QK_CASE(T) case T: return Fmt<T>::qk;
        GU_FMTS(QK_CASE)
#undef QK_CASE
        default: return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define QK_CASE(T) case T: return Fmt<T>::qk;
        D_FMTS(QK_CASE)
#undef QK_CASE
        default: return 0;
    }
}

// The per-column kernels instead of the ones that decode a weight part once for every column (the same bits; tests)
bool g_old_kernels = false;
// native_expert_grouped's launches before the group stride and the fused SwiGLU (native_grouped_set_v1; tests): also
// the warp-a-row down kernel instead of native_down_sub8_kernel (the same bits)
bool g_grouped_v1 = false;
// the grid formats' gate/up rows two a warp (native_gu2_kernel), and the SwiGLU pass inside the down kernel
// (native_down2_kernel); native_grouped_set_gu2 sets it for tests.  The same bits.
int g_gu2 = 2;
// This thread's grouped calls may launch SwiGLU/down as programmatic dependents (see native_grouped_set_dependents)
inline thread_local bool t_dependents = true;
// the most block rows a grouped call launches when its caller leaves grid_groups to it (more groups take the stride;
// the same bits)
constexpr int g_dec_gy = 24;
// Whether the current device and the stream kernel's compiled image both support sm_90+ programmatic dependent
// launches and TMA/mbarrier stream stages; an sm_89 (-DPEER_ADA=ON) or sm_86/sm_80 (-DPEER_AMPERE=ON) peer card
// takes plain launches and the tile kernels.
bool sm90_usable(const void* func) {
    static std::atomic<int> ok[64];   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       major >= 9 && cudaFuncGetAttributes(&fa, func) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        v = q && fa.ptxVersion >= 90 && fa.binaryVersion >= 90 ? 1 : 2;
        ok[dev].store(v, std::memory_order_release);
    }
    return v == 1;
}
// The codebook tables stay in constant memory here (blocks of 128 threads, one per 4 rows): staging their 2-8 KB per block
// cost more than it saved, while the grouped expert kernels gain from it (bitwise the same either way).
template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 cudaStream_t s) {
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    auto go = [&](auto kernel) { launch_pdl(kernel, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols); };
    if constexpr (!kSplit<TY>) go(mmvq_kernel<TY>);
    else if (g_old_kernels) go(mmvq_kernel<TY>);
    else if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
    else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
    else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
    else if (ncols <= 6) go(mmvq_multi_kernel<TY, 6>);
    else go(mmvq_multi_kernel<TY, 8>);   // 8 at a time past 8
}

// swiglu_q8_1_entries_kernel's body after the wait
__global__ void __launch_bounds__(256) swiglu_q8_1_entries_pdl_kernel(const float* __restrict__ gate,
                                                                      const float* __restrict__ up,
                                                                      const int32_t* __restrict__ grp_start,
                                                                      const int32_t* __restrict__ n_groups, int n_ff,
                                                                      block_q8_1* __restrict__ hq) {
    pdl_trigger();
    const long long lo = (long long) grp_start[0] * n_ff, hi = (long long) grp_start[*n_groups] * n_ff;
    pdl_wait();
    for (long long i = lo + (long long) blockIdx.x * blockDim.x + threadIdx.x; i < hi;
         i += (long long) gridDim.x * blockDim.x) {
        const float g = gate[i];
        const float h = __fmul_rn(g / (1.0f + __expf(-g)), up[i]);
        q8_1_store(h, hq, i);
    }
}

template<int TG>
void launch_gu(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up, bool allow_mma, bool rows2 = false, bool mxfp4_cpasync = false) {
    if constexpr (kGu2Q2<TG>) {
        if (allow_mma && g_gu2 && !g_old_kernels && (gu2_usable(L) || gu2_usable(L, 160))) {
            const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), grid.y);
            if (gu2_usable(L)) native_gu2_kernel<TG><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else native_gu2_kernel<TG, TG, 160><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (TG == 40 || TG == 8 || TG == 46) {   // n_embd 2304 (NVFP4 rows of 144 calls, Q8_0 of 288): the unrolled row
        constexpr int kc = TG == 40 ? 144 : 288;
        if (!g_old_kernels && L.n_embd == 2304) {
            native_gu_multi_kernel<TG, false, kc><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (TG == 40) {   // NVFP4 n_embd 2048 (32 blocks * 4 calls = 128): the unrolled row
        if (!g_old_kernels && L.n_embd == 2048) {
            if (rows2 && L.n_ff % 2 == 0) {
                const dim3 g2((unsigned) ((L.n_ff + GU_ROWS - 1) / GU_ROWS), grid.y);
                native_gu_rows2_kernel<40, 128><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
            native_gu_multi_kernel<40, false, 128><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (TG == 39) {
        if (allow_mma && !g_old_kernels && mxfp4_cpasync && mxfp4_gu_cpasync_usable(L)) {
            const dim3 g2((unsigned) ((2 * L.n_ff + 2 * GU_ROWS - 1) / (2 * GU_ROWS)), grid.y);
            native_gu_mxfp4_cpasync_kernel<<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (!g_old_kernels && L.n_embd == 2048) {
            native_gu_multi_kernel<39, false, 128><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (allow_mma && !g_old_kernels && mxfp4_gu_staged_usable(L)) {
            const dim3 g4((unsigned) ((2 * L.n_ff + 31) / 32), grid.y);
            native_gu_staged_kernel<<<g4, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (allow_mma && !g_old_kernels && mxfp4_gu_pair24_usable(L)) {   // n_embd 768: two rows a warp
            const dim3 g2((unsigned) ((2 * L.n_ff + 2 * GU_ROWS - 1) / (2 * GU_ROWS)), grid.y);
            native_gu_mxfp4_pair24_kernel<<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (!kSplit<TG>) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_old_kernels) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else native_gu_multi_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}

// The rows native_down_sub8_kernel takes: kDownSub8Calls calls of a split format that native_down_multi_kernel runs
// through its generic path (not the n_ff 640 paths): n_ff 2304 of 256-value blocks, or NVFP4 at n_ff 1152 or 512.
template<int TD>
bool down_sub8(const NativeExpertLayout& L) {
    if constexpr (TD == 40) return L.n_ff == 1152 || L.n_ff == 512;
    else if constexpr (TD == 8 || TD == 46) return L.n_ff == 1152 && L.n_embd == 2304;   // Q8_0 at 1152 x 2304: 144 calls
    else if constexpr (kDown40<TD> || TD == 42) return false;
    else return L.n_ff % Fmt<TD>::qk == 0 && (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb == kDownSub8Calls;
}

template<int TD>
void launch_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out, bool dep = false, bool mxfp4_cpasync = false) {
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (g_old_kernels) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (!g_grouped_v1 && down_sub8<TD>(L)) {
        const dim3 g8((unsigned) ((L.n_embd + kDownSub8Rows - 1) / kDownSub8Rows), grid.y);
        if constexpr (TD == 40) {
            if (L.n_ff == 512) {   // 32 calls a row
                if (dep) launch_dependent(native_down_sub8_kernel<40, true, 32>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_sub8_kernel<40, false, 32><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                return;
            }
        }
        if (dep) launch_dependent(native_down_sub8_kernel<TD, true>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_sub8_kernel<TD><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if constexpr (TD == 39) {
        if (!g_grouped_v1 && mxfp4_cpasync && mxfp4_down_cpasync_usable(L)) {
            const dim3 gd16((unsigned) ((L.n_embd + 15) / 16), grid.y);
            if (L.n_ff == 2304) {
                if (dep) launch_dependent(native_down_mxfp4_cpasync_kernel<72, true>, gd16, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_mxfp4_cpasync_kernel<72, false><<<gd16, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            } else {
                if (dep) launch_dependent(native_down_mxfp4_cpasync_kernel<64, true>, gd16, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_mxfp4_cpasync_kernel<64, false><<<gd16, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            }
            return;
        }
        if (!g_grouped_v1 && L.n_ff == 2048) {
            if (dep) launch_dependent(native_down_multi_kernel<39, true, 128>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_multi_kernel<39, false, 128><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
        if (mxfp4_down_staged_usable(L)) {
            if (dep) launch_dependent(native_down_staged_kernel<true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_staged_kernel<false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
        if (dep) launch_dependent(native_down_multi_kernel<39, true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_multi_kernel<39><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (dep) launch_dependent(native_down_multi_kernel<TD, true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else native_down_multi_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace
}  // namespace basalt::kernels
