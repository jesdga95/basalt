// Separate grouped gate/up projections, each decoded with its own row codec.
// The runtime-width Split/row_dot_multi templates match the uniform projections without requantizing weights.
// Keeping their instantiations in this translation unit bounds the grouped dispatcher's build time.
#include "iq_kernels_files.hpp"
#include "iq_kernels_multi.cuh"

#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

// The same rows/group/entry/cluster walk as native_gu_multi_kernel<TG, STAGE_GRID, KC=0>, on one side only:
// for gate rows, w_off = row * L.gu_row into gate; for up rows, w_off = L.up_off + row * L.up_row into up.
template<int TG, bool STAGE_GRID = kStageIqGrid<TG>>
__global__ void __launch_bounds__(256) native_gu_side_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                              int side, float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * GU_ROWS + warp;             // 0 .. n_ff - 1 (one side)
    if (row >= (int) L.n_ff) return;
    const bool is_up = side != 0;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) row * (is_up ? L.up_row : L.gu_row);
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TG>(grp_ptr[g], L, is_up ? 1 : 0);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = e1 - e < GRP_NC ? e1 - e : GRP_NC;
            if (n == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<TG, 1, true, STAGE_GRID>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                tail_scale<TG>(s1, sc);
                if (lane == 0) dst[(size_t) e * L.n_ff + row] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                float s2[2];
                row_dot_multi<TG, 2, true, STAGE_GRID>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                tail_scale<TG>(s2, sc);
                if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + row] = s2[lane];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = ent_tok[e + (c < n ? c : n - 1)] * xb;
                float s[GRP_NC];
                row_dot_multi<TG, GRP_NC, false, STAGE_GRID>(wr, xq, off, n, nb, lane, s, s_grid);
                tail_scale<TG>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + row] = s[c];
            }
        }
    }
}

}  // namespace

namespace iq_files {

bool grouped_gu_side(int type, dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                     const int32_t* n_groups, const int32_t* ent_tok, const void* x_q8_1, const NativeExpertLayout& L,
                     bool up_side, float* gate, float* up) {
    const block_q8_1* X = (const block_q8_1*) x_q8_1;
    switch (type) {
#define GU_SIDE_CASE(T) case T: \
        native_gu_side_kernel<T><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, up_side ? 1 : 0, gate, up); break;
        GU_SIDE_FMTS(GU_SIDE_CASE)
#undef GU_SIDE_CASE
        default:
            basalt::log::error("basalt", "native_expert_grouped: mixed gate/up side type %d has no decode template", type);
            return false;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "native_expert_grouped: mixed gate/up side type %d: %s", type, cudaGetErrorString(e));
        return false;
    }
    return true;
}

void load_mixed_gu() { cuda_launch::load_module<native_gu_side_kernel<21>>(); }

}  // namespace iq_files

}  // namespace basalt::kernels
