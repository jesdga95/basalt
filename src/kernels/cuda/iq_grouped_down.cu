// src/kernels/cuda/iq_grouped_down.cu - the grouped experts' down rows (iq_kernels_files.hpp).
#include "iq_kernels_files.hpp"

#include "gu2.cuh"   // the dependent launch
#include "iq1_window_down.cuh"
#include "iq_kernels_down.cuh"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

// a down kernel as a programmatic dependent (its DEP form), or plain
template<typename... KArgs, typename... Args>
void launch_down_kernel(void (*dependent)(KArgs...), void (*plain)(KArgs...), dim3 grid, cudaStream_t s, bool dep, Args... args) {
    if (dep) launch_dependent(dependent, grid, s, args...);
    else plain<<<grid, 256, 0, s>>>(args...);
}

template<int TD>
void launch_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out, bool dep, bool old_kernels, bool v1) {
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (old_kernels) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (!v1 && down_sub8<TD>(L)) {
        const dim3 g8((unsigned) ((L.n_embd + kDownSub8Rows - 1) / kDownSub8Rows), grid.y);
        if constexpr (TD == 40) {
            if (L.n_ff == 512) {   // 32 calls a row
                launch_down_kernel(native_down_sub8_kernel<40, true, 32>, native_down_sub8_kernel<40, false, 32>, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                return;
            }
            if (L.n_ff == 704) {   // 44 calls a row
                launch_down_kernel(native_down_sub8_kernel<40, true, 44>, native_down_sub8_kernel<40, false, 44>, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                return;
            }
        }
        if constexpr (TD == 19) {
            if (iq1w::down_takes(L)) {
                launch_down_kernel(iq1w::down_kernel<true>, iq1w::down_kernel<false>, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                return;
            }
        }
        launch_down_kernel(native_down_sub8_kernel<TD, true>, native_down_sub8_kernel<TD>, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if constexpr (TD == 39) {   // the MXFP4 kernels of iq_kernels.cu come first (launch_down_mxfp4)
        if (!v1 && L.n_ff == 2048)
            launch_down_kernel(native_down_multi_kernel<39, true, 128>, native_down_multi_kernel<39, false, 128>, grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else
            launch_down_kernel(native_down_multi_kernel<39, true>, native_down_multi_kernel<39>, grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else launch_down_kernel(native_down_multi_kernel<TD, true>, native_down_multi_kernel<TD>, grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace

namespace iq_files {

void grouped_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const void* hq, const NativeExpertLayout& L, float* out,
                  bool dep, bool old_kernels, bool v1) {
    switch (L.d_type) {
#define DOWN_CASE(T)                                                                                                     \
    case T:                                                                                                             \
        launch_down<T>(grid, s, grp_ptr, grp_start, n_groups, ent_dst, (const block_q8_1*) hq, L, out, dep, old_kernels, v1); \
        break;
        D_FMTS(DOWN_CASE)
#undef DOWN_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: down type %d", L.d_type); std::exit(1);
    }
}

void load_grouped_down() { cuda_launch::load_module<native_down_multi_kernel<GGML_TYPE_IQ4_XS>>(); }

}  // namespace iq_files
}  // namespace basalt::kernels
