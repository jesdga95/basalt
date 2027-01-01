// src/kernels/cuda/exl3_pair_rates.cu - the PAIR1 products of one rate, a kernel a rate (exl3_pair.cuh).
#include "exl3_pair.cuh"
#include "exl3_rows.cuh"

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels {
namespace {

#define STQ_PAIR_RATES(X) X(16) X(18) X(20) X(22) X(24) X(26) X(28) X(30) X(32) X(34) X(36) X(38) X(40) X(42) \
                          X(44) X(46) X(48) X(50) X(52) X(54) X(56) X(58) X(60) X(62) X(64)
#define STQ_PAIR_W18_RATES(X) X(44) X(46) X(48) X(50) X(52) X(54) X(56) X(58) X(60) X(62) X(64)

template<int NWARP>
void launch_rate(int n, int window, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    if (window == cpu::kStqPairW18Window) {
        switch (n) {
#define X(N) case N: launch_pdl(exl3_rows_kernel<0, N, NWARP, 18>, grid, dim3(32 * NWARP), 0, s, a); break;
            STQ_PAIR_W18_RATES(X)
#undef X
            default: basalt::log::error("basalt", "exl3_expert_grouped: PAIR1 W18 rate %d", n); std::exit(1);
        }
        return;
    }
    switch (n) {
#define X(N) case N: launch_pdl(exl3_rows_kernel<0, N, NWARP, 16>, grid, dim3(32 * NWARP), 0, s, a); break;
        STQ_PAIR_RATES(X)
#undef X
        default: basalt::log::error("basalt", "exl3_expert_grouped: PAIR1 rate %d", n); std::exit(1);
    }
}

}  // namespace

void launch_pair_rate(int n, int window, dim3 grid, cudaStream_t s, const RowsArgs& a) {
    const int nb = a.n_in / kHad;
    if (nb % 4 == 0) launch_rate<4>(n, window, grid, s, a);
    else if (nb % 5 == 0) launch_rate<5>(n, window, grid, s, a);
    else if (nb % 6 == 0) launch_rate<6>(n, window, grid, s, a);
    else launch_rate<8>(n, window, grid, s, a);
}

void load_pair_rates() { cuda_launch::load_module<exl3_rows_kernel<0, 64, 4, 16>>(); }

}  // namespace basalt::kernels
