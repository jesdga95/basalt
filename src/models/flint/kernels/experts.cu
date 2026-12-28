// src/models/flint/kernels/experts.cu - Flint's routed experts on tensor cores with f16 activations: the shared tile kernels
// of kernels/cuda/expert_tile.cuh at its widths.
#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/flint/kernels.hpp"
#include "basalt/throw.hpp"
#include "kernels/cuda/expert_tile.cuh"

#include <cuda_runtime.h>

namespace basalt::models::flint {
namespace {

namespace bk = basalt::kernels;
namespace xt = basalt::kernels::xt;

constexpr int kE = 2048, kF = 512;   // the widths the kernels are built for

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw_runtime("flint %s: %s", what, cudaGetErrorString(e));
}

// The rows' sum runs in moe_end: nothing to finish in the down's blocks.
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

// The tile shapes by the call's pairs. An entry's bits are the same at every shape.
constexpr int kSmallPairs = 128, kWidePairs = 1024;
template <int K> using Small = xt::Cfg<xt::kNvfp4, K, 8, 64, 3>;
template <int K> using Mid = xt::Cfg<xt::kNvfp4, K, 16, 128, 2>;
template <int K> using Wide = xt::Cfg<xt::kNvfp4, K, 32, 128, 2>;

template <class C>
void gate_up(const ExpertCall& e, const xt::Plan& p, cudaStream_t s) {
    constexpr auto kern = xt::gate_up_kernel<xt::kNvfp4, kE, C>;
    (void) bk::cuda_launch::ensure_dynamic_smem<kern>(C::SMEM);
    const dim3 grid((unsigned) (xt::max_tiles(e.pairs, e.n_expert, C::TT) * (2 * kF / C::ROWS)));
    bk::launch_pdl(kern, grid, dim3(C::NT), (size_t) C::SMEM, s, p, e.L, static_cast<const uint16_t*>(e.x), static_cast<uint16_t*>(e.h), true);
}

template <class C>
void down(const ExpertCall& e, const xt::Plan& p, cudaStream_t s) {
    constexpr auto kern = xt::down_kernel<xt::kNvfp4, kF, C, NoFinish>;
    (void) bk::cuda_launch::ensure_dynamic_smem<kern>(C::SMEM);
    const dim3 grid((unsigned) (xt::max_tiles(e.pairs, e.n_expert, C::TT) * (kE / C::ROWS)));
    bk::launch_pdl(kern, grid, dim3(C::NT), (size_t) C::SMEM, s, p, e.L, static_cast<const uint16_t*>(e.h), e.out, NoFinish{}, false, true);
}

}  // namespace

void experts(const ExpertCall& e, void* stream) {
    if (e.L.gu_type != xt::kNvfp4 || e.L.d_type != xt::kNvfp4 || e.L.n_embd != kE || e.L.n_ff != kF || e.n_expert > xt::kMaxGroups ||
        e.pairs <= 0)
        throw_invalid("flint experts: the experts' format or shape");
    xt::Plan p;
    p.ptr = e.ptr, p.start = e.start, p.n_groups = e.n_groups, p.dst = e.dst, p.tok = e.tok;
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.pairs < kSmallPairs) gate_up<Small<kE>>(e, p, s), down<Small<kF>>(e, p, s);
    else if (e.pairs < kWidePairs) gate_up<Mid<kE>>(e, p, s), down<Mid<kF>>(e, p, s);
    else gate_up<Wide<kE>>(e, p, s), down<Wide<kF>>(e, p, s);
    check("experts");
}

}  // namespace basalt::models::flint
