// src/prefill/moe_mxfp8_peer.cu - MXFP8 peer prompt tiles compiled for the primary target and PEER_ADA.
#include "basalt/prefill/moe_mxfp8_peer.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/log.hpp"
#include "kernels/cuda/expert_tile.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace basalt::prefill::mxfp8_peer {
namespace {

namespace xt = basalt::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;

__global__ void pack_xh_bf16_kernel(const float* __restrict__ x, size_t words, uint32_t* __restrict__ xh) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const size_t col = xt::xh_pair_first(i);
    const __nv_bfloat162 h = __floats2bfloat162_rn(x[col], x[col + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

constexpr int kNarrow = 24, kSmall = 128, kWide = 512;
template<int K> using MxNarrow = xt::Cfg<xt::kMxfp8, K, 8, 64, 3>;
template<int K> using MxSmall = xt::Cfg<xt::kMxfp8, K, 8, 128, 3>;
template<int K> using MxMid = xt::Cfg<xt::kMxfp8, K, 16, 128, 2>;
template<int K> using MxWide = xt::Cfg<xt::kMxfp8, K, 32, 64, 2>;

template<int K, class C>
bool launch_gu(const basalt::kernels::NativeExpertLayout& L, int n_groups, const xt::Plan& plan, int pairs, int max_group,
               const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    constexpr auto k = xt::gate_up_kernel<xt::kMxfp8, K, C>;
    if (basalt::kernels::cuda_launch::ensure_dynamic_smem<k>(C::SMEM) != cudaSuccess) return false;
    xt::Plan p = plan;
    p.one_tile = max_group > 0 && max_group <= C::TT && pairs >= n_groups;
    const int tiles = p.one_tile ? n_groups : xt::max_tiles(pairs, n_groups, C::TT, max_group);
    const int items = tiles * (2 * (int) L.n_ff / C::ROWS);
    k<<<dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s>>>(p, L, xh, h, false);
    return true;
}

template<int KF, class C>
bool launch_dn(const basalt::kernels::NativeExpertLayout& L, int n_groups, const xt::Plan& plan, int pairs, int max_group,
               const uint16_t* h, float* y, cudaStream_t s) {
    constexpr auto k = xt::down_kernel<xt::kMxfp8, KF, C, NoFinish>;
    if (basalt::kernels::cuda_launch::ensure_dynamic_smem<k>(C::SMEM) != cudaSuccess) return false;
    xt::Plan p = plan;
    p.one_tile = max_group > 0 && max_group <= C::TT && pairs >= n_groups;
    const int tiles = p.one_tile ? n_groups : xt::max_tiles(pairs, n_groups, C::TT, max_group);
    const int items = tiles * ((int) L.n_embd / C::ROWS);
    k<<<dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s>>>(p, L, h, y, NoFinish{}, false, false);
    return true;
}

template<int KH, int KF>
bool dispatch_products(const basalt::kernels::NativeExpertLayout& L, int n_groups, const xt::Plan& plan, int pairs,
                       int max_group, const uint16_t* xh, uint16_t* h, float* y, cudaStream_t s) {
    if (pairs < kNarrow)
        return launch_gu<KH, MxNarrow<KH>>(L, n_groups, plan, pairs, max_group, xh, h, s) &&
               launch_dn<KF, MxNarrow<KF>>(L, n_groups, plan, pairs, max_group, h, y, s);
    if (pairs < kSmall)
        return launch_gu<KH, MxSmall<KH>>(L, n_groups, plan, pairs, max_group, xh, h, s) &&
               launch_dn<KF, MxSmall<KF>>(L, n_groups, plan, pairs, max_group, h, y, s);
    if (pairs < kWide)
        return launch_gu<KH, MxMid<KH>>(L, n_groups, plan, pairs, max_group, xh, h, s) &&
               launch_dn<KF, MxMid<KF>>(L, n_groups, plan, pairs, max_group, h, y, s);
    return launch_gu<KH, MxWide<KH>>(L, n_groups, plan, pairs, max_group, xh, h, s) &&
           launch_dn<KF, MxWide<KF>>(L, n_groups, plan, pairs, max_group, h, y, s);
}

bool dims_ok(int64_t n_embd, int64_t n_ff) { return n_embd == kHidden && n_ff == kFf; }

}  // namespace

bool supported(int device, int64_t n_embd, int64_t n_ff) {
    if (!dims_ok(n_embd, n_ff)) return false;
    if (device < 0) return true;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#if defined(BASALT_PEER_ADA)
    if (major == 8 && minor == 9) return true;
#endif
    return basalt::core::cuda_cc_is_ours(major, minor);
}

void pack_xh_bf16(const float* x, int rows, int64_t n_embd, uint16_t* xh, void* stream) {
    if (rows <= 0 || n_embd <= 0 || (n_embd % 16) != 0) return;
    const size_t words = (size_t) rows * (size_t) n_embd / 2;
    pack_xh_bf16_kernel<<<dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, (cudaStream_t) stream>>>(
        x, words, reinterpret_cast<uint32_t*>(xh));
}

bool products(const basalt::kernels::NativeExpertLayout& L, int n_groups, const unsigned long long* ptr,
              const int32_t* start, const int32_t* n_groups_dev, const int32_t* dst, const int32_t* tok,
              int pairs, int max_group, const uint16_t* xh, uint16_t* h_bf16, float* y, void* stream) {
    if (pairs <= 0 || n_groups <= 0) return true;
    if (!dims_ok(L.n_embd, L.n_ff)) {
        basalt::log::error("basalt", "moe_mxfp8_peer: unsupported geometry %lld x %lld (built for %d x %d)",
                           (long long) L.n_embd, (long long) L.n_ff, kHidden, kFf);
        return false;
    }
    xt::Plan plan;
    plan.ptr = ptr;
    plan.start = start;
    plan.n_groups = n_groups_dev;
    plan.dst = dst;
    plan.tok = tok;
    const cudaStream_t s = (cudaStream_t) stream;
    return dispatch_products<kHidden, kFf>(L, n_groups, plan, pairs, max_group, xh, h_bf16, y, s);
}

}  // namespace basalt::prefill::mxfp8_peer
