// Exact breakpoints of the capped activation in the native mixed-format prompt product.
#include "models/mistral5/prompt_mixed.hpp"
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace basalt::models::mistral5 {
namespace {
__device__ __forceinline__ unsigned encode(unsigned x, float cap, int which) {
    const float v = fmaxf(cap * tanhf(__uint_as_float(x) / cap), 0.f);
    const float y = v * v;
    if (which == 128) {
        const unsigned ratio = __float_as_uint(y * (1.f / 448.f));
        return ((ratio >> 23) & 255u) + unsigned((ratio & 0x7fffffu) != 0);
    }
    const float inverse = __uint_as_float((254u - which) << 23);
    return unsigned(__nv_cvt_float_to_fp8(y * inverse, __NV_SATFINITE, __NV_E4M3));
}

__global__ void cuts_kernel(PromptCuts* p, float cap) {
    // Positive finite encodings are ordered as unsigned integers. The upper sentinel is infinity.
    unsigned lo = 0, hi = 0x7f800000u;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo) / 2;
        if (encode(mid, cap, blockIdx.x) < threadIdx.x) lo = mid + 1;
        else hi = mid;
    }
    if (blockIdx.x == 128) p->scale[threadIdx.x] = lo;
    else p->value[blockIdx.x][threadIdx.x] = lo;
}
}  // namespace

void prompt_cuts(PromptCuts* mapped, float cap, void* stream) {
    cuts_kernel<<<129, 128, 0, (cudaStream_t) stream>>>(mapped, cap);
}

}  // namespace basalt::models::mistral5
