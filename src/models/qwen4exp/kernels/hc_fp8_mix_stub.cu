// src/models/qwen4exp/kernels/hc_fp8_mix_stub.cu - sm_110 (Thor iGPU main) stand-in for
// hc_fp8_mix.cu: the FP8 hyper-connection mix chain uses block-scaled MMA + TMA, Blackwell
// only. Nothing registers, so hc_fp8_mix_has() is always false and every caller takes its
// hc8 / BF16 fallback. Packs with an hc_fp8 section do not run on an sm_110 main card.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

// Present only so the kernel-stack checker sees a kernel in this library; never launched.
__global__ void hc_fp8_mix_stub_dummy_kernel() {}

namespace basalt::kernels {

void hc_fp8_mix_register(const void*, const std::uint8_t*, const std::uint16_t*) {}
bool hc_fp8_mix_has(const void*) { return false; }
bool hc_fp8_mix_read(const HcFusedArgs&, void*) { return false; }

namespace hc_fp8_mix_internal {
bool read_on(const HcFusedArgs&, Route, void*) { return false; }
bool stream_kernel(const HcFusedArgs&, bool, void*) { return false; }
}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
