// src/models/qwen4exp/kernels/fused_gr.cu - see include/basalt/models/qwen4exp/kernels/fused_gr.hpp.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::shape_is_flash;

// the code once for each shape: Flash-Next's copy is the code it always had, Qwen4-MoE's has its own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf, int stamp_i0) {
    shape_is_flash() ? q4_flash::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0) : q4_moe::fused_gr_read_multi(a, n_tok, xn_scratch, stream, stamp_buf, stamp_i0);
}
bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return shape_is_flash() ? q4_flash::fused_gr_supported(n_embd, hc, hc_lr) : q4_moe::fused_gr_supported(n_embd, hc, hc_lr);
}
void fused_gr_read(const FusedGrArgs& a, void* stream) {
    shape_is_flash() ? q4_flash::fused_gr_read(a, stream) : q4_moe::fused_gr_read(a, stream);
}
int fused_gr_variant() {
    return shape_is_flash() ? q4_flash::fused_gr_variant() : q4_moe::fused_gr_variant();
}
void fused_gr_check() {
    shape_is_flash() ? q4_flash::fused_gr_check() : q4_moe::fused_gr_check();
}

}  // namespace basalt::kernels
