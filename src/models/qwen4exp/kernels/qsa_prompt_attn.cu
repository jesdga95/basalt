// src/models/qwen4exp/kernels/qsa_prompt_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp.
#include <cstdlib>
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "kernels/cuda/fp4_cvt.cuh"   // e2m1x8_f16x2 for the body's NVFP4 decode
#include "fwht256.cuh"   // fwht256_regs, which the body's gated NVFP4 kernel rotates q and its output with (the body
                          // is included inside a namespace, so the header comes in here)

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>

#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::k27b;
using models::qwen4exp::k27bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 4, "each shape runs a copy of this file's code below (its own or one of the same width) and has a case in each entry point");

// the code once for each width it holds: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "qsa_prompt_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_prompt_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_27b
#define Q4_SHAPE k27b
#include "qsa_prompt_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
// Qwen4-35B-A3B's query heads is Qwen4-MoE's: it runs that copy
static_assert(kA3b.heads == kMoe.heads && kA3b.group() == kMoe.group(), "the copy kA3bShape dispatches to has its query heads per KV head");

// the entry points, to the active shape's copy
bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_prompt_attn_batch(q, pools, ids, steps, cap, s, attn, n_q, stream);
        case k27bShape: return q4_27b::qsa_prompt_attn_batch(q, pools, ids, steps, cap, s, attn, n_q, stream);
        case kA3bShape: return q4_moe::qsa_prompt_attn_batch(q, pools, ids, steps, cap, s, attn, n_q, stream);
        default: return q4_flash::qsa_prompt_attn_batch(q, pools, ids, steps, cap, s, attn, n_q, stream);
    }
}
bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, const float* q_full, uint16_t* out16, int64_t n_q,
                           void* stream) {
    switch (shape_index()) {
        case kMoeShape:
        case kA3bShape: return q4_moe::qsa_prompt_attn_gated(q, pools, ids, steps, cap, s, q_full, out16, n_q, stream);
        case k27bShape: return q4_27b::qsa_prompt_attn_gated(q, pools, ids, steps, cap, s, q_full, out16, n_q, stream);
        default: return q4_flash::qsa_prompt_attn_gated(q, pools, ids, steps, cap, s, q_full, out16, n_q, stream);
    }
}

}  // namespace basalt::kernels
