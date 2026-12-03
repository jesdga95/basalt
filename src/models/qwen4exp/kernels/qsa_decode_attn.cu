// src/models/qwen4exp/kernels/qsa_decode_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/kernels/kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 2, "each shape has its own copy of this file's code below and a case in each entry point");

// the code once for each shape: Flash-Next's copy is the code it always had, Qwen4-MoE's has its own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream); break;
        default: q4_flash::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream);
    }
}
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_decode_attn_scratch_floats(cap, s);
        default: return q4_flash::qsa_decode_attn_scratch_floats(cap, s);
    }
}
void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream); break;
        default: q4_flash::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream);
    }
}

}  // namespace basalt::kernels
