// src/models/qwen4exp/kernels/qsa_dec_fused.cu - see include/basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp.
//
// Built with --use_fast_math like native_qsa.cu, native_rope.cu and native_qsa_indexer.cu, whose expressions this
// repeats; the INT8 append (kv_q8.cu, built without it) uses explicit IEEE instructions.
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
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
#include "qsa_dec_fused_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_dec_fused_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
bool qsa_dec_fused_supported(const QsaShapes& s) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_dec_fused_supported(s);
        default: return q4_flash::qsa_dec_fused_supported(s);
    }
}
void qsa_dec_kv_post(const QsaDecKvPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_kv_post(a, n, s, scaling, stream); break;
        default: q4_flash::qsa_dec_kv_post(a, n, s, scaling, stream);
    }
}
void qsa_dec_kv_post_seg(const QsaDecKvPost& a, const QsaSegTable& t, int n, const QsaShapes& s, const RopeScaling& scaling, bool int8, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_kv_post_seg(a, t, n, s, scaling, int8, stream); break;
        default: q4_flash::qsa_dec_kv_post_seg(a, t, n, s, scaling, int8, stream);
    }
}
void qsa_dec_q_post(const QsaDecQPost& a, int n, const QsaShapes& s, const RopeScaling& scaling, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_dec_q_post(a, n, s, scaling, stream); break;
        default: q4_flash::qsa_dec_q_post(a, n, s, scaling, stream);
    }
}

}  // namespace basalt::kernels
