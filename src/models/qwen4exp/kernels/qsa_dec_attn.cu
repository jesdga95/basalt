// src/models/qwen4exp/kernels/qsa_dec_attn.cu - see include/basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp.
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "smem_opt_in.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

// `ushort` comes from the POSIX sys/types.h where there is one; redeclaring the same type is harmless.
using ushort = unsigned short;

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::shape_is_flash;

// the code once for each shape: Flash-Next's copy is the code it always had, Qwen4-MoE's has its own widths
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#include "qsa_dec_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#include "qsa_dec_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE

// the entry points, to the active shape's copy
bool qsa_dec_attn_supported(const QsaAttnPools& pools, const QsaShapes& s) {
    return shape_is_flash() ? q4_flash::qsa_dec_attn_supported(pools, s) : q4_moe::qsa_dec_attn_supported(pools, s);
}
void qsa_dec_attn(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq, void* merge_after) {
    shape_is_flash() ? q4_flash::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after) : q4_moe::qsa_dec_attn(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, merge_after);
}
void qsa_dec_attn_seg(const float* q, const QsaSegTable& t, bool int8, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq) {
    shape_is_flash() ? q4_flash::qsa_dec_attn_seg(q, t, int8, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq) : q4_moe::qsa_dec_attn_seg(q, t, int8, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq);
}

}  // namespace basalt::kernels
