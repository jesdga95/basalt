// src/models/qwen4exp/prefill/kernels_body.inc - the prompt-chunk kernels of kernels.cu, included once per shape: Q4_NS is the
// namespace the copy lives in and Q4_SHAPE the shape its constants come from (models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int N = Q4_SHAPE.embd, HC = 4, D = N * HC, LR = Q4_SHAPE.lr, FF = Q4_SHAPE.ff, NH = Q4_SHAPE.heads;

}  // namespace
}  // namespace Q4_NS

// the parts, in order: each is included once per shape, like this file
#include "kernels_body_hc.inc"
#include "kernels_body_moe.inc"
#include "kernels_body_entry.inc"
