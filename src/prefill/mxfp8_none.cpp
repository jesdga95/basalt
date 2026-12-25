// src/prefill/mxfp8_none.cpp - builds for a card before Blackwell: no block-scaled mma, so no MXFP8 prompt products.
// mmq::supported refuses the type at the load; a call that comes here all the same ends the run.
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cstdlib>

namespace basalt::prefill::mxfp8 {
namespace {
[[noreturn]] void none() {
    basalt::log::error("basalt", "prefill mxfp8: MXFP8 weights need an RTX 50 series card");
    std::exit(1);
}
}  // namespace
void plan_blocks(const int32_t*, int, int32_t*, void*) { none(); }
void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) { none(); }
void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) { none(); }
void run(const Product&, void*) { none(); }
}  // namespace basalt::prefill::mxfp8
