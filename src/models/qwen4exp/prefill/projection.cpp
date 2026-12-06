#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
template <class RT>
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const RT* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    const uint16_t* w = T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}
template void up_mix<float>(Gemm&, const uint16_t*, const uint16_t*, float*, const float*, const float*, const float*,
                            float*, uint16_t*, uint16_t*, int64_t, void*);
template void up_mix<uint16_t>(Gemm&, const uint16_t*, const uint16_t*, float*, const uint16_t*, const float*,
                               const float*, float*, uint16_t*, uint16_t*, int64_t, void*);

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool i8_proj(Gemm& gm, const core::LayerView& v, const uint16_t* X, int64_t T, std::initializer_list<I8Proj> outs,
             std::string& err, prefill::i8::Epilogue epi) {
    Gemm::I8Out o[5];
    int n = 0, native = 0;
    int64_t K = 0;
    for (const I8Proj& p : outs) {
        native += p.w->i8 == nullptr && p.w->native_data != nullptr;
        if (p.w->i8 == nullptr && p.w->native_data == nullptr) {
            err = "prefill: " + v.name(p.suffix) + " has neither an int8 copy (the pack's dense_i8 section) nor native GGUF blocks";
            return false;
        }
        if (n == 5 || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others";
            return false;
        }
        K = p.w->ne0;
        o[n++] = {p.w->i8, p.w->i8_scales, p.w->ne1, p.Y, p.ldy};
    }
    if (native == 0) {
        gm.i8_multi(X, 1, T, K, o, n, epi);
        return true;
    }
    // the pack holds these as native GGUF blocks (Q6_K, Q8_0): each product dequantized to FP16 against the FP16 rows
    if (native != n || X == nullptr) {
        err = "prefill: " + v.name(outs.begin()->suffix) + ": the products of one input are not all native GGUF blocks";
        return false;
    }
    for (const I8Proj& p : outs) {
        if (epi == prefill::i8::Epilogue::StoreBF16)
            gm.native_bf16(X, p.w->native_type, p.w->native_data, static_cast<uint16_t*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
        else
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
    }
    return true;
}
bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy) {
    if (w->i8 == nullptr) { err = "prefill: " + name + " has no int8 copy (the pack's dense_i8 section)"; return false; }
    gm.i8(X, 1, w->i8, w->i8_scales, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->i8 != nullptr) {
        gm.i8(X, 2, w->i8, w->i8_scales, Y, T, w->ne1, w->ne0, ldy);
        return true;
    }
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace basalt::prefill
