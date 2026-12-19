#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include <atomic>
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
namespace {
// the outputs as Gemm::mx8_multi takes them; false when one is not MXFP8 blocks, the epilogue adds, or there are more
// than the product takes
bool mx8_outs(std::initializer_list<DenseOut> outs, prefill::i8::Epilogue epi, Gemm::MX8Out* q, int& nq, int64_t& K) {
    nq = 0;
    K = outs.size() > 0 ? outs.begin()->w->ne0 : 0;
    if (epi == prefill::i8::Epilogue::Add || outs.size() > (size_t) prefill::mxfp8::kDenseMaxOut) return false;
    for (const DenseOut& p : outs) {
        if (p.w->native_type != 46 || p.w->native_data == nullptr || p.w->ne0 != K) return false;
        q[nq++] = {p.w->native_data, p.w->ne1, p.Y, p.ldy};
    }
    return nq > 0;
}
}  // namespace

bool mx8_takes(const Gemm& gm, std::initializer_list<DenseOut> outs, int64_t T, prefill::i8::Epilogue epi) {
    Gemm::MX8Out q[prefill::mxfp8::kDenseMaxOut];
    int nq = 0;
    int64_t K = 0;
    return mx8_outs(outs, epi, q, nq, K) && gm.mx8_fits(T, K, q, nq);
}

bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi, bool planes_ready) {
    Gemm::I8Out o[5];
    int n = 0;
    int64_t K = 0;
    for (const DenseOut& p : outs) {
        if (native ? p.w->native_data == nullptr : p.w->i8 == nullptr) {
            err = "prefill: " + v.name(p.suffix) +
                  (native ? " has no GGUF blocks (the pack has no dense_i8 section)" : " has no int8 copy (the pack's dense_i8 section)");
            return false;
        }
        if (n == 5 || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others";
            return false;
        }
        K = p.w->ne0;
        o[n++] = {p.w->i8, p.w->i8_scales, p.w->ne1, p.Y, p.ldy};
    }
    if (!native) {
        gm.i8_multi(X, 1, T, K, o, n, epi);
        return true;
    }
    // native GGUF blocks: Q8_0 on the int8 tensor cores (the FP16 rows rounded per 32 values), Q6_K dequantized to FP16
    // once, against the FP16 rows; MXFP8 as below
    if (planes_ready) {
        Gemm::MX8Out q[prefill::mxfp8::kDenseMaxOut];
        int nq = 0;
        if (X != nullptr || !mx8_takes(gm, outs, T, epi) || !mx8_outs(outs, epi, q, nq, K)) {
            err = "prefill: " + v.name(outs.begin()->suffix) + ": MXFP8 planes written for a product that does not take them";
            return false;
        }
        gm.mx8_multi(nullptr, T, K, q, nq, epi == prefill::i8::Epilogue::StoreBF16, true);
        return true;
    }
    if (X == nullptr) {
        err = "prefill: " + v.name(outs.begin()->suffix) + ": a native product needs its FP16 rows";
        return false;
    }
    bool all_q8 = true;
    for (const DenseOut& p : outs) all_q8 = all_q8 && p.w->native_type == 8;
    if (all_q8) {   // X rounded once for every output
        Gemm::Q8Out q[5];
        int nq = 0;
        for (const DenseOut& p : outs) q[nq++] = {p.w->native_data, p.w->ne1, p.Y, p.ldy};
        const prefill::q8::Epilogue qe = epi == prefill::i8::Epilogue::StoreBF16 ? prefill::q8::Epilogue::StoreBF16
                                         : epi == prefill::i8::Epilogue::Add     ? prefill::q8::Epilogue::Add
                                                                                 : prefill::q8::Epilogue::Store;
        gm.q8_multi(X, T, K, q, nq, qe);
        return true;
    }
    // MXFP8 blocks (type 46): X rounded once to E4M3 + UE8M0 per 32 values, each weight read in place on the
    // block-scaled FP8 tensor cores, stored or rounded once to BF16, where Gemm::mx8_fits takes the shapes; an Add or
    // any other shape takes the dequantizing path below
    Gemm::MX8Out q[prefill::mxfp8::kDenseMaxOut];
    int nq = 0;
    if (mx8_takes(gm, outs, T, epi) && mx8_outs(outs, epi, q, nq, K)) {
        gm.mx8_multi(X, T, K, q, nq, epi == prefill::i8::Epilogue::StoreBF16);
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            basalt::log::info("basalt prefill", "dense projections: MXFP8 blocks on the block-scaled FP8 tensor cores");
        return true;
    }
    for (const DenseOut& p : outs) {
        if (p.w->native_type == 46) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                basalt::log::warn("basalt prefill", "%s: MXFP8 blocks dequantized to FP16 (not the MXFP8 tensor-core path)",
                                  v.name(p.suffix).c_str());
        }
        if (epi == prefill::i8::Epilogue::StoreBF16)
            gm.native_bf16(X, p.w->native_type, p.w->native_data, static_cast<uint16_t*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
        else
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy,
                      epi == prefill::i8::Epilogue::Add ? 1.0f : 0.0f);
    }
    return true;
}
bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->i8 != nullptr) {
        gm.i8(X, 2, w->i8, w->i8_scales, Y, T, w->ne1, w->ne0, ldy);
        return true;
    }
    if (X == nullptr) { err = "prefill: " + name + " has no input rows (null operand)"; return false; }
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace basalt::prefill
