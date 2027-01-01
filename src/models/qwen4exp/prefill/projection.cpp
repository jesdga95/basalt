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
namespace {
// dense_proj's existing form - a group's outputs against X: int8 copies in one launch (X null: the bound plane
// already holds it), or native GGUF blocks dequantized against the FP16 rows.  Verbatim the path a pack whose
// tensors hold neither form runs; `outs` need not be contiguous.
bool dense_proj_form(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                     const DenseOut* outs, int n, std::string& err, prefill::i8::Epilogue epi) {
    Gemm::I8Out o[5];
    int cnt = 0;
    int64_t K = 0;
    for (int i = 0; i < n; ++i) {
        const DenseOut& p = outs[i];
        if (native ? p.w->native_data == nullptr : p.w->i8 == nullptr) {
            err = "prefill: " + v.name(p.suffix) +
                  (native ? " has no GGUF blocks (the pack has no dense_i8 section)" : " has no int8 copy (the pack's dense_i8 section)");
            return false;
        }
        if (cnt == 5 || (K != 0 && p.w->ne0 != K)) {
            err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others";
            return false;
        }
        K = p.w->ne0;
        o[cnt++] = {p.w->i8, p.w->i8_scales, p.w->ne1, p.Y, p.ldy};
    }
    if (!native) {
        gm.i8_multi(X, 1, T, K, o, cnt, epi);
        return true;
    }
    // native GGUF blocks: Q8_0 on the int8 tensor cores (the FP16 rows rounded per 32 values), Q6_K dequantized to FP16
    // once, against the FP16 rows
    if (X == nullptr) {
        err = "prefill: " + v.name(outs[0].suffix) + ": a native product needs its FP16 rows";
        return false;
    }
    bool all_q8 = true;
    for (int i = 0; i < n; ++i) all_q8 = all_q8 && outs[i].w->native_type == 8;
    if (all_q8) {   // X rounded once for every output
        Gemm::Q8Out q[5];
        int nq = 0;
        for (int i = 0; i < n; ++i) q[nq++] = {outs[i].w->native_data, outs[i].w->ne1, outs[i].Y, outs[i].ldy};
        const prefill::q8::Epilogue qe = epi == prefill::i8::Epilogue::StoreBF16 ? prefill::q8::Epilogue::StoreBF16
                                         : epi == prefill::i8::Epilogue::Add     ? prefill::q8::Epilogue::Add
                                                                                 : prefill::q8::Epilogue::Store;
        gm.q8_multi(X, T, K, q, nq, qe);
        return true;
    }
    for (int i = 0; i < n; ++i) {
        const DenseOut& p = outs[i];
        if (epi == prefill::i8::Epilogue::StoreBF16)
            gm.native_bf16(X, p.w->native_type, p.w->native_data, static_cast<uint16_t*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
        else
            gm.native(X, p.w->native_type, p.w->native_data, static_cast<float*>(p.Y), T, p.w->ne1, p.w->ne0, p.ldy);
    }
    return true;
}
}  // namespace
bool dense_proj(Gemm& gm, bool native, const core::LayerView& v, const uint16_t* X, int64_t T,
                std::initializer_list<DenseOut> outs, std::string& err, prefill::i8::Epilogue epi,
                const Prefill::Impl* stq_m, const uint16_t* bf) {
    if (stq_m == nullptr) return dense_proj_form(gm, native, v, X, T, outs.begin(), (int) outs.size(), err, epi);
    // A group that can hold the trellis form (meta.dense_stq): split it - the int8/native outputs run the existing
    // form against X, the STQ ones below.  No STQ output: the existing form runs on all of them, its bits.
    const DenseOut* other[5];
    const DenseOut* stq[5];
    int no = 0, ns = 0;
    for (const DenseOut& p : outs) {
        if (p.w->has_stq()) {
            if (ns == 5) { err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others"; return false; }
            stq[ns++] = &p;
        } else {
            if (no == 5) { err = "prefill: " + v.name(p.suffix) + " does not fit one product with the others"; return false; }
            other[no++] = &p;
        }
    }
    if (no > 0) {
        DenseOut od[5];
        for (int i = 0; i < no; ++i) od[i] = *other[i];
        if (!dense_proj_form(gm, native, v, X, T, od, no, err, epi)) return false;
    }
    if (ns == 0) return true;
    if (stq_m->stq_chunk <= 0) { err = "prefill: a dense STQ projection ran before init carved its scratch"; return false; }
    for (int i = 0; i < ns; ++i) {
        const DenseOut& p = *stq[i];
        basalt::kernels::StqDenseMat sm;
        if (!stq_mat_of(*p.w, sm)) {
            err = "prefill: " + v.name(p.suffix) + ": the dense STQ form is incomplete";
            return false;
        }
        const int64_t ldy = p.ldy > 0 ? p.ldy : sm.rows;
        // in chunks of kStqPromptChunk rows (the prompt kernels are row-invariant: the split's bits are the one
        // call's); the BF16 image's rows when given, else X's FP16 rows widened to FP32, the product in stq_out
        for (int64_t t0 = 0; t0 < T; t0 += stq_m->stq_chunk) {
            const int M = (int) std::min<int64_t>(stq_m->stq_chunk, T - t0);
            const void* x;
            bool x_bf16;
            if (bf != nullptr) {
                x = bf + t0 * sm.K;
                x_bf16 = true;
            } else {
                if (X == nullptr) {
                    err = "prefill: " + v.name(p.suffix) + ": a dense STQ projection needs its input rows";
                    return false;
                }
                h_to_f(X + t0 * sm.K, stq_m->stq_x, (int64_t) M * sm.K, stq_m->cs);
                x = stq_m->stq_x;
                x_bf16 = false;
            }
            basalt::kernels::stq_prompt_gemm(sm, x, x_bf16, stq_m->stq_out, sm.rows, M, stq_m->stq_scr, stq_m->cs);
            const size_t elem_b = epi == i8::Epilogue::StoreBF16 ? sizeof(uint16_t) : sizeof(float);
            void* dst_t0 = static_cast<uint8_t*>(p.Y) + (size_t) t0 * (size_t) ldy * elem_b;
            stq_store_epilogue(stq_m->stq_out, dst_t0, epi, sm.rows, ldy, M, stq_m->cs);
        }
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
