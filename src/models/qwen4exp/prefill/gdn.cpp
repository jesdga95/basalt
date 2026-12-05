#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const basalt::kernels::LoopStep& stp, const core::LayerView& v) {
    // ======================= GDN =======================
    const int64_t l = stp.layer;
    const int pass = stp.pass;
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    const int64_t gi = stp.gdn_slot;
    float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native GGUF blocks, the FP16 product's)
    if (!i8_proj(m.gemm, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}}, err,
                 i8::Epilogue::StoreBF16))
        return false;
    if (loop_on) {
        basalt::kernels::loop_lora_add_bf16(m.mixed, (int) N, m.qkv, (int) C, pass, l, basalt::kernels::LoopTarget::kGdnQkv, (int) T, m.cs);
        basalt::kernels::loop_lora_add_bf16(m.mixed, (int) N, m.z, (int) ZV, pass, l, basalt::kernels::LoopTarget::kGdnZ, (int) T, m.cs);
    }
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    if (loop_on) {
        basalt::kernels::loop_lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), pass, l, basalt::kernels::LoopTarget::kGdnA, (int) T, m.cs);
        basalt::kernels::loop_lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), pass, l, basalt::kernels::LoopTarget::kGdnB, (int) T, m.cs);
    }
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    if (wo->i8 != nullptr) {
        // the norm writes ssm_out's int8 activations into the bound plane
        void* plane = m.gemm.i8_plane();
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K));
        const Gemm::I8Out o{wo->i8, wo->i8_scales, wo->ne1, m.bo, 0};
        m.gemm.i8_multi(nullptr, 1, T, K, &o, 1, i8::Epilogue::StoreBF16);
        if (loop_on)
            basalt::kernels::loop_lora_add_i8_to_bf16((const int8_t*) plane, i8::plane_scales(plane, T, K), (int) K,
                                                      m.bo, (int) N, pass, l, basalt::kernels::LoopTarget::kGdnOut, (int) T, m.cs);
    } else if (wo->native_data != nullptr) {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, m.yn, nullptr, (int) HV, nullptr, nullptr);
        bf16_to_f16(m.yn, m.yn, T * K, m.cs);
        m.gemm.native_bf16(m.yn, wo->native_type, wo->native_data, m.bo, T, wo->ne1, K);
        if (loop_on)
            basalt::kernels::loop_lora_add_f16_to_bf16(m.yn, (int) K, m.bo, (int) N, pass, l,
                                                       basalt::kernels::LoopTarget::kGdnOut, (int) T, m.cs);
    } else {
        err = "prefill: " + v.name("ssm_out.weight") + " has neither an int8 copy (the pack's dense_i8 section) nor native GGUF blocks";
        return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
