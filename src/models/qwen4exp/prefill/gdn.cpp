#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native GGUF blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    if (basalt::kernels::lora_has_module(basalt::kernels::kLoraAttnQkvGate) &&
        (!basalt::kernels::lora_apply_range_typed(v.layer(), basalt::kernels::kLoraAttnQkvGate, 0, g.ssm_conv_channels,
                                                  m.mixed_h, basalt::kernels::kLoraF16, g.n_embd, m.qkv,
                                                  basalt::kernels::kLoraBf16, g.ssm_conv_channels, T, m.cs, err) ||
         !basalt::kernels::lora_apply_range_typed(v.layer(), basalt::kernels::kLoraAttnQkvGate, g.ssm_conv_channels,
                                                  g.ssm_value_dim, m.mixed_h, basalt::kernels::kLoraF16, g.n_embd,
                                                  m.z, basalt::kernels::kLoraBf16, g.ssm_value_dim, T, m.cs, err)))
        return false;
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
    if (basalt::kernels::lora_has_module(basalt::kernels::kLoraSsmBetaAlpha) &&
        (!basalt::kernels::lora_apply_range(v.layer(), basalt::kernels::kLoraSsmBetaAlpha, 0, HV, m.mixed_h, true,
                                            g.n_embd, m.ab + HV, 2 * HV, T, m.cs, err) ||
         !basalt::kernels::lora_apply_range(v.layer(), basalt::kernels::kLoraSsmBetaAlpha, HV, HV, m.mixed_h, true,
                                            g.n_embd, m.ab, 2 * HV, T, m.cs, err)))
        return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    const bool lora_out = basalt::kernels::lora_has_module(basalt::kernels::kLoraSsmOut);
    if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane
        void* plane = m.gemm.i8_plane();
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, lora_out ? m.yn : nullptr, nullptr, (int) HV,
                            (int8_t*) plane, i8::plane_scales(plane, T, K));
        if (!dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
        if (lora_out &&
            !basalt::kernels::lora_apply_typed(v.layer(), basalt::kernels::kLoraSsmOut, m.yn,
                                               basalt::kernels::kLoraBf16, K, m.bo, basalt::kernels::kLoraBf16,
                                               g.n_embd, T, m.cs, err))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, m.yn, nullptr, (int) HV, nullptr, nullptr);
        bf16_to_f16(m.yn, m.yn, T * K, m.cs);
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, m.bo}}, err, i8::Epilogue::StoreBF16))
            return false;
        if (lora_out &&
            !basalt::kernels::lora_apply_typed(v.layer(), basalt::kernels::kLoraSsmOut, m.yn,
                                               basalt::kernels::kLoraF16, K, m.bo, basalt::kernels::kLoraBf16,
                                               g.n_embd, T, m.cs, err))
            return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
