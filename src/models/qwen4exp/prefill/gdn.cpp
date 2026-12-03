#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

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
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
    if (loop_on) basalt::kernels::loop_lora_add(m.mixed, (int) N, m.qkv, (int) C, pass, l, basalt::kernels::LoopTarget::kGdnQkv, (int) T, m.cs);
    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
    if (loop_on) basalt::kernels::loop_lora_add(m.mixed, (int) N, m.z, (int) ZV, pass, l, basalt::kernels::LoopTarget::kGdnZ, (int) T, m.cs);
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
    if (loop_on) basalt::kernels::loop_lora_add(m.mixed, (int) N, m.ab, (int) (2 * HV), pass, l, basalt::kernels::LoopTarget::kGdnA, (int) T, m.cs);
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    if (loop_on) basalt::kernels::loop_lora_add(m.mixed, (int) N, m.ab + HV, (int) (2 * HV), pass, l, basalt::kernels::LoopTarget::kGdnB, (int) T, m.cs);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs);
    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, m.cs);
    // the conv input is dead after the conv: the recurrence's scratch
    gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.qkv, m.y, m.y_h, T, m.cs);
    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
    if (loop_on) basalt::kernels::loop_lora_add_f16(m.y_h, (int) ZV, m.bo, (int) N, pass, l, basalt::kernels::LoopTarget::kGdnOut, (int) T, m.cs);
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
