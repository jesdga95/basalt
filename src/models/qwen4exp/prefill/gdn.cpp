#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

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
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    using basalt::models::qwen4exp::Proj;
    const int64_t l = v.layer();
    adapt(l, {{Proj::Qkv, m.qkv, C}, {Proj::Z, m.z, ZV}}, m.mixed_h);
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
    adapt(l, {{Proj::Alpha, m.ab, 2 * HV}, {Proj::Beta, m.ab + HV, 2 * HV}}, m.mixed_h, true);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    const auto& snap = run.snap;
    const bool snap_here = snap.active && snap.pos > p0 && snap.pos <= p0 + T;
    const int64_t snap_t = snap_here ? snap.pos - p0 : T;
    const auto snap_gdn_state = [&]() -> bool {
        const size_t bytes = (size_t) gdn_floats * sizeof(float);
        uint8_t* dst = snap.dev + (size_t) (gdn_index - ss.gdn_ord0) * bytes;
        if (cudaMemcpyAsync(dst, state, bytes, cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
            err = std::string("prefill inline GDN snapshot: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ++run.snap.gdn_done;
        return true;
    };
    if (!g.native_dense) {
        // the norm writes ssm_out's int8 activations into the bound plane; under TP each token's scale is the full
        // row's (both ranks' heads), and the product's FP32 partial goes to the all-reduce
        void* plane = m.gemm.i8_plane();
        basalt::kernels::GdnRowAmaxHook hook;
        if (m.tp_sync != nullptr) {
            hook.buf = m.tp_amax;
            hook.rank = m.tp_sync->rank;
            hook.user = (void*) m.tp_sync;
            hook.exchange = tp_amax_exchange;
            basalt::kernels::gdn_row_amax_hook(&hook);
        }
        int8_t* yq = (int8_t*) plane;
        float* yq_sc = i8::plane_scales(plane, T, K);
        uint16_t* yh = adapted(l, Proj::Out) ? m.yn : nullptr;
        if (snap_here && snap_t < T) {
            gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                                m.gdn_work, m.y, snap_t, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, yq, yq_sc, yh);
            if (!snap_gdn_state()) return false;
            gdn_recurrence_bf16(state, conv, m.qkv + snap_t * C, (const float*) wc->data, m.gate + snap_t * HV,
                                m.beta + snap_t * HV, m.z + snap_t * ZV, (const float*) wnm->data, EPS, m.gdn_work,
                                m.y + snap_t * ZV, T - snap_t, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV,
                                yq + snap_t * K, yq_sc + snap_t, yh ? yh + snap_t * ZV : nullptr);
        } else {
            gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                                m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, yq, yq_sc, yh);
            if (snap_here && !snap_gdn_state()) return false;
        }
        if (m.tp_sync != nullptr) basalt::kernels::gdn_row_amax_hook(nullptr);
        if (!defer_output(wo) && !dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    } else {
        // native GGUF blocks: the norm's BF16 rows as the FP16 rows of the dequantized product
        if (snap_here && snap_t < T) {
            gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                                m.gdn_work, m.y, snap_t, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn);
            if (!snap_gdn_state()) return false;
            gdn_recurrence_bf16(state, conv, m.qkv + snap_t * C, (const float*) wc->data, m.gate + snap_t * HV,
                                m.beta + snap_t * HV, m.z + snap_t * ZV, (const float*) wnm->data, EPS, m.gdn_work,
                                m.y + snap_t * ZV, T - snap_t, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV,
                                nullptr, nullptr, m.yn + snap_t * ZV);
        } else {
            gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                                m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, nullptr, nullptr, m.yn);
            if (snap_here && !snap_gdn_state()) return false;
        }
        if (!dense_proj(m.gemm, true, v, m.yn, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    }
    adapt(l, {{Proj::Out, m.bo, N}}, m.yn);
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill
