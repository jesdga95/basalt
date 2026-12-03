#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::layer(size_t sidx) {
    const basalt::kernels::LoopStep& stp = loop_plan[sidx];
    const int64_t l = stp.layer;
    const int pass = stp.pass;
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer((int64_t) sidx, (int64_t) loop_plan.size(), T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (pass == 0 && l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (pass == 0 && l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1 (pass 0 only), token by token (its conv reads the previous tokens' rows)
    if (pass == 0 && !ple_layer(l)) return false;
    if (stp.save_anchor_before) {
        cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
    }
    if (stp.run_workspace_entry) {
        basalt::kernels::loop_workspace_entry(m.R_anchor, m.R_mprev, m.R, pass - 1, (int) T, m.cs);
        normed = false;
    }
    if (stp.run_cross_pass_mixer) {
        basalt::kernels::loop_cross_pass_mixer(m.R, m.R_mprev, m.R, pass - 1, stp.core_step, (int) T, m.cs);
        normed = false;
    }
    for (int half = 0; half < 2; ++half) {
        // ---- the hyper-connection read of this half
        const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
        const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                          su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
        const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                              *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
        normed = false;
        if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
        gr_silu(m.lo, m.lo16, T, m.cs);
        if (wu->kind != core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
            err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
            return false;
        }
        // the attention half reads only the BF16 and FP16 images of the mixed rows unless loop LoRAs need FP32 mixed
        up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
               (half == 0 && !loop_on) ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
        if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(stp, v)) return false;
        } else if (half == 0) {
            if (!qsa(stp, v)) return false;
        } else {
            if (!moe(stp, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's norm when nothing else
        // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
        // control vector, not when loop materializes R)
        const bool has_next_step = sidx + 1 < loop_plan.size();
        const int64_t nl = half == 0 ? l : (has_next_step ? loop_plan[sidx + 1].layer : LE);
        const bool next_ple = half == 1 && has_next_step && loop_plan[sidx + 1].pass == 0 && nl == 1 && ple_on;
        const bool fuse = (half == 0 || has_next_step) && !next_ple &&
                          !(half == 1 && basalt::kernels::cvec().covers(l)) &&
                          !(half == 1 && stp.materialize_after);
        const core::WeightRef* wnn = nullptr;
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
            if (!wnn) return false;
        }
        if (wnn) {
            gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
            normed = true;
        } else {
            gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
        }
        if (half == 1 && basalt::kernels::cvec().covers(l))   // --control-vector-scaled
            basalt::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
        if (half == 1 && loop_on) {
            if (stp.save_anchor_after) {
                cudaMemcpyAsync(m.R_anchor, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
            }
            if (stp.save_mprev_after) {
                if (pass == 0 && basalt::kernels::loop_adapter().cd_omega != 0.0f) {
                    cudaMemcpyAsync(m.R_m0, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
                }
                if (pass == basalt::kernels::loop_adapter().num_passes - 1 &&
                    basalt::kernels::loop_adapter().cd_omega != 0.0f) {
                    basalt::kernels::loop_cd_hidden(m.R, m.R_m0, m.R, basalt::kernels::loop_adapter().cd_omega,
                                                    (int) T, m.cs);
                }
                cudaMemcpyAsync(m.R_mprev, m.R, (size_t) T * D * sizeof(float), cudaMemcpyDeviceToDevice, m.cs);
            }
        }
    }
    return true;
}

}  // namespace basalt::prefill
