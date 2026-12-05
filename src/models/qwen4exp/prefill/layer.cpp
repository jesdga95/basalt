#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::layer(int64_t l) {
    core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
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
        // the attention half reads only the BF16 and FP16 images of the mixed rows; the block drafter's taps of layer
        // l - 1 are this layer's block input, so at their layer the fp32 rows too
        int tap = -1;
        for (size_t k = 0; half == 0 && k < owner.df_layers_.size() && owner.df_taps_ != nullptr; ++k)
            if (owner.df_layers_[k] + 1 == l) tap = (int) k;
        up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
               half == 0 && tap < 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
        if (tap >= 0) {   // the chunk's last rows. Another card's taps go through pinned host: these cards have no peer access.
            const int64_t nt = owner.dflash2_tap_rows(T);
            float* dst = owner.df_taps_ + (size_t) tap * N;
            const size_t row = (size_t) N * sizeof(float);
            const float* src = m.mixed + (size_t) (T - nt) * N;
            int src_dev = 0, dst_dev = 0;
            cudaGetDevice(&src_dev);
            cudaPointerAttributes pa{};
            if (cudaPointerGetAttributes(&pa, dst) == cudaSuccess && pa.type == cudaMemoryTypeDevice) dst_dev = pa.device;
            else (void) cudaGetLastError();
            cudaError_t ce;
            if (dst_dev != src_dev) {
                if (owner.df_relay_rows_ < nt) {
                    if (owner.df_relay_ != nullptr) cudaFreeHost(owner.df_relay_);
                    owner.df_relay_ = nullptr;
                    owner.df_relay_rows_ = 0;
                    if (cudaHostAlloc(&owner.df_relay_, (size_t) nt * row, cudaHostAllocDefault) != cudaSuccess) {
                        err = "prefill: the block drafter's tap relay does not fit";
                        return false;
                    }
                    owner.df_relay_rows_ = nt;
                }
                ce = cudaMemcpy2DAsync(owner.df_relay_, row, src, row, row, (size_t) nt, cudaMemcpyDeviceToHost, m.cs);
                if (ce == cudaSuccess) ce = cudaStreamSynchronize(m.cs);
                if (ce == cudaSuccess) {   // the taps live on the drafter's card; this stream cannot write them
                    const basalt::core::OnDevice tap(dst_dev);
                    ce = cudaMemcpy2D(dst, (size_t) owner.df_ld_ * sizeof(float), owner.df_relay_, row, row, (size_t) nt,
                                      cudaMemcpyHostToDevice);
                }
            } else {
                ce = cudaMemcpy2DAsync(dst, (size_t) owner.df_ld_ * sizeof(float), src, row, row, (size_t) nt,
                                       cudaMemcpyDeviceToDevice, m.cs);
            }
            if (ce != cudaSuccess) {
                err = std::string("prefill: the block drafter's tap: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;

        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        // ---- the hyper-connection write of this half; fused with the next half's norm when nothing else
        // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
        // control vector)
        const int64_t nl = half == 0 ? l : l + 1;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                          !(half == 1 && basalt::kernels::cvec().covers(l));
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
    }
    return true;
}

}  // namespace basalt::prefill
