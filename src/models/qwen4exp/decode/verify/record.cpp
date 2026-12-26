#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// The decode window's overlap structure (all always on): in windows of 2+ tokens the shared expert's side kernels run
// at the greatest stream priority, so their blocks are scheduled ahead of the routed experts' queued blocks; in windows
// of 1-2 tokens a GDN layer's z projection is forked at that priority beside the qkv projection; the MoE route is
// split (CUDA0's plan and q8_1 rows on the main stream, the ring for the peer card and the CPU pool on a stream of its
// own) with the hc read's router items writing the FFN input's q8_1 rows and the gate/up launch building CUDA0's plan
// itself; the combine runs as the wait kernel's programmatic dependent.  A QSA layer's K, V and the indexer key/query
// run on branches of their own beside the query projection; its block scores skip a window whose selections are all
// the identity; the head's hyper-connection read does every column in one launch; layer 1's PLE takes two launches;
// the attention's merge also writes the output projection's q8_1 rows.  The attention's hc read writes the
// projections' q8_1 rows, and a GDN layer's qkv and z projections are one dense_tc_pair launch.

// ================================ THE WINDOW, AS CAPTURED ================================
//
// The stream is ordered pre(0) | post(0) pre(1) | post(1) pre(2) | ...: each layer's mixer and router, then its
// experts and combine, with the next layer's mixer launched behind them.
bool Verifier::record_window(int T, cudaStream_t cs, std::string& err) {
    WindowRecorder recorder(*this, T, cs, err);
    return recorder.run();
}

bool Verifier::WindowRecorder::run() {
    using namespace basalt::kernels;
    if (!inputs()) return false;
    fuse_head_gr = (v_.le_ == g.n_layers) &&
                   ((v_.head_ != nullptr && v_.head_->loaded()) || v_.tp_head_w_ != nullptr) &&
                   !cvec().covers(g.n_layers - 1) &&
                   !(loop_adapter().loaded() && loop_adapter().step(step_hi - 1).is_core_end);
    const auto& la = loop_adapter();
    const bool looped = la.loaded();
    // a later stage of a layer split starts with the write the stage before it handed over (inputs())
    cur_pending = step_lo > 0 && !cvec().covers(step_lo - 1);
    for (int64_t step = step_lo; step < step_hi; ++step) {
        if (looped) {
            const auto& st = la.step(step);
            if (st.has_mixer) {
                if (cur_pending) {
                    if (comb_def) flush_comb();
                    loop_hc_flush(v_.R_, v_.bo_, v_.inj2_, HC, N, T, cs);
                    cur_pending = false;
                }
                const int mi = la.mixer_index(st.phys_layer);
                if (mi < 0) { err = "verify: invalid loop mixer index"; return false; }
                loop_apply_mixer_decode(la, st.pass, mi, v_.R_, v_.loop_mprev_, v_.R_,
                                        v_.loop_cat_, v_.loop_mid_, v_.loop_delta_, T, cs);
            }
        }
        if (!pre(step)) return false;
        if (!post(step)) return false;
        if (looped) {
            const auto& st = la.step(step);
            if (st.is_prelude_end) {
                if (cur_pending) {
                    if (comb_def) flush_comb();
                    loop_hc_flush(v_.R_, v_.bo_, v_.inj2_, HC, N, T, cs);
                    cur_pending = false;
                }
                if (cudaMemcpyAsync(v_.loop_anchor_, v_.R_, (size_t) T * HC * N * sizeof(float),
                                    cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "verify: loop anchor copy failed";
                    return false;
                }
            }
            if (st.is_core_end) {
                if (cur_pending) {
                    if (comb_def) flush_comb();
                    loop_hc_flush(v_.R_, v_.bo_, v_.inj2_, HC, N, T, cs);
                    cur_pending = false;
                }
                if (st.pass == 0 && la.loopcd_omega() != 0.0f && v_.loop_m0_ != nullptr) {
                    if (cudaMemcpyAsync(v_.loop_m0_, v_.R_, (size_t) T * HC * N * sizeof(float),
                                        cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "verify: loop m0 copy failed";
                        return false;
                    }
                }
                if (st.pass == la.num_passes() - 1 && la.loopcd_omega() != 0.0f) {
                    const float* m_ref = la.loopcd_ref_penult() ? v_.loop_mprev_ : v_.loop_m0_;
                    loop_cd_hidden(v_.R_, m_ref, v_.R_, HC, N, T, la.loopcd_omega(), true,
                                   la.loopcd_outlier_thresh(), EPS, cs);
                }
                if (st.pass + 1 < la.num_passes()) {
                    if (cudaMemcpyAsync(v_.loop_mprev_, v_.R_, (size_t) T * HC * N * sizeof(float),
                                        cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                        err = "verify: loop mprev copy failed";
                        return false;
                    }
                    loop_apply_workspace_entry_decode(la, st.pass + 1, v_.loop_anchor_, v_.loop_mprev_, v_.R_,
                                                      v_.loop_cat_, v_.loop_mid_, v_.loop_delta_, v_.loop_rms_, T, cs);
                }
            }
        }
    }
    if (lz_open) cudaStreamWaitEvent(cs, v_.lz_join_, 0);
    if (v_.le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = v_.hand_out_;
        copy_from_mapped(hout, v_.R_, (int64_t) T * HC * N, cs);
        copy_from_mapped(hout + (size_t) T * HC * N, v_.bo_, (int64_t) T * N, cs);
        copy_from_mapped(hout + (size_t) T * (HC + 1) * N, v_.inj2_, (int64_t) T * HC, cs);
        if (!v_.batch_rec_ && v_.next_ != nullptr && v_.next_->m_flag_ != nullptr) signal_flag(v_.next_->m_flag_ + 12, 1, cs);
        return true;
    }
    // the layers are done, so are a solo window's taps: the drafter's commit of its rows may start beside the head
    // (df_taps_event; beside the layers it would slow their full-GPU kernels by as much as it saves)
    if (v_.df_taps_event() != nullptr && !v_.batch_rec_ && cs == v_.cs_ && !v_.df_layers_.empty() &&
        std::find(v_.df_layers_.begin(), v_.df_layers_.end(), (int) g.n_layers - 1) == v_.df_layers_.end())
        cudaEventRecordWithFlags(v_.df_taps_ev_, cs, cudaEventRecordExternal);
    return head();
}

}  // namespace basalt::core
