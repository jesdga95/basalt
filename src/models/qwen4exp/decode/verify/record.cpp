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
                   !cvec().covers(g.n_layers - 1);
    if (!pre(v_.lb_)) return false;
    for (int64_t l = v_.lb_; l < v_.le_; ++l) {
        if (!post(l)) return false;
        if (l + 1 < v_.le_ && !pre(l + 1)) return false;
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
    // (inline inside the captured verify graph on df_s_, or via df_taps_event fallback)
    if (!v_.batch_rec_ && cs == v_.cs_ && !v_.df_layers_.empty() &&
        std::find(v_.df_layers_.begin(), v_.df_layers_.end(), (int) g.n_layers - 1) == v_.df_layers_.end()) {
        if (!fork_df_commit()) {
            if (!err.empty()) return false;
            if (v_.df_taps_event() != nullptr)
                cudaEventRecordWithFlags(v_.df_taps_ev_, cs, cudaEventRecordExternal);
        }
    }
    return head();
}

bool Verifier::WindowRecorder::fork_df_commit() {
    if (df_forked || !v_.df_chk_fn_ || !v_.df_rec_fn_ || v_.batch_rec_ || cs != v_.cs_ || v_.lb_ != 0 ||
        v_.le_ != g.n_layers || v_.next_ != nullptr || dm || v_.prof_on_ || v_.df_s_ == nullptr ||
        v_.ev_df_fork_ == nullptr || v_.ev_df_join_ == nullptr || v_.df_layers_.empty() ||
        !v_.df_chk_fn_(v_.ss_, T))
        return false;
    if (cudaEventRecord(v_.ev_df_fork_, cs) != cudaSuccess ||
        cudaStreamWaitEvent(v_.df_s_, v_.ev_df_fork_, 0) != cudaSuccess) {
        err = "verify: dflash2 inline fork failed";
        return false;
    }
    if (!v_.df_rec_fn_(v_.ss_, T, v_.df_s_, pdl, err)) {
        if (err.empty()) err = "verify: dflash2 inline commit capture failed";
        return false;
    }
    if (cudaEventRecord(v_.ev_df_join_, v_.df_s_) != cudaSuccess) {
        err = "verify: dflash2 inline join event failed";
        return false;
    }
    df_forked = true;
    v_.df_rec_ok_ = true;
    return true;
}

}  // namespace basalt::core
