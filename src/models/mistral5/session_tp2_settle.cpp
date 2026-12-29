#include "models/mistral5/session_internal.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/staged_rows.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <utility>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;

bool Session::settle_tp2(int64_t pos, std::string& err) {
    if (pos == 0) {
        batch_logits_ = nullptr;
        win_inplace_ = false;
        win_conv_inplace_ = false;
        win_rows_ = 0; mtp_next_ = 0; div_win_ = div_ready_ = false, mtp_exact_ = -1;
        rec_valid_ = false;   // new conversation: a stale chain record can never authenticate
        const size_t conv_b = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
        m_.tp_worker().run_pair(
            [&] { cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_); cudaMemsetAsync(gconv_, 0, conv_b, stream_); },
            [&] { cudaMemsetAsync(r1_.gs, 0, gs_floats_ * 4, r1_.stream); cudaMemsetAsync(r1_.gconv, 0, conv_b, r1_.stream); });
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    const bool full_win = (n == win_rows_);
    div_ready_ = false;
    m_.tp_experts()->settle_rows(win_row0_, n, win_seq_);
    const GdpShape& gs = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;
    // draft-in-verify: the window's MTP rows are in the cache for the kept rows when every kept row but the last picked
    // the next row's token (then the MTP history is done; the last row's pick must be the next anchor, draft_begin_tp2)
    bool div_ok = div_win_ && m_.mtp(0) && (int) div_pick_.size() >= n;
    for (int i = 0; div_ok && i + 1 < n; ++i) div_ok = div_pick_[(size_t) i] == win_tok_[(size_t) i + 1];
    div_win_ = false;
    const int m = (m_.mtp(0) && from < to && !div_ok) ? (int) (to - from) : 0;
    const bool starts_hlast = (m > 0 && from == win_pos_ - 1);

    // Stage all m MTP history rows (h_last + tap[0..m-2]) into one slot so mtp_history_tp2 reads MTP weights once.
    int mslot = -1;
    int32_t* mtp_io = nullptr;
    if (m > 0) {
        mslot = (int) (mtp_stage_n_ % kStage);
        if (mtp_stage_n_ >= (uint64_t) kStage) {
            m_.tp_worker().run_pair([&] { core::window_sync::host_sync(mtp_io_ev_[0][mslot]); },
                                    [&] { core::window_sync::host_sync(mtp_io_ev_[1][mslot]); });
        }
        ++mtp_stage_n_;
        mtp_io = mtp_io_h_ + (size_t) mslot * 4 * w_.R;
        if (starts_hlast) {
            for (int i = 0; i < m; ++i) {
                mtp_io[i] = win_tok_[(size_t) i];
                mtp_io[w_.R + i] = (int32_t) (from + i);
            }
        } else {
            const int64_t off = from - win_pos_;
            for (int i = 0; i < m; ++i) {
                mtp_io[i] = win_tok_[(size_t) (off + 1 + i)];
                mtp_io[w_.R + i] = (int32_t) (from + i);
            }
        }
    }

    auto emit_body = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        float* rgs = rank == 0 ? gs_ : r1_.gs;
        float* rgs_win = rank == 0 ? gs_win_ : r1_.gs_win;
        float* rgconv = rank == 0 ? gconv_ : r1_.gconv;
        float* rrec_in = rank == 0 ? rec_in_ : r1_.rec_in;
        float* rrec_conv = rank == 0 ? rec_conv_ : r1_.rec_conv;
        float* rrec_ab = rank == 0 ? rec_ab_ : r1_.rec_ab;
        float* rtap = rank == 0 ? tap_ : r1_.tap;
        float* rh_last = rank == 0 ? h_last_ : r1_.h_last;
        Work& rw = rank == 0 ? w_ : r1_.w;
        if (full_win) {
            if (!win_inplace_) cudaMemcpyAsync(rgs, rgs_win, gs_floats_ * 4, cudaMemcpyDeviceToDevice, st);   // a batch one-row segment already updated gs_ in place
        } else {
            gdp_scan_layers(rrec_conv, (int64_t) rw.R * cc, rrec_ab, (int64_t) rw.R * abw, abw, rgs, (int64_t) sf,
                            g_.gdp_layers(), n, gs, st);
        }
        if (!win_conv_inplace_) gdp_conv_commit(rrec_in, cc, (int64_t) rw.R * cc, rgconv, g_.gdp_layers(), n, gs, st);   // a batch one-row segment already advanced the histories
        if (m_.mtp(rank)) {
            if (m > 0) {
                if (starts_hlast) {
                    cudaMemcpyAsync(rw.hn, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (m > 1) cudaMemcpyAsync(rw.hn + E, rtap, (size_t) (m - 1) * E * 4, cudaMemcpyDeviceToDevice, st);
                    if (!mtp_history_tp2(rank, rw, m, nullptr, rw.hn, er, -1)) return false;
                } else {
                    const float* h = rtap + (size_t) (from - win_pos_) * E;
                    if (!mtp_history_tp2(rank, rw, m, nullptr, h, er, -1)) return false;
                }
            }
            cudaMemcpyAsync(rh_last, rtap + (size_t) (n - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
        }
        return true;
    };

    // Capture settle graphs when m == 0 or starts_hlast (no dependence on keys, pos, or tokens).
    const bool can_cap = (m == 0 || starts_hlast);
    const uint64_t skey = ((uint64_t) n << 8) | ((uint64_t) m << 1) | (uint64_t) (full_win ? 1 : 0) |
                          ((uint64_t) (win_inplace_ ? 1 : 0) << 16) | ((uint64_t) (win_conv_inplace_ ? 1 : 0) << 17);
    enum class SMode { Replay, Direct, Capture };
    SMode smode = !can_cap                                                        ? SMode::Direct
                  : (settle_graphs_.count(skey) && r1_.settle_graphs.count(skey)) ? SMode::Replay
                  : settle_nocapture_.count(skey) != 0                            ? SMode::Direct
                                                                                  : SMode::Capture;
    if (smode == SMode::Capture) {
        const auto cap_t0 = std::chrono::steady_clock::now();
        auto do_cap = [&](int rank, core::CapturedGraph& gr, std::string& er) -> bool {
            const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
            try {
                const bk::PdlScope pdl(true, true);
                if (!gr.begin(st, er)) return false;
                if (!emit_body(rank, er)) { std::string ig; (void) gr.end(st, ig); return false; }
                return gr.end(st, er);
            } catch (const std::exception& e) {
                er = e.what();
                std::string ig;
                (void) gr.end(st, ig);   // the direct run below would be recorded, not run
                return false;
            }
        };
        core::CapturedGraph gr0, gr1;
        bool cap0 = false, cap1 = false;
        std::string e0, e1;
        m_.tp_worker().run_pair([&] { cap0 = do_cap(0, gr0, e0); }, [&] { cap1 = do_cap(1, gr1, e1); });
        capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count();
        if (cap0 && cap1) {
            settle_graphs_.emplace(skey, std::move(gr0));
            r1_.settle_graphs.emplace(skey, std::move(gr1));
            smode = SMode::Replay;
        } else {
            (void) cudaGetLastError();
            m_.tp_worker().run([&] { (void) cudaGetLastError(); });
            settle_nocapture_.insert(skey);
            smode = SMode::Direct;
        }
    }

    auto run_settle = [&](int rank, std::string& er) -> bool {
        const cudaStream_t st = rank == 0 ? stream_ : r1_.stream;
        Work& rw = rank == 0 ? w_ : r1_.w;
        if (m > 0) {   // the body reads rw.io: without this copy it would settle the rows staged last and report success
            const cudaError_t ce = (cudaError_t) stage_rows(
                [&] {
                    return (int) cudaMemcpyAsync(rw.io, mtp_io, (size_t) 2 * rw.R * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                },
                [&] { return (int) cudaEventRecord(mtp_io_ev_[rank][mslot], st); },
                [&] { (void) cudaStreamSynchronize(st); });
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();   // reported here: the next window's check must not meet it again
                er = "staging the MTP rows: " + core::cuda_error_text(ce);
                return false;
            }
        }
        try {
            const bk::PdlScope pdl(true, true);
            if (smode == SMode::Replay) {
                auto& smap = rank == 0 ? settle_graphs_ : r1_.settle_graphs;
                return smap.at(skey).launch(st, er);
            }
            return emit_body(rank, er);
        } catch (const std::exception& e) { er = e.what(); return false; }
    };
    bool ok0 = false, ok1 = false;
    std::string e0, e1;
    m_.tp_worker().run_pair([&] { ok0 = run_settle(0, e0); }, [&] { ok1 = run_settle(1, e1); });
    if (!ok0 || !ok1) {
        err = !ok0 ? e0 : e1;
        stale_ = true;   // a card's state may have moved on: settling the same rows again would apply them twice
        return false;
    }
    if (m_.mtp(0)) mtp_next_ = to;
    if (div_ok && n - 1 == div_a_) div_ready_ = true, div_pos_ = pos, div_anchor_ = div_pick_[(size_t) n - 1];
    batch_logits_ = nullptr;
    win_pos_ = pos;
    win_rows_ = 0;
    win_inplace_ = false;
    win_conv_inplace_ = false;
    return true;
}

}  // namespace basalt::models::mistral5
