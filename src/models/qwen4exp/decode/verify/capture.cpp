#include "common.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).  A stage with a device-planned tail changes its
// commit's form with its graphs, so the last commit is settled in the old form first.
bool Verifier::refresh_ar(std::string& err) {
    if (tp_sync_ != nullptr) return true;
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return true;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return true;
    if (dm_ != nullptr && !settle_commit(err)) return false;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 !off ? "are 100% VRAM resident again: the zero-doorbell graph"
                 : dm_ != nullptr ? "have experts out of VRAM: the doorbell graph runs the windows, its MoE tail planned on the device"
                                  : "have experts out of VRAM: the doorbell graph runs the windows, its experts planned on the host");
    return true;
}

// --exp ple_dev, decided before the first graph that reads PLE rows: they gather on the device or copy the host's
void Verifier::pick_ple_dev() {
    if (ple_dev_tried_ || ss_ == nullptr || !ss_->ple.ready() || !ple_stage()) return;
    ple_dev_tried_ = true;
    if (basalt::core::exp_flag("ple_dev", 0) == 0) return;
    std::string why;
    ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
    if (ple_dev_ == nullptr) basalt::log::warn("basalt ple", "device gather off: %s", why.c_str());
}

bool Verifier::capture(int T, std::string& err) {
    const OnDevice on_device(device_);
    pick_ple_dev();
    const int cv = cvec_slot();
    if ((ar_off_ ? exec_nr_[cv][T] : exec_[cv][T]) != nullptr && !(ar_off_ ? stale_nr_[cv][T] : stale_[cv][T])) return true;
    // First graph of a second cvec variant on this session: ask graph_room first, or evict the inactive variant.
    auto has_variant = [&](int v) {
        for (int t = 1; t < kSoloWidths; ++t)
            if (exec_[v][t] != nullptr || exec_nr_[v][t] != nullptr) return true;
        return false;
    };
    if (!has_variant(cv) && has_variant(1 - cv)) {
        constexpr size_t kSoloSetBytes = 48ull << 20;
        std::string room_err;
        if (graph_room) {
            if (graph_room(kSoloSetBytes, room_err)) {
                // graph_room may shrink the VRAM expert cache, invalidating all-residency (ar_off_).
                if (!refresh_ar(err)) return false;
            } else {
                (void) evict_inactive_solo(cv);
            }
        }
    }
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[cv][T] : exec_[cv][T];
    bool& stale_t = ar_off_ ? stale_nr_[cv][T] : stale_[cv][T];
    if (exec_t != nullptr && !stale_t) return true;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) cudaGetLastError();
        pdl_off_ = true;
        if (exec_t != nullptr) cudaGraphExecDestroy(exec_t);
        exec_t = nullptr;
        stale_t = false;
        return capture(T, err);
    };
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ce));
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
    const bool updated = exec_t != nullptr && stale_t;
    cudaError_t ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    if (ie == cudaErrorMemoryAllocation && evict_inactive_solo(cv)) {
        (void) cudaGetLastError();
        ie = place_graph(exec_t, stale_t, graph, cudaGraphInstantiateFlagUseNodePriority) ? cudaSuccess : cudaGetLastError();
    }
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        if (pdl_try) return retry_plain(cudaGetErrorString(ie));
        err = std::string("verify: instantiate: ") + cudaGetErrorString(ie);
        return false;
    }
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = cudaStreamSynchronize(cs_);
    if (updated) return true;   // (a graph pointed at another session: no new capture to report)
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, cudaGetErrorString(ue), cudaGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     cudaGetErrorString(ue), cudaGetErrorString(us));
    return true;
}

bool Verifier::place_graph(cudaGraphExec_t& ex, bool& stale, cudaGraph_t graph, unsigned long long flags) {
    if (ex != nullptr && stale) {
        stale = false;
        cudaGraphExecUpdateResultInfo info{};
        if (cudaGraphExecUpdate(ex, graph, &info) == cudaSuccess) return true;
        (void) cudaGetLastError();   // not the same work (the driver says why in info): a new instance
        cudaGraphExecDestroy(ex);
        ex = nullptr;
    }
    stale = false;
    if (ex != nullptr) return true;
    return cudaGraphInstantiateWithFlags(&ex, graph, flags) == cudaSuccess;
}

}  // namespace basalt::core
