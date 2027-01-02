// src/models/hy4flash/stq_peer_prefill.hpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer). The main card gathers the chunk's activations once and copies them over; the second card runs
// grouped v8 / fused (small experts) and FP16-dequant + clamped-SwiGLU GEMM (large experts) products matching the
// single-card prompt path with existing kernels only, and copies each expert's rows back into the main card's row
// block. The split of the RAM experts is priced by the caller (plan_stq_peer_split) and refined online by StqPeerTuner.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::models::hy4flash {

/// Sub-chunk row count for an STQ FP16 expert GEMM slice: keeps every slice at least 16 rows (when
/// `chunk_rows >= 32` and `rem > chunk_rows`) so cuBLAS never drops to a tiny GEMV/SIMT tail kernel whose rounding
/// differs from the TensorCore GEMM path across cards with different `chunk_rows` budgets.
inline int stq_gemm_slice_rows(int64_t rem, int64_t chunk_rows) {
    if (chunk_rows >= 32 && rem > chunk_rows && rem - chunk_rows < 16) return (int) (chunk_rows - 16);
    return (int) std::min<int64_t>(chunk_rows, rem);
}

struct StqPeerItem {
    int64_t rows = 0;
    uint64_t bytes = 0;
};

struct StqPeerSplit {
    bool peer_f16_ok = false;   ///< true when peer receives zero fused (<= fused_rows) experts and can copy FP16 x
    size_t pull_from_peer = 0;  ///< largest-row peer experts pulled to main (after descending-row sort)
    size_t give_from_ram = 0;   ///< smallest-row eligible RAM experts handed to peer (after ascending-row sort)
};

/// Closed-loop online scaler for `plan_stq_peer_split`: observes actual main-card (`main_ms`) vs. peer-card
/// (`peer_ms`) MoE wall times from completed layer timing events and nudges `scale()` so both cards finish together
/// across arbitrary GPU/PCIe/PHB topologies. Frozen at 1.0 when `active == false` (e.g. under `--reproducible`).
class StqPeerTuner {
public:
    explicit StqPeerTuner(bool active = true) : active_(active) {}

    double scale() const { return scale_; }
    bool active() const { return active_; }
    void reset() { scale_ = 1.0; }

    /// Observe one completed layer's GPU-0 (`main_ms`) and GPU-1 (`peer_ms`) MoE times. Returns true if `scale_`
    /// changed. Ignores tiny layers (< 1.5 ms) and stays inside a ±6% deadband to prevent jitter.
    bool observe(double main_ms, double peer_ms) {
        if (!active_ || main_ms < 1.5 || peer_ms < 1.5) return false;
        const double ratio = main_ms / peer_ms;
        if (ratio >= 0.94 && ratio <= 1.06) return false;
        const double step = std::clamp(ratio, 0.80, 1.25);
        const double next = std::clamp(scale_ * (1.0 + 0.25 * (step - 1.0)), 0.25, 2.50);
        if (next == scale_) return false;
        scale_ = next;
        return true;
    }

private:
    bool active_ = true;
    double scale_ = 1.0;
};

/// Prices the main-vs-peer split of one STQ/EXL3 prefill layer from measured link/compute rates (`link0`, `link1`,
/// `rows0`, `rows1`). `peer_items` must be sorted descending by `rows`; `ram_items` must be sorted ascending by `rows`.
/// `main_work` and `main_bytes` cover experts already committed to main (VRAM-resident, file-backed, or fused experts
/// kept on main). `peer_scale` (from StqPeerTuner, default 1.0) scales the peer's modeled speed (> 1.0 gives the peer
/// more work, < 1.0 shifts work back to main).
inline StqPeerSplit plan_stq_peer_split(double link0, double link1, double rows0, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItem>& peer_items,
                                        const std::vector<StqPeerItem>& ram_items, bool has_p2p = true,
                                        double peer_scale = 1.0, bool reduce_on_peer = false) {
    StqPeerSplit out;
    out.peer_f16_ok = peer_f16_ok;
    if (link0 <= 0.0 || link1 <= 0.0 || rows0 <= 0.0 || rows1 <= 0.0) return out;
    const double pscale = std::clamp(peer_scale, 0.25, 2.50);

    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const double out_row = sizeof(float) * (double) n_embd;
    const double inv_r0 = 1.0 / rows0;
    // Without direct P2P, per-expert host-bounce copies and cross-device stream sync add overhead to peer execution.
    const double inv_r1 = 1.0 / ((has_p2p ? 1.0 : 0.72) * rows1);
    const double p2p_raw = std::min(link0, link1);
    const double inv_l0 = 1.0 / (0.70 * link0);
    // Without direct P2P (host-staged PHB), peer H2D (x + RAM blobs) and D2H (outputs) contend on the shared host bus.
    const double inv_l1_rx = 1.0 / ((has_p2p ? 0.55 : 0.36) * link1);
    const double inv_p2p_out = 1.0 / ((has_p2p ? 0.35 : 0.40) * p2p_raw);
    const double x_bytes = (double) n_tokens * (double) n_embd * (peer_f16_ok ? 2.0 : 4.0);
    const double t_x_base = x_bytes / ((has_p2p ? 0.70 : 0.45) * p2p_raw);

    double m_work0 = main_work, m_ram_b0 = main_bytes;
    for (const StqPeerItem& it : ram_items) {
        m_work0 += exp_work(it.rows);
        m_ram_b0 += (double) it.bytes;
    }
    double p_work0 = 0.0;
    int64_t p_rows0 = 0;
    for (const StqPeerItem& it : peer_items) {
        p_work0 += exp_work(it.rows);
        p_rows0 += it.rows;
    }
    auto eval_times = [&](double mw, double mb, double pw, double prb, int64_t pr, bool has_peer,
                          double& tm, double& tp) {
        const double p_out = reduce_on_peer ? (double) n_tokens * out_row : (double) pr * out_row;
        tm = std::max(mw * inv_r0, (mb + p_out) * inv_l0);
        if (!has_peer) {
            tp = 0.0;
            return;
        }
        const double l1_bytes = has_p2p ? (x_bytes + prb) : (x_bytes + prb + p_out);
        const double raw_tp = std::max({t_x_base + pw * inv_r1, t_x_base + p_out * inv_p2p_out, l1_bytes * inv_l1_rx});
        tp = raw_tp / pscale;
    };

    double tm0 = 0.0, tp0 = 0.0;
    eval_times(m_work0, m_ram_b0, p_work0, 0.0, p_rows0, !peer_items.empty(), tm0, tp0);
    double best_t = std::max(tm0, tp0);

    if (tp0 > tm0 && !peer_items.empty()) {
        double mw = m_work0, mb = m_ram_b0, pw = p_work0;
        int64_t pr = p_rows0;
        for (size_t s = 1; s <= peer_items.size(); ++s) {
            const StqPeerItem& it = peer_items[s - 1];
            const double w = exp_work(it.rows);
            mw += w;
            mb += (double) it.bytes;
            pw -= w;
            pr -= it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, 0.0, pr, s < peer_items.size(), tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.pull_from_peer = s;
            }
            if (tm >= tp) break;
        }
    } else if (tm0 > tp0 && !ram_items.empty()) {
        double mw = m_work0, mb = m_ram_b0, pw = p_work0, prb = 0.0;
        int64_t pr = p_rows0;
        for (size_t k = 1; k <= ram_items.size(); ++k) {
            const StqPeerItem& it = ram_items[k - 1];
            const double w = exp_work(it.rows);
            mw -= w;
            mb -= (double) it.bytes;
            pw += w;
            prb += (double) it.bytes;
            pr += it.rows;
            double tm = 0.0, tp = 0.0;
            eval_times(mw, mb, pw, prb, pr, true, tm, tp);
            const double t = std::max(tm, tp);
            if (t < best_t) {
                best_t = t;
                out.give_from_ram = k;
            }
            if (tp >= tm) break;
        }
    }
    return out;
}

class StqPeerPrefill {
public:
    static bool direct_link(int main, int peer);
    struct Dims {
        int main_device = 0;
        int peer_device = 1;
        int n_embd = 0;
        int n_ff = 0;
        int max_tokens = 0;               // prompt chunk cap
        int64_t max_rows = 0;             // max total rows peer may compute in one layer
        size_t max_blob_bytes = 0;        // largest expert blob across layers
        uint64_t peer_reserve_bytes = 0;  // keep at least this free on peer after open()
        bool tune = true;                 // online main-vs-peer balancing (false under --reproducible)
        bool reduce_on_peer = false;      // accumulate weighted outputs locally into [R, n_embd] on peer
        int n_used = 16;                  // top-k experts per token (for d_rw_ size when reduce_on_peer)
        bool pair1_only = false;          // pure STQ-PAIR1 pack: skip FP16 weight dequant ring, allocate full PAIR1 scratch + FP16 x buffer
    };

    struct Expert {
        const uint8_t* blob = nullptr;    // peer device ptr if on_peer, else pinned host ptr
        bool on_peer = false;
        kernels::NativeExpertLayout L{};
        uint64_t ebytes = 0;
        const int32_t* tok = nullptr;     // [n] token indices in [0, n_tokens)
        const int32_t* pair = nullptr;    // [n] pair indices in [0, n_tokens * n_used) when reduce_on_peer
        int n = 0;                        // row count (> 0)
        int64_t out_off = 0;              // row offset into dst_main (relative to dst_main)
    };

    StqPeerPrefill();
    ~StqPeerPrefill();
    StqPeerPrefill(const StqPeerPrefill&) = delete;
    StqPeerPrefill& operator=(const StqPeerPrefill&) = delete;

    /// Picks the largest chunk_rows in {2048, 1024, 512, 256} (clamped to max_rows) whose exact buffer footprint plus
    /// 64 MiB fits in the peer's free VRAM beside d.peer_reserve_bytes. On tight peer VRAM or any CUDA/cuBLAS
    /// allocation failure: cleans up completely (0 leaked allocations) and returns false so callers fall back
    /// gracefully to single-GPU staging.
    bool open(const Dims& d, std::string& err);
    void close();
    bool is_open() const;
    bool has_p2p() const;
    bool reduces_on_peer() const;
    int64_t chunk_rows() const;
    int peer_device() const;
    /// Current online peer speed scale from StqPeerTuner (1.0 when tuning is disabled or before first completed layer).
    double peer_scale() const;

    /// Launches one layer asynchronously on an internal persistent worker thread (created in open(), joined in
    /// close() — never a fresh thread per layer). `x_main` is [n_tokens][n_embd] fp32 on main_device, ready on
    /// `main_stream`. Copies `experts` metadata and all `tok` indices synchronously into internal pinned staging
    /// BEFORE returning, so caller vectors may be destroyed right after `run()` returns. Writes FP32 rows to
    /// `dst_main + e.out_off * n_embd` on main_device. When `x_f16_main` is non-null and every expert in `experts`
    /// uses the large FP16 GEMM path (> fused_rows rows), transfers pre-converted FP16 activations and gathers
    /// directly in FP16.
    bool run(const float* x_main, int n_tokens, float swiglu_limit, const std::vector<Expert>& experts,
             float* dst_main, void* main_stream, std::string& err, const uint16_t* x_f16_main = nullptr,
             const float* rw_main = nullptr);

    /// Waits on host only until the worker thread finishes queuing peer work & D2Main copies, then orders
    /// `main_stream` (on main_device) behind `layer_done_ev_` via `cudaStreamWaitEvent`.
    /// Returns false with `err` if any CUDA/cuBLAS call failed on the worker.
    bool join(void* main_stream, std::string& err);

private:
    struct Impl;
    Impl* m_ = nullptr;
};

}  // namespace basalt::models::hy4flash
