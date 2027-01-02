// src/models/ernie55/stq_peer_prefill.hpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer). The main card gathers the chunk's activations once and copies them over; the second card runs
// the same fused (small experts) and FP16-dequant + SiTU-GLU GEMM (large experts) products as the single-card prompt
// path with the existing kernels only, and copies each expert's rows back into the main card's row block.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "basalt/kernels/iq_kernels.hpp"

namespace basalt::models::ernie55 {

struct StqPeerItem {
    int64_t rows = 0;
    uint64_t bytes = 0;
};

struct StqPeerSplit {
    bool peer_f16_ok = false;   ///< true when peer receives zero fused (<= fused_rows) experts and can copy FP16 x
    size_t pull_from_peer = 0;  ///< largest-row peer experts pulled to main (after descending-row sort)
    size_t give_from_ram = 0;   ///< smallest-row eligible RAM experts handed to peer (after ascending-row sort)
};

/// Prices the main-vs-peer split of one STQ/EXL3 prefill layer from measured link/compute rates (`link0`, `link1`,
/// `rows0`, `rows1`). `peer_items` must be sorted descending by `rows`; `ram_items` must be sorted ascending by `rows`.
/// `main_work` and `main_bytes` cover experts already committed to main (VRAM-resident, file-backed, or fused experts
/// kept on main).
inline StqPeerSplit plan_stq_peer_split(double link0, double link1, double rows0, double rows1, int n_tokens,
                                        int n_embd, int fused_rows, bool peer_f16_ok, double main_work,
                                        double main_bytes, const std::vector<StqPeerItem>& peer_items,
                                        const std::vector<StqPeerItem>& ram_items) {
    StqPeerSplit out;
    out.peer_f16_ok = peer_f16_ok;
    if (link0 <= 0.0 || link1 <= 0.0 || rows0 <= 0.0 || rows1 <= 0.0) return out;

    auto exp_work = [&](int64_t ne) -> double {
        return ne > fused_rows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
    };
    const double out_row = 4.0 * (double) n_embd;
    const double inv_r0 = 1.0 / rows0, inv_r1 = 1.0 / rows1;
    const double p2p_raw = std::min(link0, link1);
    const double inv_l0 = 1.0 / (0.70 * link0);
    const double inv_l1_rx = 1.0 / (0.55 * link1);
    const double inv_p2p_out = 1.0 / (0.35 * p2p_raw);
    const double x_bytes = (double) n_tokens * (double) n_embd * (peer_f16_ok ? 2.0 : 4.0);
    const double t_x_base = x_bytes / (0.70 * p2p_raw);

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
        const double p_out = (double) pr * out_row;
        tm = std::max(mw * inv_r0, (mb + p_out) * inv_l0);
        if (!has_peer) {
            tp = 0.0;
            return;
        }
        tp = std::max({t_x_base + pw * inv_r1, t_x_base + p_out * inv_p2p_out, (x_bytes + prb) * inv_l1_rx});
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

constexpr int kStqPeerFusedRows = 24;
constexpr int64_t kStqPeerMinChunkRows = 256;
constexpr uint64_t kStqPeerSlackBytes = 64ull << 20;       // streams, events and driver headroom checked in open()
constexpr uint64_t kStqPeerTierSlackBytes = 64ull << 20;   // peer slot/scratch allocation granularity between plan and open()

struct StqPeerPlanDims {
    int64_t n_embd = 0, n_ff = 0;
    int64_t max_tokens = 0, max_rows = 0;
    uint64_t max_blob_bytes = 0;
    uint64_t fused_scratch_bytes = 0;
    uint64_t fused_plan_bytes = 0;
    uint64_t pair1_scratch_bytes = 0;
    bool pair1_only = false;
};

/// Exact peer-device buffer footprint of StqPeerPrefill for one `chunk_rows` candidate (clamped to `max_rows`).
inline uint64_t stq_peer_footprint(const StqPeerPlanDims& d, int64_t chunk_rows) {
    if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) return 0;
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, d.max_rows));
    const uint64_t n = (uint64_t) d.n_embd, ff = (uint64_t) d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * n * 4;     // d_x_
    b += (uint64_t) d.max_rows * 4;           // d_tok_
    b += 2 * d.max_blob_bytes;                // d_blob_[2]
    b += 2 * (uint64_t) cr * n * 4;           // d_out_[2] (also stages FP16 x slices when pair1_only)
    if (d.pair1_only) {
        b += d.pair1_scratch_bytes;           // d_pair1_scr_
        return b;
    }
    b += (uint64_t) cr * 4;                   // d_ident_
    b += (uint64_t) cr * n * 2;               // d_xq1_
    b += (uint64_t) cr * ff * 2;              // d_xq2_
    b += (uint64_t) cr * 2 * ff * 4;          // d_gu_
    b += 2 * 2 * ff * n * 2;                  // dq_gu_[2]
    b += 2 * n * ff * 2;                      // dq_dn_[2]
    b += d.fused_scratch_bytes;               // d_fused_scr_
    b += d.fused_plan_bytes;                  // d_fused_plan_[2]
    return b;
}

/// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so StqPeerPrefill::open() fits at least its smallest
/// chunk candidate (`kStqPeerMinChunkRows`) plus runtime slack after peer slot and scratch allocations.
inline uint64_t stq_peer_reserve_bytes(const StqPeerPlanDims& d) {
    const uint64_t fp = stq_peer_footprint(d, kStqPeerMinChunkRows);
    return fp > 0 ? fp + kStqPeerSlackBytes + kStqPeerTierSlackBytes : 0;
}

class StqPeerPrefill {
public:
    struct Dims {
        int main_device = 0;
        int peer_device = 1;
        int n_embd = 0;
        int n_ff = 0;
        int max_tokens = 0;               // prompt chunk cap (e.g. 8192..32768)
        int64_t max_rows = 0;             // max total rows peer may compute in one layer
        size_t max_blob_bytes = 0;        // largest expert blob across layers
        uint64_t peer_reserve_bytes = 0;  // keep at least this free on peer after open()
        bool pair1_only = false;          // true when every STQ layer is PAIR1 (fused FP16 block-MMA only)
    };

    struct Expert {
        const uint8_t* blob = nullptr;    // peer device ptr if on_peer, else pinned host ptr
        bool on_peer = false;
        kernels::NativeExpertLayout L{};
        uint64_t ebytes = 0;
        const int32_t* tok = nullptr;     // [n] token indices in [0, n_tokens)
        int n = 0;                        // row count (> 0)
        int64_t out_off = 0;              // row offset into dst_main (relative to dst_main)
    };

    StqPeerPrefill();
    ~StqPeerPrefill();
    StqPeerPrefill(const StqPeerPrefill&) = delete;
    StqPeerPrefill& operator=(const StqPeerPrefill&) = delete;

    /// Peer VRAM ExpertTier must hold back beside peer-reserve-mib so open() can fit at least its smallest chunk
    /// candidate plus runtime slack after peer slot/scratch allocation overhead (0 on invalid dimensions).
    static uint64_t min_reserve_bytes(const Dims& d);

    /// Picks the largest chunk_rows in {2048, 1024, 512, 256} (clamped to max_rows) whose exact buffer footprint plus
    /// 64 MiB fits in the peer's free VRAM beside d.peer_reserve_bytes.
    bool open(const Dims& d, std::string& err);
    void close();
    bool is_open() const;

    /// Launches one layer asynchronously on an internal persistent worker thread.
    /// `x_main` is [n_tokens][n_embd] fp32 on main_device, ready on `main_stream`.
    /// When `x_f16_main` is non-null and every expert uses the large FP16 GEMM path (> 24 rows),
    /// transfers pre-converted FP16 activations (half the P2P copy volume) and gathers directly in FP16.
    bool run(const float* x_main, int n_tokens, float gate_softcap, float up_softcap,
             const std::vector<Expert>& experts, float* dst_main, void* main_stream, std::string& err,
             const uint16_t* x_f16_main = nullptr);

    /// Waits on host only until the worker thread finishes queuing peer work & D2Main copies, then orders
    /// `main_stream` (on main_device) behind `layer_done_ev_` via `cudaStreamWaitEvent`.
    bool join(void* main_stream, std::string& err);

private:
    struct Impl;
    Impl* m_ = nullptr;
};

}  // namespace basalt::models::ernie55
