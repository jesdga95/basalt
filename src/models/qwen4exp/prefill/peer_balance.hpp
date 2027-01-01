#pragma once

#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::prefill::detail {

/// NVFP4 grouped GEMM pads every expert's row segment to a whole 64-row tile (`fp4::kTileTokens`).
inline constexpr int64_t kPeerFp4TileRows = 64;

inline constexpr int64_t peer_pad_fp4_rows(int64_t rows) noexcept {
    return rows > 0 ? ((rows + kPeerFp4TileRows - 1) / kPeerFp4TileRows) * kPeerFp4TileRows : 0;
}

/// Throughput rates for balancing one MoE layer's peer-resident experts between the main card and the peer card
/// (`PeerShare`).  Compute terms are affine per expert (`a`: fixed launch/weight-load seconds per expert) plus per
/// routed row (`b`: marginal seconds per row; per 64-row padded tile row when `main_is_fp4`).
struct PeerRates {
    double link0 = 0.0;       ///< main card pinned host-to-device bandwidth (bytes/s)
    double link1 = 0.0;       ///< peer card pinned host<->device bandwidth (bytes/s)
    double main_mmq_a = 0.0;  ///< main card MMQ fixed seconds per expert (used when !fp4_l)
    double main_mmq_b = 0.0;  ///< main card MMQ marginal seconds per row
    double main_fp4_a = 0.0;  ///< main card NVFP4 grouped GEMM fixed seconds per expert (used when fp4_l)
    double main_fp4_b = 0.0;  ///< main card NVFP4 grouped GEMM marginal seconds per padded row
    double peer_mmq_a = 0.0;  ///< peer card PeerShare MMQ fixed seconds per expert
    double peer_mmq_b = 0.0;  ///< peer card PeerShare MMQ marginal seconds per row
    double peer_fixed = 0.0;  ///< peer card fixed per-layer dispatch/sync overhead (seconds)

    bool valid() const noexcept {
        return std::isfinite(link0) && link0 > 0.0 && std::isfinite(link1) && link1 > 0.0 &&
               std::isfinite(main_mmq_a) && main_mmq_a >= 0.0 && std::isfinite(main_mmq_b) && main_mmq_b >= 0.0 &&
               std::isfinite(main_fp4_a) && main_fp4_a >= 0.0 && std::isfinite(main_fp4_b) && main_fp4_b >= 0.0 &&
               std::isfinite(peer_mmq_a) && peer_mmq_a >= 0.0 && std::isfinite(peer_mmq_b) && peer_mmq_b >= 0.0 &&
               std::isfinite(peer_fixed) && peer_fixed >= 0.0;
    }
};

/// Hardware-derived throughput rates built on top of `basalt::prefill::share_rates`.
/// `link0`/`link1` are effective host<->device rates in bytes/s; `sm_hz0`/`sm_hz1` are SM count * clock Hz;
/// `mem_bw0`/`mem_bw1` are device VRAM bandwidths in bytes/s (0 falls back to 1 TB/s).
inline PeerRates analytical_peer_rates(double link0, double sm_hz0, double mem_bw0,
                                       double link1, double sm_hz1, double mem_bw1,
                                       bool fp4_pack, bool peer_no_fp4,
                                       int64_t n_embd, int64_t n_ff, uint64_t blob_bytes,
                                       bool mx8_peer = false) noexcept {
    PeerRates r;
    const double l0 = (std::isfinite(link0) && link0 > 0.0) ? link0 : 25.0e9;
    const double l1 = (std::isfinite(link1) && link1 > 0.0) ? link1 : 25.0e9;
    const double s0 = (std::isfinite(sm_hz0) && sm_hz0 > 0.0) ? sm_hz0 : 2.5e11;
    const double s1 = (std::isfinite(sm_hz1) && sm_hz1 > 0.0) ? sm_hz1 : 2.5e11;
    const double bw0 = (std::isfinite(mem_bw0) && mem_bw0 > 0.0) ? mem_bw0 : 1.0e12;
    const double bw1 = (std::isfinite(mem_bw1) && mem_bw1 > 0.0) ? mem_bw1 : 1.0e12;
    const ShareRates sr = share_rates(l0, s0, l1, s1, n_embd, n_ff);
    r.link0 = sr.link0;
    r.link1 = sr.link1;
    const double read0 = (double) blob_bytes / bw0;
    const double read1 = (double) blob_bytes / bw1;
    if (mx8_peer) {
        // Main card runs MXFP8 block-scaled FP8 tensor cores (~2x MMQ, half NVFP4's 4x issue rate); peer card runs
        // zero-copy MXFP8 BF16 m16n8k16 tiles (128 BF16 MACs/SM-cycle == kMmqMacsPerSmCycle -> 1.0x MMQ time).
        r.main_mmq_b = sr.rows0 > 0.0 ? 0.50 / sr.rows0 : 0.0;
        r.main_fp4_b = r.main_mmq_b;
        r.peer_mmq_b = sr.rows1 > 0.0 ? 1.0 / sr.rows1 : 0.0;
        r.main_mmq_a = read0 + 1.0e-6;
        r.main_fp4_a = r.main_mmq_a;
        r.peer_mmq_a = read1 + 2.0e-6;
        r.peer_fixed = 100.0e-6;
        return r;
    }
    // Main card runs MMQ at kMmqMacsPerSmCycle and NVFP4 tensor cores at ~4x MMQ throughput.
    // A peer card without FP4 instructions pays software per-16 scale unpacking in NVFP4 MMQ.
    const double peer_mmq_scale = (fp4_pack && peer_no_fp4) ? 3.0 : 1.0;
    r.main_mmq_b = sr.rows0 > 0.0 ? 1.0 / sr.rows0 : 0.0;
    r.main_fp4_b = sr.rows0 > 0.0 ? 0.25 / sr.rows0 : 0.0;
    r.peer_mmq_b = sr.rows1 > 0.0 ? peer_mmq_scale / sr.rows1 : 0.0;
    // Fixed per-expert overhead: both main and peer MMQ run the same grouped MMQ + SwiGLU + quantize pipeline, while
    // main NVFP4 runs fused tensor-core grouped GEMM directly from the blobs.
    r.main_mmq_a = read0 * 2.0 + 3.0e-6;
    r.main_fp4_a = read0 + 1.0e-6;
    r.peer_mmq_a = read1 * 2.0 + 3.0e-6;
    r.peer_fixed = 100.0e-6;
    return r;
}

/// One routed expert currently resident on the peer card (and not on the main card).
struct PeerCand {
    int32_t expert = 0;
    int32_t rows = 0;
    uint64_t blob_bytes = 0;
};

/// Result of `balance_peer_layer`: the prefix `cands[0..take)` (sorted fewest-rows-first) runs on the peer card, while
/// `cands[take..)` spills to the main card.  `reduce` is true when `PeerShare::Reduce` strictly beats raw row return
/// at that fixed prefix.  `none_s` and `all_s` are the raw-return evaluated costs at `k == 0` and `k == P` (`all_s` is
/// `0.0` if `cap_rows` cut the sweep short before `k == P`).
struct PeerDecision {
    int take = 0;
    double best_s = 0.0;
    double none_s = 0.0;
    double all_s = 0.0;
    bool reduce = false;
};

/// Chooses the deterministic prefix of `cands` (sorted ascending by `(rows, expert)`) for the peer card that minimizes
/// `max(t_main, t_peer)`.  Keeping fewest-row experts on the peer maximizes avoided PCIe weight transfers per unit of
/// peer compute and return traffic, while spilling heavy-row experts to the main card.
/// When `main_is_fp4` is true, `main_comp_rows` must already be padded per-expert via `peer_pad_fp4_rows`, and
/// spilled peer candidates are padded the same way for main compute while return PCIe uses actual row counts.
/// When `out_cap_rows > 0`, the winning raw prefix `take` is kept unchanged and `PeerShare::Reduce` (eligible when
/// that prefix has `peer_rows > out_cap_rows`) is enabled only when it strictly lowers the modeled layer time at that
/// exact assignment.
inline PeerDecision balance_peer_layer(const PeerRates& r, bool main_is_fp4, bool peer_exclusive, int64_t cap_rows,
                                       int64_t n_main_exp, int64_t main_comp_rows, uint64_t ram_bytes,
                                       int64_t out_row_bytes, uint64_t act_bytes,
                                       std::vector<PeerCand>& cands,
                                       double cpu_share = 0.0, int64_t out_cap_rows = 0,
                                       bool p2p_1hop = false) noexcept {
    PeerDecision out;
    if (!r.valid() || cands.empty() || cap_rows <= 0) return out;
    std::sort(cands.begin(), cands.end(), [](const PeerCand& a, const PeerCand& b) {
        return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert;
    });
    const int P = (int) cands.size();
    auto comp_rows = [main_is_fp4](int32_t rows) noexcept -> int64_t {
        return main_is_fp4 ? peer_pad_fp4_rows(rows) : (int64_t) rows;
    };
    int64_t total_peer_comp_rows = 0;
    uint64_t total_peer_bytes = 0;
    for (const PeerCand& c : cands) {
        total_peer_comp_rows += comp_rows(c.rows);
        total_peer_bytes += c.blob_bytes;
    }

    const double a_main = main_is_fp4 ? r.main_fp4_a : r.main_mmq_a;
    const double b_main = main_is_fp4 ? r.main_fp4_b : r.main_mmq_b;
    const double t_peer_act = p2p_1hop ? (double) act_bytes / std::min(r.link0, r.link1)
                                       : (double) act_bytes * (1.0 / r.link0 + 1.0 / r.link1);
    const double keep_ram = (std::isfinite(cpu_share) && cpu_share > 0.0 && cpu_share < 1.0) ? (1.0 - cpu_share) : 1.0;

    const double ret_bytes_red = out_cap_rows > 0 ? (double) out_cap_rows * (double) out_row_bytes : 0.0;
    const double t_ret_red = out_cap_rows > 0 ? ret_bytes_red / std::min(r.link0, r.link1) : 0.0;

    int raw_take = 0;
    double raw_best_s = 0.0;
    double red_at_raw_s = 0.0;

    int64_t peer_rows = 0;
    int64_t peer_comp_rows = 0;
    uint64_t peer_bytes = 0;
    for (int k = 0; k <= P; ++k) {
        if (k > 0) {
            const PeerCand& cur = cands[(size_t) (k - 1)];
            peer_rows += cur.rows;
            peer_comp_rows += comp_rows(cur.rows);
            peer_bytes += cur.blob_bytes;
            if (peer_rows > cap_rows) break;
        }
        const int spilled_exp = P - k;
        const int64_t spilled_comp_rows = total_peer_comp_rows - peer_comp_rows;
        const uint64_t spilled_bytes = total_peer_bytes - peer_bytes;
        const double eff_stream = (double) ram_bytes * keep_ram + (double) spilled_bytes;
        const double t_main_comp =
            (double) (n_main_exp + spilled_exp) * a_main + (double) (main_comp_rows + spilled_comp_rows) * b_main;
        const double t_peer_comp =
            k > 0 ? (r.peer_fixed + (double) k * r.peer_mmq_a + (double) peer_rows * r.peer_mmq_b) : 0.0;

        // Raw row return: groups stream back concurrently with later peer launches.
        const double ret_bytes_raw = (double) peer_rows * (double) out_row_bytes;
        double t_main_raw = std::max((eff_stream + ret_bytes_raw) / r.link0, t_main_comp);
        double t_peer_raw = 0.0;
        if (k > 0) {
            t_peer_raw = t_peer_act + std::max(t_peer_comp, ret_bytes_raw / r.link1);
            // Under --peer-exclusive, spilled peer blobs D2H-stream concurrently with peer activation H2D and compete
            // on the peer's D2H link with return rows rather than waiting behind `t_peer_act`.
            if (peer_exclusive && spilled_bytes > 0)
                t_peer_raw = std::max(t_peer_raw, (ret_bytes_raw + (double) spilled_bytes) / r.link1);
        } else if (peer_exclusive && spilled_bytes > 0) {
            t_main_raw = std::max(t_main_raw, (double) spilled_bytes / r.link1);
        }
        const double t_raw = std::max(t_main_raw, t_peer_raw);
        if (k == 0) {
            out.none_s = t_raw;
            raw_best_s = t_raw;
            red_at_raw_s = t_raw;
            raw_take = 0;
        } else if (t_raw < raw_best_s) {
            raw_best_s = t_raw;
            raw_take = k;
            red_at_raw_s = t_raw;
            if (out_cap_rows > 0 && peer_rows > out_cap_rows) {
                // Peer-side reduction at the winning raw prefix: accumulate weighted rows on peer, then transfer the
                // reduced [T, N] sum back (symmetric with raw's link-time accounting and upstream PeerShare::peer_plan).
                const double t_main_red = std::max((eff_stream + ret_bytes_red) / r.link0, t_main_comp);
                double t_peer_red = t_peer_act + t_peer_comp + t_ret_red;
                if (peer_exclusive && spilled_bytes > 0)
                    t_peer_red = std::max(t_peer_red, (ret_bytes_red + (double) spilled_bytes) / r.link1);
                red_at_raw_s = std::max(t_main_red, t_peer_red);
            }
        }
        if (k == P) out.all_s = t_raw;
    }

    out.take = raw_take;
    out.reduce = red_at_raw_s < raw_best_s;
    out.best_s = out.reduce ? red_at_raw_s : raw_best_s;
    return out;
}

}  // namespace basalt::prefill::detail
