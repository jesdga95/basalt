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
    double link0 = 0.0;             ///< main card pinned host-to-device bandwidth (bytes/s)
    double link1 = 0.0;             ///< peer card pinned host<->device bandwidth (bytes/s)
    double main_mmq_a = 0.0;        ///< main card MMQ fixed seconds per expert (used when !fp4_l)
    double main_mmq_b = 0.0;        ///< main card MMQ marginal seconds per row
    double main_fp4_a = 0.0;        ///< main card NVFP4 grouped GEMM fixed seconds per expert (used when fp4_l)
    double main_fp4_b = 0.0;        ///< main card NVFP4 grouped GEMM marginal seconds per padded row
    double peer_mmq_a = 0.0;        ///< peer card PeerShare MMQ fixed seconds per expert
    double peer_mmq_b = 0.0;        ///< peer card PeerShare MMQ marginal seconds per row
    double peer_fixed = 0.0;        ///< peer card fixed per-layer dispatch/sync overhead (seconds)
    double probe_act_bytes = 0.0;   ///< activation bytes already covered by `peer_fixed` from startup calibration

    bool valid() const noexcept {
        return std::isfinite(link0) && link0 > 0.0 && std::isfinite(link1) && link1 > 0.0 &&
               std::isfinite(main_mmq_a) && main_mmq_a >= 0.0 && std::isfinite(main_mmq_b) && main_mmq_b >= 0.0 &&
               std::isfinite(main_fp4_a) && main_fp4_a >= 0.0 && std::isfinite(main_fp4_b) && main_fp4_b >= 0.0 &&
               std::isfinite(peer_mmq_a) && peer_mmq_a >= 0.0 && std::isfinite(peer_mmq_b) && peer_mmq_b >= 0.0 &&
               std::isfinite(peer_fixed) && peer_fixed >= 0.0 &&
               std::isfinite(probe_act_bytes) && probe_act_bytes >= 0.0;
    }
};

/// Deterministic hardware-derived fallback rates built on top of `basalt::prefill::share_rates` (used under
/// `--reproducible` or if startup calibration cannot run).  `link0`/`link1` are effective host<->device rates in
/// bytes/s; `sm_hz0`/`sm_hz1` are SM count * clock Hz.
inline PeerRates analytical_peer_rates(double link0, double sm_hz0, double link1, double sm_hz1, bool fp4_pack,
                                       int64_t n_embd, int64_t n_ff, uint64_t blob_bytes) noexcept {
    PeerRates r;
    const double l0 = (std::isfinite(link0) && link0 > 0.0) ? link0 : 25.0e9;
    const double l1 = (std::isfinite(link1) && link1 > 0.0) ? link1 : 25.0e9;
    const double s0 = (std::isfinite(sm_hz0) && sm_hz0 > 0.0) ? sm_hz0 : 2.5e11;
    const double s1 = (std::isfinite(sm_hz1) && sm_hz1 > 0.0) ? sm_hz1 : 2.5e11;
    const ShareRates sr = share_rates(l0, s0, l1, s1, n_embd, n_ff);
    r.link0 = sr.link0;
    r.link1 = sr.link1;
    // Both cards use the same MMQ rate model (`share_rates` / `kMmqMacsPerSmCycle`); NVFP4 MMQ pays an extra per-16
    // scale-unpacking factor uniformly on both cards, while main FP4 tensor cores retire at a higher multiple.
    const double mmq_scale = fp4_pack ? 2.0 : 1.0;
    r.main_mmq_b = sr.rows0 > 0.0 ? mmq_scale / sr.rows0 : 0.0;
    r.peer_mmq_b = sr.rows1 > 0.0 ? mmq_scale / sr.rows1 : 0.0;
    r.main_fp4_b = sr.rows0 > 0.0 ? 0.25 / sr.rows0 : 0.0;
    // Fixed per-expert overhead: local VRAM weight read (nominal bandwidth) plus kernel launch / peer gather cost.
    const double read_s = (double) blob_bytes / 1.0e12;
    r.main_mmq_a = read_s + 2.0e-6;
    r.main_fp4_a = read_s + 2.0e-6;
    r.peer_mmq_a = read_s * 2.0 + 4.0e-6;
    r.peer_fixed = 80.0e-6;
    r.probe_act_bytes = 0.0;
    return r;
}

/// One routed expert currently resident on the peer card (and not on the main card).
struct PeerCand {
    int32_t expert = 0;
    int32_t rows = 0;
    uint64_t blob_bytes = 0;
    /// True when spilling this expert (under non-exclusive peer mode) increments `cpu_select()`'s `n_stream`
    /// (i.e. not held in the main expert cache's slot table).
    bool cpu_stream = false;
    /// True when spilling this expert (under non-exclusive peer mode) also makes it eligible for CPU offload
    /// (`cpu_stream && rows <= MAXT` with a host copy).
    bool cpu_eligible = false;
};

/// One non-peer, non-cached RAM expert eligible for CPU offload in `cpu_select()`.
struct CpuRamCand {
    int32_t expert = 0;
    int32_t rows = 0;
    uint64_t stream_bytes = 0;   ///< blob bytes that would cross link0 if NOT offloaded to CPU (0 if copied ahead)
};

/// Optional CPU expert-pool offload context (mirrors `Group::cpu_select()`), so `balance_peer_layer` prices exact
/// post-CPU-offload GPU compute and PCIe traffic at every candidate split `k` (including non-exclusive peer spills).
struct PeerCpuOffload {
    double share = 0.0;                  ///< cpu_share_now in [0, 1]; <= 0 disables CPU offload accounting
    int64_t ram_stream_n = 0;            ///< non-peer routed experts counted in `cpu_select()`'s `n_stream`
    std::vector<CpuRamCand> ram_cands;   ///< non-peer CPU-eligible experts
};

/// Result of `balance_peer_layer`: the prefix `cands[0..take)` (sorted fewest-rows-first) runs on the peer card, while
/// `cands[take..)` spills to the main card.  `all_s` is the evaluated cost when all `P` candidates fit under
/// `cap_rows` (or `0.0` if `cap_rows` cut the sweep short before `k == P`).
struct PeerDecision {
    int take = 0;
    double best_s = 0.0;
    double none_s = 0.0;
    double all_s = 0.0;
};

/// Chooses the deterministic prefix of `cands` (sorted ascending by `(rows, expert)`) for the peer card that minimizes
/// `max(t_main, t_peer)`.  Keeping fewest-row experts on the peer maximizes avoided PCIe weight transfers per unit of
/// peer compute and return traffic, while spilling heavy-row experts to the main card.
/// When `main_is_fp4` is true, `main_comp_rows` must already be padded per-expert via `peer_pad_fp4_rows`, and
/// spilled peer candidates are padded the same way for main compute while return PCIe uses actual row counts.
/// When `cpu` is provided with `cpu->share > 0`, `n_main_exp`, `main_comp_rows`, and `ram_bytes` must include the
/// `cpu->ram_cands` experts; `balance_peer_layer` deducts the exact subset `cpu_select()` will offload at each `k`.
inline PeerDecision balance_peer_layer(const PeerRates& r, bool main_is_fp4, bool peer_exclusive, int64_t cap_rows,
                                       int64_t n_main_exp, int64_t main_comp_rows, uint64_t ram_bytes,
                                       int64_t out_row_bytes, uint64_t act_bytes,
                                       std::vector<PeerCand>& cands,
                                       const PeerCpuOffload* cpu = nullptr) noexcept {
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

    // Precompute sorted CPU-offload candidate arrays and prefix sums so each split k evaluates exact `cpu_select()`
    // deductions in O(log P) time.
    const bool cpu_on = cpu != nullptr && std::isfinite(cpu->share) && cpu->share > 0.0;
    std::vector<CpuRamCand> ram_cpu;
    std::vector<int64_t> ram_pref_comp;
    std::vector<uint64_t> ram_pref_bytes;
    std::vector<int64_t> spilled_stream_after;
    std::vector<int> peer_cpu_idx;
    std::vector<size_t> peer_cpu_start;
    std::vector<int64_t> peer_pref_comp;
    std::vector<uint64_t> peer_pref_bytes;
    int64_t ram_stream_base = 0;
    if (cpu_on) {
        ram_cpu = cpu->ram_cands;
        std::sort(ram_cpu.begin(), ram_cpu.end(), [](const CpuRamCand& a, const CpuRamCand& b) {
            return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert;
        });
        ram_stream_base = std::max<int64_t>(cpu->ram_stream_n, (int64_t) ram_cpu.size());
        ram_pref_comp.resize(ram_cpu.size() + 1, 0);
        ram_pref_bytes.resize(ram_cpu.size() + 1, 0);
        for (size_t i = 0; i < ram_cpu.size(); ++i) {
            ram_pref_comp[i + 1] = ram_pref_comp[i] + comp_rows(ram_cpu[i].rows);
            ram_pref_bytes[i + 1] = ram_pref_bytes[i] + ram_cpu[i].stream_bytes;
        }
        spilled_stream_after.assign((size_t) P + 1, 0);
        peer_cpu_start.assign((size_t) P + 1, 0);
        if (!peer_exclusive) {
            for (int j = P - 1; j >= 0; --j) {
                const bool s = cands[(size_t) j].cpu_stream || cands[(size_t) j].cpu_eligible;
                spilled_stream_after[(size_t) j] = spilled_stream_after[(size_t) j + 1] + (s ? 1 : 0);
            }
            peer_cpu_idx.reserve((size_t) P);
            for (int j = 0; j < P; ++j) {
                peer_cpu_start[(size_t) j] = peer_cpu_idx.size();
                if (cands[(size_t) j].cpu_eligible) peer_cpu_idx.push_back(j);
            }
            peer_cpu_start[(size_t) P] = peer_cpu_idx.size();
            peer_pref_comp.resize(peer_cpu_idx.size() + 1, 0);
            peer_pref_bytes.resize(peer_cpu_idx.size() + 1, 0);
            for (size_t i = 0; i < peer_cpu_idx.size(); ++i) {
                const PeerCand& pc = cands[(size_t) peer_cpu_idx[i]];
                peer_pref_comp[i + 1] = peer_pref_comp[i] + comp_rows(pc.rows);
                peer_pref_bytes[i + 1] = peer_pref_bytes[i] + pc.blob_bytes;
            }
        }
    }

    const double a_main = main_is_fp4 ? r.main_fp4_a : r.main_mmq_a;
    const double b_main = main_is_fp4 ? r.main_fp4_b : r.main_mmq_b;
    const double extra_act = (double) act_bytes > r.probe_act_bytes ? (double) act_bytes - r.probe_act_bytes : 0.0;
    const double t_peer_act = extra_act * (1.0 / r.link0 + 1.0 / r.link1);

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

        int64_t cpu_exp = 0;
        int64_t cpu_comp_rows = 0;
        uint64_t cpu_pcie_bytes = 0;
        if (cpu_on) {
            const int64_t n_stream = ram_stream_base + spilled_stream_after[(size_t) k];
            const size_t avail_ram = ram_cpu.size();
            const size_t p0 = peer_cpu_start[(size_t) k];
            const size_t avail_peer = peer_cpu_idx.size() - p0;
            const size_t cpu_take = std::min(avail_ram + avail_peer,
                                             (size_t) std::max<long long>(0, std::llround(cpu->share * (double) n_stream)));
            if (cpu_take > 0) {
                size_t lo = cpu_take > avail_peer ? cpu_take - avail_peer : 0;
                size_t hi = std::min(cpu_take, avail_ram);
                while (lo < hi) {
                    const size_t mid = lo + (hi - lo) / 2;
                    const size_t b = cpu_take - mid;
                    const CpuRamCand& rc = ram_cpu[mid];
                    const PeerCand& pc = cands[(size_t) peer_cpu_idx[p0 + b - 1]];
                    const bool rc_lt_pc = rc.rows != pc.rows ? rc.rows < pc.rows : rc.expert < pc.expert;
                    if (rc_lt_pc) lo = mid + 1;
                    else hi = mid;
                }
                const size_t a = lo;
                const size_t b = cpu_take - a;
                cpu_exp = (int64_t) cpu_take;
                cpu_comp_rows = ram_pref_comp[a] + (peer_pref_comp.empty() ? 0 : peer_pref_comp[p0 + b] - peer_pref_comp[p0]);
                cpu_pcie_bytes = ram_pref_bytes[a] + (peer_pref_bytes.empty() ? 0 : peer_pref_bytes[p0 + b] - peer_pref_bytes[p0]);
            }
        }

        const int64_t eff_main_exp = std::max<int64_t>(0, n_main_exp + spilled_exp - cpu_exp);
        const int64_t eff_main_comp_rows = std::max<int64_t>(0, main_comp_rows + spilled_comp_rows - cpu_comp_rows);
        const uint64_t main_stream_bytes = ram_bytes + spilled_bytes;
        const uint64_t eff_stream_bytes = main_stream_bytes > cpu_pcie_bytes ? main_stream_bytes - cpu_pcie_bytes : 0;
        const double ret_bytes = (double) peer_rows * (double) out_row_bytes;
        // Main card H2D link carries GPU-streamed RAM misses, spilled peer experts not taken by CPU, and returned rows.
        const double main_pcie_bytes = (double) eff_stream_bytes + ret_bytes;
        double t_main = std::max(main_pcie_bytes / r.link0,
                                 (double) eff_main_exp * a_main + (double) eff_main_comp_rows * b_main);
        double t_peer = 0.0;
        if (k > 0) {
            const double t_peer_comp = r.peer_fixed + (double) k * r.peer_mmq_a + (double) peer_rows * r.peer_mmq_b;
            t_peer = t_peer_act + std::max(t_peer_comp, ret_bytes / r.link1);
            // Under --peer-exclusive, spilled peer blobs D2H-stream concurrently with peer activation H2D and compete
            // on the peer's D2H link with return rows rather than waiting behind `t_peer_act`.
            if (peer_exclusive && spilled_bytes > 0)
                t_peer = std::max(t_peer, (ret_bytes + (double) spilled_bytes) / r.link1);
        } else if (peer_exclusive && spilled_bytes > 0) {
            t_main = std::max(t_main, (double) spilled_bytes / r.link1);
        }
        const double t = std::max(t_main, t_peer);
        if (k == 0) {
            out.none_s = t;
            out.best_s = t;
            out.take = 0;
        } else if (t < out.best_s) {
            out.best_s = t;
            out.take = k;
        }
        if (k == P) out.all_s = t;
    }
    return out;
}

}  // namespace basalt::prefill::detail
