// src/core/expert_tier_share.cpp - post-pinning prompt PeerShare sizing on second cards.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>

namespace basalt::core {

// Cap VRAM-sized homes only when a peer streams decode experts faster than the main card.
int ExpertTier::limit_decode_homes(int homes, int peer_slots) const {
    // One rate cannot price layers assigned to different peers. Keep explicit placement unchanged.
    if (s_.n_embd <= 0 || s_.n_ff <= 0 || s_.gpus.cards.size() != 2 || s_.diag_tier_frozen ||
        s_.diag_tier_vram >= 0 || s_.expert_cache > 0 || homes <= n_expert_ - peer_slots) return homes;
    int main_dev = 0;
    if (cudaGetDevice(&main_dev) != cudaSuccess) return homes;
    const double main_rate = core::calibrate_decode_expert_rate(main_dev, s_.n_embd, s_.n_ff);
    const double peer_rate = core::calibrate_decode_expert_rate(s_.gpus.cards[1].device, s_.n_embd, s_.n_ff);
    basalt::log::info(s_.area.c_str(), "decode calibration: main %.0f GB/s, fastest peer %.0f GB/s (main homes %d)",
                      main_rate / 1e9, peer_rate / 1e9, homes);
    const int target = policy::decode_homes(n_expert_, s_.top_k, homes, peer_slots, main_rate, peer_rate);
    if (target >= homes) return homes;
    basalt::log::info(s_.area.c_str(), "decode calibration: peer streams faster (%.0f vs %.0f GB/s); main homes %d -> %d",
                      peer_rate / 1e9, main_rate / 1e9, homes, target);
    return target;
}

// Re-sizes second card `card`'s prompt share strictly within post-pinning / post-slot / post-scratch free VRAM,
// preserving the card's configured peer reserve and headroom for the on-demand FP32 reduction buffer so decode slots
// and fetch scratch are never reduced.
void ExpertTier::tune_share(size_t card) {
    if (card >= shares_.size() || !shares_[card] || !s_.share_max_tokens || !s_.share_stride) return;
    const prefill::PeerShare::Dims base_d = shares_[card]->dims();
    const uint64_t base_peer = prefill::PeerShare::peer_bytes(base_d);
    const uint64_t base_host = prefill::PeerShare::host_bytes(base_d);
    const uint64_t free_b = peers_[card]->room();
    const uint64_t peer_res = (uint64_t) std::max(s_.peer_reserve_for(card), 0) << 20;
    const uint64_t prefill_keep = card < peer_init_room_.size() ? peer_prefill_keep(peer_init_room_[card]) : 0;
    // Leave 32 MiB reduction headroom plus 48 MiB for lazy CUDA module and decode-graph allocations on the second card.
    const uint64_t acc_keep = (uint64_t) s_.share_max_tokens * (uint64_t) s_.n_embd * 4 + (80ull << 20);
    const uint64_t vram_budget = core::policy::peer_share_tune_budget(free_b, base_peer, peer_res, acc_keep, prefill_keep);
    platform::HostMemory hm;
    const uint64_t host_avail = platform::host_available_memory(hm) ? hm.pinnable : 0;
    const uint64_t host_reserve = platform::ram_reserve() + (1ull << 30);

    const int max_lexp = std::min(prefill::mmq::kGatherGroupMax, std::max(base_d.launch_experts, n_expert_));
    auto make_cand = [&](int lexp, int sexp, int64_t lrows, int sbufs, int bufs) {
        prefill::PeerShare::Dims d = base_d;
        d.launch_experts = std::min(lexp, max_lexp);
        d.stage_experts = std::min(sexp, d.launch_experts);
        d.launch_rows = lrows;
        d.stage_bufs = std::clamp(sbufs, 1, prefill::PeerShare::kMaxStageBufs);
        d.bufs = std::clamp(bufs, 2, prefill::PeerShare::kMaxBufs);
        d.group_bytes = (size_t) s_.share_stride * (size_t) d.stage_experts;
        d.fused_act = true;
        d.reduce_primary = true;
        d.peer_reserve_bytes = (size_t) (peer_res + prefill_keep);
        return d;
    };
    auto fits = [&](const prefill::PeerShare::Dims& d) {
        if (prefill::PeerShare::peer_bytes(d) > vram_budget) return false;
        const uint64_t hb = prefill::PeerShare::host_bytes(d);
        const uint64_t extra_h = hb > base_host ? hb - base_host : 0;
        return extra_h == 0 || (host_avail > host_reserve && host_avail - host_reserve >= extra_h);
    };

    prefill::PeerShare::Dims best = base_d;
    bool upgraded = false;
    struct Cand { int lexp; int sexp; int64_t lrows; int sbufs; int bufs; };
    const Cand ladder[] = {
        {16, 8, 4096, 4, 3},
        {16, 6, 4096, 4, 3},
        {16, 6, 4096, 3, 3},
        {16, 4, 4096, 3, 3},
        {16, 3, 4096, 2, 3},
        {16, 4, 3072, 2, 3},
        {16, 3, 3072, 2, 3},
        {16, 6, 2048, 2, 3},
        {16, 4, 2048, 2, 3},
        {16, 3, 2048, 2, 3},
    };
    for (const Cand& c : ladder) {
        const prefill::PeerShare::Dims d = make_cand(c.lexp, c.sexp, c.lrows, c.sbufs, c.bufs);
        if (fits(d)) {
            best = d;
            upgraded = true;
            break;
        }
    }
    const int dev = peers_[card]->device();
    if (!upgraded) {
        basalt::log::info(s_.area.c_str(),
                          "peer GPU %d prompt share: keeping default (post-pin free %.0f MiB, budget %.0f MiB)",
                          dev, (double) free_b / 1048576.0, (double) vram_budget / 1048576.0);
        return;
    }

    shares_[card].reset();
    auto share = std::make_unique<prefill::PeerShare>();
    std::string ignore;
    if (share->open(device_, dev, best, ignore)) {
        shares_[card] = std::move(share);
        basalt::log::info(s_.area.c_str(),
                          "peer GPU %d prompt share: %d launch x %lld rows, %d RAM x %d stage bufs (cap %d), %d host bufs "
                          "(%.0f MiB of %.0f MiB budget, %.0f MiB free)",
                          dev, best.launch_experts, (long long) best.launch_rows, best.stage_experts, best.stage_bufs,
                          shares_[card]->stage_capacity(), best.bufs,
                          (double) prefill::PeerShare::peer_bytes(best) / 1048576.0,
                          (double) vram_budget / 1048576.0, (double) peers_[card]->room() / 1048576.0);
    } else {
        auto fallback = std::make_unique<prefill::PeerShare>();
        if (fallback->open(device_, dev, base_d, ignore)) shares_[card] = std::move(fallback);
    }
}

// Each layer's prompt-share prices, from the main card and the card that holds the layer (blocks_ is set).
void ExpertTier::fill_share_rates() {
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    core::DeviceRates r0 = core::device_rates(main_dev);
    // The main card needs the same fallback as the peer: an integrated main
    // card reports no driver link, and share_rates would carry link0 = 0.
    if (r0.link_bytes <= 0.0) {
        const double measured = core::calibrate_link_bytes(main_dev);
        if (measured > 0.0) {
            basalt::log::info("basalt", "main %d: no driver link rate; measured host<->device %.1f GB/s",
                              main_dev, measured / 1e9);
            r0.link_bytes = prefill::resolve_link(r0.link_bytes, measured);
        }
    }
    rates_.assign((size_t) n_layers_, {});
    const double rows0_cal = core::calibrate_rows_per_sec(main_dev, s_.n_embd, s_.n_ff);
    for (size_t card = 0; card < blocks_.lo.size() && card < peers_.size(); ++card) {
        const int peer_dev = peers_[card]->device();
        core::DeviceRates r1 = core::device_rates(peer_dev);
        const double rows1_cal = core::calibrate_rows_per_sec(peer_dev, s_.n_embd, s_.n_ff);
        // No driver-reported link (integrated GPUs): device_rates leaves
        // link_bytes 0 and plan_stq_peer_split early-returns (no re-pricing
        // ever). Measure the card's host<->device copy rate instead so the
        // planner can decide.
        if (r1.link_bytes <= 0.0) {
            const double measured = core::calibrate_link_bytes(peer_dev);
            if (measured > 0.0) {
                basalt::log::info("basalt", "peer %d: no driver link rate; measured host<->device %.1f GB/s",
                                  peer_dev, measured / 1e9);
                r1.link_bytes = prefill::resolve_link(r1.link_bytes, measured);
            }
        }
        const double macs = 3.0 * (double) s_.n_embd * (double) s_.n_ff;
        basalt::log::info("basalt", "rate calibration: main rows/s measured %.0f (model %.0f), "
                                    "peer %d rows/s measured %.0f (model %.0f)%s",
                          rows0_cal, r0.sm_hz * prefill::kMmqMacsPerSmCycle / macs, peer_dev,
                          rows1_cal, r1.sm_hz * prefill::kMmqMacsPerSmCycle / macs,
                          (rows0_cal > 0.0 && rows1_cal > 0.0) ? "" : " (fallback: model pricing)");
        for (int l = blocks_.lo[card]; l < blocks_.hi[card]; ++l) {
            rates_[(size_t) l] = prefill::share_rates(r0.link_bytes, r0.sm_hz, r1.link_bytes, r1.sm_hz,
                                                      s_.n_embd, s_.n_ff, rows0_cal, rows1_cal);
        }
    }
}

}  // namespace basalt::core
