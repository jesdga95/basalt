// src/core/tier_reports.cpp - a session's reports over its expert tiers and ExpertTier::report.
#include "basalt/core/tier_reports.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/log.hpp"
#include "basalt/program/expert_spill.hpp"

namespace basalt::core {

model::ModelSession::ExpertCounts tier_counts(Tiers tiers) {
    model::ModelSession::ExpertCounts n;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        n.hits += t->hits();
        n.lookups += t->lookups();
        n.offloaded += t->offloaded();
        n.peer += t->peer_lookups();
        n.files += t->file_lookups();
    }
    return n;
}

std::vector<model::ModelSession::CardExperts> tier_cards(Tiers tiers) {
    std::vector<model::ModelSession::CardExperts> out;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        for (const ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
    }
    return out;
}

bool tier_map(Tiers tiers, int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    bool any = false;
    std::vector<uint8_t> pair_home;
    std::vector<uint32_t> lookups;
    for (ExpertTier* t : tiers) {
        if (!t) continue;
        std::vector<uint8_t> c_home;
        std::vector<uint32_t> c_look;
        t->expert_pairs(c_home, c_look);
        pair_home.insert(pair_home.end(), c_home.begin(), c_home.end());
        lookups.insert(lookups.end(), c_look.begin(), c_look.end());
        any = true;
    }
    total = (int64_t) pair_home.size();
    expert_map_build(pair_home, lookups, homes, routed);   // one map over the tiers' pairs in layer order
    return any;
}

std::string tier_info_words(Tiers tiers, const std::string& kv) {
    int64_t slots = 0, primary = 0, ram_mib = 0;
    program::ExpertSpill spill{};
    bool any = false;
    for (const ExpertTier* t : tiers) {
        if (!t) continue;
        slots += (int64_t) t->gpu_slots();
        primary += (int64_t) t->slots();
        ram_mib += t->ram_bytes() >> 20;
        spill.experts += t->spill().experts;
        spill.total += t->spill().total;
        spill.bytes += t->spill().bytes;
        any = true;
    }
    if (!any) return {};
    return "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
           " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill);
}

void ExpertTier::report(const char* tag) const {
    const int64_t n = hits_ + cpu_ + fetched_ + peer_hits_;
    if (n == 0) return;
    basalt::log::info(s_.area.c_str(), "TIER %s: %lld lookups: %.1f%% VRAM, %.1f%% second card, %.1f%% bus copy, %.1f%% CPU (file %.1f%%); promoted %lld, dropped %lld, bus %.0f%%/%.0f%%, home claims %lld, peer moves %lld, peer up %lld", tag,
                 (long long) n, 100.0 * (double) hits_ / (double) n, 100.0 * (double) peer_hits_ / (double) n, 100.0 * (double) fetched_ / (double) n,
                 100.0 * (double) cpu_ / (double) n, 100.0 * (double) file_hits_ / (double) n, (long long) promoted_, (long long) dropped_,
                 100.0 * (double) bus_share_[0].load(std::memory_order_relaxed),
                 100.0 * (double) bus_share_[1].load(std::memory_order_relaxed), (long long) promoted_home_, (long long) promoted_peer_,
                 (long long) upgraded_peer_);
    if (const kernels::cpu::ExpertPool* pl = pool(); pl && pl->multi_bytes > 0) {
        const double ms = pl->ms_multi_gu + pl->ms_multi_down;
        basalt::log::info(s_.area.c_str(), "TIER %s: the CPU pool's batches: %.0f MB in %.1f ms, %.1f GB/s", tag,
                          (double) pl->multi_bytes / 1e6, ms, (double) pl->multi_bytes / 1e6 / (ms > 0 ? ms : 1e-9));
    }
    if (ready_ && ready_->uses() > 0)
        basalt::log::info(s_.area.c_str(), "TIER %s: ready experts: %.1f%% of %lld CPU experts from bit planes, %.1f%% written", tag,
                          100.0 * (double) ready_->hits() / (double) ready_->uses(), (long long) ready_->uses(),
                          100.0 * (double) ready_->fills() / (double) ready_->uses());
    // The join may already have waited for CPU rows. This counts only time spent polling each peer stream.
    for (const auto& peer : peers_) {
        if (peer && peer->ms_wait > 0)
            basalt::log::info(s_.area.c_str(), "TIER %s: host wait for peer GPU %d stream: %.1f ms", tag, peer->device(), peer->ms_wait);
    }
    if (reads_.is_open())
        basalt::log::info(s_.area.c_str(), "TIER %s: %lld experts read into %s (%s)", tag, (long long) read_,
                          direct_vram_ssd_ ? "the staging ring" : visit_reads_ ? "the RAM tier by the windows" : "the RAM tier",
                          reads_.unbuffered() ? "unbuffered" : "through the file cache");
    if (reads_.dual()) {   // each queue measured by its own clock (the sum of its piece times): the two rates compare
        const auto mib_s = [](uint64_t bytes, uint64_t us) {
            return us ? (double) bytes * 1e6 / (double) us / 1048576.0 : 0.0;
        };
        const uint64_t a = reads_.disk_bytes(0), b = reads_.disk_bytes(1);
        basalt::log::info(s_.area.c_str(), "TIER %s: the file experts streamed off two disks: pack %.1f GiB at %.0f MiB/s, mirror %.1f GiB at %.0f MiB/s",
                          tag, (double) a / 1073741824.0, mib_s(a, reads_.disk_us(0)), (double) b / 1073741824.0,
                          mib_s(b, reads_.disk_us(1)));
    }
    unsigned long long c[8] = {};
    if (route_counts_ != nullptr && basalt::core::device_copy(c, route_counts_, sizeof c, cudaMemcpyDeviceToHost) == cudaSuccess)
        for (const std::string& line : route_report(c, route_tail_skip_, route_prior_))
            basalt::log::info(s_.area.c_str(), "TIER %s: %s", tag, line.c_str());
    else
        cudaGetLastError();
}

}  // namespace basalt::core
