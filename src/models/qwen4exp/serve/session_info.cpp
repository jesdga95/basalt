// Per-session memory, expert placement and runtime statistics.
#include "session.hpp"
#include "basalt/models/qwen4exp/serve/kv_line.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace basalt::models::qwen4exp::serve {
using basalt::model::Result;
using basalt::model::Status;

std::vector<basalt::model::ModelSession::CardKv> Engine::slot_kv_by_card(int b) {
    // each side's share on its own card: CUDA0's and a layer split's later stages'; deduplicate COW-shared physical
    // granules already counted on lower-numbered slots so summing across slots reports true physical VRAM per card.
    std::vector<basalt::model::ModelSession::CardKv> out;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const int dev = k == 0 ? home_dev() : stages[k - 1]->dev;
        if (basalt::core::session_kv_shared_bytes(u) == 0) {
            out.push_back({dev, basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0)});
            continue;
        }
        std::unordered_set<unsigned long long> seen;
        if (!bslot_ss.empty() && k < bslot_ss.size()) {
            for (int p = 0; p < b && (size_t) p < bslot_ss[k].size(); ++p)
                (void) basalt::core::session_kv_unique_mapped_bytes(*bslot_ss[k][(size_t) p], seen);
        }
        out.push_back({dev, basalt::core::session_kv_unique_mapped_bytes(u, seen) + basalt::core::session_kv_bytes_for(u, 0)});
    }
    return out;
}

std::string Engine::kv_line(int b) {
    if (o.kv_ram_pool_mib > 0)
        return "slot " + std::to_string(b) + " holds " + std::to_string(basalt::core::session_kv_host_cells(slot_state(b))) +
               " cells; KV pool in RAM: " + std::to_string(kv_ram_mapped() >> 20) + " of " + std::to_string(o.kv_ram_pool_mib) + " MiB";
    if (kv_floor <= 0) return "KV: whole";
    // the cells the slot backs on every side: the least over the sides
    int64_t cells = -1;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state(k, b));
        cells = cells < 0 ? c : std::min(cells, c);
    }
    std::vector<KvLineStage> later;
    for (const auto& st : stages) later.push_back({st->dev, st->cache.slots(), st->cache.full_slots()});
    return kv_line_text(cells, b, xcache.slots(), xcache.full_slots(), later);
}

basalt::core::DecodeHostTiming::AdaptStats Session::decode_adapt_stats() const {
    return {e_.adapt_in_bytes.load(std::memory_order_relaxed), e_.adapt_out_bytes.load(std::memory_order_relaxed),
            e_.adapt_worker_ns.load(std::memory_order_relaxed)};
}

// ---- the engine's facts

Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string err;
    if (!e_.sleep_cache(low, expert_slots, err)) return {Status::Error, err};
    return {};
}

Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    std::string err;
    if (!e_.vram_reserve(mib, expert_slots, err)) return {Status::Error, err};
    return {};
}

Session::ExpertCounts Session::expert_counts() const {
    const basalt::program::serve::LookupCounts c = e_.lookup_counts_now();
    ExpertCounts o;
    o.hits = c.hits;
    o.lookups = c.lookups;
    o.offloaded = c.offloaded;
    o.files = c.files;
    o.peer = c.peer;
    return o;
}

std::vector<Session::CardExperts> Session::experts_by_card() const { return e_.cards_experts(); }

bool Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return e_.expert_map(total, homes, routed);
}

std::string Session::info_words() const { return e_.info_words(); }

}  // namespace basalt::models::qwen4exp::serve
