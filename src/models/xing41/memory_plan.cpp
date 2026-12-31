// src/models/xing41/memory_plan.cpp - placement without loading the weights.
#include "models/xing41/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/model/pack_json.hpp"
#include "basalt/core/on_device.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/forward.hpp"

#include <algorithm>

namespace basalt::models::xing41 {

void XingModel::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const auto& req = ask.req;
    const bool split = req.gpus.mode == program::GpuMode::Split;
    if (ask.cards.empty() || req.paths.empty() ||
        (split ? ask.cards.size() != 2 || req.gpus.cards.size() != 2 :
                 req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer)) {
        p.reason = "xing41: memory planning needs a pack and one card, peers or a two-card split";
        return;
    }
    struct Read {
        Pack pack;
        std::string error;
        bool ok = false;
    };
    const auto& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = open_pack(req.paths.front(), r.pack, r.error);
    });
    if (!read.ok) {
        p.reason = "xing41: " + read.error;
        return;
    }
    XingModel m;
    m.planning_ = true;
    m.pack_ = read.pack;
    const auto& g = m.geo();
    m.req_ = req;
    m.card_dev_[0] = ask.cards.front().device;
    m.kv_fp8_ = ask.kv != "fp16";
    m.num_slots_ = std::clamp(req.sessions, 1, kExpertRows);
    p.kv = ask.kv;
    p.longest = g.context_length;
    p.context = ask.context > 0 ? ask.context : p.longest;
    if (p.context <= 0 || (p.longest > 0 && p.context > p.longest)) {
        p.why = "xing41: context outside the pack's range";
        return;
    }
    m.context_ = (uint64_t) p.context;
    m.req_.max_context = p.context;
    p.host.available = ask.host_available;
    m.mtp_active_ = m.pack_.mtp.present && req.spec >= 2 && req.draft &&
                    (split || ask.cards.front().free >= m.mtp_start_bytes(m.context_));
    if (split) {
        if (req.expert_cache > 0) {
            p.why = "xing41: gpu-mode split does not support --expert-cache";
            return;
        }
        for (size_t i = 0; i < 2; ++i) m.req_.gpus.cards[i].free = ask.cards[i].free;
        if (!m.split_open(m.req_.gpus, p.why)) return;
    }
    model::CardMemory cards[2];
    uint64_t free[2]{};
    const int head = m.head_card();
    for (const auto& [name, tensor] : m.pack_.tensors) {
        if (name == "token_embd.weight") continue;  // fetched from the file by row
        const int layer = model::pack_json::tensor_layer(name);
        cards[layer < 0 ? head : m.card_of(layer)].weights += core::cuda_malloc_bytes(tensor.bytes);
    }
    if (m.mtp_enabled()) {
        for (const auto& item : m.pack_.mtp.tensors) cards[head].weights += core::cuda_malloc_bytes(item.second.bytes);
    }
    for (int i = 0; i < m.cards(); ++i) {
        auto& c = cards[i];
        const auto& room = ask.cards[(size_t) i];
        c.device = room.device;
        c.role = i ? "split" : "main";
        c.free = room.free;
        c.total = room.total;
        c.weights += core::cuda_malloc_bytes(sizeof(RopeTable::step));
        free[i] = c.free > c.weights ? c.free - c.weights : 0;
        m.footprint_[i] = xing41_forward_footprint_bytes(g, m.pack_);
    }
    if (!m.plan_kv_residency(m.context_, p.why, free)) return;
    m.req_.vram_reserve_mib = m.reserve_mib();
    const int draft = m.draft_slots(head, free[head]);
    const auto layout = CacheLayout::from_geo(g, m.kv_fp8_);
    std::vector<model::KvFloorAt> floors;
    for (int i = 0; i < m.cards(); ++i) {
        const core::OnDevice here(m.card_device(i));
        const auto r = m.tier_reserve(i, i == head ? draft : 0);
        floors.push_back({m.tier_floor(i, m.tier_spec(i), r), free[i], m.kv_pool(i).pool.budget()});
        auto& c = cards[i];
        c.reserve = (uint64_t) m.req_.vram_reserve_mib << 20;
        c.kv_full = m.cache_bytes_[i];
        c.kv_per_token = layout.range_bytes(g, m.layer_begin(i), m.layer_end(i), 1, &m.layer_host_vmm_);
        if (draft && i == head && !m.mtp_host_vmm_) c.kv_per_token += layout.mtp_bytes(1);
    }
    std::vector<model::KvFloorLaid> laid;
    p.why = model::plan_kv_floor(req.kv_floor, floors, laid);
    for (const auto& layer : m.pack_.experts) p.experts_total_bytes += layer.total_bytes(g.n_expert);
    const uint64_t rows = (uint64_t) kExpertRows * g.n_embd * sizeof(float);
    p.host.pinned = rows * (m.cards() * (g.n_used + 1) + (draft ? g.n_used : 0));
    for (int i = 0; i < m.cards(); ++i) {
        auto& c = cards[i];
        const auto spec = m.tier_spec(i);
        const auto r = m.tier_reserve(i, i == head ? draft : 0);
        model::TierAsk t;
        model::lay_kv_floor(c, laid[(size_t) i], &t);
        for (const auto& layer : spec.layers) t.blob.push_back(layer.blob_bytes);
        p.experts_total += (int64_t) spec.n_layers * g.n_expert;
        t.n_expert = g.n_expert;
        t.top_k = g.n_used;
        t.copies = r.copies;
        t.homes = r.homes;
        t.beside_homes = r.beside_homes;
        t.modules = r.modules;
        t.caches = r.caches;
        t.vram_floor = c.reserve;
        t.resident_budget = spec.resident_budget;
        t.cap = req.expert_cache > 0 ? req.expert_cache / std::max(1, spec.n_layers) : -1;
        t.host_available = ask.host_available;
        t.host_total = platform::total_physical_memory();
        t.host_buffers = p.host.pinned + p.host.expert_bytes;
        t.ram_reserve = platform::ram_reserve();
        model::TierPeers peers;
        peers.cards = &req.gpus;
        peers.rooms = ask.cards;
        peers.keep = core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff_exp) + spec.peer_prefill_reserve_bytes;
        peers.reserve = (uint64_t) spec.peer_reserve_mib << 20;
        for (size_t i = 0; i < spec.peer_reserves_mib.size(); ++i)
            peers.reserves.push_back((uint64_t) spec.peer_reserve_for(i) << 20);
        model::plan_tier_card(c, t, spec.n_layers, "xing41: insufficient memory for the expert tier", p,
                              req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
    }
    // The target tier reserved room for these copies. Its placement counts neither them nor the session buffers.
    auto& main = p.cards[(size_t) head];
    main.workspace = (uint64_t) m.num_slots_ * (core::cuda_malloc_bytes((uint64_t) g.n_vocab * sizeof(float)) +
        core::cuda_malloc_bytes(kExpertRows * sizeof(int32_t)) +
        (draft ? core::cuda_malloc_bytes((uint64_t) kExpertRows * g.n_embd * sizeof(float)) : 0));
    if (draft) {
        const auto& e = m.pack_.mtp.experts;
        main.experts += draft;
        main.experts_full += draft;
        main.expert_bytes += (uint64_t) draft * e.blob_bytes;
        p.experts_total += g.n_expert;
        p.experts_total_bytes += e.total_bytes(g.n_expert);
        p.host.experts += g.n_expert - draft;
        if (draft < g.n_expert) p.host.expert_bytes += e.total_bytes(g.n_expert);
    }
}

}  // namespace basalt::models::xing41
