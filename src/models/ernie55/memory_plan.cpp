// src/models/ernie55/memory_plan.cpp - the dry run of an ERNIE 5.5 start (memory_plan.hpp): plan()'s dense tensors from the
// pack's table, the context check against what they leave, every session's startup caches and the expert tier's placement
// (model::plan_tier) from the tier's own spec and reserve.
#include "models/ernie55/dspark.hpp"
#include "models/ernie55/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "models/ernie55/session_internal.hpp"

#include <algorithm>

namespace basalt::models::ernie55 {

void ErnieModel::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer) {
        p.reason = "ernie55: the dry run covers one card and gpu-mode peer";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) {
        r.ok = !req.paths.empty() && open_pack(req.paths.front(), r.pack, r.err);
        if (req.paths.empty()) r.err = "no model path";
    });
    if (!read.ok) {
        p.reason = "ernie55: " + read.err;
        return;
    }
    ErnieModel m;
    m.pack_ = read.pack;
    std::string err;
    if (!ctxp::cache_format(ask.kv, m.cache_fmt_)) {
        p.reason = "ernie55: unsupported --kv '" + ask.kv + "' (use fp8 or fp16)";
        return;
    }
    const Geometry& g = m.pack_.geo;
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kErnie55Reserve.mib, 0);
    m.flags_ = req;
    m.flags_.kv = ask.kv;
    m.flags_.vram_reserve_mib = reserve.mib;
    m.path_ = req.paths.front();
    m.gpus_ = req.gpus;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    m.ctx_ = want;
    const int n_sess = std::max(req.sessions, 1);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    const int n_moe = m.tier_n(0);
    p.experts_total = (int64_t) n_moe * g.n_expert;
    for (int l = m.tier_lo(0); l < m.tier_lo(0) + n_moe; ++l) p.experts_total_bytes += m.pack_.experts[(size_t) l].total_bytes(g.n_expert);
    p.host.available = ask.host_available;
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) reserve.mib << 20;
    // plan(): every dense tensor to the card, one allocation each with the bytes its products read past the end; the token
    // embedding mapped from the file
    for (const auto& [name, t] : m.pack_.tensors) {
        if (name == "token_embd.weight") continue;
        const uint64_t bytes = tensor_dev_bytes(name, t);
        const int type = bytes != t.bytes ? (name == "output.weight" ? 8 : 30) : t.type;
        const uint64_t past = !t.shape.empty() && prefill::mmq::supported(type) ? prefill::mmq::read_past_bytes(type, (int64_t) t.shape[0]) : 0;
        c.weights += core::cuda_malloc_bytes(bytes + past);
    }
    const int hca_ratio = g.compress_ratios.empty() ? 128 : std::max(1, g.compress_ratios.front());
    // a session's startup caches (the HCA rows of the whole context, the MLA-DSA caches' base) and the MLA-DSA bytes of a
    // position; the start backs or holds startup_positions of the MLA-DSA caches, every session's together
    const uint64_t one_start = ctxp::startup_kv_bytes(want, g.num_hca_layers(), g.num_dsa_layers(), hca_ratio, g.hca_head_dim, g.mla_kv_lora,
                                                      g.mla_qk_rope, g.idx_dim, m.cache_fmt_, n_sess);
    const uint64_t dsa_pos = ctxp::dsa_bytes_per_position(g.num_dsa_layers(), g.mla_kv_lora, g.mla_qk_rope, g.idx_dim, m.cache_fmt_);
    const int64_t base = ctxp::dsa_base_positions(want, n_sess);
    const uint64_t floor_more = (uint64_t) (ctxp::startup_positions(want, n_sess, req.kv_floor) - (int64_t) n_sess * base) * dsa_pos;
    // the drafter (--spec 2 and up) beside the dense weights, its hot experts cached for what the card has left once
    // the sessions' startup caches and a GiB are counted
    if (m.pack_.dspark.present && req.spec >= 2) {
        const uint64_t taken = c.weights + one_start * (uint64_t) n_sess + floor_more + (1ull << 30);
        const int cache = req.draft_experts >= 0 ? std::clamp(req.draft_experts, 0, 128) : dspark_auto_cache(c.free > taken ? c.free - taken : 0);
        c.weights += ErnieDsparkDrafter::device_weight_bytes(m.pack_, cache);
    }
    const uint64_t free_w = c.free > c.weights ? c.free - c.weights : 0;
    const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, free_w / (uint64_t) n_sess, g.num_hca_layers(), g.num_dsa_layers(),
                                             hca_ratio, g.hca_head_dim, g.mla_kv_lora, g.mla_qk_rope, g.idx_dim, m.cache_fmt_, n_sess);
    if (c.weights > c.free) {
        p.why = "ernie55: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (!cp.error.empty()) {
        p.why = "ernie55: " + cp.error;
    }
    // every session backs its startup caches before the tier opens: the HCA rows of the whole context and the MLA-DSA
    // caches' first positions; the rest grows into the tier's copies
    c.kv = one_start * (uint64_t) n_sess;
    c.kv_full = c.kv + (uint64_t) n_sess * (uint64_t) (want - base) * dsa_pos;
    c.kv_per_token = dsa_pos;
    const core::ExpertTierSpec spec = m.tier_spec(0);
    const core::ExpertTier::Reserve r = ErnieSession::planned_reserve(m);
    model::TierAsk t;
    // the KV floor (--kv-pool full|N), held by the first session before any session backs its base (which then comes out
    // of it), out of what the card has beyond the weights, that session's HCA rows and the tier's least placement
    if (p.why.empty()) {
        const uint64_t bases = (uint64_t) n_sess * (uint64_t) base * dsa_pos, hca = one_start - (uint64_t) base * dsa_pos;
        const uint64_t at_hold = free_w > hca ? free_w - hca : 0;
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{ErnieSession::kv_floor_shape(m, 0), at_hold > bases ? at_hold - bases : 0, UINT64_MAX, 0, bases}}, laid);
        model::lay_kv_floor(c, laid[0], &t);
    }
    for (const core::ExpertTierSpec::Layer& l : spec.layers) t.blob.push_back(l.blob_bytes);
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.copies = r.copies;
    t.homes = r.homes;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    t.caches = r.caches;
    t.vram_floor = c.reserve;
    t.cap = req.expert_cache > 0 ? req.expert_cache / n_moe : -1;
    platform::HostMemory hm;
    if (platform::host_available_memory(hm)) {
        t.host_available = hm.shared_room(true);
        t.host_physical = hm.physical().shared_room(true);
        t.host_pinnable = hm.host_pinnable;
        t.cgroup_available = hm.cgroup_available;
        t.cgroup_limit = hm.cgroup_limit;
    } else {
        t.host_available = ask.host_available;
        t.host_pinnable = ask.host_pinnable;
    }
    const uint64_t phys = platform::total_physical_memory();
    t.host_total = hm.capacity(phys).shared_room(true);
    t.ram_reserve = platform::ram_reserve();
    model::TierPeers peers;   // gpu-mode peer: the second cards' blocks, each card holding the peer kernels' buffers first
    peers.cards = &req.gpus;
    peers.rooms = ask.cards;
    peers.keep = core::PeerExperts::device_overhead_bytes(spec.n_embd, spec.n_ff);
    peers.reserve = (uint64_t) spec.peer_reserve_mib << 20;
    for (size_t i = 0; i < spec.peer_reserves_mib.size(); ++i) peers.reserves.push_back((uint64_t) spec.peer_reserve_for(i) << 20);
    model::plan_tier_card(c, t, n_moe, "ernie55: not enough device memory for the expert tier", p, req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
}

}  // namespace basalt::models::ernie55
