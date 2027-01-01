// src/models/hy4flash/memory_plan.cpp - the dry run of a Hy4-flash start (memory_plan.hpp): plan()'s dense tensors from the
// pack's table, the context check against what they leave, the caches a session backs at start and the expert tier's
// placement (model::plan_tier) from the tier's own spec and reserve.
#include "models/hy4flash/model.hpp"

#include "basalt/adapter/adapter.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/hy4flash/context_policy.hpp"
#include "models/hy4flash/dfly.hpp"
#include "models/hy4flash/session_bufs.hpp"

#include <algorithm>

namespace basalt::models::hy4flash {

void Hy4Model::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer) {
        p.reason = "hy4flash: the dry run covers one card and gpu-mode peer";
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
        p.reason = "hy4flash: " + read.err;
        return;
    }
    Hy4Model m;
    m.pack_ = read.pack;
    std::string err;
    const Geometry& g = m.pack_.geo;
    m.flags_ = req;
    m.flags_.kv = ask.kv;
    m.path_ = req.paths.front();
    m.gpus_ = req.gpus;
    m.tier_lo_ = {g.n_dense, g.n_dense};
    m.tier_n_ = {g.n_layers - g.n_dense, g.n_layers - g.n_dense};
    const auto row = kv_row_format(ask.kv);
    m.kv_row_ = row;
    const core::Json* dmeta = m.pack_.file.meta().get("dfly2");
    const bool has_dfly = dmeta && dmeta->is_object();
    const bool drafter_off = req.draft && has_dfly && req.drafter_gpu >= 0 && req.drafter_gpu != ask.cards[0].device;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length > 0 ? g.context_length : ctxp::kLegacyContext;
    const int n_moe = g.n_layers - g.n_dense;
    p.experts_total = (int64_t) n_moe * g.n_expert;
    for (int l = g.n_dense; l < g.n_layers; ++l) p.experts_total_bytes += m.pack_.experts[(size_t) l].total_bytes(g.n_expert);
    p.host.available = ask.host_available;
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) m.vram_reserve().mib << 20;
    // plan(): every dense tensor to the card, one allocation each with the bytes its products read past the end; the token
    // embedding in host memory, the Engram table in the file (or RAM)
    for (const auto& [name, t] : m.pack_.tensors) {
        if (name == "token_embd.weight") {
            p.host.pinned += t.bytes;
            continue;
        }
        if (name == "per_layer_token_embd.weight") continue;
        const uint64_t bytes = tensor_dev_bytes(name, t);
        const int type = name == "output.weight" ? 8 : bytes != t.bytes ? 30 : t.type;
        const uint64_t past = !t.shape.empty() && prefill::mmq::supported(type) ? prefill::mmq::read_past_bytes(type, (int64_t) t.shape[0]) : 0;
        c.weights += core::cuda_malloc_bytes(bytes + past);
    }
    uint64_t drafter_weights = 0, drafter_workspace = 0, drafter_pinned = 0;
    if (req.draft && has_dfly) {
        uint64_t dfly = 0;
        std::string derr;
        if (drafter_off) {
            DflyRunnerSizes sizes;
            if (!dfly_weight_bytes(m.pack_, dfly, derr) ||
                !dfly_runner_sizes(m.pack_, g.idx_top_k + g.idx_pool, row, sizes, derr)) {
                p.why = "hy4flash: " + derr;
                return;
            }
            const uint64_t sessions = (uint64_t) std::max(req.sessions, 1);
            drafter_weights = dfly + core::cuda_malloc_bytes(dfly_head_q8_bytes(m.pack_));
            drafter_workspace = sizes.device * sessions;
            drafter_pinned = sizes.pinned * sessions;
            c.workspace += sizes.head * sessions;   // the target cache gather scratch each slot holds on the head card
        } else if (dfly_weight_bytes(m.pack_, dfly, derr)) {
            c.weights += dfly;
        }
    }
    if (!req.adapters.empty()) {
        adapter::Cost ad_cost;
        if (!adapter::cost(m.places(), req.adapters, ad_cost, err)) {
            p.why = "--adapter: " + err;
            return;
        }
        m.pack_.geo.adapter_rank = std::max(1, ad_cost.rank);
        c.weights += ad_cost.dense;
    }
    std::vector<model::CardRoom> tier_rooms = ask.cards;
    uint64_t peer_vision = 0;
    int peer_vision_at = -1;
    uint64_t peer_drafter_weights = 0, peer_drafter_workspace = 0;
    int peer_drafter_at = -1;
    if (req.vision && p.why.empty()) {
        const bool off = req.vision_device >= 0 && req.vision_device != ask.cards[0].device;
        if (!off) {
            p.host.pinned += m.pack_.vision.bytes;
        } else {
            size_t weights = 0, need = 0;
            if (!ImageEncoder::resident_sizing(m.pack_.vision, g.n_embd, weights, need, err)) {
                p.why = "hy4flash: vision: " + err;
            } else {
                int at = -1;
                for (size_t i = 1; i < ask.cards.size(); ++i)
                    if (ask.cards[i].device == req.vision_device) at = (int) i;
                if (at >= 0) {   // a peer card: the encoder's bytes come out of the room its expert slots are dealt from
                    const uint64_t room = tier_rooms[(size_t) at].free;
                    if (need > room) {
                        p.why = "--vision-gpu " + std::to_string(req.vision_device) + " needs " + std::to_string(need >> 20) +
                                " MiB, " + std::to_string(room >> 20) + " MiB are free on GPU " + std::to_string(req.vision_device);
                    } else {
                        tier_rooms[(size_t) at].free = room - need;
                        peer_vision = need;
                        peer_vision_at = at;
                    }
                } else {
                    model::plan_offload(p, ask, "vision", req.vision_device, weights, need > weights ? need - weights : 0);
                }
            }
        }
    }
    if (drafter_off && p.why.empty()) {
        const uint64_t need = drafter_weights + drafter_workspace;
        int at = -1;
        for (size_t i = 1; i < ask.cards.size(); ++i)
            if (ask.cards[i].device == req.drafter_gpu) at = (int) i;
        if (at >= 0) {   // a peer card: the drafter's bytes come out of the room its expert slots are dealt from
            const uint64_t room = tier_rooms[(size_t) at].free;
            if (need > room) {
                p.why = "--drafter-gpu " + std::to_string(req.drafter_gpu) + " needs " + std::to_string(need >> 20) +
                        " MiB, " + std::to_string(room >> 20) + " MiB are free on GPU " + std::to_string(req.drafter_gpu);
            } else {
                tier_rooms[(size_t) at].free = room - need;
                peer_drafter_weights = drafter_weights;
                peer_drafter_workspace = drafter_workspace;
                peer_drafter_at = at;
            }
        } else {
            model::plan_offload(p, ask, "drafter", req.drafter_gpu, drafter_weights, drafter_workspace);
        }
        if (p.why.empty()) p.host.pinned += drafter_pinned;
    }
    if (m.pack_.engram.present) {
        p.host.ple_mode = req.ple_io.empty() ? "direct" : req.ple_io;
        if (req.ple_io == "ram") p.host.ple = m.pack_.engram.rows * (uint64_t) m.pack_.engram.row_bytes;
    }
    const uint64_t free_w = c.free > c.weights ? c.free - c.weights : 0;
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    m.kv_host_vmm_ = kv_host_vmm;
    int sparse = 0;
    for (int l = 0; l < g.n_layers; ++l) sparse += !g.swa[(size_t) l];
    const ctxp::Plan cp = ctxp::plan_context(want, g.context_length, free_w, sparse, row, kv_host_vmm);
    if (p.why.empty()) {
        if (c.weights > c.free) {
            p.why = "hy4flash: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                    std::to_string(c.free >> 20) + " MiB are free";
        } else if (!cp.error.empty()) {
            p.why = "hy4flash: " + cp.error;
        }
    }
    m.ctx_ = want;
    // the caches are elastic: a session backs its first positions at start, the rest from the tier's copies as it grows
    const int64_t base = std::min<int64_t>(want, core::kElasticKvBase);
    c.kv = ctxp::context_bytes(base, sparse, row, kv_host_vmm);
    c.kv_full = ctxp::context_bytes(want, sparse, row, kv_host_vmm);
    c.kv_per_token = (ctxp::context_bytes(want + 1024, sparse, row, kv_host_vmm) - c.kv_full) / 1024;
    if (kv_host_vmm) p.host.pinned += ctxp::host_cache_bytes(want, sparse, row);
    const core::ExpertTierSpec spec = m.tier_spec(0);
    const core::ExpertTier::Reserve r = session_bufs_detail::expert_tier_reserve();
    model::TierAsk t;
    // the KV floor (--kv-pool full|N), held before the tier out of the pool's budget (what the weights and the first session
    // leave above the reserve and kPoolKeep) and what the tier's least placement leaves
    if (p.why.empty()) {
        const uint64_t free_now = c.free > c.weights ? c.free - c.weights : 0, keep = c.reserve + kPoolKeep;
        std::vector<model::KvFloorLaid> laid;
        const uint64_t slots = (uint64_t) (std::max(req.sessions, 1) - 1) * m.slot_buffer_bytes(0);   // out of the budget, as the start takes them
        p.why = model::plan_kv_floor(req.kv_floor, {{m.kv_floor_shape(0), free_now > c.kv ? free_now - c.kv : 0, free_now > keep ? free_now - keep : 0, slots, c.kv}},
                                     laid);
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
    const uint64_t phys = platform::total_physical_memory();
    platform::HostMemory hm;
    if (platform::host_available_memory(hm)) {
        model::reclaim_host(hm, ask.host_reclaimed, phys);
        t.host_available = hm.shared_room(true);
        t.host_physical = hm.physical().shared_room(true);
        t.cgroup_available = hm.cgroup_available;
        t.cgroup_limit = hm.cgroup_limit;
    } else {
        t.host_available = ask.host_available;
    }
    t.host_total = hm.capacity(phys).shared_room(true);
    t.host_buffers = p.host.ple + p.host.pinned;
    t.ram_reserve = platform::ram_reserve();
    model::TierPeers peers;   // gpu-mode peer: the second cards' blocks, each card holding the peer kernels' buffers first
    peers.cards = &req.gpus;
    peers.rooms = tier_rooms;
    peers.keep = core::PeerExperts::device_overhead_bytes(spec.n_embd, spec.n_ff);
    peers.reserve = (uint64_t) spec.peer_reserve_mib << 20;
    for (size_t i = 0; i < spec.peer_reserves_mib.size(); ++i) peers.reserves.push_back((uint64_t) spec.peer_reserve_for(i) << 20);
    model::plan_tier_card(c, t, n_moe, "hy4flash: not enough device memory for the expert tier", p, req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
    if (peer_vision_at >= 0 && peer_vision_at < (int) p.cards.size()) {   // its expert room already excludes these bytes
        p.cards[(size_t) peer_vision_at].free = ask.cards[(size_t) peer_vision_at].free;
        p.cards[(size_t) peer_vision_at].vision += peer_vision;
    }
    if (peer_drafter_at >= 0 && peer_drafter_at < (int) p.cards.size()) {   // its expert room already excludes these bytes
        p.cards[(size_t) peer_drafter_at].free = ask.cards[(size_t) peer_drafter_at].free;
        p.cards[(size_t) peer_drafter_at].weights += peer_drafter_weights;
        p.cards[(size_t) peer_drafter_at].workspace += peer_drafter_workspace;
    }
}

bool Hy4Model::prepare_drafter_offload(const model::LoadRequest& req, const Geometry& g, int drafter_dev, uint64_t head_bytes,
                                       DflyRunnerSizes& sizes, std::string& err) {
    const core::Json* dmeta = pack_.file.meta().get("dfly2");
    if (!dmeta || !dmeta->is_object()) return true;
    uint64_t weights = 0;
    if (!dfly_weight_bytes(pack_, weights, err) || !dfly_runner_sizes(pack_, g.idx_top_k + g.idx_pool, kv_row_, sizes, err)) {
        err = "hy4flash: " + err;
        return false;
    }
    weights += basalt::core::cuda_malloc_bytes(head_bytes);
    const uint64_t n_sessions = (uint64_t) std::max(req.sessions, 1);
    const uint64_t need = weights + sizes.device * n_sessions;
    size_t free_b = 0, total_b = 0;
    {
        const core::OnDevice on(drafter_dev);
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "--drafter-gpu " + std::to_string(drafter_dev) + ": its free memory cannot be read";
            return false;
        }
    }
    if (need > free_b) {
        err = "--drafter-gpu " + std::to_string(drafter_dev) + " needs " + std::to_string(need >> 20) +
              " MiB for the drafter, GPU " + std::to_string(drafter_dev) + " has " + std::to_string(free_b >> 20) +
              " MiB free; use another card or free memory on it";
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
