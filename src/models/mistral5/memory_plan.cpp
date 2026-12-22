// src/models/mistral5/memory_plan.cpp - the dry run of a Mistral 5 start (memory_plan.hpp): plan()'s dense tensors from the
// pack's table, the draft head, the sizes the start keeps free beside the expert tier (size_start, tier_reserve: the same
// functions the start calls) and the tier's placement (model::plan_tier) from the tier's own reserve.
#include "models/mistral5/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace {

// What a start holds on the main card beside its weights, the tier's slots and the shared scratch, measured as the card's
// free memory once the start is ready, against the plan's sums: the CUDA runtime's own memory, the prompt path's cuBLAS handle,
// the kernel modules the first windows load, the page tables of the registered RAM. The same on a 16 GB and a 32 GB card, at
// every context and for both KV formats.
constexpr uint64_t kRuntimeBytes = 338ull << 20;
// Of those, what the engine's context takes before the tier opens, which the plan's own context does not show: the free
// memory the tier is sized from is this much below the plan's reading minus the weights (the start's refusal at the least
// placement moves with it).
constexpr uint64_t kContextBytes = 4ull << 20;
// In gpu-mode peer, measured the same way: the main card holds this much less beside its tier (the prompt path takes less of
// it), and each second card this much more beside its slots (the exchange's buffers and kernel modules).
constexpr uint64_t kPeerMainLess = 27ull << 20, kPeerCardBytes = 99ull << 20;

// The device bytes of plan()'s tensors, in plan()'s order: each one allocation. `missing` names the first tensor the pack lacks.
struct Dense {
    const Pack& pk;
    uint64_t bytes = 0;
    std::string missing;
    void add(const std::string& name) {
        const TensorRef* t = pk.find(name);
        if (!t) {
            if (missing.empty()) missing = name;
            return;
        }
        bytes += core::cuda_malloc_bytes(t->bytes);
    }
    void ports(const std::string& b, const char* port) {
        for (const char* k : {"_read", "_write", "_retain"}) add(b + port + k);
    }
    void sdsa(const std::string& b) {
        for (const char* n : {"attn_qkv", "attn_out", "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"}) add(b + n);
    }
    void moe(const std::string& b) {
        for (const char* n : {"moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router", "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down"})
            add(b + n);
    }
};

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer) {
        p.reason = "mistral5: the dry run covers one card and gpu-mode peer";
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
        p.reason = "mistral5: " + read.err;
        return;
    }
    if (ask.kv != "fp8" && ask.kv != "int8") {
        p.reason = "mistral5: unsupported --kv '" + ask.kv + "' (use fp8 or int8)";
        return;
    }
    const Geometry& g = read.pack.geo;
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them (plan())
    const bool mtp = g.mtp_layers > 0 && req.spec >= 2;
    const int drafts = mtp ? std::min({req.spec - 1, g.mtp_depth, kMaxDrafts}) : 0;
    std::vector<ExpertLayer> experts = read.pack.experts;
    if (!mtp) experts.resize((size_t) g.n_moe);
    const KvFmt kv = ask.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    const int layers = (int) experts.size();
    p.experts_total = (int64_t) layers * g.n_expert;
    for (const ExpertLayer& e : experts) p.experts_total_bytes += (uint64_t) g.n_expert * e.blob_bytes;
    p.host.available = ask.host_available;

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    c.reserve = (uint64_t) reserve.mib << 20;

    // plan(): the dense tensors to the card, one allocation each; the token embedding in mapped host memory
    Dense d{read.pack, 0, {}};
    d.add("output");
    d.add("output_norm");
    d.add("readout");
    for (const Block& b : g.blocks) {
        const std::string n = "blk." + std::to_string(b.layer) + ".";
        if (b.kind == Kind::Mlp) {
            d.add(n + "ffn_norm");
            d.ports(n, "ffn");
            d.add(n + "ffn_up");
            d.add(n + "ffn_down");
            continue;
        }
        d.add(n + "attn_norm");
        d.ports(n, "attn");
        if (b.kind == Kind::Gdp) {
            for (const char* k : {"gdp_in", "gdp_out", "gdp_ab", "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"}) d.add(n + k);
        } else {
            d.sdsa(n);
        }
        if (b.moe >= 0) {
            d.add(n + "ffn_norm");
            d.ports(n, "ffn");
            d.add(n + "moe_read");
            d.moe(n);
        }
    }
    if (mtp) {
        for (const char* k : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj"}) d.add(std::string("mtp.") + k);
        d.sdsa("mtp.");
        d.moe("mtp.");
        std::vector<int32_t> ids;
        std::string path, note;
        if (const std::string e = read_draft_ids(g.n_vocab, ids, path, note); !e.empty()) {
            p.why = "mistral5: " + e;
        } else {
            d.bytes += draft_head_bytes(g, ids.size());
        }
    }
    if (const TensorRef* t = read.pack.find("token_embd")) p.host.pinned += t->bytes;
    if (!d.missing.empty()) {
        p.reason = "mistral5: " + d.missing + " is missing";
        return;
    }
    if (req.vision) {
        if (!g.vision) {
            p.why = "mistral5: --vision: the pack has no image encoder";
        } else {
            p.host.pinned += ImageEncoder::staged_bytes(g);
        }
    }
    c.weights = d.bytes;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        if (p.why.empty())
            p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        p.cards.push_back(c);
        return;
    }

    const Sizing sz = size_start(g, kv, mtp, drafts, want, req);
    const uint64_t slot = expert_slot(experts);
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    if (!p.why.empty()) {
    } else if (c.weights > c.free) {
        p.why = "mistral5: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (sz.need + c.reserve > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(sz.need >> 20) + " MiB, " + std::to_string(free_b >> 20) +
                " MiB available; lower --max-context or use --kv int8";
    }
    // what the start backs on the card beside the tier: the shared scratch and the slots' state, which come out of `need`
    // (the tier keeps it free), and the pool's first pages
    c.kv_full = sz.single_context;
    c.kv_pool = sz.pool_pages;
    c.kv_per_token = cell_bytes(g, kv, mtp);
    const core::ExpertTier::Reserve r = tier_reserve(g, sz, want, slot);

    model::TierAsk t;
    for (const ExpertLayer& e : experts) t.blob.push_back(e.blob_bytes);
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.copies = r.copies;
    t.homes = r.homes;
    t.per_off = r.per_off;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    t.caches = r.caches;
    if (p.why.empty() && req.kv_floor) {
        const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
        if (!gran) {
            p.why = "--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management";
        } else {
            const auto shape = kv_floor_shape(g, kv, mtp, sz, want, gran, reserve.mib, experts);
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b, sz.pool, sz.graphs, 0}}, laid);
            if (p.why.empty()) {
                model::lay_kv_floor(c, laid.front(), &t);
                t.caches = t.kv_floor_one_conv;
            }
        }
    }
    t.vram_floor = c.reserve;
    t.cap = req.expert_cache > 0 ? req.expert_cache / layers : -1;
    platform::HostMemory hm;
    if (platform::host_available_memory(hm)) {
        t.host_available = hm.shared_room(true);
        t.cgroup_available = hm.cgroup_available;
        t.cgroup_limit = hm.cgroup_limit;
    } else {
        t.host_available = ask.host_available;
    }
    const uint64_t phys = platform::total_physical_memory();
    t.host_total = hm.capacity(phys).shared_room(true);
    t.host_buffers = p.host.pinned;
    t.ram_reserve = platform::ram_reserve();
    model::TierPeers peers;   // gpu-mode peer: the second cards' blocks, each card holding the peer kernels' buffers first
    peers.cards = &req.gpus;
    peers.rooms = ask.cards;
    core::PeerExperts::set_capacity((sz.batch_rows ? sz.batch_rows : sz.verify_rows) * g.n_used);   // a second card takes a whole window's pairs in one launch
    peers.keep = core::PeerExperts::device_overhead_bytes(g.n_latent, g.n_ff_exp) + kContextBytes;
    peers.reserve = (uint64_t) req.peer_reserve_mib << 20;
    for (size_t i = 0; i < req.peer_reserves_mib.size(); ++i) peers.reserves.push_back((uint64_t) std::max(req.peer_reserves_mib[i], 0) << 20);
    c.runtime = kContextBytes;
    model::plan_tier_card(c, t, layers, "mistral5: not enough device memory for the expert tier", p,
                          p.why.empty() && req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
    // the start's own bytes beside the tier, counted after it (the tier's reserve keeps them free)
    model::CardMemory& m = p.cards.front();
    m.workspace = scratch_bytes(g, sz.batch_rows, sz.verify_rows, want, mtp);
    const bool peer = req.gpus.mode == program::GpuMode::Peer && p.cards.size() > 1;
    if (p.why.empty()) {
        m.runtime = kRuntimeBytes - (peer ? kPeerMainLess : 0);
        for (size_t i = 1; i < p.cards.size(); ++i) p.cards[i].runtime += kPeerCardBytes;
    }
}

}  // namespace basalt::models::mistral5
