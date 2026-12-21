// src/models/mistral5/memory_plan.cpp - the dry run of a Mistral 5 start (memory_plan.hpp): plan()'s dense tensors from the
// pack's table, the draft head, the sizes the start keeps free beside the expert tier (size_start, tier_reserve: the same
// functions the start calls), the tier's placement (model::plan_tier) from the tier's own reserve, and gpu-mode split's
// cut and per-card parts from the pure split_spec_of (models/mistral5/split_plan.hpp).
#include "models/mistral5/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_plan.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace {

constexpr uint64_t kMiB = 1ull << 20;

uint64_t tensor_bytes(const Pack& pack, const char* name) {
    const TensorRef* t = pack.find(name);
    return t ? t->bytes : 0;
}

// The image encoder's weights as ImageEncoder::stage pins them: the globals and every layer's slices, the patch
// embedding widened from BF16 to FP32.
uint64_t vision_host_bytes(const Pack& pack) {
    uint64_t n = 0, patch = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.rfind("v.", 0) == 0) {
            n += t.bytes;
            if (name == "v.patch_embd") patch = t.bytes;
        }
    return n + patch;
}


// The ask's cards and mode: checked before a pack is read and again by the in-memory plan's own entry.
bool check_ask(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const program::GpuMode mode = req.gpus.mode;
    if (mode != program::GpuMode::One && mode != program::GpuMode::Peer && mode != program::GpuMode::Split) {
        p.reason = "mistral5: the dry run covers one card, gpu-mode peer and gpu-mode split";
        return false;
    }
    if (ask.cards.empty()) {
        p.reason = "mistral5: no card";
        return false;
    }
    if (mode == program::GpuMode::Split && ask.cards.size() < 2) {
        p.reason = "mistral5: gpu-mode split takes two or more cards";
        return false;
    }
    if (mode == program::GpuMode::Peer && ask.cards.size() < 2) {
        p.reason = "mistral5: gpu-mode peer takes two or more cards";
        return false;
    }
    if (req.gpus.diag_same) {
        if (mode != program::GpuMode::Split) {
            p.reason = "mistral5: --diag-gpu-same needs --gpu-mode split with two cards and --diag-gpu-cut L, the layer the "
                       "second part starts at";
            return false;
        }
        if (ask.cards.size() != 2 || req.gpus.diag_cut <= 0) {
            p.reason = "mistral5: --diag-gpu-same needs two cards and --diag-gpu-cut L, the layer the second part starts at";
            return false;
        }
    }
    return true;
}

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

void Mistral5Model::plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    if (!check_ask(ask, p)) return;
    const model::LoadRequest& req = ask.req;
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
    plan_memory_from_pack(ask, read.pack, p);
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) { Mistral5Model::plan_memory(ask, p); }

// The dry run's body over an already opened pack: the same plan for a pack in memory, without a file read.
void plan_memory_from_pack(const model::MemoryAsk& ask, const Pack& pack_in, model::MemoryPlan& p) {
    if (!check_ask(ask, p)) return;
    const model::LoadRequest& req = ask.req;
    const program::GpuMode mode = req.gpus.mode;
    const bool split = mode == program::GpuMode::Split;
    Pack pack = pack_in;
    if (pack.geo.mtp_layers == 0 || req.spec < 2) pack.experts.resize((size_t) pack.geo.n_moe);
    const Geometry& g = pack.geo;
    if (!ask.kv.empty() && ask.kv != "fp8" && ask.kv != "int8") {
        p.reason = "mistral5: unsupported --kv '" + ask.kv + "' (use fp8 or int8)";
        return;
    }
    const KvFmt kv = ask.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    p.kv = ask.kv.empty() ? "fp8" : ask.kv;
    p.context = want;
    p.longest = g.context_length > 0 ? g.context_length : kDefaultContext;
    const bool with_mtp = g.mtp_layers > 0 && req.spec >= 2;
    const int drafts = with_mtp ? std::min({req.spec - 1, g.mtp_depth, kMaxDrafts}) : 0;
    const int slots = std::max(1, req.sessions);
    const int batch_rows = slots > 1 ? std::max(kRows, model::batch_window_rows(slots, drafts + 1, kBatchCap)) : 0;
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMistral5Reserve.mib, 0);
    const uint64_t reserve_bytes = (uint64_t) reserve.mib * kMiB;
    p.experts_total = (int64_t) pack.experts.size() * g.n_expert;
    p.experts_total_bytes = 0;
    for (const ExpertLayer& el : pack.experts) p.experts_total_bytes += (uint64_t) g.n_expert * el.blob_bytes;
    const bool vision = req.vision && g.vision;
    p.host.available = ask.host_available;
    // the token embedding is pinned host memory: counted here alone, never in any card's weights
    p.host.pinned = tensor_bytes(pack, "token_embd") + (vision ? vision_host_bytes(pack) : 0);

    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    if (req.kv_floor != 0) {
        p.why = "mistral5: --kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor";
        return;
    }
    if (req.vision && !g.vision) {
        p.why = "mistral5: --vision: the pack has no image encoder";
        return;
    }
    if (split && req.expert_cache > 0) {
        p.why = "mistral5: gpu-mode split does not run --expert-cache (each card's tier would cap its copies)";
        return;
    }
    if (req.gpus.diag_same) {
        p.reason = "mistral5: the dry run covers the chosen cards, not --diag-gpu-same";
        return;
    }

    std::vector<model::GpuCards::Card> cards;
    cards.reserve(ask.cards.size());
    for (size_t i = 0; i < ask.cards.size(); ++i) {
        model::GpuCards::Card c;
        if (i < req.gpus.cards.size()) c = req.gpus.cards[i];
        c.device = ask.cards[i].device;
        c.free = ask.cards[i].free;
        c.index = ask.cards[i].visible;
        if (c.label.empty()) c.label = "GPU " + std::to_string(c.index);
        cards.push_back(c);
    }
    model::GpuCards plan_gpus = req.gpus;
    plan_gpus.cards = cards;
    plan_gpus.mode = mode;
    if (plan_gpus.given.size() != cards.size()) plan_gpus.given.clear();

    if (split) {
        model::LoadRequest flags = req;
        flags.gpus = plan_gpus;
        std::vector<uint64_t> free_per_card;
        free_per_card.reserve(ask.cards.size());
        for (const model::CardRoom& r : ask.cards) free_per_card.push_back(r.free);
        const SplitPlan plan = split_spec_of(pack, g, flags, kv, want, slots, batch_rows, with_mtp, free_per_card, cards,
                                             req.gpus.diag_same, reserve.mib);
        if (!plan.cut.error.empty()) {
            p.why = plan.cut.error;
            return;
        }
        model::SplitKv sk;
        const int state_slots = (req.diag_tier_frozen && slots > 1) ? slots : 1;
        const int verify_rows = kRows;
        const int L = (int) g.blocks.size();
        const auto align16 = [](uint64_t v) { return (v + 15) / 16 * 16; };
        for (int l = 0; l < L; ++l) {
            const Block& b = g.blocks[(size_t) l];
            const uint64_t at = block_kv_state_bytes(g, kv, b, want, state_slots, verify_rows);
            sk.layer.push_back(at);
            sk.layer_full.push_back(at);
            sk.layer_token.push_back(b.kind == Kind::Sdsa ? align16(kv_row_bytes(kv)) + align16(kIdxRowBytes) : 0);
        }
        const uint64_t mtp_cell = with_mtp ? cell_bytes_for_card(g, kv, true, 0, 0) : 0;
        for (int c = 0; c < (int) cards.size(); ++c) {
            const bool card0 = c == 0;
            uint64_t fixed_kv = (uint64_t) state_slots * session_fixed_bytes(g, with_mtp, card0, verify_rows);
            if (card0 && with_mtp) fixed_kv += mtp_cell * (uint64_t) want;
            sk.fixed.push_back(fixed_kv);
            sk.fixed_full.push_back(fixed_kv);
        }
        model::plan_split(plan_gpus, ask.cards, plan.spec, sk, p);
        if (!p.why.empty()) return;
        const MainCardBytes mb = main_card_bytes(pack, g, kv, want, with_mtp, vision);
        const uint64_t prompt_reserve = PromptPath::reserve_bytes(g, want);
        const int window_rows = batch_rows > kRows ? batch_rows : kRows;
        uint64_t card_expert_bytes = 0;
        int64_t held_experts = 0;
        for (int c = 0; c < (int) p.cards.size() && c < (int) cards.size(); ++c) {
            model::CardMemory& m = p.cards[(size_t) c];
            const bool card0 = c == 0;
            const int begin = c < (int) plan.block_begin.size() ? plan.block_begin[(size_t) c] : 0;
            const int end = c < (int) plan.block_end.size() ? plan.block_end[(size_t) c] : 0;
            const int caches = batch_rows > 0
                                   ? (c < (int) plan.sdsa_n.size() ? plan.sdsa_n[(size_t) c] : 0) +
                                         ((card0 && with_mtp) ? 1 : 0)
                                   : 0;
            const bool same = plan.diag_same;
            const uint64_t work_c = ((!same || c == 0) ? card_window_bytes(g, c, window_rows, want) : 0) +
                                    (batch_rows > 0 ? (same && c > 0 ? batch_card_table_bytes(g, caches)
                                                                     : batch_card_bytes(g, batch_rows, want, caches))
                                                    : 0);
            const uint64_t workspace = prompt_reserve + work_c +
                                       (card0 ? batch_main_bytes(g, batch_rows, want, with_mtp) : 0);
            const uint64_t runtime = kSplitModuleRoom;
            const uint64_t vision_c = card0 ? mb.vision : 0;
            uint64_t expert_bytes = card0 && !plan.fixed_experts.empty() ? plan.fixed_experts[0] : 0;
            uint64_t one_each = 0;
            int n_layers = 0;
            const auto count_layer = [&](uint64_t layer_idx) {
                if (layer_idx < pack.experts.size()) {
                    const uint64_t blob = pack.experts[(size_t) layer_idx].blob_bytes;
                    one_each += (blob + 255) / 256 * 256;
                    ++n_layers;
                }
            };
            for (int b = begin; b < end; ++b) {
                if (b < (int) plan.layer_experts.size()) expert_bytes += plan.layer_experts[(size_t) b];
                const int moe = g.blocks[(size_t) b].moe;
                if (moe >= 0) count_layer((uint64_t) moe);
            }
            if (card0 && with_mtp) count_layer((uint64_t) g.n_moe);
            if (card0 && with_mtp) m.kv_per_token += mtp_cell;
            const uint64_t moved = workspace + runtime + vision_c + expert_bytes;
            m.weights = m.weights > moved ? m.weights - moved : 0;
            m.workspace = workspace;
            m.runtime = runtime;
            m.vision = vision_c;
            m.expert_bytes = expert_bytes;
            card_expert_bytes += expert_bytes;
            int64_t experts = 0;
            if (one_each > 0 && n_layers > 0) {
                const double per_layer = (double) expert_bytes / (double) one_each;
                experts = (int64_t) (per_layer * (double) n_layers + 0.5);
                const int64_t full = (int64_t) n_layers * g.n_expert;
                experts = std::clamp<int64_t>(experts, 0, full);
            }
            m.experts = experts;
            m.experts_full = experts;
            held_experts += experts;
            m.reserve = kSplitMargin + (card0 ? reserve_bytes : 0);
        }
        p.host.experts = std::max<int64_t>(0, p.experts_total - held_experts);
        p.host.expert_bytes = p.experts_total_bytes > card_expert_bytes ? p.experts_total_bytes - card_expert_bytes : 0;
        return;
    }

    // One card or peer: the dense weights on the main card, the context's cells and slots, then the expert tier.
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.visible = ask.cards[0].visible;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = reserve_bytes;

    // plan(): the dense tensors to the card, one allocation each; the token embedding in mapped host memory
    Dense d{pack, 0, {}};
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
    if (with_mtp) {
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
    if (!d.missing.empty()) {
        p.reason = "mistral5: " + d.missing + " is missing";
        return;
    }
    c.weights = d.bytes;

    const Sizing sz = size_start(g, kv, with_mtp, drafts, want, req);
    const std::vector<ExpertLayer> experts = pack.experts;
    const uint64_t slot = expert_slot(experts);
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    if (!p.why.empty()) {
    } else if (req.kv_floor != 0) {
        p.why = "mistral5: --kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor";
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "mistral5: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (sz.need + c.reserve > free_b) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(sz.need >> 20) + " MiB, " + std::to_string(free_b >> 20) +
                " MiB available; lower --max-context or use --kv int8";
    }
    // what the start backs on the card beside the tier: the shared scratch and the slots' state, which come out of `need`
    // (the tier keeps it free), and the pool's first pages
    c.kv_full = sz.pool;
    c.kv_per_token = cell_bytes(g, kv, with_mtp);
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
    t.vram_floor = c.reserve;
    const int layers = (int) experts.size();
    t.cap = req.expert_cache > 0 ? req.expert_cache / std::max(layers, 1) : -1;
    platform::HostMemory hm;
    t.host_available = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
    t.host_total = std::min(platform::total_physical_memory(), hm.cgroup_limit);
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
                          req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
    // the start's own bytes beside the tier, counted after it (the tier's reserve keeps them free)
    model::CardMemory& m = p.cards.front();
    m.workspace = scratch_bytes(g, sz.batch_rows, sz.verify_rows, want, with_mtp);
    const bool peer = req.gpus.mode == program::GpuMode::Peer && p.cards.size() > 1;
    if (p.why.empty()) {
        m.runtime = kRuntimeBytes - (peer ? kPeerMainLess : 0);
        for (size_t i = 1; i < p.cards.size(); ++i) p.cards[i].runtime += kPeerCardBytes;
    }
}

}  // namespace basalt::models::mistral5
