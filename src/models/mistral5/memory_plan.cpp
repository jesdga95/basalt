// src/models/mistral5/memory_plan.cpp - the dry run of a Mistral 5 start (memory_plan.hpp): plan()'s dense tensors from the
// pack's table, the draft head, the sizes the start keeps free beside the expert tier (size_start, tier_reserve: the same
// functions the start calls), the tier's placement (model::plan_tier) from the tier's own reserve, gpu-mode split's
// cut and per-card parts from the pure split_spec_of (models/mistral5/split_plan.hpp), and with gpu-mode tensor, each card's
// share of plan_tp2's split (model_tp2.cpp) and the expert store's slots (tp_split_slots).
#include "models/mistral5/model.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/routed_split.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/context_room.hpp"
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


uint64_t tensor_bytes(const Pack& pack, const char* name) {
    const TensorRef* t = pack.find(name);
    return t ? t->bytes : 0;
}


// The ask's cards and mode: checked before a pack is read and again by the in-memory plan's own entry.
bool check_ask(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const program::GpuMode mode = req.gpus.mode;
    if (mode != program::GpuMode::One && mode != program::GpuMode::Peer && mode != program::GpuMode::Split &&
        mode != program::GpuMode::Tensor) {
        p.reason = "mistral5: the dry run covers one card, gpu-mode peer, gpu-mode split and gpu-mode tensor";
        return false;
    }
    if (ask.cards.empty()) {
        p.reason = "mistral5: no card";
        return false;
    }
    if (mode == program::GpuMode::One && ask.cards.size() != 1) {
        p.reason = "mistral5: gpu-mode one card takes exactly one card";
        return false;
    }
    if (mode == program::GpuMode::Split && ask.cards.size() < 2) {
        p.reason = "mistral5: gpu-mode split takes two or more cards";
        return false;
    }
    if (mode == program::GpuMode::Split && ask.cards.size() > (size_t) (kMaxSecondCards + 1)) {
        p.reason = "mistral5: gpu-mode split takes two to six cards";
        return false;
    }
    if (mode == program::GpuMode::Peer && ask.cards.size() < 2) {
        p.reason = "mistral5: gpu-mode peer takes two or more cards";
        return false;
    }
    if (mode == program::GpuMode::Peer && ask.cards.size() > (size_t) (kMaxSecondCards + 1)) {
        p.reason = "mistral5: gpu-mode peer takes two to six cards";
        return false;
    }
    if (mode == program::GpuMode::Tensor && ask.cards.size() != 2) {
        p.reason = "mistral5: gpu-mode tensor takes exactly two cards";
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
constexpr uint64_t kRuntimeBytes = 274ull << 20;
// Of those, what the engine's context takes before the tier opens, which the plan's own context does not show: the free
// memory the tier is sized from is this much below the plan's reading minus the weights (the start's refusal at the least
// placement moves with it).
constexpr uint64_t kContextBytes = 4ull << 20;
// In gpu-mode peer, measured the same way: the main card holds this much less beside its tier (the prompt path takes less of
// it), and each second card this much more beside its slots (the exchange's buffers and kernel modules).
constexpr uint64_t kPeerMainLess = 27ull << 20, kPeerCardBytes = 99ull << 20;

// The 256-byte-aligned pieces of plan()'s single dense weight arena. `missing` names the first tensor the pack lacks.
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
        bytes += (t->bytes + 255) & ~uint64_t(255);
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

// plan()'s dense and MTP tensors in plan()'s order, shared by plan() (through dense_weight_bytes) and the one-card
// and split dry runs: the head, every block's mixer and MoE tensors, then the MTP block's when `mtp`.
// `missing` names the first tensor the pack lacks.
Dense dense_for(const Pack& pack, const Geometry& g, bool mtp) {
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
    if (mtp) {
        for (const char* k : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj"}) d.add(std::string("mtp.") + k);
        d.sdsa("mtp.");
        d.moe("mtp.");
    }
    return d;
}

// The first image-encoder tensor (ImageEncoder::stage's globals, then each layer's slices) the pack lacks, or "".
// Presence only, as Dense's: the start checks types and shapes when it stages the encoder.
std::string vision_missing(const Pack& pack, const Geometry& g) {
    for (const char* n : {"v.patch_embd", "v.ln_pre", "v.pre_proj_norm", "v.merger", "v.adapter_in", "v.adapter_out"})
        if (!pack.find(n)) return n;
    for (int l = 0; l < g.v_layers; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + ".";
        for (const char* n : {"attn_qkv", "attn_out", "ffn_gate_up", "ffn_down", "attn_norm", "ffn_norm"})
            if (!pack.find(b + n)) return b + n;
    }
    return "";
}

// --gpu-mode tensor: each card's device bytes of plan_tp2's dense tensors (model_tp2.cpp), each one allocation on both
// cards: `rep` whole on each, `half` split between them (by rows, by the products' inner dimension, or the head's 128-row
// stripes), the SDSA QKV with half the query rows and the whole KV rows on each.
struct TensorDense {
    const Pack& pk;
    const Geometry& g;
    uint64_t bytes[2] = {0, 0};
    std::string missing;
    const TensorRef* find(const std::string& name) {
        const TensorRef* t = pk.find(name);
        if (!t && missing.empty()) missing = name;
        return t;
    }
    void add(uint64_t b0, uint64_t b1) {
        bytes[0] += core::cuda_malloc_bytes(b0);
        bytes[1] += core::cuda_malloc_bytes(b1);
    }
    void rep(const std::string& name) {
        if (const TensorRef* t = find(name)) add(t->bytes, t->bytes);
    }
    void half(const std::string& name) {
        if (const TensorRef* t = find(name)) add(t->bytes / 2, t->bytes / 2);
    }
    void ports(const std::string& b, const char* port) {
        for (const char* k : {"_read", "_write", "_retain"}) rep(b + port + k);
    }
    void sdsa(const std::string& b) {
        if (find(b + "attn_qkv")) {
            const uint64_t q = mx8_bytes((int64_t) g.n_head * g.head_dim / 2 + 2 * g.head_dim, g.n_embd);
            add(q, q);
        }
        half(b + "attn_out");
        for (const char* n : {"idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"}) rep(b + n);
    }
    void moe(const std::string& b) {
        for (const char* n : {"moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router", "moe_lat_down"}) rep(b + n);
        for (const char* n : {"moe_lat_up", "shexp_up", "shexp_down"}) half(b + n);
    }
};

// The link's inboxes on each card over P2P (the decode pair's 2 MiB and rank 0's head top-k inbox, the latent pair's,
// the drafter's): host memory over the host link, so this is the larger of the two.
constexpr uint64_t kTensorLinkBytes = 4ull << 20;

void plan_tensor(const model::MemoryAsk& ask, const Pack& pk, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const Geometry& g = pk.geo;
    const bool mtp = g.mtp_layers > 0 && req.spec >= 2;
    const int drafts = mtp ? std::min({req.spec - 1, g.mtp_depth, kMaxDrafts}) : 0;
    const KvFmt kv = ask.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const int64_t E = g.n_embd, V = g.n_vocab;
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    auto experts = pk.experts;
    if (!mtp) experts.resize((size_t) g.n_moe);
    const int layers = (int) experts.size();
    p.experts_total = (int64_t) layers * g.n_expert;
    for (const ExpertLayer& e : experts) p.experts_total_bytes += (uint64_t) g.n_expert * e.blob_bytes;
    p.host.available = ask.host_available;
    if (req.sessions > 1) {
        p.why = "mistral5: --gpu-mode tensor supports --max-running 1 only";
    } else if (req.vision && !g.vision) {
        p.why = "mistral5: --vision: the pack has no image encoder";
    } else if (req.kv_floor != 0) {
        p.why = "mistral5: --kv-pool N|full is not supported with mistral5";
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if ((g.gdp.heads % 2) != 0 || (g.n_head % 2) != 0 || (g.n_ff % 256) != 0 || (V % 256) != 0 ||
               (g.gdp.out_cols() % 256) != 0 || ((g.n_head * g.head_dim) % 256) != 0 || (g.n_latent % 4) != 0) {
        p.why = "mistral5: pack geometry is not divisible for --gpu-mode tensor";
    }
    if (p.why.empty() && req.vision && g.vision) {
        if (const std::string missing = vision_missing(pk, g); !missing.empty()) {
            p.reason = "mistral5: " + missing + " is missing";
            return;
        }
    }
    Geometry lg = g;   // each card's half of the heads and the MLP rows
    lg.gdp.heads = g.gdp.heads / 2;
    lg.n_head = g.n_head / 2;
    lg.n_ff = g.n_ff / 2;

    TensorDense d{pk, g, {0, 0}, {}};
    d.half("output");
    d.rep("output_norm");
    d.rep("readout");
    for (const Block& b : g.blocks) {
        const std::string n = "blk." + std::to_string(b.layer) + ".";
        if (b.kind == Kind::Mlp) {
            d.rep(n + "ffn_norm");
            d.ports(n, "ffn");
            d.half(n + "ffn_up");
            d.half(n + "ffn_down");
            continue;
        }
        d.rep(n + "attn_norm");
        d.ports(n, "attn");
        if (b.kind == Kind::Gdp) {
            for (const char* k : {"gdp_in", "gdp_out", "gdp_ab", "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"}) d.half(n + k);
        } else {
            d.sdsa(n);
        }
        if (b.moe >= 0) {
            d.rep(n + "ffn_norm");
            d.ports(n, "ffn");
            d.rep(n + "moe_read");
            d.moe(n);
        }
    }
    if (mtp) {
        for (const char* k : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj"}) d.rep(std::string("mtp.") + k);
        d.sdsa("mtp.");
        d.moe("mtp.");
        // the subset draft head split as draft_vocab_tp2 splits it: the spare rows and their ids on the second card
        std::vector<int32_t> ids;
        std::string path, note;
        if (const std::string e = read_draft_ids((int) V, ids, path, note); !e.empty()) {
            if (p.why.empty()) p.why = "mistral5: " + e;
        } else if (ids.empty()) {
            if (p.why.empty()) p.why = "mistral5: --gpu-mode tensor with MTP requires a subset draft vocabulary (omit --draft-vocab none)";
        } else if (!basalt::kernels::mx_screen_supported((int) E)) {
            if (p.why.empty()) p.why = "mistral5: the draft head's 2-bit screen does not take this width";
        } else {
            const int64_t base = (int64_t) ids.size(), n = base + kDraftCtxRows;
            const int64_t n0 = std::min((base / 32) * 32, ((n / 2 + 31) / 32) * 32), n1 = n - n0;
            d.add(mx8_bytes(n0, E), mx8_bytes(n1, E));
            d.add((uint64_t) n0 * 4, (uint64_t) n1 * 4);
            d.add(0, (uint64_t) kDraftCtxRows * 4);
            d.add(basalt::kernels::mx_screen_bytes((int) E, n0), basalt::kernels::mx_screen_bytes((int) E, n1));
        }
    }
    if (!d.missing.empty()) {
        p.reason = "mistral5: " + d.missing + " is missing";
        return;
    }
    const int vr = verify_window_rows(req, drafts);
    // the head's 2-bit verify proxy, split as the head is
    const bool vhead = basalt::kernels::mx_vhead_supported((int) E, (int) (V / 2), vr);
    if (vhead) d.add(basalt::kernels::mx_vproxy_bytes((int) E, V / 2), basalt::kernels::mx_vproxy_bytes((int) E, V / 2));

    // plan_tp2's sums: each card's KV cells and slot state, its logits and its window scratch
    const uint64_t cells = cell_bytes(lg, kv, mtp) * (uint64_t) want + (4ull << 20);
    const uint64_t slot_fixed = tp_slot_bytes(lg, mtp, vr);
    const uint64_t logits[2] = {(uint64_t) vr * (uint64_t) (V + V / 2) * 4, (uint64_t) vr * (uint64_t) (V / 2) * 4};
    const uint64_t scratch[2] = {batch_bytes(lg, 0, vr, want, true, true, false), batch_bytes(lg, 0, vr, want, false, true, false)};
    const uint64_t vhead_scr = vhead ? (uint64_t) basalt::kernels::mx_vhead_scratch_bytes() : 0;
    const int def_reserve = models::default_vram_reserve_mib(models::kMistral5Reserve, 2);
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, def_reserve, 0);
    const uint64_t floor = (uint64_t) reserve.mib << 20;

    // the expert store (TpExpertStore::open): every expert in RAM, each card's slots in what its sums leave
    uint64_t ram_total = 0, slot = 0;
    for (const ExpertLayer& e : experts) {
        ram_total += core::ram_padded(e.blob_bytes * (uint64_t) g.n_expert);
        slot = std::max(slot, (e.blob_bytes + 255) / 256 * 256);
    }
    const uint64_t lendable =
        (want > kDefaultContext &&
         automatic_vram_placement(req.expert_cache, req.diag_tier_frozen, req.diag_tier_vram, req.diag_tier_ram))
            ? cell_bytes(lg, kv, mtp) * (uint64_t) (want - kDefaultContext)
            : 0;
    const uint64_t side = tp_cache_side_bytes(floor, ram_total, layers, g.n_expert, vr * g.n_used);
    int64_t avail[2] = {0, 0}, avail_full[2] = {0, 0};
    for (int r = 0; r < 2; ++r) {
        model::CardMemory c;
        c.device = ask.cards[(size_t) r].device;
        c.role = r == 0 ? "main" : "tensor";
        c.free = ask.cards[(size_t) r].free;
        c.total = ask.cards[(size_t) r].total;
        c.reserve = floor;
        c.weights = d.bytes[r];
        c.kv = cells - lendable + slot_fixed;
        c.kv_full = cells + slot_fixed;
        c.kv_per_token = cell_bytes(lg, kv, mtp);
        c.workspace = logits[r] + scratch[r] + vhead_scr;
        c.runtime = kContextBytes + kTensorLinkBytes + (side - floor);
        const uint64_t at_open = c.free > c.weights + kContextBytes + kTensorLinkBytes ? c.free - c.weights - kContextBytes - kTensorLinkBytes : 0;
        const uint64_t need_full = c.kv_full + c.workspace;
        const uint64_t need_start = c.kv + c.workspace;
        if (!p.why.empty()) {
        } else if (c.weights + kContextBytes + kTensorLinkBytes > c.free) {
            p.why = "mistral5: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights on GPU " +
                    std::to_string(c.device) + ", " + std::to_string(c.free >> 20) + " MiB are free";
        } else if (need_full + floor > at_open) {
            p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(need_full >> 20) + " MiB on GPU " +
                    std::to_string(c.device) + " (" + std::to_string(at_open >> 20) + " MiB free)";
        }
        avail[r] = at_open > need_start + side && slot ? (int64_t) ((at_open - need_start - side) / slot) : 0;
        avail_full[r] = at_open > need_full + side && slot ? (int64_t) ((at_open - need_full - side) / slot) : 0;
        p.cards.push_back(c);
    }
    if (const TensorRef* t = pk.find("token_embd")) p.host.pinned += t->bytes;
    p.host.pinned += TpPromptPath::host_bytes(vr);
    p.host.pinned += ksplit_staging_bytes(pk, mtp);
    // The image encoder's weights are staged in page-locked RAM (its picture buffers are borrowed from GPU 0's expert
    // copies while encoding, session_prompt.cpp), so the plan counts the staging and not a second card allocation.
    if (req.vision && g.vision) {
        platform::HostMemory vis_hm;
        const bool have_hm = platform::host_available_memory(vis_hm);
        p.host.pinned += have_hm ? ImageEncoder::staged_bytes(g, vis_hm, platform::ram_reserve())
                                 : ImageEncoder::staged_bytes_ring(g);
    }
    // The tensor expert store is page-locked: judge it against pinnable RAM
    // (the ask's host_pinnable, supplied by the dry-run entry), not available RAM.
    platform::HostMemory hm;
    const uint64_t pin = ask.host_pinnable ? *ask.host_pinnable
                         : (platform::host_available_memory(hm) ? hm.pinnable : 0);
    const bool store_mtp = layers == g.n_moe + 1;
    TpSlotSplit sp, sp_full;
    std::string reason;
    if (p.why.empty() && !tp_ram_fits(ram_total, req.resident_budget, pin, p.host.pinned, platform::ram_reserve(), reason))
        p.why = "mistral5: " + reason;
    if (p.why.empty() && req.expert_cache > 0) {
        const uint64_t free = p.cards[0].free + p.cards[1].free;
        if (!tp_exact_slots(sp, avail, g.n_moe, g.n_expert, store_mtp, req.expert_cache, req.diag_tier_vram,
                            free, reserve.mib, reason))
            p.why = "mistral5: " + reason;
        sp_full = sp;   // an explicit count never borrows the KV tail
    } else if (p.why.empty()) {
        const auto w = tp_layer_slot_weights(layers);
        sp = tp_split_slots(avail, g.n_moe, g.n_expert, g.n_used, store_mtp, req.diag_tier_vram, w);
        sp_full = tp_split_slots(avail_full, g.n_moe, g.n_expert, g.n_used, store_mtp, req.diag_tier_vram, w);
    }
    int64_t held = 0;
    for (int r = 0; r < 2 && p.why.empty(); ++r) {
        model::CardMemory& c = p.cards[(size_t) r];
        for (int64_t n : sp.counts[r]) c.experts += n;
        c.experts += sp.mtp_n[r];
        for (int64_t n : sp_full.counts[r]) c.experts_full += n;
        c.experts_full += sp_full.mtp_n[r];
        c.expert_bytes = (uint64_t) c.experts * slot;
        held += c.experts;
    }
    p.host.experts = std::max<int64_t>(0, p.experts_total - held);
    p.host.expert_bytes = ram_total;
}

}  // namespace

uint64_t dense_weight_bytes(const Pack& pack, bool mtp, std::string& missing) {
    const Dense d = dense_for(pack, pack.geo, mtp);
    missing = d.missing;
    return d.bytes;
}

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

// The free entry point: check_ask first, so the diag-gpu-same and card-count refusals apply to every
// production mode, then Split to the split-aware planner and One/Peer/Tensor to the single
// plan_memory_from_pack body (which handles Tensor, One and Peer itself).
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    if (!check_ask(ask, p)) return;
    const model::LoadRequest& req = ask.req;
    if (req.gpus.mode == program::GpuMode::Split) {
        Mistral5Model::plan_memory(ask, p);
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
    plan_memory_from_pack(ask, read.pack, p);
}

// The dry run's body over an already opened pack: the same plan for a pack in memory, without a file read.
void plan_memory_from_pack(const model::MemoryAsk& ask, const Pack& pack_in, model::MemoryPlan& p) {
    if (!check_ask(ask, p)) return;
    const model::LoadRequest& req = ask.req;
    const program::GpuMode mode = req.gpus.mode;
    const bool split = mode == program::GpuMode::Split;
    Pack pack = pack_in;
    const Geometry& g = pack.geo;
    if (!ask.kv.empty() && ask.kv != "fp8" && ask.kv != "int8") {
        p.reason = "mistral5: unsupported --kv '" + ask.kv + "' (use fp8 or int8)";
        return;
    }
    if (split && req.kv_host_vmm) {
        p.why = "--kv-resident host is not supported with --gpu-mode split";
        return;
    }
    if (mode == program::GpuMode::Tensor) {
        if (!req.adapters.empty()) {
            p.why = kNoAdapters;
            return;
        }
        plan_tensor(ask, pack, p);
        return;
    }
    adapter::Cost adapters;
    if (std::string why; !req.adapters.empty()) {
        if (!adapter::cost(adapter_places(g), req.adapters, adapters, why)) {
            p.why = "--adapter: " + why;
            return;
        }
        pack.geo.adapter_rank = std::max(1, adapters.rank);
    }
    // the MTP block's experts are the pack's last layer: without the drafter nothing reads them (plan())
    const bool mtp = g.mtp_layers > 0 && req.spec >= 2;
    const int drafts = mtp ? std::min({req.spec - 1, g.mtp_depth, kMaxDrafts}) : 0;
    std::vector<ExpertLayer> experts = pack.experts;
    if (!mtp) {
        experts.resize((size_t) g.n_moe);
        pack.experts.resize((size_t) g.n_moe);
    }
    const KvFmt kv = ask.kv == "int8" ? KvFmt::Int8 : KvFmt::Fp8;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    p.kv = ask.kv.empty() ? "fp8" : ask.kv;
    p.context = want;
    p.longest = g.context_length > 0 ? g.context_length : kDefaultContext;
    const bool with_mtp = mtp;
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
    p.host.pinned = tensor_bytes(pack, "token_embd");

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
        // The split dry run validates the same dense and MTP tensors the one-card planner does, before it plans:
        // a pack missing one answers `reason`, not a plan. Vision tensors are checked the same way, when --vision.
        const Dense dense = dense_for(pack, g, with_mtp);
        if (!dense.missing.empty()) {
            p.reason = "mistral5: " + dense.missing + " is missing";
            return;
        }
        if (vision) {
            if (const std::string missing = vision_missing(pack, g); !missing.empty()) {
                p.reason = "mistral5: " + missing + " is missing";
                return;
            }
        }
        if (with_mtp) {
            std::vector<int32_t> ids;
            std::string path, note;
            if (const std::string e = read_draft_ids(g.n_vocab, ids, path, note); !e.empty()) {
                p.why = "mistral5: " + e;
                return;
            }
        }

        model::LoadRequest flags = req;
        flags.gpus = plan_gpus;
        std::vector<uint64_t> free_per_card;
        free_per_card.reserve(ask.cards.size());
        for (const model::CardRoom& r : ask.cards) free_per_card.push_back(r.free);
        const SplitPlan plan = split_spec_of(pack, g, flags, kv, want, slots, batch_rows, with_mtp, free_per_card, cards,
                                             req.gpus.diag_same, reserve.mib, adapters.dense);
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
            uint64_t fixed_kv = (uint64_t) state_slots * (session_fixed_bytes(g, with_mtp, card0, verify_rows) + kSlotWindowGraphBytes) +
                                (uint64_t) std::max(slots, 0) * (4ull * kMiB);   // the start's per-card KV-pool overhead, as in spec.fixed
            if (card0 && with_mtp) fixed_kv += mtp_cell * (uint64_t) want;
            sk.fixed.push_back(fixed_kv);
            sk.fixed_full.push_back(fixed_kv);
        }
        model::plan_split(plan_gpus, ask.cards, plan.spec, sk, p);
        if (!p.why.empty()) return;
        const MainCardBytes mb = main_card_bytes(pack, g, kv, want, with_mtp, vision);
        const uint64_t prompt_reserve = PromptPath::reserve_bytes(g, want);
        const int window_rows = batch_rows > kRows ? batch_rows : kRows;
        uint64_t slot = 0;
        for (const ExpertLayer& e : pack.experts) slot = std::max(slot, (e.blob_bytes + 255) / 256 * 256);
        platform::HostMemory host_hm;
        const bool have_host_hm = platform::host_available_memory(host_hm);
        const uint64_t host_total = host_hm.capacity(platform::total_physical_memory()).shared_room(true);
        const uint64_t ram_reserve = platform::ram_reserve();
        if (vision) {
            p.host.pinned += have_host_hm ? ImageEncoder::staged_bytes(g, host_hm, ram_reserve)
                                          : ImageEncoder::staged_bytes_ring(g);
        }
        // The token embedding and vision staging are allocated before any tier opens: deduct every planned pin from
        // the RAM available now, while total capacity keeps its separate calculation.
        const uint64_t pinned = p.host.pinned;
        const uint64_t host_avail_raw = have_host_hm ? host_hm.shared_room(true) : ask.host_available;
        const uint64_t host_phys_raw = have_host_hm ? host_hm.physical().shared_room(true) : 0;
        const uint64_t host_avail = host_avail_raw > pinned ? host_avail_raw - pinned : 0;
        const uint64_t host_phys = host_phys_raw > pinned ? host_phys_raw - pinned : 0;
        const int n_cards = (int) std::min<size_t>(p.cards.size(), cards.size());
        const int total_expert_layers = (int) pack.experts.size();
        const int profile_layers = g.mtp_layers > 0 ? g.n_moe + 1 : g.n_moe;
        uint64_t planned_ram = 0;
        for (int c = 0; c < n_cards; ++c) {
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
            // The cut's spare-room share for experts is already in its bytes: take it out of the dense part here and
            // place each card's experts from its own tier below (model_tier.cpp opens the same slice).
            uint64_t expert_add = card0 && !plan.fixed_experts.empty() ? plan.fixed_experts[0] : 0;
            for (int b = begin; b < end; ++b)
                if (b < (int) plan.layer_experts.size()) expert_add += plan.layer_experts[(size_t) b];
            uint64_t moved = workspace + runtime + vision_c + expert_add;
            if (card0 && with_mtp) m.kv_per_token += mtp_cell;   // SplitKv's fixed part already holds the MTP cells
            m.weights = m.weights > moved ? m.weights - moved : 0;
            m.workspace = workspace;
            m.runtime = runtime;
            m.vision = vision_c;
            m.reserve = kSplitMargin + (card0 ? reserve_bytes : 0);

            const TierLayerSlice slice = split_tier_slice(g, plan.cut.first, c, with_mtp, total_expert_layers);
            const int n_layers = (int) slice.layers.size();
            model::TierAsk t;
            for (int gi : slice.layers)
                if (gi >= 0 && gi < (int) pack.experts.size()) t.blob.push_back(pack.experts[(size_t) gi].blob_bytes);
            t.slice_layers = n_layers;
            t.profile_layers = !slice.layers.empty() && profile_layers >= n_layers ? profile_layers : 0;
            t.n_expert = g.n_expert;
            t.top_k = g.n_used;
            const uint64_t card_fixed = m.weights + m.kv + m.workspace + m.runtime + m.vision;
            t.free = m.free > card_fixed ? m.free - card_fixed : 0;
            const uint64_t scratch_c = workspace - prompt_reserve;
            const uint64_t need_c = m.kv + scratch_c + kSplitModuleRoom;
            t.copies = need_c;
            t.homes = need_c + prompt_reserve;
            t.beside_homes = t.homes > kSplitModuleRoom ? t.homes - kSplitModuleRoom : 0;
            t.per_off = prompt_reserve ? 2 * slot : 0;
            t.modules = kSplitModuleRoom;
            t.vram_floor = card0 ? reserve_bytes : kSplitMargin;
            t.cap = req.expert_cache > 0 ? req.expert_cache / std::max(n_layers, 1) : -1;
            if (req.diag_tier_vram >= 0)
                t.cap = t.cap >= 0 ? std::min<int64_t>(t.cap, req.diag_tier_vram) : req.diag_tier_vram;
            t.resident_budget = req.resident_budget;
            t.diag_tier_ram = req.mmap_experts ? 0 : req.diag_tier_ram;
            t.host_available = host_avail > planned_ram ? host_avail - planned_ram : 0;
            t.host_physical = host_phys > planned_ram ? host_phys - planned_ram : 0;
            if (have_host_hm) {
                t.cgroup_available = host_hm.cgroup_available;
                t.cgroup_limit = host_hm.cgroup_limit;
            }
            t.host_total = host_total;
            t.host_buffers = p.host.pinned;
            t.ram_reserve = ram_reserve;
            const model::TierFit f = model::plan_tier(t);
            if (n_layers > 0 && f.main == 0 && f.base < t.top_k) {
                p.why = "mistral5: not enough device memory for the expert tier on GPU " + std::to_string(m.device);
                return;
            }
            m.experts = (int64_t) f.start * n_layers;
            m.experts_full = m.experts;
            m.expert_bytes = (uint64_t) f.start * f.one_each;
            p.host.experts += std::max<int64_t>(0, (int64_t) t.n_expert - std::min<int64_t>((int64_t) f.start + f.peer, t.n_expert)) *
                              n_layers;
            p.host.expert_bytes += (uint64_t) f.ram * f.one_each_ram;
            const uint64_t ram_extra = (f.file == 0 && f.main == 0 && f.peer == 0) ? 0 : 1;
            planned_ram += ((uint64_t) f.ram + ram_extra) * f.one_each_ram;
        }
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
    Dense d = dense_for(pack, g, with_mtp);
    // The dense tensors are one allocation, rounded once; the draft head is separate allocations, each
    // already rounded by draft_head_bytes(), so add it after rounding d.bytes, not before.
    uint64_t w_bytes = core::cuda_malloc_bytes(d.bytes);
    if (with_mtp) {
        std::vector<int32_t> ids;
        std::string path, note;
        if (const std::string e = read_draft_ids(g.n_vocab, ids, path, note); !e.empty()) {
            p.why = "mistral5: " + e;
        } else {
            w_bytes += draft_head_bytes(g, ids.size());
        }
    }
    if (!d.missing.empty()) {
        p.reason = "mistral5: " + d.missing + " is missing";
        return;
    }
    if (req.vision) {
        if (!g.vision) {
            p.why = "mistral5: --vision: the pack has no image encoder";
        } else {
            platform::HostMemory vis_hm;
            const bool have_hm = platform::host_available_memory(vis_hm);
            p.host.pinned += have_hm ? ImageEncoder::staged_bytes(g, vis_hm, platform::ram_reserve())
                                     : ImageEncoder::staged_bytes_ring(g);
        }
    }
    c.weights = w_bytes + adapters.dense;

    const uint64_t free_b = c.free > c.weights + kContextBytes ? c.free - c.weights - kContextBytes : 0;
    const Sizing sz = size_start(g, kv, mtp, drafts, want, req, experts, free_b);
    c.weights += vhead_bytes(g, experts, sz, req.expert_cache, free_b, c.reserve);
    const uint64_t available = c.free > c.weights ? c.free - c.weights : 0;
    if (!p.why.empty()) {
    } else if (req.kv_floor != 0) {
        p.why = "mistral5: --kv-pool N|full: the pool holds one conversation of the context and the slots' state; no floor";
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "mistral5: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (sz.need + c.reserve > available) {
        p.why = models::context_room_refusal(want, sz.need + c.reserve, c.reserve, available);
    }
    // what the start backs on the card beside the tier: the shared scratch and the slots' state, which come out of `need`
    // (the tier keeps it free), and the pool's first pages
    c.kv_full = sz.pool;
    c.kv_per_token = sz.kv_per_token;
    p.host.pinned += sz.kv_host_bytes;
    const core::ExpertTier::Reserve r = tier_reserve(sz);
    const int layers = (int) experts.size();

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
    t.cap = req.expert_cache > 0 ? req.expert_cache / std::max(layers, 1) : -1;
    t.resident_budget = req.resident_budget;
    if (req.mmap_experts) t.diag_tier_ram = 0;
    platform::HostMemory hm;
    if (platform::host_available_memory(hm)) {
        t.host_available = hm.shared_room(true);
        t.host_physical = hm.physical().shared_room(true);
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
    const model::TierFit fit = model::plan_tier_card(c, t, layers, "mistral5: not enough device memory for the expert tier", p,
                                                     req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
    // the routed reads' host room, where the start opens it (PromptPath::routed_fits, routed_measure): from what the tier, its spare
    // places and the buffers above leave of the RAM
    if (p.why.empty() && p.cards.size() == 1 && !req.reproducible && !req.diag_tier_frozen && fit.file == 0 && fit.start < g.n_expert) {
        const RoutedRoom room = routed_room(g.n_expert, g.n_used, g.n_latent);
        const uint64_t spare = fit.main > 0 ? fit.one_each_ram : 0;
        if (routed_room_opens(core::ram_tier_room(hm, t.ram_reserve, true, core::plan_reserve(t.ram_reserve) - t.ram_reserve),
                              p.host.total() + spare, room)) {
            p.host.pinned += room.pinned();
            p.host.pageable += room.pageable;
        }
    }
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
