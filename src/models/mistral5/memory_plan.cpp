// src/models/mistral5/memory_plan.cpp - the dry run of a Mistral 5 start (memory_plan.hpp): plan()'s dense tensors from the
// pack's table, the draft head, the sizes the start keeps free beside the expert tier (size_start, tier_reserve: the same
// functions the start calls) and the tier's placement (model::plan_tier) from the tier's own reserve. With gpu-mode tensor,
// each card's share of plan_tp2's split (model_tp2.cpp) and the expert store's slots (tp_split_slots).
#include "models/mistral5/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/model/batch_rows.hpp"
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

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }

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
    if (req.sessions > kTpMaxSlots) {
        p.why = "mistral5: --gpu-mode tensor runs at most " + std::to_string(kTpMaxSlots) + " slots (--max-running)";
    } else if (req.vision && !g.vision) {
        p.why = "mistral5: --vision: the pack has no image encoder";
    } else if (req.kv_resident < 0) {
        p.why = "mistral5: --kv-resident must be >= 0";
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if ((g.gdp.heads % 2) != 0 || (g.n_head % 2) != 0 || (g.n_ff % 256) != 0 || (V % 256) != 0 ||
               (g.gdp.out_cols() % 256) != 0 || ((g.n_head * g.head_dim) % 256) != 0 || (g.n_latent % 4) != 0) {
        p.why = "mistral5: pack geometry is not divisible for --gpu-mode tensor";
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
    if (req.vision && g.vision) {
        platform::HostMemory vis_hm;
        const bool have_hm = platform::host_available_memory(vis_hm);
        p.host.pinned += have_hm ? ImageEncoder::staged_bytes(g, vis_hm, platform::ram_reserve())
                                 : ImageEncoder::staged_bytes_ring(g);
    }
    const Sizing sz = size_start(g, kv, mtp, drafts, want, req, experts, 0);
    const int slots = sz.slots;
    const int vr = sz.verify_rows;
    // the head's 2-bit verify proxy, split as the head is
    const bool vhead = basalt::kernels::mx_vhead_supported((int) E, (int) (V / 2), vr);
    if (vhead) d.add(basalt::kernels::mx_vproxy_bytes((int) E, V / 2), basalt::kernels::mx_vproxy_bytes((int) E, V / 2));

    // plan_tp2's sums: each card's KV cells (index + one resident prefix per slot) and slot state, logits, and scratch
    const uint64_t kv_b = g.sdsa_layers() * kv_row_bytes(kv) + (mtp ? kv_row_bytes(KvFmt::Bf16) : 0);
    const int64_t offload = std::max<int64_t>(0, want - (int64_t) slots * sz.resident);
    const uint64_t cells = cell_bytes(lg, kv, mtp) * (uint64_t) want - kv_b * (uint64_t) offload +
                           (uint64_t) slots * (8ull << 20);
    const uint64_t tail_cache = sz.resident < want ? kv_tail_cache_bytes(g.sdsa_layers(), kv, mtp) : 0;
    const int rec_rows = slots > 1 ? kRows : vr;
    const uint64_t slot_fixed = tp_slot_bytes(lg, mtp, rec_rows);
    const uint64_t slots_fixed = (uint64_t) slots * (slot_fixed + (4ull << 20));
    const uint64_t logits[2] = {(uint64_t) vr * (uint64_t) V * 4 +
                                    (V % 256 ? 0ull : (uint64_t) vr * (uint64_t) (V / 2) * 4),
                                (uint64_t) vr * (uint64_t) (V / 2) * 4};
    const uint64_t aux_b = slots > 1 ? tp_batch_aux_bytes(lg, mtp) : 0;
    const bool solo_dscreen = slots <= 1;
    const uint64_t scratch[2] = {batch_bytes(lg, 0, vr, want, true, solo_dscreen, false, true) + aux_b,
                                 batch_bytes(lg, 0, vr, want, false, solo_dscreen, false, true) + aux_b};
    const uint64_t vhead_scr = vhead ? (uint64_t) basalt::kernels::mx_vhead_scratch_bytes() : 0;
    const int def_reserve = models::default_vram_reserve_mib(models::kMistral5Reserve, 2);
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, def_reserve, 0);
    const uint64_t floor = (uint64_t) reserve.mib << 20;

    const uint64_t ws[2] = {logits[0] + scratch[0] + vhead_scr + tail_cache,
                            logits[1] + scratch[1] + vhead_scr + tail_cache};
    const uint64_t base_kv = cells + slots_fixed;
    uint64_t kv_floor_b = 0, pool_budget = base_kv;
    if (req.kv_floor != 0 && p.why.empty()) {
        std::vector<model::KvFloorAt> at_cards;
        for (int r = 0; r < 2; ++r) {
            const uint64_t free_r = ask.cards[(size_t) r].free;
            const uint64_t at_open = free_r > d.bytes[r] + kContextBytes + kTensorLinkBytes
                                         ? free_r - d.bytes[r] - kContextBytes - kTensorLinkBytes
                                         : 0;
            const core::KvFloorShape sh =
                kv_floor_shape("CUDA" + std::to_string(ask.cards[(size_t) r].device), lg, kv, mtp, slots, want,
                               sz.resident, slot_fixed, floor + ws[r], 2ull << 20);
            if (r == 0) pool_budget = std::max(base_kv, sh.plan.bytes(req.kv_floor));
            at_cards.push_back({sh, at_open, pool_budget, 0, 0});
        }
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, at_cards, laid);
        if (p.why.empty()) kv_floor_b = laid[0].bytes;
    }

    // the expert store (TpExpertStore::open): every expert in RAM, each card's slots in what its sums leave
    uint64_t ram_total = 0, slot = 0;
    for (const ExpertLayer& e : experts) {
        ram_total += core::ram_padded(e.blob_bytes * (uint64_t) g.n_expert);
        slot = std::max(slot, (e.blob_bytes + 255) / 256 * 256);
    }
    const uint64_t lendable =
        (req.kv_floor == 0 && sz.resident == want && want > kDefaultContext && req.expert_cache <= 0 && !req.resident_budget &&
         !req.diag_tier_frozen && req.diag_tier_vram < 0 && req.diag_tier_ram < 0)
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
        c.kv = std::max(cells - lendable + slots_fixed, kv_floor_b);
        c.kv_full = pool_budget;
        c.kv_per_token = sz.kv_per_token;
        c.workspace = ws[r];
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
    p.host.pinned += TpPromptPath::host_bytes(vr) + sz.host_tail;
    platform::HostMemory hm;
    const uint64_t pin = platform::host_available_memory(hm) ? hm.pinnable : ask.host_available;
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

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool tensor = req.gpus.mode == program::GpuMode::Tensor;
    if (req.gpus.mode != program::GpuMode::One && req.gpus.mode != program::GpuMode::Peer && !tensor) {
        p.reason = "mistral5: the dry run covers one card, gpu-mode peer and gpu-mode tensor";
        return;
    }
    if (tensor && ask.cards.size() != 2) {
        p.reason = "mistral5: gpu-mode tensor takes exactly two cards";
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
    if (tensor) {
        if (!req.adapters.empty()) {
            p.why = kNoAdapters;
            return;
        }
        plan_tensor(ask, read.pack, p);
        return;
    }
    Geometry g = read.pack.geo;
    adapter::Cost adapters;
    if (std::string why; !req.adapters.empty()) {
        if (!adapter::cost(adapter_places(g), req.adapters, adapters, why)) {
            p.why = "--adapter: " + why;
            return;
        }
        g.adapter_rank = std::max(1, adapters.rank);
    }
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
            platform::HostMemory vis_hm;
            const bool have_hm = platform::host_available_memory(vis_hm);
            p.host.pinned += have_hm ? ImageEncoder::staged_bytes(g, vis_hm, platform::ram_reserve())
                                     : ImageEncoder::staged_bytes_ring(g);
        }
    }
    c.weights = d.bytes + adapters.dense;

    const uint64_t free_b = c.free > c.weights + kContextBytes ? c.free - c.weights - kContextBytes : 0;
    const Sizing sz = size_start(g, kv, mtp, drafts, want, req, experts, free_b);
    c.weights += vhead_bytes(g, experts, sz, req.expert_cache, free_b, c.reserve);
    p.host.pinned += sz.host_tail;   // streamed K/V pages (--kv-resident N), taken as a prompt grows
    const uint64_t available = c.free > c.weights ? c.free - c.weights : 0;
    if (!p.why.empty()) {
    } else if (req.kv_resident < 0) {
        p.why = "mistral5: --kv-resident must be >= 0";
    } else if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "mistral5: --max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "mistral5: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (req.kv_floor == 0 && sz.need + c.reserve > available) {
        p.why = "--max-context " + std::to_string(want) + " needs " + std::to_string(sz.need >> 20) + " MiB, " + std::to_string(available >> 20) +
                " MiB available; lower --max-context or use --kv int8";
    }
    // what the start backs on the card beside the tier: the shared scratch and the slots' state, which come out of `need`
    // (the tier keeps it free), and the pool's first pages
    c.kv_full = sz.pool;
    c.kv_per_token = sz.kv_per_token;
    p.host.pinned += sz.kv_host_bytes;
    const core::ExpertTier::Reserve r = tier_reserve(sz);

    model::TierAsk t;
    if (p.why.empty() && req.kv_floor != 0) {
        const uint64_t slot_fixed = slot_bytes(g, mtp, sz.verify_rows) > (64ull << 20)
                                        ? slot_bytes(g, mtp, sz.verify_rows) - (64ull << 20)
                                        : 0;
        const uint64_t after = c.reserve + (sz.need > sz.cells ? sz.need - sz.cells : 0);
        const core::KvFloorShape shape =
            kv_floor_shape("", g, kv, mtp, sz.slots, want, sz.resident, slot_fixed, after, 2ull << 20);
        const uint64_t budget = std::max(sz.pool, shape.plan.bytes(req.kv_floor));
        c.kv_full = budget;
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, available, budget, 0, 0}}, laid);
        if (p.why.empty()) {
            model::lay_kv_floor(c, laid[0], &t);
            t.caches = sz.cells;
        }
    }
    for (const ExpertLayer& e : experts) t.blob.push_back(e.blob_bytes);
    t.n_expert = g.n_expert;
    t.top_k = g.n_used;
    t.copies = r.copies;
    t.homes = r.homes;
    t.per_off = r.per_off;
    t.beside_homes = r.beside_homes;
    t.modules = r.modules;
    if (t.caches == 0) t.caches = r.caches;
    t.vram_floor = c.reserve;
    t.cap = req.expert_cache > 0 ? req.expert_cache / layers : -1;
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
    model::plan_tier_card(c, t, layers, "mistral5: not enough device memory for the expert tier", p,
                          req.gpus.mode == program::GpuMode::Peer ? &peers : nullptr);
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
