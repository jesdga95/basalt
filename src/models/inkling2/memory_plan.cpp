// src/models/inkling2/memory_plan.cpp - the bytes an Inkling 2 start places, from the pack alone: the layer split's shares
// and the dry run of a start (memory_plan.hpp), which sizes plan()'s weights from the pack's tensor table, the slots and the
// least KV pool beside them, the experts that leave for RAM (plan_spill), and gpu-mode peer's deal or the layer split's cut.
#include "models/inkling2/sizing.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/model_internal.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/spill.hpp"

#include <algorithm>

namespace basalt::models::inkling2 {

uint64_t driver_floor() { return (platform::gpu_memory_pages() ? 256 : 128) * kMiB; }

bool trunk_bf16(const Pack& pack) {
    const TensorRef* probe = pack.find("blk.0.attn_q.weight");
    return probe != nullptr && probe->type == kTypeBF16;
}

uint64_t layer_dense_bytes(const Pack& pack, bool bf16_trunk) {
    const int64_t n_embd = pack.geo.n_embd;
    return (uint64_t) kProj * kQ8Row + (uint64_t) n_embd * (3072 / 32 * 34) + prefill::q8::scale_plane_bytes(kProjQ, n_embd) +
           2 * prefill::q8::scale_plane_bytes(kProjKV, n_embd) + prefill::q8::scale_plane_bytes(n_embd, 3072) +
           (bf16_trunk ? (uint64_t) kProj * (uint64_t) n_embd * 2 : 0);
}

namespace {

// A layer's caches of one visit on the split's card: a sliding-window visit's rings in every slot; a full visit's cells in
// the card's KV pool, at least one slot at the whole context or every slot at one granule.
uint64_t split_visit_kv(const Geometry& g, int l, int64_t want, uint64_t n_sess, bool fp8, bool int8, bool nvfp4, uint64_t gran) {
    const uint64_t cells = (uint64_t) kKvHeads * kv_cache_row_bytes(fp8, int8, nvfp4) * (uint64_t) want;
    const uint64_t full = (cells + gran - 1) / gran * gran;
    return g.swa[(size_t) l] ? visit_cache_bytes(g, l, want, fp8, int8, nvfp4) * n_sess : 2 * std::max(full, n_sess * gran);
}

std::vector<int> layer_visits(const Geometry& g) {
    std::vector<int> visits((size_t) g.n_layers, 0);
    for (const Visit& v : g.visits) ++visits[(size_t) v.layer];
    return visits;
}

}  // namespace

uint64_t drafter_bytes(const Pack& pack) {
    const std::string prefix = pack.dflash2.present ? "dflash2." : "dspark.";
    uint64_t n = 0;
    for (const auto& [name, t] : pack.tensors)
        if (name.starts_with(prefix) && name != "dspark.markov.w1.weight") n += t.bytes;   // (w1: mapped host memory)
    return n;
}

model::SplitSpec split_bytes(const Pack& pack, const model::LoadRequest& req, uint64_t gran) {
    const Geometry& g = pack.geo;
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const bool fp8 = req.kv == "fp8", int8 = req.kv == "int8", nvfp4 = req.kv == "nvfp4";
    const std::vector<int> visits = layer_visits(g);
    const uint64_t dense = layer_dense_bytes(pack, trunk_bf16(pack));
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& el = pack.experts[(size_t) l];
        s.layer.push_back((uint64_t) g.n_expert * expert_stride(el.gu_type, el.d_type, el.blob_bytes) + dense +
                          (uint64_t) visits[(size_t) l] * split_visit_kv(g, l, want, n_sess, fp8, int8, nvfp4, gran));
    }
    const uint64_t slot_rest = session_bytes(g, want, fp8, int8, nvfp4, g.n_layers, 1);   // a slot's own beyond its caches (no layer on card 1)
    s.fixed = {kCardSpare + shared_bytes(g, req.spec >= 2, true, (int) n_sess) + batch_graphs_bytes((int) n_sess) + slot_rest * n_sess +
                   (req.spec >= 2 ? drafter_bytes(pack) : 0),
               kCardSpare + shared_bytes(g, false, false, (int) n_sess) + slot_rest * n_sess};
    return s;
}

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const program::GpuMode mode = req.gpus.mode;
    if (mode != program::GpuMode::One && mode != program::GpuMode::Peer && mode != program::GpuMode::Split) {
        p.reason = "inkling2: this gpu-mode has no dry run";
        return;
    }
    if (req.gpus.diag_same) {
        p.reason = "inkling2: --diag-gpu-same has no dry run";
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
        p.reason = "inkling2: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    std::string err;
    if (!core::vmm::supported()) {
        p.reason = "inkling2: the KV pool needs virtual memory management, which this card does not offer";
        return;
    }
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const bool fp8 = ask.kv == "fp8", int8 = ask.kv == "int8", nvfp4 = ask.kv == "nvfp4";
    const uint64_t gran = core::vmm::granularity();
    const bool bf16_trunk = trunk_bf16(pack);
    const std::vector<int> visits = layer_visits(g);
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    p.experts_total = (int64_t) g.n_layers * g.n_expert;
    std::vector<uint64_t> stride;
    for (const ExpertLayer& el : pack.experts) {
        stride.push_back(expert_stride(el.gu_type, el.d_type, el.blob_bytes));
        p.experts_total_bytes += (uint64_t) g.n_expert * el.blob_bytes;
    }
    p.host.available = ask.host_available;
    // the token embedding in mapped host memory; the image encoder staged in page-locked RAM
    p.host.pinned = (uint64_t) g.n_vocab * (uint64_t) g.n_embd * 2 + (req.vision ? pack.vision.size() : 0);
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
        return;
    }
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib,
                                                                       models::kInkling2Reserve.mib, (int) (driver_floor() / kMiB));
    const uint64_t spare = reserve.how == program::VramReserve::How::Default ? kCardSpare : (uint64_t) reserve.mib * kMiB;
    const int n_sess_asked = std::max(req.sessions, 1);
    const bool drafter = req.spec >= 2;

    if (mode == program::GpuMode::Split) {
        if (ask.cards.size() != 2) {
            p.reason = "inkling2: gpu-mode split takes two cards";
            return;
        }
        model::LoadRequest r = req;
        r.max_context = want;
        r.kv = ask.kv;
        model::SplitSpec s = split_bytes(pack, r, gran);
        // the head is on the main card before the cut is taken: the room is what it leaves
        const uint64_t head = core::cuda_malloc_bytes((uint64_t) g.n_vocab * kQ8Row);
        for (size_t i = 0; i < ask.cards.size(); ++i) {
            const uint64_t held = i == 0 ? head : 0;
            s.room.push_back(ask.cards[i].free > held ? ask.cards[i].free - held : 0);
        }
        model::SplitKv kv;
        for (int l = 0; l < g.n_layers; ++l) {
            const uint64_t one = (uint64_t) visits[(size_t) l] * split_visit_kv(g, l, want, (uint64_t) n_sess_asked, fp8, int8, nvfp4, gran);
            kv.layer.push_back(one);
            kv.layer_full.push_back(one);
            kv.layer_token.push_back(g.swa[(size_t) l] ? 0 : (uint64_t) visits[(size_t) l] * 2 * kKvHeads * kv_cache_row_bytes(fp8, int8, nvfp4));
        }
        const model::SplitCut cut = model::plan_split(req.gpus, ask.cards, s, kv, p);
        // each card holds every expert of its layers; of what it holds whatever its layers, the spare is its reserve, the
        // drafter (the main card's) its weights and the rest the sessions' buffers; the head is on the main card
        for (size_t i = 0; i < p.cards.size(); ++i) {
            model::CardMemory& m = p.cards[i];
            const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : g.n_layers;
            for (int l = cut.first[i]; l < end; ++l) {
                m.experts += g.n_expert;
                m.expert_bytes += (uint64_t) g.n_expert * stride[(size_t) l];
            }
            m.experts_full = m.experts;
            const uint64_t draft = i == 0 && drafter ? drafter_bytes(pack) : 0;
            m.reserve = kCardSpare;
            m.workspace = s.fixed[i] - kCardSpare - draft;
            m.weights = m.weights - m.expert_bytes - s.fixed[i] + draft + (i == 0 ? head : 0);
        }
        return;
    }

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = spare;
    // plan()'s allocations on the main card before the context: the head (BF16 rounded to Q8_0), every layer's dense rows,
    // the F32 tensors and the loop controls' BF16 rows (each its own allocation), the drafter's weights
    c.weights = core::cuda_malloc_bytes((uint64_t) g.n_vocab * kQ8Row) +
                (uint64_t) g.n_layers * core::cuda_malloc_bytes(layer_dense_bytes(pack, bf16_trunk)) + (drafter ? drafter_bytes(pack) : 0);
    for (const auto& [name, t] : pack.tensors) {
        const bool trunk = name.starts_with("blk.") && std::stoi(name.substr(4)) < g.n_layers;
        const bool top = name == "token_embd_norm.weight" || name == "output_norm.weight" || name == "output_res_query.weight";
        if ((trunk || top) && (t.type == 0 || (t.type == kTypeBF16 && name.find("_ctrl_") != std::string::npos)))
            c.weights += core::cuda_malloc_bytes(t.bytes);
    }
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    // the context's sizing (plan()): a slot's own buffers, its rings in the pool, the least pool (one slot at the whole
    // context, or the floor), and what the slots share
    const auto ring = session_ring_bytes(g, want, fp8, int8, nvfp4, 0, 0);
    const uint64_t own = session_bytes(g, want, fp8, int8, nvfp4, 0, 0) - ring + (drafter ? dspark_session_bytes(pack) : 0);
    const auto one_at = [&](int64_t positions, uint64_t round) {
        return pool_bytes(g, positions, fp8, int8, nvfp4, round, 0, 0) + (drafter ? dspark_pool_bytes(pack, positions, round, fp8 || int8 || nvfp4) : 0);
    };
    const auto pool_at = [&](int64_t positions) { return one_at(positions, gran) + ring; };
    const core::KvFloorShape floor_shape = kv_floor_shape(g, want, fp8, int8, nvfp4, gran, 0, 0, n_sess_asked, "");
    int n_sess = n_sess_asked;
    int64_t floor_tok = req.kv_floor;   // the floor the placement is sized for (floor_fit tries smaller ones)
    const auto pool_on = [&] { return std::max(pool_at(want), core::kv_floor_size(floor_tok, n_sess, want, floor_shape.plan.conv)); };
    const auto kept = [&] { return own * (uint64_t) n_sess + shared_bytes(g, drafter, true, n_sess) + batch_graphs_bytes(n_sess) + spare; };
    // every expert as load_experts maps it, each layer's range rounded to the granule past what the products read beyond it
    uint64_t full = 0;
    std::vector<uint64_t> resident;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& el = pack.experts[(size_t) l];
        const uint64_t past = std::max<uint64_t>(16, std::max(prefill::mmq::read_past_bytes(el.gu_type, g.n_embd),
                                                              prefill::mmq::read_past_bytes(el.d_type, g.n_ff_exp)));
        resident.push_back(((uint64_t) g.n_expert * stride[(size_t) l] + past + gran - 1) / gran * gran);
        full += resident.back();
    }
    const auto short_now = [&] {
        const uint64_t need = full + kept() + pool_on() + vmm_margin(pool_on());
        return need > free_b ? need - free_b : 0;
    };
    const int64_t keep = req.expert_cache > 0 ? req.expert_cache : -1;
    const std::vector<std::pair<int32_t, int32_t>> rank;
    const auto fits = [&](int n) {
        n_sess = n;
        if (short_now() == 0) return true;
        SpillPlan probe;
        std::string e;
        return plan_spill(g.n_layers, g.n_expert, stride, gran, rank, short_now(), keep, probe, e, visits, resident);
    };
    // the start's floor refusal beside `slots` slots (floor_fit: the largest count the experts' spill makes room for)
    const auto floor_refusal = [&](int slots) {
        core::KvFloorShape shape = floor_shape;
        shape.plan.slots = slots;
        const int64_t fit = floor_fit(shape, [&](int64_t count) { return floor_tok = count, fits(slots); });
        floor_tok = req.kv_floor;
        n_sess = slots;
        return floor_fit_refusal(req.kv_floor, shape, fit);
    };
    if (n_sess_asked > 1 && !fits(n_sess_asked)) {   // the most slots that fit beside one conversation of the whole context
        int lo = 1, hi = n_sess_asked - 1;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (fits(mid)) lo = mid;
            else hi = mid - 1;
        }
        n_sess = lo;
        // a floor is never cut with the slots: one that would hold less on fewer slots is refused for the slots asked
        if (req.kv_floor != 0 && core::kv_floor_size(req.kv_floor, lo, want, floor_shape.plan.conv) <
                                     core::kv_floor_size(req.kv_floor, n_sess_asked, want, floor_shape.plan.conv))
            p.why = floor_refusal(n_sess_asked);
    }
    SpillPlan spill;
    const uint64_t short_b = short_now();
    c.workspace = shared_bytes(g, drafter, true, n_sess) + batch_graphs_bytes(n_sess) + own * (uint64_t) n_sess;
    c.kv = pool_on();
    c.kv_per_token = one_at(2, 1) - one_at(1, 1);
    c.runtime = vmm_margin(pool_on());
    if (!p.why.empty()) {
    } else if (c.weights > c.free) {
        p.why = "inkling2: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if ((short_b > 0 || keep >= 0) &&
               !plan_spill(g.n_layers, g.n_expert, stride, gran, rank, short_b, keep, spill, err, visits, resident)) {
        // a floor that the context alone does not need: its own refusal
        p.why = req.kv_floor != 0 && core::kv_floor_size(req.kv_floor, n_sess, want, floor_shape.plan.conv) > pool_at(want)
                    ? floor_refusal(n_sess)
                    : "inkling2: " + err + " (--max-context " + std::to_string(want) + ")";
    }
    if (spill.any()) {
        c.expert_bytes = spill.device;
        c.experts = p.experts_total - spill.spilled;
    } else if (p.why.empty()) {
        c.expert_bytes = full;
        c.experts = p.experts_total;
    }
    // the pool takes what is left beside the experts: every slot at the whole context when it fits
    const uint64_t used = c.weights + c.workspace + c.reserve + c.expert_bytes + c.runtime;
    c.kv_full = std::max(c.kv, std::min((uint64_t) n_sess * pool_at(want), c.free > used ? c.free - used : 0));
    c.experts_full = c.experts;
    p.cards.push_back(c);
    if (!p.why.empty()) return;
    int64_t on_card = c.experts;
    if (mode == program::GpuMode::Peer) {
        if (!spill.any()) {
            p.why = "gpu-mode peer: " + (ask.cards.size() > 1 ? req.gpus.cards[1].label : std::string("the second card")) +
                    " would hold nothing: the main card holds every expert; use gpu " + std::to_string(req.gpus.cards[0].index);
            return;
        }
        model::PeerSpec s;
        s.deal = model::PeerDeal::Experts;
        const size_t n_ram = spill.ram.size();
        for (size_t i = 0; i < n_ram; ++i) {
            const ExpertLayer& el = pack.experts[(size_t) spill.ram[peer_ram_index(n_ram, i)].first];
            s.unit.push_back(expert_stride(el.gu_type, el.d_type, el.blob_bytes, kPeerSlotAlign));
        }
        s.reserve = prompt_bytes(g) + kPeerSpare;
        std::vector<uint64_t> keep_b(ask.cards.size(), 0);
        for (size_t i = 1; i < ask.cards.size(); ++i) keep_b[i] = core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff_exp);
        const model::PeerPlacement d = model::plan_peers(req.gpus, ask.cards, s, keep_b, p);
        for (int64_t h : d.held) on_card += h;
    }
    p.host.experts = p.experts_total - on_card;
    for (const auto& [l, e] : spill.ram) p.host.expert_bytes += stride[(size_t) l];
    if (p.why.empty() && ask.host_available && p.host.expert_bytes > ask.host_available)
        p.why = "inkling2: spilled experts need " + std::to_string(p.host.expert_bytes >> 20) +
                " MiB of page-locked RAM but only " + std::to_string(ask.host_available >> 20) +
                " MiB of physical memory are available";
}

}  // namespace basalt::models::inkling2
