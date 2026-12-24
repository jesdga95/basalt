// src/models/museglimmer/placement.cpp - single-card NVFP4 layer slab packing and embedding placement decisions, and the workspace of the
// decode products.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

namespace basalt::models::museglimmer {
namespace {

constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;

uint64_t align4k(uint64_t n) { return (n + 4095ull) & ~4095ull; }

int parse_blk_layer(const std::string& name) {
    if (!name.starts_with("blk.")) return -1;
    int l = 0;
    size_t i = 4;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        l = l * 10 + (name[i] - '0');
        ++i;
    }
    return (i > 4 && i < name.size() && name[i] == '.') ? l : -1;
}

bool is_layer_nvfp4_proj_weight(const std::string& name) {
    return name.ends_with(".attn_qgkv.weight") || name.ends_with(".attn_output.weight") ||
           name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") ||
           name.ends_with(".ffn_down.weight");
}

}  // namespace

LayerSlab make_layer_slab(const Geometry& g) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const uint64_t b_qgkv = (uint64_t) nvfp4p::bytes(2 * qd + 2 * kd, E);
    const uint64_t b_o    = (uint64_t) nvfp4p::bytes(E, qd);
    const uint64_t b_gate = (uint64_t) nvfp4p::bytes(g.n_ff, E);
    const uint64_t b_up   = (uint64_t) nvfp4p::bytes(g.n_ff, E);
    const uint64_t b_down = (uint64_t) nvfp4p::bytes(E, g.n_ff);
    LayerSlab s;
    s.off_qgkv   = 0;
    s.off_o      = align4k(s.off_qgkv + b_qgkv);
    s.off_gate   = align4k(s.off_o + b_o);
    s.off_up     = align4k(s.off_gate + b_gate);
    s.off_down   = align4k(s.off_up + b_up);
    s.slab_bytes = align4k(s.off_down + b_down);
    return s;
}

bool layer_nvfp4_packable(const Pack& pack, int l) {
    if (pack.mx8) return false;
    const std::string b = "blk." + std::to_string(l) + ".";
    for (const char* s : {"attn_qgkv.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
        const TensorRef* t = pack.find(b + s);
        if (!t || t->type != kTypeNvfp4Planes) return false;
    }
    return true;
}

std::vector<uint64_t> packed_layer_weight_bytes(const Pack& pack) {
    const Geometry& g = pack.geo;
    const LayerSlab slab = make_layer_slab(g);
    std::vector<uint64_t> per_layer((size_t) g.n_layers, 0);
    std::vector<bool> packed((size_t) g.n_layers, false);
    for (int l = 0; l < g.n_layers; ++l) {
        if (layer_nvfp4_packable(pack, l)) {
            packed[(size_t) l] = true;
            per_layer[(size_t) l] += core::cuda_malloc_bytes(slab.slab_bytes);
        }
    }
    for (const auto& [name, t] : pack.tensors) {
        const int l = parse_blk_layer(name);
        if (l < 0 || l >= g.n_layers) continue;
        if (name.ends_with(".ffn_up.input_scale")) continue;   // prompt path reads gate's for both
        if (packed[(size_t) l] && t.type == kTypeNvfp4Planes && is_layer_nvfp4_proj_weight(name)) continue;
        per_layer[(size_t) l] += core::cuda_malloc_bytes(t.type == kTypeBF16 ? t.bytes * 2 : t.bytes);
    }
    return per_layer;
}

uint64_t packed_card_weight_bytes(const Pack& pack, const model::LoadRequest& req, int64_t want) {
    const Geometry& g = pack.geo;
    uint64_t w = 0;
    for (const uint64_t lb : packed_layer_weight_bytes(pack)) w += lb;
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("dflash.") || name.starts_with("v.")) continue;   // drafter below; vision staged in RAM
        const int l = parse_blk_layer(name);
        if (l >= 0 && l < g.n_layers) continue;   // counted in packed_layer_weight_bytes
        if (t.type == kTypeBF16) {
            w += core::cuda_malloc_bytes(t.bytes * 2);
            continue;
        }
        if (name.ends_with(".ffn_up.input_scale")) continue;
        w += core::cuda_malloc_bytes(t.bytes);
    }
    if (req.draft && g.draft.layers > 0) w += drafter_card_bytes(pack);
    w += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    return w;
}

SingleCardPlacement decide_single_card_placement(const Pack& pack, uint64_t packed_weights, uint64_t workspace,
                                                 uint64_t reserve, uint64_t conv, uint64_t free_vram,
                                                 bool vram_known, std::optional<uint64_t> host_pinnable) {
    SingleCardPlacement out;
    out.gpu_weights = packed_weights;
    out.workspace = workspace;
    out.reserve = reserve;
    out.conv = conv;
    const uint64_t need = out.workspace + out.reserve + out.conv;
    const bool tight = vram_known && (out.gpu_weights > free_vram || need > free_vram - out.gpu_weights);
    if (tight && !pack.mx8) {
        if (const TensorRef* te = pack.find("token_embd.weight"); te && te->type == kTypeNvfp4Planes) {
            const uint64_t embd_vram = core::cuda_malloc_bytes(te->bytes);
            if (out.gpu_weights >= embd_vram && (!host_pinnable.has_value() || *host_pinnable >= te->bytes)) {
                out.gpu_weights -= embd_vram;
                out.host_embedding = te->bytes;
                out.map_embd_host = true;
            }
        }
    }
    return out;
}

void window_workspace(const Geometry& g, size_t& partial, size_t& tickets, bool mx8) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    wg::Call c[6];
    for (wg::Call& x : c) x.fmt = wg::Format::Nvfp4;
    c[0].K = E, c[0].m[0].rows = 2 * qd + 2 * kd;                               // the stacked attention projections
    c[1].K = qd, c[1].m[0].rows = E;                                            // the output projection
    c[2].K = E, c[2].m[0].rows = c[2].m[1].rows = g.n_ff, c[2].n = 2, c[2].epi = wg::Epilogue::SwiGLU;   // gate and up
    c[3].K = g.n_ff, c[3].m[0].rows = E;                                        // down
    c[4].K = E, c[4].m[0].rows = g.vocab_rows();                                // the head
    if (g.adapter_rank > 0) c[5].K = E, c[5].m[0].rows = g.n_ff;                // gate or up alone, before an adapter's step
    size_t p = 0, t = 0;
    if (!mx8) {   // an 8-bit pack's text products are not window_gemm's
        for (const wg::Call& x : c) {
            if (x.K == 0) continue;
            wg::workspace_need(x, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
        if (g.n_head % 2 == 0 && g.n_kv % 2 == 0 && g.n_ff % 2 == 0) {
            wg::Call tp[4];
            for (wg::Call& x : tp) x.fmt = wg::Format::Nvfp4, x.rounds = true;
            tp[0].K = E, tp[0].m[0].rows = qd + kd;
            tp[1].K = qd / 2, tp[1].m[0].rows = E;
            tp[2].K = E, tp[2].m[0].rows = tp[2].m[1].rows = g.n_ff / 2, tp[2].n = 2, tp[2].epi = wg::Epilogue::SwiGLU;
            tp[3].K = g.n_ff / 2, tp[3].m[0].rows = E;
            for (const wg::Call& x : tp) {
                size_t p = 0, t = 0;
                wg::workspace_need(x, p, t);
                partial = std::max(partial, p);
                tickets = std::max(tickets, t);
            }
        }
    }
    const DraftGeometry& d = g.draft;
    if (d.layers == 0) return;
    wg::Call h = c[4];
    if (const int64_t r0 = draft_head_rows0(g); r0 > 0)   // [tensor] each card's rows of the drafts' head
        for (const int64_t rows : {r0, g.vocab_rows() - r0}) {
            h.m[0].rows = rows;
            wg::workspace_need(h, p, t);
            partial = std::max(partial, p);
            tickets = std::max(tickets, t);
        }
    // the drafter's products (drafter.cpp): a tap's block of fc, q k v, o, gate and up, down, k v of the context, the
    // convolutions' kernel projections and the selector's (BF16)
    const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
    wg::Call dc[9];
    for (wg::Call& x : dc) x.fmt = wg::Format::Nvfp4;
    dc[0].K = E, dc[0].m[0].rows = E;
    dc[1].K = E, dc[1].m[0].rows = dq, dc[1].m[1].rows = dc[1].m[2].rows = dk, dc[1].n = 3;
    dc[2].K = dq, dc[2].m[0].rows = E;
    dc[3].K = E, dc[3].m[0].rows = dc[3].m[1].rows = d.n_ff, dc[3].n = 2, dc[3].epi = wg::Epilogue::SwiGLU;
    dc[4].K = d.n_ff, dc[4].m[0].rows = E;
    dc[5].fmt = wg::Format::Bf16, dc[5].K = E, dc[5].m[0].rows = 4 * E / d.conv_group;
    dc[6].fmt = wg::Format::Bf16, dc[6].K = E, dc[6].m[0].rows = d.rank;
    dc[7] = dc[3], dc[8] = dc[4];
    if (draft_mlp_shared(g)) dc[7].m[0].rows = dc[7].m[1].rows = d.n_ff / 2, dc[8].K = d.n_ff / 2;   // [tensor] a card's half
    for (const wg::Call& x : dc) {
        wg::workspace_need(x, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, int64_t context, int sessions, bool drafter, int rows,
                                  uint64_t gran, int l0, int l1, bool main, bool kv_host_vmm, int resident_globals,
                                  int n_kv_override) {
    const Geometry& g = pack.geo;
    std::vector<uint64_t> full, ring;
    int64_t ring_cap = 0;
    pool_cells(g, kv, full, ring, ring_cap, l0, l1, n_kv_override);
    const auto stride = [](const std::vector<uint64_t>& v) {   // add_cells: each cache at a 16-byte offset
        uint64_t n = 0;
        for (const uint64_t c : v) n += (c + 15) & ~(uint64_t) 15;
        return n;
    };
    uint64_t full_b = 0;
    if (resident_globals >= 0) {
        const size_t keep = std::min<size_t>((size_t) resident_globals * 2, full.size());
        for (size_t i = 0; i < keep; ++i) full_b += (full[i] + 15) & ~(uint64_t) 15;
    } else if (!kv_host_vmm) {
        full_b = stride(full);
    }
    const uint64_t fixed = main ? pool_fixed_bytes(g, drafter, rows) : 0, ring_b = stride(ring);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * full_b, gran) +
               core::kv_pages((uint64_t) std::min(p, ring_cap) * ring_b, gran);
    };
    return s;
}

int assign_host_vmm_layers(const Pack& pack, int64_t want, KvType kv, bool has_drafter, int verify_rows,
                           uint64_t gran, int n_sess, uint64_t free_b, uint64_t one_conv, int64_t kv_floor,
                           bool kv_host_vmm, bool kv_host_vmm_auto, std::vector<uint8_t>& host_vmm_layer,
                           core::KvFloorShape& floor_shape, std::vector<core::KvFloorShape>& floor_shapes,
                           uint64_t& floor_extra, std::string& err) {
    const Geometry& g = pack.geo;
    host_vmm_layer.assign((size_t) g.n_layers, 0);
    err.clear();
    if (!kv_host_vmm) return 0;
    int total_globals = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) ++total_globals;

    const uint64_t base_conv = floor_shape.plan.conv(want);
    int vram_globals = 0;
    if (kv_host_vmm_auto) {
        constexpr uint64_t kKeepMargin = 512ull << 20;
        const uint64_t budget = free_b > one_conv + kKeepMargin ? free_b - one_conv - kKeepMargin : 0;
        const uint64_t sess = (uint64_t) std::max(n_sess, 1);
        for (int k = 1; k <= total_globals; ++k) {
            const core::KvFloorShape cand = kv_floor_shape(pack, kv, want, n_sess, has_drafter, verify_rows,
                                                           gran, 0, -1, true, /*kv_host_vmm=*/true, k);
            const uint64_t full_k = cand.plan.conv(want);
            const uint64_t one_delta = full_k > base_conv ? full_k - base_conv : 0;
            if (one_delta * sess > budget || one_conv + one_delta > free_b) break;
            std::vector<model::KvFloorLaid> laid;
            if (!model::plan_kv_floor(kv_floor, {{cand, free_b - one_conv - one_delta, UINT64_MAX, 0, full_k}}, laid).empty())
                break;
            vram_globals = k;
        }
    }
    int kept = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        if (g.swa[(size_t) l]) continue;
        if (kept < vram_globals) ++kept;
        else host_vmm_layer[(size_t) l] = 1;
    }
    if (vram_globals > 0) {
        const core::KvFloorShape mixed = kv_floor_shape(pack, kv, want, n_sess, has_drafter, verify_rows,
                                                        gran, 0, -1, true, /*kv_host_vmm=*/true, vram_globals);
        const uint64_t mixed_conv = mixed.plan.conv(want);
        const uint64_t one_delta = mixed_conv > base_conv ? mixed_conv - base_conv : 0;
        if (one_conv + one_delta > free_b) {
            err = "museglimmer: hybrid KV floor exceeds free VRAM";
            return 0;
        }
        std::vector<model::KvFloorLaid> laid;
        err = model::plan_kv_floor(kv_floor, {{mixed, free_b - one_conv - one_delta, UINT64_MAX, 0, mixed_conv}}, laid);
        if (!err.empty()) return 0;
        floor_shape = mixed;
        floor_shapes = {floor_shape};
        floor_extra = laid[0].extra;
    }
    if (kv_host_vmm_auto) {
        basalt::log::info("basalt museglimmer", "host-VMM auto: %d of %d global layers in VRAM, %d in host NUMA VMM",
                          vram_globals, total_globals, total_globals - vram_globals);
    }
    return vram_globals;
}

}  // namespace basalt::models::museglimmer
