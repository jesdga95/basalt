// src/models/museglimmer/placement.cpp - per-layer slab packing, single-card embedding placement decisions, and the workspace of the
// decode products.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"

namespace basalt::models::museglimmer {
namespace {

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

bool is_layer_proj_weight(const std::string& name) {
    return name.ends_with(".attn_qgkv.weight") || name.ends_with(".attn_output.weight") ||
           name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") ||
           name.ends_with(".ffn_gate_up.weight") || name.ends_with(".ffn_down.weight");
}

bool is_mlp_weight(const std::string& name) {
    return name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") || name.ends_with(".ffn_down.weight");
}

bool layer_proj_slab_bytes(const Pack& pack, const std::string& name, int64_t rows, int64_t K, uint64_t& bytes) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack.find(name);
    if (!t || t->bytes == 0) return false;
    if (pack.mx8) {
        bytes = mx8_bytes(rows, K);
        return t->type == kTypeMxfp8 && t->bytes == bytes;
    }
    if (t->type == kTypeNvfp4Planes) {
        const uint64_t need = (uint64_t) nvfp4p::bytes(rows, K);
        if (t->bytes != need) return false;
        bytes = need;
        return true;
    }
    int rate_n = 0;
    if (stq_pair_type(t->type, rate_n)) {
        if (t->section != "stq") return false;
        const uint64_t need = stq_pair_blob_bytes(rows, K, rate_n);
        if (t->bytes != need) return false;
        bytes = need;
        return true;
    }
    return false;
}

uint64_t conv_host_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) n += 2 * cell_bytes(g, kv, false) * (uint64_t) context;
    return n;
}

}  // namespace

bool make_layer_slab(const Pack& pack, int l, LayerSlab& out) {
    const Geometry& g = pack.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const std::string b = "blk." + std::to_string(l) + ".";
    uint64_t b_qgkv = 0, b_o = 0, b_gate = 0, b_up = 0, b_down = 0;
    if (!layer_proj_slab_bytes(pack, b + "attn_qgkv.weight", 2 * qd + 2 * kd, E, b_qgkv) ||
        !layer_proj_slab_bytes(pack, b + "attn_output.weight", E, qd, b_o) ||
        !layer_proj_slab_bytes(pack, b + "ffn_down.weight", E, g.n_ff, b_down))
        return false;
    if (pack.mx8) {
        if (!layer_proj_slab_bytes(pack, b + "ffn_gate_up.weight", 2 * (int64_t) g.n_ff, E, b_gate)) return false;
    } else if (!layer_proj_slab_bytes(pack, b + "ffn_gate.weight", g.n_ff, E, b_gate) ||
               !layer_proj_slab_bytes(pack, b + "ffn_up.weight", g.n_ff, E, b_up))
        return false;
    out.off_qgkv   = 0;
    out.off_o      = align4k(out.off_qgkv + b_qgkv);
    out.off_gate   = align4k(out.off_o + b_o);
    out.off_up     = align4k(out.off_gate + b_gate);
    out.off_down   = align4k(out.off_up + b_up);
    out.slab_bytes = align4k(out.off_down + b_down);
    return true;
}

bool make_draft_slab(const Pack& pack, DraftSlab& out) {
    out.offsets.clear();
    out.slab_bytes = 0;
    const bool halves = draft_mlp_shared(pack.geo);   // [tensor] each card loads its half of the MLPs on its own
    uint64_t off = 0;
    for (const auto& [name, t] : pack.tensors) {
        if (!name.starts_with("dflash.") || (halves && is_mlp_weight(name))) continue;
        int rate_n = 0;
        const bool stq = stq_pair_type(t.type, rate_n) && t.section == "stq";
        const bool nv = t.type == kTypeNvfp4Planes && name.ends_with(".weight");
        if ((!stq && !nv) || t.bytes == 0) continue;
        if (t.bytes > UINT64_MAX - off - 4095) return false;
        out.offsets.emplace(name, off);
        off = align4k(off + t.bytes);
    }
    out.slab_bytes = off;
    return !out.offsets.empty();
}

bool mlp_formats_mixed(const Pack& pack) {
    for (int l = 0; l < pack.geo.n_layers; ++l) {
        int stq = 0, rate_n = 0;
        for (const char* s : {".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"}) {
            const TensorRef* t = pack.find("blk." + std::to_string(l) + s);
            if (t && stq_pair_type(t->type, rate_n)) ++stq;
        }
        if (stq != 0 && stq != 3) return true;
    }
    return false;
}

std::vector<uint64_t> packed_layer_weight_bytes(const Pack& pack) {
    const Geometry& g = pack.geo;
    std::vector<uint64_t> per_layer((size_t) g.n_layers, 0);
    std::vector<bool> packed((size_t) g.n_layers, false);
    for (int l = 0; l < g.n_layers; ++l) {
        LayerSlab slab;
        if (make_layer_slab(pack, l, slab)) {
            packed[(size_t) l] = true;
            per_layer[(size_t) l] += core::cuda_malloc_bytes(slab.slab_bytes);
        }
    }
    for (const auto& [name, t] : pack.tensors) {
        const int l = parse_blk_layer(name);
        if (l < 0 || l >= g.n_layers) continue;
        if (name.ends_with(".ffn_up.input_scale")) continue;   // prompt path reads gate's for both
        int rate_n = 0;
        if (packed[(size_t) l] && (t.type == kTypeNvfp4Planes || t.type == kTypeMxfp8 || stq_pair_type(t.type, rate_n)) &&
            is_layer_proj_weight(name))
            continue;
        per_layer[(size_t) l] += core::cuda_malloc_bytes(t.type == kTypeBF16 ? t.bytes * 2 : t.bytes);
    }
    return per_layer;
}

uint64_t drafter_card_bytes(const Pack& pack) {
    uint64_t n = 0;
    DraftSlab slab;
    const bool packed = make_draft_slab(pack, slab);
    if (packed) n += core::cuda_malloc_bytes(slab.slab_bytes);
    for (const auto& [name, t] : pack.tensors) {
        if (!name.starts_with("dflash.")) continue;
        if (packed && slab.offsets.contains(name)) continue;
        n += core::cuda_malloc_bytes(t.type == kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
    }
    return n;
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

void SingleCardPlacement::try_map_embedding(const TensorRef& table, std::optional<uint64_t> host_pinnable) {
    const uint64_t embd_vram = core::cuda_malloc_bytes(table.bytes);
    if (map_embd_host || gpu_weights < embd_vram || (host_pinnable && *host_pinnable < table.bytes)) return;
    gpu_weights -= embd_vram;
    host_embedding = table.bytes;
    map_embd_host = true;
}

void SingleCardPlacement::try_map_draft_selectors(const Pack& pack, std::optional<uint64_t> host_pinnable) {
    if (map_draft_selectors_host) return;
    const TensorRef* pred = pack.find("dflash.selector.pred");
    const TensorRef* succ = pack.find("dflash.selector.succ");
    if (!pred || !succ || pred->type != kTypeBF16 || succ->type != kTypeBF16 ||
        pred->shape.size() != 2 || succ->shape.size() != 2)
        return;
    const uint64_t host_bytes = pred->bytes + succ->bytes;
    const uint64_t vram_bytes = core::cuda_malloc_bytes(pred->bytes) + core::cuda_malloc_bytes(succ->bytes);
    const uint64_t used_pins = host_embedding + host_draft_selectors;
    if (gpu_weights < vram_bytes) return;
    if (host_pinnable && (*host_pinnable < used_pins || *host_pinnable - used_pins < host_bytes)) return;
    gpu_weights -= vram_bytes;
    host_draft_selectors = host_bytes;
    map_draft_selectors_host = true;
}

bool embedding_spill_fits(uint64_t table_bytes, uint64_t one_conv, uint64_t free_vram, bool has_scale) {
    // Only NVFP4 keeps a separate device scale when the table moves to host.
    const uint64_t scale = has_scale ? core::cuda_malloc_bytes(sizeof(float)) : 0;
    if (free_vram < one_conv || free_vram - one_conv < scale) return false;
    return core::cuda_malloc_bytes(table_bytes) > free_vram - one_conv - scale;
}

SingleCardPlacement decide_single_card_placement(const Pack& pack, uint64_t packed_weights, uint64_t workspace,
                                                 uint64_t reserve, uint64_t conv, uint64_t free_vram,
                                                 bool vram_known, std::optional<uint64_t> host_pinnable,
                                                 bool draft) {
    SingleCardPlacement out;
    out.gpu_weights = packed_weights;
    out.workspace = workspace;
    out.reserve = reserve;
    out.conv = conv;
    const uint64_t need = out.workspace + out.reserve + out.conv;
    const auto is_tight = [&] {
        return vram_known && (out.gpu_weights > free_vram || need > free_vram - out.gpu_weights);
    };
    if (is_tight()) {
        const TensorRef* te = pack.find("token_embd.weight");
        if (te && te->type == (pack.mx8 ? kTypeMxfp8 : kTypeNvfp4Planes)) out.try_map_embedding(*te, host_pinnable);
    }
    if (draft && pack.geo.draft.layers > 0 && is_tight()) out.try_map_draft_selectors(pack, host_pinnable);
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

uint64_t conv_bytes(const Geometry& g, int64_t context, KvType kv, bool drafter, int rows, bool kv_host_vmm) {
    uint64_t n = pool_fixed_bytes(g, drafter, rows);
    for (int l = 0; l < g.n_layers; ++l) {
        if (kv_host_vmm && !g.swa[(size_t) l]) continue;
        n += 2 * cell_bytes(g, kv, g.swa[(size_t) l]) * (g.swa[(size_t) l] ? (uint64_t) ring_cells(g) : (uint64_t) context);
    }
    return n;
}

bool staging_fits(uint64_t need, uint64_t free_b, const core::KvFloorPlan& plan, int64_t floor) {
    if (need > free_b) return false;
    if (floor == 0) return true;
    const uint64_t bytes = plan.bytes(floor), held = plan.conv(plan.context);
    return bytes <= held || bytes - held <= free_b - need;
}

int global_layers(const Geometry& g) {
    int n = 0;
    for (int l = 0; l < g.n_layers; ++l) n += g.swa[(size_t) l] ? 0 : 1;
    return n;
}

bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv) {
    const size_t kd = (size_t) g.n_kv * g.hd;
    const size_t min_b = host_vmm_alias_bytes(g, context, kv);
    const size_t min_floats = (min_b + sizeof(float) - 1) / sizeof(float);
    const size_t stage_bytes =
        std::max({(size_t) g.chunk * (size_t) g.n_embd, ((size_t) context * kd + 1) / 2, min_floats}) * sizeof(float);
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b <= stage_bytes;
}

SingleCardPlacement plan_single_card_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv,
                                               uint64_t free_vram, bool vram_known, std::optional<uint64_t> host_pinnable,
                                               uint64_t adapter_bytes) {
    const Geometry& g = pack.geo;
    const bool drafter = req.draft && g.draft.layers > 0;
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kMuseglimmerReserve.mib, 0);
    const int64_t stage_cells = kv_host_vmm ? want : 0;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const int rows = verify_rows(pack, req, false);
    const uint64_t packed_w = packed_card_weight_bytes(pack, req, want) + adapter_bytes;
    const uint64_t res_b = (uint64_t) reserve.mib * kMiB + vision_room(pack, req.vision, drafter, stage_cells);
    const uint64_t conv_b = kSessionOwn + conv_bytes(g, want, kv, drafter, rows, kv_host_vmm);
    int alloc_slots = 0;
    if (kv_host_vmm) {
        if (n_sess == 1 && prompt_aliases_two(g, want, kv)) {
            alloc_slots = 0;
        } else {
            const uint64_t free_b0 = vram_known && free_vram > packed_w ? free_vram - packed_w : 0;
            const core::KvFloorShape shape = kv_floor_shape(pack, kv, want, (int) n_sess, drafter, rows,
                                                            core::vmm::supported() ? core::vmm::granularity() : 0, 0, -1, true, kv_host_vmm);
            const uint64_t need2 = shared_bytes(g, want, kv, (int) n_sess, drafter, pack.stq_trunk(), pack.mx8, rows, kv_host_vmm, 2,
                                                false, false, pack.stq_drafter(), pack.drafter_blas) + res_b + conv_b;
            alloc_slots = staging_fits(need2, free_b0, shape.plan, req.kv_floor) ? 2 : (n_sess == 1 ? 0 : 1);
        }
    }
    std::optional<uint64_t> embd_pinnable = host_pinnable;
    if (kv_host_vmm && embd_pinnable.has_value()) {
        const uint64_t kv_host_b = n_sess * conv_host_bytes(g, want, kv);
        *embd_pinnable = *embd_pinnable > kv_host_b ? *embd_pinnable - kv_host_b : 0;
    }
    return decide_single_card_placement(
        pack,
        packed_w,
        shared_bytes(g, want, kv, (int) n_sess, drafter, pack.stq_trunk(), pack.mx8, rows, kv_host_vmm, alloc_slots, false, false,
                     pack.stq_drafter(), pack.drafter_blas),
        res_b,
        conv_b,
        free_vram,
        vram_known,
        embd_pinnable,
        allow_selector_offload(req));
}

static uint64_t auto_attach_margin(int slots) { return slots > 1 ? kAutoUncounted : 0; }

// `--kv-resident auto` on one card is placed as `--kv-resident 0` is, every cell in VRAM: token_embd leaves the card before
// any global layer does. What the check after it counts past that placement (the window graphs, the pool's page rounding,
// an image encoder's modules past their estimate) comes off the free bytes, or a card short of it alone would keep the
// embedding and spill layers.
SingleCardPlacement plan_auto_placement(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, uint64_t free_vram,
                                        bool vram_known, std::optional<uint64_t> host_pinnable, uint64_t adapter_bytes) {
    const uint64_t past = kSessionGraphs + auto_attach_margin(req.sessions) + kAutoTableSlack;
    model::LoadRequest device = req;
    device.kv_host_vmm = false;
    device.kv_host_vmm_auto = true;  // size device KV while preserving the automatic placement policy
    return plan_single_card_placement(pack, device, want, kv, free_vram > past ? free_vram - past : 0, vram_known, host_pinnable,
                                      adapter_bytes);
}

int auto_chunk(const Pack& pack, const model::LoadRequest& req, int64_t want, KvType kv, uint64_t gran, int rows, uint64_t spare,
               uint64_t free_b) {
    Pack p = pack;
    const bool drafter = req.draft && p.geo.draft.layers > 0;
    const int n = std::max(req.sessions, 1);
    const auto fits = [&](int chunk) {
        p.geo.chunk = chunk;
        return device_kv_fits(kv_floor_shape(p, kv, want, n, drafter, rows, gran), req.kv_floor,
                              shared_bytes(p.geo, want, kv, n, drafter, p.stq_trunk(), p.mx8, rows, false, 0,
                                           false, false, p.stq_drafter(), p.drafter_blas),
                              spare + vision_room(p, req.vision, drafter), kSessionOwn + conv_bytes(p.geo, want, kv, drafter, rows), free_b);
    };
    // Just below the two larger chunks' thresholds, avoid the extra staging cost of host KV.
    for (int chunk : {kChunk, kSmallChunk, kMinChunk})
        if (fits(chunk)) return chunk;
    return kChunk;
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

bool device_kv_fits(const core::KvFloorShape& dev, int64_t kv_floor, uint64_t workspace, uint64_t reserve, uint64_t conv,
                    uint64_t free_b) {
    // plan()'s sum, then the pool attach() budgets: what a session keeps beside it comes off first
    const uint64_t margin = auto_attach_margin(dev.plan.slots);
    if (free_b < margin) return false;
    free_b -= margin;
    const uint64_t need = workspace + reserve + conv, held = workspace + reserve + kSessionOwn;
    const uint64_t one = dev.plan.conv(dev.plan.context);
    if (need > free_b || held + one + kSessionGraphs > free_b) return false;
    if (kv_floor == 0) return true;
    const uint64_t budget = free_b - held;
    std::vector<model::KvFloorLaid> laid;
    const auto plan_error = model::plan_kv_floor(kv_floor, {{dev, free_b - need, UINT64_MAX, 0, one}}, laid);
    if (!plan_error.empty()) return false;
    const auto attach_error = model::plan_kv_floor(
        kv_floor, {{dev, budget, budget, (uint64_t) dev.plan.slots * kSessionGraphs, 0}}, laid);
    return attach_error.empty();
}

int assign_host_vmm_layers(const Pack& pack, int64_t want, KvType kv, bool has_drafter, int verify_rows,
                           uint64_t gran, int n_sess, uint64_t free_b, uint64_t one_conv, uint64_t spare, int64_t kv_floor,
                           bool kv_host_vmm, bool kv_host_vmm_auto, std::vector<uint8_t>& host_vmm_layer,
                           core::KvFloorShape& floor_shape, std::vector<core::KvFloorShape>& floor_shapes,
                           uint64_t& floor_extra, std::string& err) {
    const Geometry& g = pack.geo;
    host_vmm_layer.assign((size_t) g.n_layers, 0);
    const uint64_t base_conv = floor_shape.plan.conv(want);
    std::vector<model::KvFloorLaid> first;
    err = model::plan_kv_floor(kv_floor, {{floor_shape, free_b - std::min(free_b, one_conv), UINT64_MAX, 0, base_conv}}, first);
    if (!err.empty()) return 0;
    floor_extra = first[0].extra;
    if (!kv_host_vmm) return 0;
    const int total_globals = global_layers(g);
    // What the prompt path wants free beside the spare to prefetch the spilled layers over the whole context.
    const uint64_t prefetch = prefetch_room(g, kv, want, spare);
    // attach()'s own check of a KV floor: every slot's cells and window graphs in what the first conversation leaves, here
    // with the prefetch planes' room beside them
    const auto attach_takes = [&](const core::KvFloorShape& s) {
        const uint64_t held = one_conv - std::min(one_conv, base_conv) + kAutoUncounted + prefetch;
        const uint64_t room = free_b > held ? free_b - held : 0;
        std::vector<model::KvFloorLaid> laid;
        return model::plan_kv_floor(kv_floor, {{s, room, room, (uint64_t) s.plan.slots * kSessionGraphs, 0}}, laid).empty();
    };
    int vram_globals = 0;
    if (kv_host_vmm_auto) {
        // The card's spare is already in one_conv. 256 MiB more are for what the start does not count (the slots' window
        // graphs, page rounding), or the prefetch's room where that is larger. That holds for one running slot: the pool of
        // several can grow into it, and the prompt path then reads the host cells directly.
        const uint64_t margin = std::max<uint64_t>(256ull << 20, prefetch);
        const uint64_t budget = free_b > one_conv + margin ? free_b - one_conv - margin : 0;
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
            if (kv_floor != 0 && !attach_takes(cand)) break;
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
    return vram_globals;
}

}  // namespace basalt::models::museglimmer
