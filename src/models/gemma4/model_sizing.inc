// src/models/gemma4/model_sizing.inc - VRAM and pool sizing helpers extracted from model.cpp.
#pragma once

namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4 = 40;
constexpr int kTypeF8 = 44;
constexpr int kTypeNvfp4Planes = 45;
// what each session needs beside its caches (its graphs and staging), and what the card keeps free for the kernels'
// modules and the driver
constexpr uint64_t kSessionFixed = 96 * kMiB;
constexpr uint64_t kCardSpare = (uint64_t) models::kGemma4Reserve.mib * kMiB;   // the default reserve
// with the KV pool: what a session keeps beside the pool (the drafter's chain buffers, the sampling buffers)
constexpr uint64_t kSessionOwn = 16 * kMiB;

KvType parse_kv(const std::string& s) {
    return s == "nvfp4" ? KvType::F4 : s == "fp8" ? KvType::F8 : KvType::F16;
}
const char* kv_name(KvType t) {
    return t == KvType::F4 ? "nvfp4" : t == KvType::F8 ? "fp8" : "fp16";
}

uint64_t layer_cache_bytes(const Geometry& g, int l, int64_t context, KvType kv) {
    const LayerShape s = g.shape(l);
    const uint64_t cell = (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv) * (s.one ? 1 : 2);
    return cell * (s.window > 0 ? (uint64_t) s.window + kChunk : (uint64_t) context);
}

bool read_gemma4_room(uint64_t card_spare, uint64_t vision_room, VramRoom& out, std::string& err) {
    size_t avail_b = 0, raw_b = 0, total_b = 0;
    cudaError_t e = basalt::core::gpu_mem_info_after_reserve((size_t) card_spare, &avail_b, &total_b);
    if (e == cudaSuccess && avail_b == 0) e = basalt::core::gpu_mem_info(&raw_b, &total_b);
    if (e != cudaSuccess) {
        err = "cannot read free device memory: " + basalt::core::cuda_error_text(e);
        (void) cudaGetLastError();
        return false;
    }
    out = compute_vram_room(avail_b, raw_b, card_spare, vision_room);
    return true;
}

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, KvType kv) {
    uint64_t caches = 0;
    for (int l = 0; l < g.n_layers; ++l) caches += layer_cache_bytes(g, l, context, kv);
    return caches + kSessionFixed + (uint64_t) kRows * (uint64_t) g.n_vocab * 4;
}

bool pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap) {
    full.clear();
    ring.clear();
    ring_cap = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        const uint64_t cell = (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv);
        std::vector<uint64_t>& to = s.window > 0 ? ring : full;
        to.push_back(cell);
        if (!s.one) to.push_back(cell);
        if (s.window > 0) {
            if (ring_cap != 0 && ring_cap != (int64_t) s.window + kChunk) return false;
            ring_cap = (int64_t) s.window + kChunk;
        }
    }
    return true;
}

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter) {
    return (uint64_t) kRows * g.n_vocab * 4 + (drafter ? (uint64_t) kRows * g.n_embd * 4 : 0) + 1024;
}

core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, bool drafter, int64_t context, int sessions, uint64_t gran) {
    const Geometry& g = pack.geo;
    std::vector<uint64_t> full, ring;
    int64_t ring_cap = 0;
    pool_cells(g, kv, full, ring, ring_cap);
    const auto stride = [](const std::vector<uint64_t>& v) {   // add_cells: each cache at a 16-byte offset
        uint64_t n = 0;
        for (const uint64_t c : v) n += (c + 15) & ~(uint64_t) 15;
        return n;
    };
    const uint64_t fixed = pool_fixed_bytes(g, drafter), full_b = stride(full), ring_b = stride(ring);
    core::KvFloorShape s;
    s.plan.slots = std::max(sessions, 1);
    s.plan.context = context;
    s.plan.conv = [=](int64_t p) {
        return core::kv_pages(fixed, gran) + core::kv_pages((uint64_t) std::min(p, context) * full_b, gran) +
               core::kv_pages((uint64_t) std::min(p, ring_cap) * ring_b, gran);
    };
    if (g.moe()) {   // the tier's least: top-k slots in every layer beside a prompt's staging of every expert (open_tier with no homes)
        core::ExpertTierSpec ls;
        ls.top_k = g.n_used;
        uint64_t slot = 0;
        for (const ExpertLayer& el : pack.experts) {
            core::ExpertTierSpec::Layer lay;
            lay.blob_bytes = el.blob_bytes;
            ls.layers.push_back(lay);
            slot = std::max<uint64_t>(slot, (el.blob_bytes + 255) / 256 * 256);
        }
        core::ExpertTier::Reserve lr;
        lr.copies = 2 * (uint64_t) g.n_expert * slot;
        s.after = core::ExpertTier::least_free(ls, lr);
    }
    return s;
}

void mlp_workspace(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, size_t& partial, size_t& tickets) {
    namespace wg = basalt::kernels::wgemm;
    partial = tickets = 0;
    if (!mlp_nvfp4) return;
    wg::Call gu;   // the gate and up products in one call, then the down product
    gu.fmt = wg::Format::Nvfp4;
    gu.K = g.n_embd;
    gu.m[0].rows = gu.m[1].rows = n_ff_pad;
    gu.n = 2;
    wg::Call dn;
    dn.fmt = wg::Format::Nvfp4;
    dn.K = n_ff_pad;
    dn.m[0].rows = g.n_embd;
    for (const wg::Call* c : {&gu, &dn}) {
        size_t p = 0, t = 0;
        wg::workspace_need(*c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    }
}

uint64_t shared_bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, int sessions) {
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t qmax = (uint64_t) g.n_head * std::max(g.hd_swa, g.hd_full);
    const auto rowbuf = [&](uint64_t R) { return R * (4 * E + 3 * qmax + 3 * (uint64_t) n_ff_pad) * 4; };
    const auto experts = [&](uint64_t R) { return g.moe() ? R * (uint64_t) g.n_used * (E * 4 + (uint64_t) g.n_ff_exp * 16) + (64ull << 20) : 0; };
    const uint64_t attn = attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)) * 4;   // (in groups of kRows rows)
    size_t ws_p = 0, ws_t = 0;
    mlp_workspace(g, n_ff_pad, mlp_nvfp4, ws_p, ws_t);
    // batch windows of the sessions' rows (window_rows: up to kBatchRows) and a decode window's rows for a short prompt
    // piece read beside them (no head); one session runs no batch window: neither their logits nor the scratch beside them
    const uint64_t R = (uint64_t) window_rows(sessions, true);
    const bool windows = sessions > 1;
    const uint64_t side = windows ? rowbuf(kRows) + experts(kRows) + attn + (ws_p + ws_t) * 4 : 0;
    return rowbuf(R) + experts(R) + attn + side + (ws_p + ws_t) * 4 + (windows ? R * (uint64_t) g.n_vocab * 4 : 0) + 256 * kMiB +
           PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8);
}

Gemma4Model::Gemma4Model() = default;

ExpertRoom Gemma4Model::expert_room() const {
    ExpertRoom r;
    for (const ExpertLayer& el : pack_.experts) {
        const uint64_t slot = (el.blob_bytes + 255) / 256 * 256;   // the tier's slots are 256-byte aligned
        r.one_each += slot;
        r.slot = std::max(r.slot, slot);
    }
    return r;
}

