// src/models/gemma4/model.cpp - loads a Gemma 4 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/gemma4/model.hpp"

#include "models/gemma4/experts.hpp"
#include "models/gemma4/prompt.hpp"

#include "basalt/models/gemma4/context_refusal.hpp"
#include "basalt/models/gemma4/vram_room.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/cuda_error.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace basalt::models::gemma4 {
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

// The homes a layer, h, leave the room of a prompt's staging of the other n_expert - h experts in two layers' buffers:
// h one_each + 2 (n_expert - h) slot <= what the context leaves. The tier solves the same sum from its own reading of the
// free memory (Reserve::per_off), which can come out lower than the plan's (#2120), so the staging holds what its homes
// leave off the card; it fits once the copies beside the homes give way (shrink).
bool Gemma4Model::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const ExpertRoom room = expert_room();
    const uint64_t left = free_b > need ? free_b - need : 0, all = 2 * (uint64_t) g.n_expert * room.slot;
    int64_t h = left > all && room.one_each > 2 * room.slot ? (int64_t) ((left - all) / (room.one_each - 2 * room.slot)) : 0;
    h = std::min<int64_t>(h, g.n_expert);
    // an exact --expert-cache or the diagnostic's homes cap them as the tier does
    if (req.expert_cache > 0) h = std::min<int64_t>(h, req.expert_cache / g.n_layers);
    if (req.diag_tier_vram >= 0) h = std::min<int64_t>(h, req.diag_tier_vram);
    stage_slot_ = room.slot;
    core::ExpertTierSpec s;
    s.area = "basalt gemma4";
    s.name = "gemma4";
    s.n_layers = g.n_layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.gelu = true;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.expert_mirror = req.expert_mirror;   // --expert-mirror: the file reads split over both copies
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = req.diag_tier_frozen ? 0 : (int) ((pool_spare_ + kMiB - 1) / kMiB);
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    const bool keep_homes = req.diag_tier_frozen;
    s.keep_homes = keep_homes;
    s.lend_segment = keep_homes ? 0 : (128ull << 20);
    tier_max_rows_ = gemma4::window_rows(std::max(req.sessions, 1), true);
    const size_t tier_pairs = (size_t) tier_max_rows_ * (size_t) g.n_used;
    if (cudaHostAlloc((void**) &tier_rows_, tier_pairs * g.n_embd * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) !=
        cudaSuccess) {
        cudaGetLastError();
        tier_rows_ = nullptr;
        err = "cannot pin the experts' host rows";
        return false;
    }
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    if (keep_homes) {
        res.copies = need + 2 * (uint64_t) (g.n_expert - h) * room.slot;
        res.homes = res.beside_homes = need;
    } else {
        const uint64_t attach_b = attach_bytes(pack_, n_ff_pad_, mlp_nvfp4_, ctx_, kv_, mxfp8_experts_, drafter_ != nullptr,
                                               std::max(req.sessions, 1));
        res.copies = attach_b + floor_bytes_ + kSessionOwn + kSessionGraphs;
        res.homes = need > pool_spare_ ? need - pool_spare_ : 0;
        res.modules = 128ull << 20;
        // When ExpertTier keeps card homes (not all experts fit in RAM), gemma4 does not lend or shrink ext slots
        // beside homes, so plan_ext() must leave res.homes intact for attach() and the KV pool. In copies-only mode
        // (main_card_homes == 0), reclaim() clamps to std::min(beside_homes, modules) = 128 MiB.
        res.beside_homes = res.homes > res.modules ? res.homes - res.modules : 0;
    }
    res.per_off = 2 * (uint64_t) room.slot;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = (int) (g.n_expert - tier_->main_card_homes());
    return true;
}

Gemma4Model::~Gemma4Model() {
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (clear_stream_) cudaStreamDestroy(clear_stream_);
    if (tier_rows_) cudaFreeHost(tier_rows_);
    for (void* p : dev_) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Gemma4Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back(p);
    return p;
}

float* Gemma4Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of the expected size" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Gemma4Model::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m,
                      std::string& err, bool per_row, bool nvfp4) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const TensorRef* t = pack_.find(name + ".weight");
    const int type = nvfp4 ? kTypeNvfp4Planes : kTypeF8;
    const uint64_t want = nvfp4 ? (uint64_t) nvfp4p::bytes(rows, K) : (uint64_t) rows * K;
    if (!t || t->type != type || t->bytes != want || t->shape.size() != 2 || (int64_t) t->shape[0] != K ||
        (nvfp4 && !nvfp4p::fits(rows, K))) {
        err = name + ".weight" + (t ? std::string(" is not ") + (nvfp4 ? "NVFP4_PLANES" : "F8_E4M3") + " [" + std::to_string(rows) +
                                          "][" + std::to_string(K) + "]"
                                    : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.rows = rows;
    m.K = K;
    m.fmt = nvfp4 ? basalt::kernels::wgemm::Format::Nvfp4 : basalt::kernels::wgemm::Format::F8;
    weight_bytes_ += t->bytes;
    m.scale = small(name + ".scale", per_row ? (uint64_t) rows : 1, reads, file, err);
    return m.scale != nullptr;
}

model::Result Gemma4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "gemma4: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "gemma4: " + err};
    flags_ = req;
    cudaGetDevice(&device_);
    kv_ = parse_kv(req.kv);
    const Geometry& g = pack_.geo;
    desc_.arch = "gemma4";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return {model::Status::Error, "gemma4: cannot open " + path};
    const int file = reads.file_fd(fd_);
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "gemma4: " + e}; };
    const int64_t E = g.n_embd, V = g.n_vocab;

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (or in VRAM when host pinning fails,
    // e.g. under WSL2's ~1 GiB pinned budget)
    {
        const TensorRef* t = pack_.find("token_embd.weight");
        if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) V * E * 2) return fail("token_embd.weight is not BF16 [n_embd][n_vocab]");
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        core::MappedTable embd;
        if (!core::alloc_mapped_or_vram(t->bytes, it, "basalt gemma4", "the token embedding",
                                        [&](uint64_t b) { return device_buf(b); }, embd, err))
            return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        reads.add(it);
    }
    if (!mat("output", V, E, reads, file, head_, err, true)) return fail(err);
    const TensorRef* down0 = pack_.find("blk.0.ffn_down.weight");
    mlp_nvfp4_ = down0 && down0->type == kTypeNvfp4Planes;
    if (!(output_norm_ = small("output_norm.weight", (uint64_t) E, reads, file, err))) return fail(err);
    {   // the router input's unweighted norm
        std::vector<float> one((size_t) E, 1.f);
        if (!(ones_ = (float*) device_buf((uint64_t) E * 4)) ||
            core::device_copy(ones_, one.data(), one.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the small tables");
    }
    // the rotary tables of the two layer kinds, for the longest context the model takes
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    for (int kind = 0; kind < 2; ++kind) {
        const int l = (int) (std::find(g.swa.begin(), g.swa.end(), kind == 0) - g.swa.begin()) % g.n_layers;
        const LayerShape sh = g.shape(l);
        std::vector<float> lo(rope_lo_floats(sh.hd)), hi(rope_hi_floats(sh.hd, want));
        rope_tables(sh.hd, sh.rot, kind == 0 ? g.rope_base_swa : g.rope_base, want, lo.data(), hi.data());
        float* dl = (float*) device_buf(lo.size() * 4);
        float* dh = (float*) device_buf(hi.size() * 4);
        if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the rotary tables");
        (kind == 0 ? rope_swa_ : rope_full_) = {dl, dh};
    }
    {
        const TensorRef* t = pack_.find("blk.0.ffn_down.weight");
        if (!t || t->shape.size() != 2) return fail("blk.0.ffn_down.weight is missing");
        n_ff_pad_ = (int64_t) t->shape[0];
        if (n_ff_pad_ < g.n_ff || n_ff_pad_ % 128) return fail("the MLP's padded width is not a multiple of 128 at least its width");
        if (mlp_nvfp4_ && (n_ff_pad_ % 256 || E % 256))   // the prompt's FP4 products take K in multiples of 256
            return fail("an NVFP4 MLP whose widths are not multiples of 256");
    }

    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        w.rope = w.sh.window > 0 ? rope_swa_ : rope_full_;
        const uint64_t before = weight_bytes_;
        const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd, kd = (int64_t) w.sh.n_kv * w.sh.hd;
        auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
        if (!mat(b + "attn_q", qd, E, reads, file, w.q, err) || !mat(b + "attn_k", kd, E, reads, file, w.k, err) ||
            (!w.sh.one && !mat(b + "attn_v", kd, E, reads, file, w.v, err)) ||
            !mat(b + "attn_output", E, qd, reads, file, w.o, err) ||
            !mat(b + "ffn_gate", n_ff_pad_, E, reads, file, w.gate, err, false, mlp_nvfp4_) ||
            !mat(b + "ffn_up", n_ff_pad_, E, reads, file, w.up, err, false, mlp_nvfp4_) ||
            !mat(b + "ffn_down", E, n_ff_pad_, reads, file, w.down, err, false, mlp_nvfp4_))
            return fail(err);
        layer_bytes_.push_back(weight_bytes_ - before);
        if (!(w.attn_norm = S("attn_norm.weight", (uint64_t) E)) || !(w.q_norm = S("attn_q_norm.weight", (uint64_t) w.sh.hd)) ||
            !(w.k_norm = S("attn_k_norm.weight", (uint64_t) w.sh.hd)) || !(w.post_attn = S("post_attention_norm.weight", (uint64_t) E)) ||
            !(w.ffn_norm = S("ffn_norm.weight", (uint64_t) E)) || !(w.post_ffw = S("post_ffw_norm.weight", (uint64_t) E)) ||
            !(w.scalar = S("layer_scalar", 1)))
            return fail(err);
        if (!g.moe()) continue;
        if (!(w.post_ffw1 = S("post_ffw_norm_1.weight", (uint64_t) E)) || !(w.post_ffw2 = S("post_ffw_norm_2.weight", (uint64_t) E)) ||
            !(w.pre_ffw2 = S("pre_ffw_norm_2.weight", (uint64_t) E)) ||
            !(w.router = S("ffn_gate_inp.weight", (uint64_t) g.n_expert * E)))
            return fail(err);
        const ExpertLayer& el = pack_.experts[(size_t) l];
        if (el.gu_type != el.d_type || (el.gu_type != kTypeNvfp4 && el.gu_type != kTypeMxfp8))
            return fail("experts of a type other than NVFP4 or MXFP8 at layer " + std::to_string(l));
        if (el.gu_type == kTypeMxfp8 && E % 128)
            return fail("MXFP8 experts need a hidden size that is a multiple of 128 (layer " + std::to_string(l) + ")");
        if (el.blob_bytes != basalt::kernels::native_expert_layout(el.gu_type, el.d_type, E, g.n_ff_exp).bytes)
            return fail("experts.layout: the blobs of layer " + std::to_string(l) + " are not the size of their type");
        mxfp8_experts_ = mxfp8_experts_ || el.gu_type == kTypeMxfp8;
        w.gu_type = el.gu_type;
        w.d_type = el.d_type;
        w.blob_bytes = el.blob_bytes;
    }

    // the assistant drafter, when the pack has one and the verify window drafts
    if (req.spec >= 2 && g.drafter.present) {
        const DrafterGeometry& dg = g.drafter;
        auto d = std::make_unique<DrafterWeights>();
        const int64_t DE = dg.n_embd;
        d->n_embd = dg.n_embd;
        {
            const TensorRef* t = pack_.find("assistant.blk.0.ffn_down.weight");
            if (!t || t->shape.size() != 2) return fail("assistant.blk.0.ffn_down.weight is missing");
            d->n_ff_pad = (int64_t) t->shape[0];
        }
        if (!mat("assistant.pre_proj", DE, 2 * E, reads, file, d->pre, err) || !mat("assistant.post_proj", E, DE, reads, file, d->post, err) ||
            !mat("assistant.head", V, DE, reads, file, d->head, err, true) ||
            !(d->out_norm = small("assistant.output_norm.weight", (uint64_t) DE, reads, file, err)))
            return fail(err);
        int last_swa = -1, last_full = -1;
        for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? last_swa : last_full) = l;
        for (int l = 0; l < dg.n_layers; ++l) {
            DrafterLayer w;
            const bool sw = dg.swa[(size_t) l];
            w.source = sw ? last_swa : last_full;
            if (w.source < 0) return fail("the drafter reads a kind of layer the model does not have");
            w.sh = g.shape(w.source);
            w.sh.n_head = dg.n_head;
            w.rope = sw ? rope_swa_ : rope_full_;
            const std::string b = "assistant.blk." + std::to_string(l) + ".";
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, file, err); };
            if (!mat(b + "attn_q", qd, DE, reads, file, w.q, err) || !mat(b + "attn_output", DE, qd, reads, file, w.o, err) ||
                !mat(b + "ffn_gate", d->n_ff_pad, DE, reads, file, w.gate, err) || !mat(b + "ffn_up", d->n_ff_pad, DE, reads, file, w.up, err) ||
                !mat(b + "ffn_down", DE, d->n_ff_pad, reads, file, w.down, err) ||
                !(w.attn_norm = S("attn_norm.weight", (uint64_t) DE)) || !(w.q_norm = S("attn_q_norm.weight", (uint64_t) w.sh.hd)) ||
                !(w.post_attn = S("post_attention_norm.weight", (uint64_t) DE)) || !(w.ffn_norm = S("ffn_norm.weight", (uint64_t) DE)) ||
                !(w.post_ffw = S("post_ffw_norm.weight", (uint64_t) DE)) || !(w.scalar = S("layer_scalar", 1)))
                return fail(err);
            d->layers.push_back(w);
        }
        drafter_ = std::move(d);
    }

    // [vision] the image encoder staged before the context is sized; it keeps none of the card: a request's pictures borrow
    // their region from the prompt path's buffers (lend_room) and give it back (refill). Only what those do not cover of
    // the region stays free beside the caches. What staging leaves on the card (the encoder's kernels, stream and product
    // handle) comes out of the card's spare, which is there for the kernels' modules.
    uint64_t vision_room = 0, vision_modules = 0;
    if (req.vision) {
        size_t before = 0, after = 0, total = 0;
        basalt::core::gpu_mem_info(&before, &total);
        if (!vis_.stage(pack_.vision, g.n_embd, g.image_cells, err)) return fail("vision: " + err);
        basalt::core::gpu_mem_info(&after, &total);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, kCardSpare / 4);
        const uint64_t region = vis_.region_bytes(), lent = PromptPath::bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_);
        vision_room = region > lent ? region - lent : 0;
        vis_.set_lender({[this](uint64_t bytes, std::string& e) { return lend_room(bytes, e); }, [this] { refill(); }});
        basalt::log::info("basalt gemma4", "image encoder: %.2f GiB staged in page-locked RAM (its kernels' %.0f MiB inside the "
                          "card's spare), a request's pictures take %.2f GiB of the card while they are read, lent by the prompt "
                          "path's buffers (%.2f GiB)",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) region / (double) kGiB, (double) lent / (double) kGiB);
    }

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kGemma4Reserve.mib, 0);
    program::log_vram_reserve("basalt gemma4", reserve);
    const uint64_t asked = (uint64_t) reserve.mib * kMiB;
    card_spare_ = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    vision_room_ = vision_room;
    const uint64_t spare = card_spare_ + vision_room_;
    VramRoom room;
    if (!read_gemma4_room(card_spare_, vision_room_, room, err)) return fail(err);
    const uint64_t free_b = room.plan_free;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    // the experts' least: top-k slots in every layer and a prompt's staging of every expert (two layers' worth)
    // a session costs nothing idle: the pool holds one of the whole context (the experts' tier takes what that leaves), and
    // with --kv-pool full|N the floor held beside it; the slots past the first are made in attach while the card has room
    pool_spare_ = spare;
    const uint64_t one_conv = shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, (int) n_sess) + spare + kSessionOwn +
                              (session_bytes(g, want, kv_) - kSessionFixed);
    // --kv-pool full|N: the floor's pages (past the first conversation's, which `one_conv` counts) come before the expert
    // tier, which keeps its least placement beside them; a floor past what the card has left for it is refused with the
    // count that fits (model::plan_kv_floor, as --gpu-plan lays it out)
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_ = kv_floor_shape(pack_, kv_, drafter_ != nullptr, want, (int) n_sess, gran);
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings(context_refusal(want, one_conv, card_spare_, free_b, kv_))};
    const uint64_t one_cells = floor_shape_.plan.conv(want);
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_, free_b - one_conv, UINT64_MAX, 0, one_cells}}, laid); !e.empty())
        return {model::Status::Error, e};
    floor_bytes_ = laid[0].bytes;
    floor_extra_ = laid[0].extra;
    const uint64_t need = one_conv + floor_extra_;
    ctx_ = want;
    uint64_t experts = 0;
    if (g.moe()) {   // the tier: the card's experts beside what the context needs, the rest in RAM
        if (!open_tier(req, need, free_b, reads, err)) return fail(err);
        for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) experts += c.bytes;
    }
    int n_mx = 0;
    for (const ExpertLayer& el : pack_.experts) n_mx += el.gu_type == kTypeMxfp8;
    const std::string fmt = n_mx == 0 ? "NVFP4" : n_mx == (int) pack_.experts.size() ? "MXFP8"
                                                : "NVFP4, MXFP8 at " + std::to_string(n_mx) + " layers";
    char ex[160] = "";
    if (g.moe())
        std::snprintf(ex, sizeof ex, ", experts (%s) %.2f GiB on the card (%lld of %d a layer), %.2f GiB in RAM", fmt.c_str(),
                      (double) experts / (double) kGiB, (long long) (tier_->gpu_slots() / g.n_layers), g.n_expert,
                      (double) tier_->ram_bytes() / (double) kGiB);
    basalt::log::info("basalt gemma4", "weights: projections and head %.2f GiB (%s)%s, embedding %.2f GiB in %s; context "
                      "%lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB, mlp_nvfp4_ ? "FP8, the MLP NVFP4" : "FP8", ex,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM",
                      (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_));
    return {};
}

model::Result Gemma4Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    {
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&clear_stream_, cudaStreamNonBlocking, hi) != cudaSuccess)
            return {model::Status::Error, "gemma4: cannot create a stream"};
    }
    const auto tier_gpu_bytes = [&]() -> uint64_t {
        if (!tier_) return 0;
        uint64_t b = 0;
        for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) b += c.bytes;
        return b;
    };
    const uint64_t lendable_pre =
        (tier_ && tier_->main_card_homes() == 0 && !tier_->frozen() && tier_->partial_lend()) ? tier_gpu_bytes() : 0;
    const uint64_t stage_keep =
        (tier_ && tier_->main_card_homes() == 0) ? 2 * (uint64_t) pack_.geo.n_expert * stage_slot_ + 4096 : 0;
    if (tier_ && lendable_pre == 0) {
        std::string err;
        if (!tier_->attach(err) ||
            !(experts_ = TierExperts::make(geo(), stage_experts() > 0, *tier_, tier_rows_, tier_max_rows_, err)))
            return {model::Status::Error, "gemma4: " + err};
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // with the KV pool a slot costs only its own small buffers idle: slots past the first are made while the pool keeps
        // one conversation of the whole context (running slots share it; a long conversation preempts the newest)
        if (i > 0) {
            uint64_t room = 0; std::string rerr;
            if (!pool_room(room, rerr)) return {model::Status::Error, "gemma4: " + rerr};
            const uint64_t avail = room + lendable_pre;
            const uint64_t usable = avail > stage_keep ? avail - stage_keep : avail;
            if (usable < floor_shape_.plan.conv(ctx_) + kSessionGraphs + kSessionOwn + floor_extra_) {
                basalt::log::info("basalt gemma4", "%d slots of %d: the next would leave the KV pool short of one conversation of the "
                                  "whole context", i, req.sessions);
                break;
            }
        }
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "gemma4: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    {
        uint64_t room = 0; std::string rerr;
        if (!pool_room(room, rerr)) return {model::Status::Error, "gemma4: " + rerr};
        const uint64_t avail = room + lendable_pre;
        const uint64_t budget = avail > stage_keep ? avail - stage_keep : avail;
        const core::KvFloorPlan one{1, ctx_, [&](int64_t p) { return floor_shape_.plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal("", one, budget); !e.empty()) return {model::Status::Error, e};
        kv_pool_.pool.set_budget(budget);
        if (kv_floor_ != 0) {   // --kv-pool full|N: the floor's pages are held now, the tier having left room for them
            core::KvFloorShape held = floor_shape_;
            held.after = 0;
            std::string e;
            if (!core::hold_kv_floor(kv_pool_, kv_floor_, held, budget, e, true) ||
                !core::check_kv_floors({{&kv_pool_, (uint64_t) held.plan.slots * kSessionGraphs}}, e))
                return {model::Status::Error, e};
        }
    }
    if (tier_ && !experts_) {
        std::string err;
        if (!tier_->attach(err) ||
            !(experts_ = TierExperts::make(geo(), stage_experts() > 0, *tier_, tier_rows_, tier_max_rows_, err)))
            return {model::Status::Error, "gemma4: " + err};
    }
    {
        uint64_t room = 0; std::string rerr;
        if (!pool_room(room, rerr)) return {model::Status::Error, "gemma4: " + rerr};
        const uint64_t held = kv_pool_.reservoir.free_bytes();
        const uint64_t lendable_post =
            (tier_ && tier_->main_card_homes() == 0 && !tier_->frozen() && tier_->partial_lend()) ? tier_gpu_bytes() : 0;
        const uint64_t raw = room + held + lendable_post;
        const uint64_t budget = raw > stage_keep ? raw - stage_keep : raw;
        kv_pool_.pool.set_budget(budget);
        const int64_t pool_tokens = (int64_t) (budget / std::max<uint64_t>(position_bytes(), 1));
        elastic_room_bytes_ = (lendable_post > 0 && budget > held) ? budget - held : 0;
        elastic_room_tokens_ = std::min<int64_t>(pool_tokens, (int64_t) sessions.size() * ctx_);
        basalt::log::info("basalt gemma4", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                          "%lld positions in all (%.1f KiB each)", (double) budget / (double) kGiB,
                          elastic_room_bytes_ > 0 ? " elastic" : "", (double) least_ / (double) kMiB,
                          (long long) pool_tokens, (double) position_bytes() / 1024.0);
    }
    return {};
}

uint64_t Gemma4Model::position_bytes() const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            n += (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv_) * (s.one ? 1 : 2);
        }
    return n;
}

bool Gemma4Model::experts_off() const { return experts_ && experts_->off_card(); }

int Gemma4Model::window_rows() const {
    return gemma4::window_rows(sessions(), true);
}

bool Gemma4Model::pool_room(uint64_t& room, std::string& err) const {
    VramRoom r;
    if (!read_gemma4_room(card_spare_, vision_room_, r, err)) return false;
    room = r.avail;
    return true;
}

// [vision] ENC runs between calls, each of which syncs its stream: nothing reads the prompt path's buffers until refill.
bool Gemma4Model::lend_room(uint64_t bytes, std::string& err) {
    if (prompt_) {
        prompt_->park();
        parked_ = true;
    }
    uint64_t avail_b = 0;
    auto probe = [&]() {
        size_t ab = 0, total_b = 0;
        if (const cudaError_t e = basalt::core::gpu_mem_info_after_reserve((size_t) card_spare_, &ab, &total_b); e != cudaSuccess) {
            (void) cudaGetLastError();
            refill();
            err = "cannot read free device memory: " + basalt::core::cuda_error_text(e);
            return false;
        }
        avail_b = ab;
        return true;
    };
    if (!probe()) return false;
    if (avail_b >= bytes) return true;
    if (tier_ && tier_->main_card_homes() == 0 && !tier_->frozen()) {
        cudaDeviceSynchronize();
        tier_->settle();
        tier_->shrink();
        vis_lent_ = true;
        if (!probe()) return false;
        if (avail_b >= bytes) return true;
        if (!(tier_->partial_lend() && (avail_b > 0 ? tier_->lend_bytes(bytes - avail_b) : tier_->lend(bytes))))
            tier_->lend_all();
        if (!probe()) return false;
        if (avail_b >= bytes) return true;
    }
    refill();
    err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB beside the card's " +
          std::to_string((unsigned long long) (card_spare_ >> 20)) + " MiB spare; " + std::to_string((unsigned long long) (avail_b >> 20)) +
          " MiB available with the prompt path's buffers lent)";
    return false;
}

void Gemma4Model::refill() {
    if (parked_) {
        parked_ = false;
        std::string err;
        if (prompt_ && !prompt_->unpark(err)) {
            // no prompt may run without them: the card is out of memory it just had
            basalt::log::error("basalt gemma4", "the prompt path's buffers lent to the image encoder cannot come back to the card: %s",
                               err.c_str());
            std::abort();
        }
    }
    if (vis_lent_ && tier_) {
        vis_lent_ = false;
        std::string e;
        if (!tier_->reclaim(e, /*restore=*/true))
            basalt::log::warn("basalt gemma4", "the expert tier stays small after vision: %s", e.c_str());
        tier_->grow();
    }
}

}  // namespace basalt::models::gemma4

namespace basalt::models::gemma4 {

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table, its context check against what
// they leave, and the expert tier's homes (open_tier) from the room past the context's need.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (ask.cards.size() != 1) {
        p.reason = "gemma4: the dry run covers one card";
        return;
    }
    struct Read {
        Pack pack;
        std::string err;
        bool ok = false;
    };
    const Read& read = ask.reads->get<Read>([&](Read& r) { r.ok = open_pack(req.paths.front(), r.pack, r.err); });
    if (!read.ok) {
        p.reason = "gemma4: " + read.err;
        return;
    }
    const Pack& pack = read.pack;
    const Geometry& g = pack.geo;
    const int64_t want = ask.context > 0 ? ask.context : kDefaultContext;
    const KvType kv = parse_kv(ask.kv);
    const bool drafter = req.spec >= 2 && g.drafter.present;
    p.kv = ask.kv;
    p.context = want;
    p.longest = g.context_length;
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    // every tensor of the text stack goes to the card one allocation each; the embedding to mapped host memory, the
    // assistant drafter's only when it drafts
    for (const auto& [name, t] : pack.tensors) {
        if (name == "token_embd.weight") {
            p.host.pinned += t.bytes;
            continue;
        }
        if (name.starts_with("assistant.") && !drafter) continue;
        c.weights += core::cuda_malloc_bytes(t.bytes);
    }
    c.weights += core::cuda_malloc_bytes((uint64_t) g.n_embd * 4);   // the router input's norm of ones
    for (int kind = 0; kind < 2; ++kind) {   // the rotary tables of the two layer kinds
        const int l = (int) (std::find(g.swa.begin(), g.swa.end(), kind == 0) - g.swa.begin()) % g.n_layers;
        const int hd = g.shape(l).hd;
        c.weights += core::cuda_malloc_bytes((uint64_t) rope_lo_floats(hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(hd, want) * 4);
    }
    const TensorRef* down0 = pack.find("blk.0.ffn_down.weight");
    if (!down0 || down0->shape.size() != 2) {
        p.reason = "gemma4: blk.0.ffn_down.weight is missing";
        return;
    }
    const int64_t n_ff_pad = (int64_t) down0->shape[0];
    const bool mlp_nvfp4 = down0->type == kTypeNvfp4Planes;
    bool mxfp8 = false;
    for (const ExpertLayer& el : pack.experts) mxfp8 = mxfp8 || el.gu_type == kTypeMxfp8;
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kGemma4Reserve.mib, 0);
    c.reserve = (uint64_t) reserve.mib * kMiB;
    const uint64_t n_sess = (uint64_t) std::max(req.sessions, 1);
    const uint64_t shared = shared_bytes(g, n_ff_pad, mlp_nvfp4, want, kv, mxfp8, (int) n_sess);
    const uint64_t conv = kSessionOwn + (session_bytes(g, want, kv) - kSessionFixed);
    uint64_t need = shared + c.reserve + conv;
    c.workspace = shared;
    c.kv_full = conv;
    for (int l = 0; l < g.n_layers; ++l)
        if (!g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            c.kv_per_token += (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv) * (s.one ? 1 : 2);
        }
    const uint64_t free_b = c.free > c.weights ? c.free - c.weights : 0;
    const core::KvFloorShape shape = kv_floor_shape(pack, kv, drafter, want, (int) n_sess, core::vmm::supported() ? core::vmm::granularity() : 0);
    const uint64_t attach_b = attach_bytes(pack, n_ff_pad, mlp_nvfp4, want, kv, mxfp8, drafter, (int) n_sess);
    uint64_t extra = 0;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length)) {
        p.why = "--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length);
    } else if (c.weights > c.free) {
        p.why = "gemma4: out of device memory for " + std::to_string(c.weights >> 20) + " MiB of weights, " +
                std::to_string(c.free >> 20) + " MiB are free";
    } else if (need > free_b) {
        p.why = context_refusal(want, need, c.reserve, free_b, kv);
    } else {
        // the start's KV floor (--kv-pool full|N), held before the tier: what it holds and its refusal, the start's own call
        std::vector<model::KvFloorLaid> laid;
        p.why = model::plan_kv_floor(req.kv_floor, {{shape, free_b - need, UINT64_MAX, 0, shape.plan.conv(want)}}, laid);
        extra = laid[0].extra;
        need += extra;
        c.kv = laid[0].bytes;
        c.kv_full = std::max(c.kv_full, c.kv);
    }
    bool lendable = false;
    uint64_t stage_keep = 0;
    if (g.moe()) {
        uint64_t one_each = 0, slot = 0, blobs = 0;
        for (const ExpertLayer& el : pack.experts) {
            const uint64_t s = (el.blob_bytes + 255) / 256 * 256;
            one_each += s;
            slot = std::max(slot, s);
            blobs += el.blob_bytes;
        }
        p.experts_total = (int64_t) g.n_expert * g.n_layers;
        p.experts_total_bytes = blobs * (uint64_t) g.n_expert;
        const bool all_ram = !req.diag_tier_frozen && ask.host_available >= p.host.pinned + p.experts_total_bytes + (4ull << 30);
        if (all_ram && core::vmm::supported()) {
            lendable = true;
            const uint64_t keep = attach_b + c.kv + kSessionOwn + kSessionGraphs + c.reserve;
            int64_t copies = free_b > keep && one_each > 0 ? (int64_t) ((free_b - keep) / one_each) : 0;
            copies = std::min<int64_t>(copies, g.n_expert);
            if (req.expert_cache > 0) copies = std::min<int64_t>(copies, req.expert_cache / g.n_layers);
            if (!p.why.empty()) copies = 0;
            c.experts = c.experts_full = copies * g.n_layers;
            c.expert_bytes = (uint64_t) copies * one_each;
            stage_keep = 2 * (uint64_t) g.n_expert * slot + 4096;
            p.host.experts = p.experts_total;
            p.host.expert_bytes = p.experts_total_bytes;
        } else {
            const uint64_t left = free_b > need ? free_b - need : 0, all = 2 * (uint64_t) g.n_expert * slot;
            int64_t h = left > all && one_each > 2 * slot ? (int64_t) ((left - all) / (one_each - 2 * slot)) : 0;
            h = std::min<int64_t>(h, g.n_expert);
            if (req.expert_cache > 0) h = std::min<int64_t>(h, req.expert_cache / g.n_layers);
            if (!p.why.empty()) h = 0;
            c.experts = c.experts_full = h * g.n_layers;
            c.expert_bytes = (uint64_t) h * one_each;
            c.workspace += 2 * (uint64_t) (g.n_expert - h) * slot;
            p.host.experts = p.experts_total - c.experts;
            p.host.expert_bytes = blobs * (uint64_t) (g.n_expert - h);
        }
    }
    // the attach-time check (Gemma4Model::attach): the tier and the sessions placed, the pool's budget is what the card has
    // left above the spare (plus lendable expert copies when all experts fit in RAM)
    if (p.why.empty()) {
        const uint64_t placed = attach_b + (lendable ? stage_keep : c.expert_bytes + (c.workspace - shared)) + c.reserve;
        const uint64_t budget = free_b > placed ? free_b - placed : 0;
        const core::KvFloorPlan one{1, want, [&](int64_t q) { return shape.plan.conv(q) + kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, budget);
        if (p.why.empty() && req.kv_floor != 0) {
            core::KvFloorShape held = shape;
            held.after = 0;   // the tier is placed
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(req.kv_floor, {{held, budget, budget, (uint64_t) held.plan.slots * kSessionGraphs, 0}}, laid);
        }
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}

}  // namespace basalt::models::gemma4
