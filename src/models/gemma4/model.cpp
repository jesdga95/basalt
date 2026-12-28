// src/models/gemma4/model.cpp - loads a Gemma 4 pack: each layer on its assigned card, the embedding to mapped host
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
#include "basalt/core/on_device.hpp"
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

bool pool_cells(const Geometry& g, KvType kv, std::vector<uint64_t>& full, std::vector<uint64_t>& ring, int64_t& ring_cap, int lo,
                int hi) {
    full.clear();
    ring.clear();
    ring_cap = 0;
    hi = hi < 0 ? g.n_layers : std::min(hi, g.n_layers);
    lo = std::max(lo, 0);
    for (int l = lo; l < hi; ++l) {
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

uint64_t pool_fixed_bytes(const Geometry& g, bool drafter, bool head) {
    return (head ? (uint64_t) kRows * g.n_vocab * 4 : 0) + (drafter ? (uint64_t) kRows * g.n_embd * 4 : 0) + (head || drafter ? 1024 : 0);
}

core::KvFloorShape kv_floor_shape(const Pack& pack, KvType kv, bool drafter, int64_t context, int sessions, uint64_t gran, int lo,
                                  int hi, bool head) {
    const Geometry& g = pack.geo;
    hi = hi < 0 ? g.n_layers : std::min(hi, g.n_layers);
    lo = std::max(lo, 0);
    std::vector<uint64_t> full, ring;
    int64_t ring_cap = 0;
    pool_cells(g, kv, full, ring, ring_cap, lo, hi);
    const auto stride = [](const std::vector<uint64_t>& v) {   // add_cells: each cache at a 16-byte offset
        uint64_t n = 0;
        for (const uint64_t c : v) n += (c + 15) & ~(uint64_t) 15;
        return n;
    };
    const uint64_t fixed = pool_fixed_bytes(g, drafter, head), full_b = stride(full), ring_b = stride(ring);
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
        for (int l = lo; l < hi && (size_t) l < pack.experts.size(); ++l) {
            const ExpertLayer& el = pack.experts[(size_t) l];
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

void mlp_workspace(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, size_t& partial, size_t& tickets, int rows) {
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
    const size_t groups = (size_t) std::max(1, (rows + wg::kRows - 1) / wg::kRows);
    for (const wg::Call* c : {&gu, &dn}) {
        size_t p = 0, t = 0;
        wg::workspace_need(*c, p, t);
        partial = std::max(partial, p * groups);
        tickets = std::max(tickets, t * groups);
    }
}

uint64_t shared_bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, int sessions) {
    const uint64_t E = (uint64_t) g.n_embd;
    const uint64_t qmax = (uint64_t) g.n_head * std::max(g.hd_swa, g.hd_full);
    const auto rowbuf = [&](uint64_t R) { return R * (4 * E + 3 * qmax + 3 * (uint64_t) n_ff_pad) * 4; };
    const auto experts = [&](uint64_t R) { return g.moe() ? R * (uint64_t) g.n_used * (E * 4 + (uint64_t) g.n_ff_exp * 16) + (64ull << 20) : 0; };
    const uint64_t attn = attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)) * 4;   // (in groups of kRows rows)
    // batch windows of the sessions' rows (window_rows: up to kBatchRows) and a decode window's rows for a short prompt
    // piece read beside them (no head); one session runs no batch window: neither their logits nor the scratch beside them
    const int R = window_rows(sessions, true);
    size_t ws_p = 0, ws_t = 0;
    mlp_workspace(g, n_ff_pad, mlp_nvfp4, ws_p, ws_t, R);
    const bool windows = sessions > 1;
    uint64_t side = 0;
    if (windows) {
        size_t side_p = 0, side_t = 0;
        mlp_workspace(g, n_ff_pad, mlp_nvfp4, side_p, side_t, kRows);
        side = rowbuf(kRows) + experts(kRows) + attn + (side_p + side_t) * 4;
    }
    return rowbuf(R) + experts(R) + attn + side + (ws_p + ws_t) * 4 + (windows ? R * (uint64_t) g.n_vocab * 4 : 0) + 256 * kMiB +
           PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8);
}

Gemma4Model::Gemma4Model() = default;

Gemma4Model::~Gemma4Model() {
    for (int part = 0; part < (split() ? 2 : 1); ++part) {
        core::OnDevice here(card_device(part));
        experts_[part].reset();
        tier_[part].reset();
        if (clear_stream_[(size_t) part]) cudaStreamDestroy(clear_stream_[(size_t) part]);
    }
    if (cut_stage_) cudaFreeHost(cut_stage_);
    if (prompt_stage_) cudaFreeHost(prompt_stage_);
    for (float* p : tier_rows_) if (p) cudaFreeHost(p);
    for (auto [device, p] : dev_) { core::OnDevice here(device); cudaFree(p); }
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* Gemma4Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
    dev_.push_back({weight_device_, p});
    return p;
}

float* Gemma4Model::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, std::string& err) {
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
    it.file = t->path == pack_.experts_range.path ? reads.file_fd(fd_) : reads.file(t->path);
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = weight_device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool Gemma4Model::mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, Mat& m,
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
    it.file = t->path == pack_.experts_range.path ? reads.file_fd(fd_) : reads.file(t->path);
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = weight_device_;
    reads.add(it);
    m.w = static_cast<uint8_t*>(p);
    m.rows = rows;
    m.K = K;
    m.fmt = nvfp4 ? basalt::kernels::wgemm::Format::Nvfp4 : basalt::kernels::wgemm::Format::F8;
    weight_bytes_ += t->bytes;
    m.scale = small(name + ".scale", per_row ? (uint64_t) rows : 1, reads, err);
    return m.scale != nullptr;
}

model::Result Gemma4Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "gemma4: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "gemma4: " + err};
    flags_ = req;
    if (req.gpus.mode == program::GpuMode::Split && (req.expert_cache > 0 || req.resident_budget > 0))
        return {model::Status::Error, "gemma4: --expert-cache and --resident-budget-gib are not supported with a layer split"};
    cudaGetDevice(&device_);
    weight_device_ = device_;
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
    if (g.moe()) {
        fd_ = platform::open_fd_utf8(pack_.experts_range.path);
        if (fd_ < 0) return {model::Status::Error, "gemma4: cannot open " + pack_.experts_range.path};
    }
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "gemma4: " + e}; };
    const int64_t E = g.n_embd, V = g.n_vocab;
    const TensorRef* embedding = pack_.find("token_embd.weight");
    if (!embedding || embedding->type != kTypeBF16 || embedding->bytes != (uint64_t) V * E * 2)
        return fail("token_embd.weight is not BF16 [n_embd][n_vocab]");
    const TensorRef* down0 = pack_.find("blk.0.ffn_down.weight");
    if (!down0 || down0->shape.size() != 2) return fail("blk.0.ffn_down.weight is missing");
    n_ff_pad_ = (int64_t) down0->shape[0];
    mlp_nvfp4_ = down0->type == kTypeNvfp4Planes;
    if (n_ff_pad_ < g.n_ff || n_ff_pad_ % 128) return fail("the MLP's padded width is not a multiple of 128 at least its width");
    if (mlp_nvfp4_ && (n_ff_pad_ % 256 || E % 256)) return fail("an NVFP4 MLP whose widths are not multiples of 256");
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    const uint64_t n_sess = std::max(req.sessions, 1);
    ctx_ = want;
    kv_floor_ = req.kv_floor;
    for (const auto& e : pack_.experts) mxfp8_experts_ = mxfp8_experts_ || e.gu_type == kTypeMxfp8;
    core::MappedTable embd;
    if (req.gpus.mode == program::GpuMode::Split) {
        // The cut needs to know whether each reader needs a VRAM copy before placing any weights.
        if (!core::pin_mapped_table(embedding->bytes, "the token embedding", embd, err)) return fail(err);
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_vram_ = !embd.host;
    }
    uint64_t vision_room = 0, vision_modules = 0;
    if (req.vision) {
        size_t before = 0, after = 0, total = 0;
        basalt::core::gpu_mem_info(&before, &total);
        if (!vis_.stage(pack_.vision, g.n_embd, g.image_cells, err)) return fail("vision: " + err);
        basalt::core::gpu_mem_info(&after, &total);
        vision_modules = std::min<uint64_t>(before > after ? before - after : 0, kCardSpare / 4);
        const uint64_t region = vis_.region_bytes();
        const uint64_t lent = PromptPath::bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_);
        vision_room = region > lent ? region - lent : 0;
        vis_.set_lender({[this](uint64_t bytes, std::string& e) { return lend_room(bytes, e); }, [this] { refill(); }});
    }
    if (req.gpus.mode == program::GpuMode::Split) {
        if (req.gpus.cards.size() != 2) return fail("gpu-mode split needs two cards");
        if (req.gpus.diag_same && (req.gpus.diag_cut <= 0 || req.sessions > 1 || kv_floor_ != 0))
            return fail("--diag-gpu-same needs an explicit cut, one slot and --kv-pool on");
        const auto reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kGemma4Reserve.mib, 0);
        program::log_vram_reserve("basalt gemma4", reserve);
        const uint64_t spare = (uint64_t) reserve.mib * kMiB;
        card_spare_ = spare > vision_modules ? spare - vision_modules : 0;
        pool_spare_[0] = card_spare_ + vision_room;
        pool_spare_[1] = (req.gpus.diag_same ? 0 : spare) + (req.spec >= 2 && g.drafter.present ? n_sess * kSessionGraphs : 0);
        model::GpuCards cards = req.gpus;
        for (int c = 0; c < 2; ++c) {
            const core::OnDevice here(cards.cards[req.gpus.diag_same ? 0 : c].device);
            size_t free = 0, total = 0;
            if (basalt::core::gpu_mem_info(&free, &total) != cudaSuccess) return fail("cannot read split card memory");
            split_free_[c] = cards.cards[c].free = free;
            gran_[c] = core::vmm::supported() ? core::vmm::granularity() : 0;
            if (kv_floor_ != 0 && gran_[c] == 0) return fail("--kv-pool floor needs the driver's virtual memory management");
        }
        if (!split_open(cards, err)) return fail(err);
        basalt::log::info("basalt gemma4", "split at %d/%d, pinned host hand-off; planned %llu/%llu MiB, free %llu/%llu MiB%s",
                          cut_, g.n_layers, (unsigned long long) (split_need_[0] >> 20), (unsigned long long) (split_need_[1] >> 20),
                          (unsigned long long) (split_free_[0] >> 20), (unsigned long long) (split_free_[1] >> 20),
                          split_on_one_card() ? " (one physical card)" : "");
    }

    // the token embedding: BF16 rows in mapped host memory, gathered by the card (or in VRAM when host pinning fails,
    // e.g. under WSL2's ~1 GiB pinned budget)
    {
        core::LoadItem it;
        it.file = embedding->path == pack_.experts_range.path ? reads.file_fd(fd_) : reads.file(embedding->path);
        it.off = embedding->offset;
        it.bytes = embedding->bytes;
        const auto alloc = [&](uint64_t bytes) { return device_buf(bytes); };
        if (split()) {
            if (!core::place_mapped_table(it.bytes, it, "basalt gemma4", "the token embedding", alloc, embd, err)) return fail(err);
        } else if (!core::alloc_mapped_or_vram(it.bytes, it, "basalt gemma4", "the token embedding", alloc, embd, err)) {
            return fail(err);
        }
        embd_host_ = static_cast<uint16_t*>(embd.host);
        embd_dev_ = static_cast<uint16_t*>(embd.dev);
        if (split() && req.spec >= 2 && g.drafter.present) {
            if (card_device(1) == device_) {
                embd_second_ = embd_dev_;
            } else if (embd.in_vram()) {
                weight_device_ = card_device(1);
                {
                    const core::OnDevice here(weight_device_);
                    embd_second_ = static_cast<uint16_t*>(device_buf(it.bytes));
                }
                weight_device_ = device_;
                if (!embd_second_) return fail("cannot place the token embedding on the drafter card");
                core::LoadItem copy = it;
                copy.from = reinterpret_cast<const uint8_t*>(embd_dev_);
                copy.from_device = device_;
                copy.dev = embd_second_;
                copy.device = card_device(1);
                copy.count = 0;
                reads.add(copy);
            } else {
                const core::OnDevice here(card_device(1));
                void* alias = nullptr;
                if (!core::map_table_alias(embd.host, alias, "the token embedding on the drafter card", err)) return fail(err);
                embd_second_ = static_cast<uint16_t*>(alias);
            }
        }
        reads.add(it);
    }
    if (!mat("output", V, E, reads, head_, err, true)) return fail(err);
    weight_device_ = split() ? card_device(1) : device_;
    { core::OnDevice here(weight_device_); output_norm_ = small("output_norm.weight", (uint64_t) E, reads, err); }
    weight_device_ = device_;
    if (!output_norm_) return fail(err);
    {   // router input's unweighted norm
        std::vector<float> one((size_t) E, 1.f);
        if (!(ones_ = (float*) device_buf((uint64_t) E * 4)) ||
            core::device_copy(ones_, one.data(), one.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory for the small tables");
        if (split() && g.moe()) {
            weight_device_ = card_device(1);
            core::OnDevice here(weight_device_);
            if (!(ones_second_ = (float*) device_buf((uint64_t) E * 4)) ||
                core::device_copy(ones_second_, one.data(), one.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory for the second card's small tables");
            weight_device_ = device_;
        }
    }
    for (int part = 0; part < (split() ? 2 : 1); ++part) {
        weight_device_ = card_device(part);
        core::OnDevice here(weight_device_);
        for (int kind = 0; kind < 2; ++kind) {
            const int l = (int) (std::find(g.swa.begin(), g.swa.end(), kind == 0) - g.swa.begin()) % g.n_layers;
            const LayerShape sh = g.shape(l);
            std::vector<float> lo(rope_lo_floats(sh.hd)), hi(rope_hi_floats(sh.hd, want));
            rope_tables(sh.hd, sh.rot, kind == 0 ? g.rope_base_swa : g.rope_base, want, lo.data(), hi.data());
            float* dl = (float*) device_buf(lo.size() * 4);
            float* dh = (float*) device_buf(hi.size() * 4);
            if (!dl || !dh || core::device_copy(dl, lo.data(), lo.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                core::device_copy(dh, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice))
                return fail("out of device memory for the rotary tables");
            (kind == 0 ? rope_swa_[part] : rope_full_[part]) = {dl, dh};
        }
    }
    weight_device_ = device_;

    layers_.assign((size_t) g.n_layers, LayerWeights{});
    layer_bytes_.clear();
    if (split()) {
        cut_norm_ = small("blk." + std::to_string(cut_) + ".attn_norm.weight", (uint64_t) E, reads, err);
        if (!cut_norm_) return fail(err);
    }
    for (int l = 0; l < g.n_layers; ++l) {
        const int part = card_of(l);
        weight_device_ = card_device(part);
        core::OnDevice here(weight_device_);
        LayerWeights& w = layers_[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        w.sh = g.shape(l);
        w.rope = w.sh.window > 0 ? rope_swa_[part] : rope_full_[part];
        const uint64_t before = weight_bytes_;
        const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd, kd = (int64_t) w.sh.n_kv * w.sh.hd;
        auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, err); };
        if (!mat(b + "attn_q", qd, E, reads, w.q, err) || !mat(b + "attn_k", kd, E, reads, w.k, err) ||
            (!w.sh.one && !mat(b + "attn_v", kd, E, reads, w.v, err)) ||
            !mat(b + "attn_output", E, qd, reads, w.o, err) ||
            !mat(b + "ffn_gate", n_ff_pad_, E, reads, w.gate, err, false, mlp_nvfp4_) ||
            !mat(b + "ffn_up", n_ff_pad_, E, reads, w.up, err, false, mlp_nvfp4_) ||
            !mat(b + "ffn_down", E, n_ff_pad_, reads, w.down, err, false, mlp_nvfp4_))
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

    weight_device_ = device_;
    // the assistant drafter, when the pack has one and the verify window drafts
    if (req.spec >= 2 && g.drafter.present) {
        weight_device_ = card_device(split() ? 1 : 0);
        core::OnDevice drafter_device(weight_device_);
        const DrafterGeometry& dg = g.drafter;
        auto d = std::make_unique<DrafterWeights>();
        const int64_t DE = dg.n_embd;
        d->n_embd = dg.n_embd;
        {
            const TensorRef* t = pack_.find("assistant.blk.0.ffn_down.weight");
            if (!t || t->shape.size() != 2) return fail("assistant.blk.0.ffn_down.weight is missing");
            d->n_ff_pad = (int64_t) t->shape[0];
        }
        if (!mat("assistant.pre_proj", DE, 2 * E, reads, d->pre, err) || !mat("assistant.post_proj", E, DE, reads, d->post, err) ||
            !mat("assistant.head", V, DE, reads, d->head, err, true) ||
            !(d->out_norm = small("assistant.output_norm.weight", (uint64_t) DE, reads, err)))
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
            w.rope = sw ? rope_swa_[split() ? 1 : 0] : rope_full_[split() ? 1 : 0];
            const std::string b = "assistant.blk." + std::to_string(l) + ".";
            const int64_t qd = (int64_t) w.sh.n_head * w.sh.hd;
            auto S = [&](const char* suffix, uint64_t floats) { return small(b + suffix, floats, reads, err); };
            if (!mat(b + "attn_q", qd, DE, reads, w.q, err) || !mat(b + "attn_output", DE, qd, reads, w.o, err) ||
                !mat(b + "ffn_gate", d->n_ff_pad, DE, reads, w.gate, err) || !mat(b + "ffn_up", d->n_ff_pad, DE, reads, w.up, err) ||
                !mat(b + "ffn_down", DE, d->n_ff_pad, reads, w.down, err) ||
                !(w.attn_norm = S("attn_norm.weight", (uint64_t) DE)) || !(w.q_norm = S("attn_q_norm.weight", (uint64_t) w.sh.hd)) ||
                !(w.post_attn = S("post_attention_norm.weight", (uint64_t) DE)) || !(w.ffn_norm = S("ffn_norm.weight", (uint64_t) DE)) ||
                !(w.post_ffw = S("post_ffw_norm.weight", (uint64_t) DE)) || !(w.scalar = S("layer_scalar", 1)))
                return fail(err);
            d->layers.push_back(w);
        }
        drafter_ = std::move(d);
        weight_device_ = device_;
    }

    if (req.vision)
        basalt::log::info("basalt gemma4", "image encoder: %.2f GiB staged in page-locked RAM (its kernels' %.0f MiB inside the card's spare), "
                          "a request's pictures take %.2f GiB of the card while they are read, lent by the prompt path's buffers (%.2f GiB)",
                          (double) vis_.weights_bytes() / (double) kGiB, (double) vision_modules / (double) kMiB,
                          (double) vis_.region_bytes() / (double) kGiB,
                          (double) PromptPath::bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_) / (double) kGiB);

    // the context: what the weights leave, less the card's spare
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    if (split()) {
        const bool wide = planned_split_wide(cut_);
        const std::array<RangeBudget, 2> budget{range_budget(0, cut_, wide, card_device(0)),
                                                 range_budget(1, cut_, wide, card_device(1))};
        std::vector<model::KvFloorAt> floor_cards;
        std::array<uint64_t, 2> free{};
        for (int part = 0; part < 2; ++part) {
            const core::OnDevice here(card_device(part));
            size_t avail = 0, total = 0;
            if (basalt::core::gpu_mem_info(&avail, &total) != cudaSuccess) return fail("cannot read split card memory");
            free[part] = avail;
            floor_shape_[part] = budget[part].floor;
            floor_extra_[part] = budget[part].extra;
            const uint64_t base = budget[part].need() - budget[part].extra;
            if (free[part] < base) return fail(floor_shape_[part].label + ": one conversation does not fit beside the weights");
            floor_cards.push_back({floor_shape_[part], free[part] - base, UINT64_MAX, 0, floor_shape_[part].plan.conv(ctx_)});
        }
        if (split_on_one_card() && budget[0].need() + budget[1].need() > free[0])
            return fail("--diag-gpu-same: both parts do not fit beside the weights");
        std::vector<model::KvFloorLaid> laid;
        if (const std::string e = model::plan_kv_floor(kv_floor_, floor_cards, laid); !e.empty()) return fail(e);
        if (g.moe()) {
            for (int part = 0; part < 2; ++part) {
                const core::OnDevice on(card_device(part));
                size_t avail = 0, total = 0;
                if (basalt::core::gpu_mem_info(&avail, &total) != cudaSuccess) return fail("cannot read split card memory");
                uint64_t need = budget[part].need();
                if (split_on_one_card()) {
                    need += budget[1 - part].need();
                    if (part == 0) {
                        const ExpertRoom r = expert_room(cut_, g.n_layers);
                        const int homes = req.diag_tier_vram >= 0 ? std::min(req.diag_tier_vram, g.n_expert) : g.n_expert;
                        need += expert_placed_bytes(r, g.n_expert, g.n_used, homes, false);
                    } else need += expert_stage_reserve(stage_slot_[0], stage_experts_[0]);
                }
                if (!open_tier(req, part, need, avail, reads, err)) return fail(err);
            }
        }
        if (embd_vram_) basalt::log::info("basalt gemma4", "embedding: %llu MiB in VRAM (%d copies)",
                                           (unsigned long long) (gpu_embedding_bytes() >> 20), embd_second_ && embd_second_ != embd_dev_ ? 2 : 1);
        return {};
    }
    const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kGemma4Reserve.mib, 0);
    program::log_vram_reserve("basalt gemma4", reserve);
    const uint64_t asked = (uint64_t) reserve.mib * kMiB;
    card_spare_ = asked > vision_modules ? asked - vision_modules : 0;   // [vision]
    vision_room_ = vision_room;
    const uint64_t spare = card_spare_ + vision_room_;
    VramRoom room;
    if (!read_gemma4_room(card_spare_, vision_room_, room, err)) return fail(err);
    const uint64_t free_b = room.plan_free;
    // the experts' least: top-k slots in every layer and a prompt's staging of every expert (two layers' worth)
    // a session costs nothing idle: the pool holds one of the whole context (the experts' tier takes what that leaves), and
    // with --kv-pool full|N the floor held beside it; the slots past the first are made in attach while the card has room
    pool_spare_[0] = spare;
    tier_lo_[0] = 0;
    tier_n_[0] = g.n_layers;
    const uint64_t one_conv = shared_bytes(g, n_ff_pad_, mlp_nvfp4_, want, kv_, mxfp8_experts_, (int) n_sess) + spare + kSessionOwn +
                              (session_bytes(g, want, kv_) - kSessionFixed);
    // --kv-pool full|N: the floor's pages (past the first conversation's, which `one_conv` counts) come before the expert
    // tier, which keeps its least placement beside them; a floor past what the card has left for it is refused with the
    // count that fits (model::plan_kv_floor, as --gpu-plan lays it out)
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (req.kv_floor != 0 && gran == 0) return fail("--kv-pool " + core::kv_floor_text(req.kv_floor) + " needs the driver's virtual memory management");
    kv_floor_ = req.kv_floor;
    floor_shape_[0] = kv_floor_shape(pack_, kv_, drafter_ != nullptr, want, (int) n_sess, gran);
    if (one_conv > free_b)
        return {model::Status::Error, core::refuse_settings(context_refusal(want, one_conv, card_spare_, free_b, kv_))};
    const uint64_t one_cells = floor_shape_[0].plan.conv(want);
    std::vector<model::KvFloorLaid> laid;
    if (const std::string e = model::plan_kv_floor(req.kv_floor, {{floor_shape_[0], free_b - one_conv, UINT64_MAX, 0, one_cells}}, laid); !e.empty())
        return {model::Status::Error, e};
    floor_bytes_ = laid[0].bytes;
    floor_extra_[0] = laid[0].extra;
    const uint64_t need = one_conv + floor_extra_[0];
    ctx_ = want;
    uint64_t experts = 0;
    if (g.moe()) {   // the tier: the card's experts beside what the context needs, the rest in RAM
        if (!open_tier(req, 0, need, free_b, reads, err)) return fail(err);
        for (const core::ExpertTier::CardSlots& c : tier_[0]->slots_by_card()) experts += c.bytes;
    }
    int n_mx = 0;
    for (const ExpertLayer& el : pack_.experts) n_mx += el.gu_type == kTypeMxfp8;
    const std::string fmt = n_mx == 0 ? "NVFP4" : n_mx == (int) pack_.experts.size() ? "MXFP8"
                                                : "NVFP4, MXFP8 at " + std::to_string(n_mx) + " layers";
    char ex[160] = "";
    if (g.moe())
        std::snprintf(ex, sizeof ex, ", experts (%s) %.2f GiB on the card (%lld of %d a layer), %.2f GiB in RAM", fmt.c_str(),
                      (double) experts / (double) kGiB, (long long) (tier_[0]->gpu_slots() / g.n_layers), g.n_expert,
                      (double) tier_[0]->ram_bytes() / (double) kGiB);
    basalt::log::info("basalt gemma4", "weights: projections and head %.2f GiB (%s)%s, embedding %.2f GiB in %s; context "
                      "%lld x %llu sessions, %s KV",
                      (double) weight_bytes_ / (double) kGiB, mlp_nvfp4_ ? "FP8, the MLP NVFP4" : "FP8", ex,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM",
                      (long long) ctx_, (unsigned long long) n_sess, kv_name(kv_));
    return {};
}

model::Result Gemma4Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (split()) {
        const size_t rows = (size_t) gemma4::window_rows(std::max(req.sessions, 1), planned_split_wide(cut_));
        const size_t residual = rows * (size_t) pack_.geo.n_embd * 4;
        const size_t act = (rows * (size_t) pack_.geo.n_embd * 2 + 255) & ~(size_t) 255;
        const size_t io = rows * 2 * sizeof(int32_t);
        if (cudaMallocHost(&cut_stage_, residual + act + io) != cudaSuccess) {
            cudaGetLastError();
            return {model::Status::Error, "gemma4: cannot allocate the split hand-off"};
        }
        if (cudaMallocHost(&prompt_stage_, (size_t) kChunk * pack_.geo.n_embd * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return {model::Status::Error, "gemma4: cannot allocate the split prompt staging"};
        }
    }
    for (int part = 0; part < (split() ? 2 : 1); ++part) {
        // A split attaches each card's tier with its staging held back for prompts; one card attaches below, once the
        // lendable copies say whether the tier can grow after the KV floor is held.
        if (split() && tier_[part]) {
            core::OnDevice here(card_device(part));
            std::string err;
            // Keep the staging of the actual off-card experts free for prompts even when the KV pool fills.
            const uint64_t staging = stage_experts_[part] > 0
                ? core::cuda_malloc_bytes(expert_stage_bytes(stage_slot_[part], stage_experts_[part])) : 0;
            if (!tier_[part]->attach(err, staging) ||
                !(experts_[part] = TierExperts::make(geo(), stage_experts_[part] > 0, *tier_[part], tier_lo(part),
                                                     tier_n(part), tier_rows_[part], tier_max_rows_, err)))
                return {model::Status::Error, "gemma4: " + err};
            pool_spare_[part] += staging;
        }
        {
            core::OnDevice here(card_device(part));
            int lo = 0, hi = 0;
            cudaDeviceGetStreamPriorityRange(&lo, &hi);
            if (cudaStreamCreateWithPriority(&clear_stream_[part], cudaStreamNonBlocking, hi) != cudaSuccess)
                return {model::Status::Error, "gemma4: cannot create a pool stream"};
        }
    }
    const auto tier_gpu_bytes = [&]() -> uint64_t {
        if (!tier_[0]) return 0;
        uint64_t b = 0;
        for (const core::ExpertTier::CardSlots& c : tier_[0]->slots_by_card()) b += c.bytes;
        return b;
    };
    const uint64_t lendable_pre =
        (tier_[0] && tier_[0]->main_card_homes() == 0 && !tier_[0]->frozen() && tier_[0]->partial_lend()) ? tier_gpu_bytes() : 0;
    const uint64_t stage_keep =
        (tier_[0] && tier_[0]->main_card_homes() == 0) ? 2 * (uint64_t) pack_.geo.n_expert * stage_slot_[0] + 4096 : 0;
    if (!split() && tier_[0] && lendable_pre == 0) {
        std::string err;
        if (!tier_[0]->attach(err) ||
            !(experts_[0] = TierExperts::make(geo(), stage_experts_[0] > 0, *tier_[0], 0, geo().n_layers, tier_rows_[0],
                                              tier_max_rows_, err)))
            return {model::Status::Error, "gemma4: " + err};
    }
    for (int i = 0; i < std::max(req.sessions, 1); ++i) {
        // with the KV pool a slot costs only its own small buffers idle: slots past the first are made while the pool keeps
        // one conversation of the whole context (running slots share it; a long conversation preempts the newest)
        if (i > 0) {
            uint64_t room = 0; std::string rerr;
            if (!pool_room(0, room, rerr)) return {model::Status::Error, "gemma4: " + rerr};
            const uint64_t avail = room + lendable_pre;
            const uint64_t usable = avail > stage_keep ? avail - stage_keep : avail;
            if (!split() && usable < floor_shape_[0].plan.conv(ctx_) + kSessionGraphs + kSessionOwn + floor_extra_[0]) {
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
    if (split()) {
        std::vector<core::KvFloorCheck> floors;
        std::string err;
        uint64_t room = 0;
        if (split_on_one_card()) { std::string rerr; if (!pool_room(0, room, rerr)) return {model::Status::Error, "gemma4: " + rerr}; }
        const uint64_t shared = room > pool_spare_[1] ? room - pool_spare_[1] : 0;
        if (split_on_one_card() && floor_shape_[0].plan.conv(ctx_) + floor_shape_[1].plan.conv(ctx_) > shared)
            return {model::Status::Error, "gemma4: --diag-gpu-same: both KV ranges do not fit beside the weights"};
        for (int part = 0; part < 2; ++part) {
            const core::OnDevice on(card_device(part));
            auto& shape = floor_shape_[part];
            uint64_t budget = split_on_one_card() ? shape.plan.conv(ctx_) : 0;
            if (!split_on_one_card()) { std::string rerr; if (!pool_room(part, budget, rerr)) return {model::Status::Error, "gemma4: " + rerr}; }
            if (std::string e = core::kv_pool_context_refusal(shape.label, shape.plan, budget); !e.empty()) return {model::Status::Error, e};
            kv_pool_[part].pool.set_budget(budget);
            if (kv_floor_ != 0) {
                shape.after = 0;
                if (!core::hold_kv_floor(kv_pool_[part], kv_floor_, shape, budget, err, true)) return {model::Status::Error, err};
                floors.push_back({&kv_pool_[part], 0});
            }
        }
        if (!floors.empty() && !core::check_kv_floors(floors, err)) return {model::Status::Error, err};
        for (int part = 0; part < 2; ++part) {
            const core::OnDevice on(card_device(part));
            size_t free = 0, total = 0;
            basalt::core::gpu_mem_info(&free, &total);
            basalt::log::info("basalt gemma4", "part %d CUDA%d: %llu MiB committed, %llu MiB KV budget, %llu MiB floor, prompt stages %d experts/layer",
                              part, card_device(part), (unsigned long long) ((split_free_[part] - std::min<uint64_t>(free, split_free_[part])) >> 20),
                              (unsigned long long) (kv_pool_[part].pool.budget() >> 20),
                              (unsigned long long) (kv_pool_[part].reservoir.free_bytes() >> 20), stage_experts_[part]);
        }
    } else {
        uint64_t room = 0; std::string rerr;
        if (!pool_room(0, room, rerr)) return {model::Status::Error, "gemma4: " + rerr};
        const uint64_t avail = room + lendable_pre;
        const uint64_t budget = avail > stage_keep ? avail - stage_keep : avail;
        const core::KvFloorPlan one{1, ctx_, [&](int64_t p) { return floor_shape_[0].plan.conv(p) + kSessionGraphs; }};
        if (std::string e = core::kv_pool_context_refusal("", one, budget); !e.empty()) return {model::Status::Error, e};
        kv_pool_[0].pool.set_budget(budget);
        if (kv_floor_ != 0) {   // --kv-pool full|N: the floor's pages are held now, the tier having left room for them
            core::KvFloorShape held = floor_shape_[0];
            held.after = 0;   // the tier is placed
            std::string e;
            if (!core::hold_kv_floor(kv_pool_[0], kv_floor_, held, budget, e, true) ||
                !core::check_kv_floors({{&kv_pool_[0], (uint64_t) held.plan.slots * kSessionGraphs}}, e))
                return {model::Status::Error, e};
        }
        if (tier_[0] && !experts_[0]) {   // the tier attaches late: the floor's pages are held and the budget known
            std::string err;
            if (!tier_[0]->attach(err) ||
                !(experts_[0] = TierExperts::make(geo(), stage_experts_[0] > 0, *tier_[0], 0, geo().n_layers, tier_rows_[0],
                                                  tier_max_rows_, err)))
                return {model::Status::Error, "gemma4: " + err};
        }
        {
            const uint64_t held = kv_pool_[0].reservoir.free_bytes();
            const uint64_t lendable_post =
                (tier_[0] && tier_[0]->main_card_homes() == 0 && !tier_[0]->frozen() && tier_[0]->partial_lend()) ? tier_gpu_bytes() : 0;
            uint64_t room = 0; std::string rerr;
            if (!pool_room(0, room, rerr)) return {model::Status::Error, "gemma4: " + rerr};
            const uint64_t raw = room + held + lendable_post;
            const uint64_t budget = raw > stage_keep ? raw - stage_keep : raw;
            kv_pool_[0].pool.set_budget(budget);
            const int64_t pool_tokens = (int64_t) (budget / std::max<uint64_t>(position_bytes(), 1));
            elastic_room_bytes_ = (lendable_post > 0 && budget > held) ? budget - held : 0;
            elastic_room_tokens_ = std::min<int64_t>(pool_tokens, (int64_t) sessions.size() * ctx_);
            basalt::log::info("basalt gemma4", "KV pool: %.2f GiB%s for the running slots' logits (%.0f MiB each at least), rings and cells, "
                              "%lld positions in all (%.1f KiB each)", (double) budget / (double) kGiB,
                              elastic_room_bytes_ > 0 ? " elastic" : "", (double) least_[0] / (double) kMiB,
                              (long long) pool_tokens, (double) position_bytes() / 1024.0);
        }
    }
    return {};
}

uint64_t Gemma4Model::position_bytes(int part) const {
    const Geometry& g = pack_.geo;
    uint64_t n = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (card_of(l) == part && !g.swa[(size_t) l]) {
            const LayerShape s = g.shape(l);
            n += (uint64_t) s.n_kv * (uint64_t) kv_row_bytes(s.hd, kv_) * (s.one ? 1 : 2);
        }
    return n;
}

bool Gemma4Model::experts_off() const {
    for (int part = 0; part < (split() ? 2 : 1); ++part)
        if (experts_[part] && experts_[part]->off_card()) return true;
    return false;
}

bool Gemma4Model::planned_split_wide(int cut) const {
    if (!geo().moe()) return true;
    return cut > 0 && (size_t) cut <= split_wide_cuts_.size() && split_wide_cuts_[(size_t) cut - 1] != 0;
}

int Gemma4Model::window_rows() const {
    const bool wide = split() ? planned_split_wide(cut_) && !experts_off() : !experts_off();
    return gemma4::window_rows(sessions(), wide);
}

bool Gemma4Model::pool_room(int part, uint64_t& room, std::string& err) const {
    const core::OnDevice here(card_device(part));
    VramRoom r;
    if (!read_gemma4_room(part == 0 ? card_spare_ : pool_spare_[(size_t) part], part == 0 ? vision_room_ : 0, r, err)) return false;
    room = r.avail;
    return true;
}

uint64_t Gemma4Model::pool_room(int part) const {
    uint64_t room = 0; std::string err;
    return pool_room(part, room, err) ? room : 0;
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
    if (tier_[0] && tier_[0]->main_card_homes() == 0 && !tier_[0]->frozen()) {
        cudaDeviceSynchronize();
        tier_[0]->settle();
        tier_[0]->shrink();
        vis_lent_ = true;
        if (!probe()) return false;
        if (avail_b >= bytes) return true;
        if (!(tier_[0]->partial_lend() && (avail_b > 0 ? tier_[0]->lend_bytes(bytes - avail_b) : tier_[0]->lend(bytes))))
            tier_[0]->lend_all();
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
    if (vis_lent_ && tier_[0]) {
        vis_lent_ = false;
        std::string e;
        if (!tier_[0]->reclaim(e, /*restore=*/true))
            basalt::log::warn("basalt gemma4", "the expert tier stays small after vision: %s", e.c_str());
        tier_[0]->grow();
    }
}

}  // namespace basalt::models::gemma4

namespace basalt::models::gemma4 {

// The dry run of a start (memory_plan.hpp): plan()'s weights from the pack's tensor table, its context check against what
// they leave, and the expert tier's homes (open_tier) from the room past the context's need.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    if (ask.cards.size() != 1) {
        p.reason = ask.cards.empty() ? "gemma4: no selected GPU" : "gemma4: the dry run covers one card";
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
