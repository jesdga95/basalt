// src/models/deepseek41/model.cpp - loads a DeepSeek-V4.1 pack onto the GPU.
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/pack_json.hpp"
#include "models/deepseek41/model.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/loop_adapter.hpp"
#include "models/deepseek41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace basalt::models::deepseek41 {

namespace {

// copies a decode window may claim per row (a window's rows route to mostly different experts)
constexpr int kClaimsPerRow = 128;
// tokens after which the lookup counts that choose the main card's victims halve: the experts that recur over hundreds of
// tokens keep their slots through runs of experts that come once (core::ExpertTierSpec::victim_half_life; a prompt clears
// the counts, session_prompt.cpp)
constexpr int kVictimHalfLife = 256;
// how many more lookups an admitted miss needs over its victim before promoting (core::ExpertTierSpec::admit_margin)
constexpr int kAdmitMargin = 2;

// ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)

// what a card holds for a forward's row buffers and state whatever its layers (the prompt path halves its chunk until
// the buffers fit, so this is the floor a run needs, not what it spends)
constexpr uint64_t kSplitPromptFloor = 1ull << 30;

// The drafter's weights ride with the card that runs it (context_policy.hpp's choose_drafter_card): its scratch takes
// this much beside them whatever the session count.
constexpr uint64_t kDrafterScratch = 1ull << 30;

// The drafter's MXFP4 block geometry (dspark_kernels.hpp).
constexpr int kMxfp4 = 39;
constexpr uint64_t kMxfp4BlockElems = 32;
constexpr uint64_t kMxfp4BlockBytes = 17;
constexpr uint64_t kMxfp4Pad = 16;

/// The device bytes `name` takes as it loads (the tensor loop's own roundings: the BF16 routers widen to F32).
uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t) {
    if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") return 0;
    const bool widen = t.type == 30 && name.find("ffn_gate_inp.weight") != std::string::npos;
    return widen ? t.bytes * 2 : t.bytes;
}

/// The device bytes of the layer's window ring and compressed caches at `positions` (ops_kernels.cpp's allocations).
uint64_t layer_cache_bytes(const Geometry& g, int il, int64_t positions, CacheFormat f) {
    uint64_t bytes = (uint64_t) kWindowSlots * (uint64_t) win_row_bytes(f);   // its window ring
    const int ratio = g.compress_ratio[(size_t) il];
    if (ratio == 0) return bytes;
    if (ctxp::owns_cache(il, ratio)) {   // the caches, the compressor's partial-group state and its workspace
        const uint64_t rows = ctxp::cache_rows(positions, ratio);
        bytes += rows * (ctxp::latent_row_bytes(f) + ctxp::index_row_bytes(f));
        bytes += 2ull * (uint64_t) ratio * kLatent * 4 + compress_workspace_bytes();
    }
    return bytes;
}

/// The device bytes the drafter's weights take on its card (its scratch is kDrafterScratch beside them): the dspark
/// section's tensors at their payload sizes, each expert matrix scaled to the kept experts when a ranking profile trims
/// it and padded as dspark_load.cpp allocates it.
bool dspark_weight_bytes(const Pack& pack, int draft_experts, const std::string& profile_dir, uint64_t& bytes, std::string& err) {
    bytes = 0;
    if (pack.dspark.empty() || pack.dspark.bytes == 0) return true;   // the pack carries none
    const std::string ranking = dspark_ranking_path(profile_dir);
    uint64_t rbytes = 0;
    const int keep = draft_experts > 0 && !ranking.empty() && platform::file_size(ranking, rbytes) && rbytes > 0 ? draft_experts : 0;
    try {
        GgufFile g(pack.dspark.path, pack.dspark.offset, pack.dspark.bytes);
        for (const TensorInfo& t : g.tensors()) {
            uint64_t b = t.type == kMxfp4 ? t.elements() / kMxfp4BlockElems * kMxfp4BlockBytes : tensor_payload_bytes(t);
            if (keep > 0 && t.name.find("_exps.") != std::string::npos && !t.shape.empty() && t.shape.back() > (uint64_t) keep)
                b = b / t.shape.back() * (uint64_t) keep;
            bytes += b + (t.type == kMxfp4 ? kMxfp4Pad : 0);
        }
    } catch (const std::exception& e) {
        err = std::string("the drafter's section: ") + e.what();
        return false;
    }
    return true;
}

}  // namespace

DsModel::DsModel() = default;

DsModel::~DsModel() {
    loop_adapter_.reset();
    for (auto& [name, t] : dev_) {
        if (!t.ptr) continue;
        core::OnDevice here(t.device);
        cudaFree(t.ptr);
    }
    if (embd_fd_ >= 0) platform::close_fd(embd_fd_);
    if (experts_fd_ >= 0) platform::close_fd(experts_fd_);
}

bool DsModel::load(core::LoadPlan& plan, bool ple_ram, std::string& err) {
    // dense tensors to the device; the token embedding and the Engram table stay in the file
    uint64_t total = 0;
    const int dense_file = plan.file_fd(embd_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight" || name == "per_layer_token_embd.weight") continue;
        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        // the router reads its gate as F32; BF16 widens exactly (the compressor and indexer kernels read BF16)
        const bool widen = t.type == 30 && name.find("ffn_gate_inp.weight") != std::string::npos;
        if (widen) {
            d.type = 0;
            d.bytes = t.bytes * 2;
        }
        // the card of a split runs the tensor's layer (the global tensors and the head ride with the head card)
        const int tl = model::pack_json::tensor_layer(name);
        d.device = card_device(tl >= 0 ? card_of(tl) : head_card());
        core::OnDevice here(d.device);
        if (cudaMalloc(&d.ptr, d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = dense_file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = d.device;
        it.conv = widen ? core::Conv::Bf16ToF32 : core::Conv::Copy;
        plan.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }
    basalt::log::info("basalt deepseek41", "%zu dense tensors, %.2f GiB on the GPU", dev_.size(),
                 (double) total / (1024.0 * 1024.0 * 1024.0));

    if (pack_.engram.present) {
        engram_ = std::make_unique<ngram::PleReader>();
        const EngramInfo& e = pack_.engram;
        // under --ple-io ram its RAM is taken and held here, before the context and the tier are sized, and its bytes
        // are a part of the start's one pass
        if (ple_ram) {
            if (!engram_ram_.open(path_, e.file_offset, e.rows * (uint64_t) e.row_bytes, core::RamTable::kNgramPart, plan, err) ||
                !engram_->open_ram(engram_ram_.data(), e.rows, err, e.row_bytes))
                return false;
        } else if (!engram_->open(path_, e.file_offset, e.rows, 256, 1 << 20, err, e.row_bytes)) {
            return false;
        }
    }
    return true;
}

int64_t DsModel::ctxp_default() { return ctxp::kLegacyContext; }

static std::vector<int> cache_ratios(const Geometry& g) {
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ratios;
}

uint64_t DsModel::context_bytes() const { return ctxp::context_bytes(context(), cache_ratios(pack_.geo), cache_format_); }

uint64_t DsModel::context_bytes(int card) const {
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (card_of(il) == card && ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return ctxp::context_bytes(context(), ratios, cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed) const {
    return prefillp::keep_positions(backed, cache_ratios(pack_.geo), cache_format_);
}

int64_t DsModel::keep_positions(int64_t backed, int card) const {
    const Geometry& g = pack_.geo;
    std::vector<int> ratios;
    for (int il = 0; il < g.n_layers; ++il)
        if (card_of(il) == card && ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
    return prefillp::keep_positions(backed, ratios, cache_format_);
}

core::ExpertTierSpec DsModel::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    const int lo = tier_lo_[(size_t) card], n = tier_n_[(size_t) card];
    core::ExpertTierSpec s;
    s.area = "basalt deepseek41";
    s.name = "deepseek41";
    s.n_layers = n;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = lo; l < lo + n; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        core::ExpertTierSpec::Layer tl;
        tl.gu_type = e.gu_type;
        tl.d_type = e.d_type;
        tl.offset = e.offset;
        tl.blob_bytes = e.blob_bytes;
        tl.clamp = g.clamp_exp[(size_t) l];
        if (e.has_per_expert()) {
            tl.expert_gu_type = e.expert_gu_type;
            tl.expert_up_type = e.expert_gu_type;
            tl.expert_d_type = e.expert_d_type;
            tl.expert_offset = e.expert_off;
            tl.expert_bytes = e.expert_bytes;
        }
        s.layers.push_back(std::move(tl));
        s.share_stride = std::max<uint64_t>(s.share_stride, staged_stride(e));
    }
    s.path = path_;
    s.fd = experts_fd();
    s.range = pack_.experts_range;
    if (cards() == 1) {
        s.gpus = gpus_;
    } else {   // the card of a split runs its own tier alone: no peers, its homes on its own device
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.push_back({});
        s.gpus.cards.back().device = card_device(card);
    }
    s.diag_tier_ram = diag_tier_ram_;
    s.diag_tier_vram = diag_tier_vram_;
    s.diag_tier_frozen = tiers_.diag_tier_frozen;
    s.route_tail_skip = tiers_.route.tail_skip;
    s.route_prior = tiers_.route.prior;
    s.vram_reserve_mib = tiers_.vram_reserve_mib;
    s.kv_floor_bytes = kv_pool_[(size_t) card].reservoir.floor_bytes();   // held before the tier opens (plan)
    s.kv_floor_one_conv = kv_pool_[(size_t) card].floor_one_conv;
    s.peer_reserve_mib = tiers_.peer_reserve_mib;
    s.expert_cache = tiers_.expert_cache;
    s.resident_budget = tiers_.resident_budget;
    if (cards() == 1) {
        s.pool_workers = tiers_.pool_workers;
    } else {   // one CPU worker budget for the split: the machine's full count in ONE pool both tiers join
        const kernels::cpu::PoolAffinity aff =
            tiers_.pool_affinity_given ? tiers_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)   // the tier specs come in card order; the first one's pool is the shared one
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(tiers_.pool_workers, tiers_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    }
    s.pool_affinity = tiers_.pool_affinity;
    s.pool_affinity_given = tiers_.pool_affinity_given;
    // the profile ranks the 40 layers; a split card's tier holds a slice of them and takes its slice of the ranking
    s.expert_profile = tiers_.expert_profile;
    if (cards() > 1) {
        s.profile_layers = g.n_layers;
        s.profile_layer_lo = lo;
    }
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lend_segment = 128ull << 20;
    const bool loop_on_card = loop_active() && card == head_card() && loop_adapter_->passes() >= 2;
    s.layer_weights = ctxp::layer_slot_weights(
        g.n_layers, s.n_expert, lo, n,
        loop_on_card ? loop_adapter_->core_start() : 0,
        loop_on_card ? loop_adapter_->core_end() : 0,
        loop_on_card ? loop_adapter_->passes() : 1);
    // Non-evicting flat byte-packed PCIe fetch scratch (~80 MiB/bank, 2 double-buffered banks allocated in attach()
    // strictly from post-slot headroom so permanent VRAM slots per layer are never reduced).
    uint64_t max_layer_blob = 0;
    for (const auto& tl : s.layers) max_layer_blob = std::max(max_layer_blob, tl.blob_bytes);
    if (max_layer_blob > 0)
        s.fetch_scratch = (int) std::clamp<uint64_t>((80ull << 20) / max_layer_blob, 6ull, 12ull);
    s.ring_pieces = prefillp::kRingPieces;
    s.share_max_tokens = prefillp::kMaxChunk;
    // EXL3/STQ packs skip MMQ PeerShare and instead run parallel STQ peer prefill when a peer card has headroom.
    bool has_stq_layer = false;
    for (const auto& tl : s.layers) {
        if (kernels::cpu::exl3_supported(tl.gu_type) || kernels::cpu::stq_pair_supported(tl.gu_type)) {
            has_stq_layer = true;
            break;
        }
        for (int t : tl.expert_gu_type)
            if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) { has_stq_layer = true; break; }
        if (has_stq_layer) break;
    }
    if (has_stq_layer && s.share_max_tokens > 0) s.peer_prefill_reserve_bytes = 448ull << 20;
    // the image encoder's cuBLAS handle takes host memory when created, so it opens before the RAM tier reads the free
    // memory, with the prompt path's buffers: the first card's tier opens them once - PromptHost::open is not
    // idempotent, a second call would overwrite its pointers and leak the first allocation - and the second card's
    // tier sizes its homes beside what the first pinned. Both cards hold back Engram RAM (locked only in attach(),
    // after both tiers size) and both can open the shared prompt ring if either keeps experts in the file; warm_token_table
    // runs only once every card's tier reports 0 file-backed experts.
    if (card == 0) {
        s.host.open = [this](std::string& err) {
            if (tiers_.vision && !vision_blas().open(err)) return false;
            return prompt_host_.open(*this, 0, sessions(), tiers_.vision, err);
        };
        s.host.bytes = [this] { return prompt_host_.bytes() + (engram_ ? engram_->ram_bytes() : 0); };
    }
    s.host.set_ring = [this](int pieces, std::string& err) {
        if (pieces <= prompt_host_.ring_pieces) return true;
        return prompt_host_.set_ring(pieces, err);
    };
    s.host.ram_only = [this, card] {
        split_ram_only_mask_ |= (1u << card);
        const uint32_t all = (1u << cards()) - 1u;
        if ((split_ram_only_mask_ & all) == all) warm_token_table();
    };
    return s;
}

prefillp::Dims DsModel::prompt_dims() const {
    const Geometry& g = pack_.geo;
    prefillp::Dims d;
    d.n_embd = g.n_embd;
    d.n_used = g.n_used;
    d.n_expert = g.n_expert;
    d.n_ff_exp = g.n_ff_exp;
    d.engram_cols = (int64_t) pack_.engram.hash.n_cols() * 256;
    d.engram_row_bytes = (uint64_t) pack_.engram.hash.n_cols() * pack_.engram.row_bytes;
    bool has_stq = false;
    auto is_stq_or_exl3 = [](int t) {
        return basalt::kernels::cpu::exl3_supported(t) || basalt::kernels::cpu::stq_pair_supported(t);
    };
    for (const ExpertLayer& e : pack_.experts) {
        d.expert_blob_bytes = std::max<uint64_t>(d.expert_blob_bytes, e.blob_bytes);
        if (is_stq_or_exl3(e.gu_type) || is_stq_or_exl3(e.d_type)) has_stq = true;
        for (int t : e.expert_gu_type)
            if (is_stq_or_exl3(t)) { has_stq = true; break; }
        if (!has_stq)
            for (int t : e.expert_d_type)
                if (is_stq_or_exl3(t)) { has_stq = true; break; }
    }
    if (has_stq) {
        // double-buffered FP16 gate/up [2*n_ff, n_embd] + down [n_embd, n_ff] + 32 MiB cuBLAS room
        d.stq_dq_bytes = 2ull * (3ull * (uint64_t) g.n_embd * (uint64_t) g.n_ff_exp * 2ull) + (32ull << 20);
    }
    d.attn_fixed_bytes = attn_batch_fixed_bytes(cache_format_);
    d.attn_token_bytes = attn_batch_token_bytes();
    if (loop_active()) {
        const uint64_t n = (uint64_t) g.n_embd;
        const bool need_prev = loop_adapter_->cd_active();
        // anchor [4, n], optional LoopCD prev [4, n], anchor pre_lag [hc_coef]; entry_apply runs in 1024-token sub-chunks
        const uint64_t entry_f = 3ull * 4ull * n + 4ull + 4ull * (uint64_t) std::max(loop_adapter_->entry_rank(), 1);
        d.loop_extra_fixed_bytes = 4ull * 1024ull * entry_f;
        d.loop_extra_token_bytes = 4ull * ((need_prev ? 8ull : 4ull) * n + (uint64_t) d.hc_coef);
    }
    return d;
}

bool DsModel::loop_active() const { return loop_adapter_ && loop_adapter_->active(); }

bool DsModel::resolve_context(int64_t requested, std::string& err) {
    const Geometry& g = pack_.geo;
    std::string note;
    // the context: refused when its caches would take more than half of what the weights leave; with a split, per card, and
    // the run takes what both cards agree on (--diag-gpu-same puts both parts on one card, which sizes as a single card does)
    if (cards() == 2 && !gpus_.diag_same) {
        int64_t least = 0;
        for (int c = 0; c < 2; ++c) {
            std::vector<int> ratios;
            for (int il = 0; il < g.n_layers; ++il)
                if (card_of(il) == c && ctxp::owns_cache(il, g.compress_ratio[(size_t) il])) ratios.push_back(g.compress_ratio[(size_t) il]);
            core::OnDevice here(card_device(c));
            uint64_t free_b = 0, total_b = 0;
            std::string why;
            if (!core::device_memory(-1, free_b, total_b, why)) {
                err = "deepseek41: cannot query the free device memory: " + why;
                return false;
            }
            const ctxp::Plan p = ctxp::plan_context(requested, g.context_length, free_b, ratios, cache_format_);
            if (!p.error.empty()) {
                err = "deepseek41: card " + std::to_string(c) + ": " + p.error;
                return false;
            }
            if (!p.note.empty()) basalt::log::info("basalt deepseek41", "card %d: %s", c, p.note.c_str());
            least = least == 0 ? p.context : std::min(least, p.context);
        }
        ctx_ = least;
    } else {
        const std::vector<int> ratios = cache_ratios(g);
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!core::device_memory(-1, free_b, total_b, why)) {
            err = "deepseek41: cannot query the free device memory: " + why;
            return false;
        }
        const ctxp::Plan p = ctxp::plan_context(requested, g.context_length, free_b, ratios, cache_format_);
        if (!p.error.empty()) {
            err = "deepseek41: " + p.error;
            return false;
        }
        ctx_ = p.context;
        note = p.note;
    }
    if (ctx_ < ctxp::kMinContext) {
        err = "deepseek41: the context the cards agree on is below " + std::to_string(ctxp::kMinContext) + " tokens";
        return false;
    }
    const uint64_t full = context_bytes();
    const uint64_t backed = ctxp::context_bytes(0, cache_ratios(g), cache_format_);
    context_room_ = full > backed ? full - backed : 0;
    core::LoadProgress::kv(core::LoadProgress::cuda(0), backed, ctx_);
    basalt::log::info("basalt deepseek41", "context %lld tokens (caches of a full context: %.2f GiB, --kv %s)%s%s%s", (long long) ctx_,
                 (double) full / (1024.0 * 1024.0 * 1024.0), cache_format_ == CacheFormat::Fp8 ? "fp8" : "fp16",
                 cards() > 1 ? " (per card where they stand)" : "",
                 note.empty() ? "" : "; ", note.c_str());
    return true;
}

const DevTensor* DsModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool DsModel::embedding_row(int32_t token, float* out, std::string& err) const {
    const TensorRef* t = pack_.find("token_embd.weight");
    if (!t || (t->type != 14 && t->type != 13 && t->type != 8) || t->shape.size() != 2) {
        err = "token_embd.weight is missing or not Q5_K, Q6_K or Q8_0";
        return false;
    }
    const uint64_t n_embd = t->shape[0];
    if (token < 0 || (uint64_t) token >= t->shape[1]) {
        err = "token id out of range";
        return false;
    }
    const bool q8 = t->type == 8;
    const uint64_t q5_block = 176;
    const uint64_t row_bytes = q8 ? n_embd / 32 * 34 : n_embd / 256 * (t->type == 13 ? q5_block : 210);
    std::vector<uint8_t> row(row_bytes);
    if (!platform::pread_all(embd_fd_, row.data(), row_bytes, t->offset + (uint64_t) token * row_bytes)) {
        err = "cannot read the embedding row";
        return false;
    }
    if (q8) {
        for (uint64_t b = 0; b < n_embd / 32; ++b) dequantize_q8_0(row.data() + b * 34, out + b * 32);
    } else if (t->type == 13) {
        for (uint64_t b = 0; b < n_embd / 256; ++b) dequantize_q5_K(row.data() + b * q5_block, out + b * 256);
    } else {
        for (uint64_t b = 0; b < n_embd / 256; ++b) dequantize_q6_K(row.data() + b * 210, out + b * 256);
    }
    return true;
}

void DsModel::warm_token_table() const {
    if (const TensorRef* t = pack_.find("token_embd.weight")) platform::advise_willneed(embd_fd_, t->offset, t->bytes);
}

bool DsModel::open_mmproj(vision::Mmproj& mp, std::string& err) const {
    if (pack_.vision.empty() || pack_.vision.bytes == 0) {
        err = "this pack carries no vision projector (convert with --mmproj)";
        return false;
    }
    return mp.open(pack_.vision, err, "deepseek41v");
}

model::SplitSpec DsModel::split_spec(const model::GpuCards& c) const {
    const Geometry& g = pack_.geo;
    // the cut is planned at the context the run will size: --max-context, or the shared default; a layer's ring and caches
    // count for one conversation (the slots beside it take theirs from each card's KV pool as they run)
    const int64_t want = req_ && req_->max_context > 0 ? req_->max_context : ctxp_default();
    model::SplitSpec s;
    for (int l = 0; l < g.n_layers; ++l) {
        uint64_t bytes = 0;
        for (const auto& [name, t] : pack_.tensors)
            if (model::pack_json::tensor_layer(name) == l) bytes += tensor_dev_bytes(name, t);
        bytes += layer_cache_bytes(g, l, want, cache_format_);
        s.layer.push_back(bytes);
    }
    // what each card holds whatever its layers: the head side's global tensors, the decode indexer workspace,
    // the drafter on its card, and the prompt buffers' floor on both
    uint64_t head_side = 0;
    uint64_t card0_side = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (model::pack_json::tensor_layer(name) < 0 && name != "token_embd.weight" && name != "per_layer_token_embd.weight")
            head_side += tensor_dev_bytes(name, t);
    const uint64_t ws_bytes = ctxp::workspace_bytes(want);
    split_dsp_head_ = split_dsp_card0_ = 0;
    if (req_ && req_->draft && !pack_.dspark.empty()) {
        uint64_t dsp = 0;
        std::string derr;
        if (dspark_weight_bytes(pack_, req_->draft_experts, req_->profile_dir, dsp, derr)) {
            // on the head card the drafter reads its output matrix in place, on card 0 it carries a copy (dspark_load.cpp)
            split_dsp_head_ = dsp + kDrafterScratch;
            const TensorRef* ow = pack_.find("output.weight");
            split_dsp_card0_ = split_dsp_head_ + (ow ? ow->bytes : 0);
            if (req_->drafter_device >= 0 && c.cards.size() == 2 &&
                req_->drafter_device == c.cards[0].device && req_->drafter_device != c.cards[1].device) {
                card0_side += split_dsp_card0_;
            } else if (req_->drafter_device < 0 ||
                       (c.cards.size() == 2 && req_->drafter_device == c.cards[1].device)) {
                head_side += split_dsp_head_;
            }
        } else
            basalt::log::warn("basalt deepseek41", "the drafter's bytes cannot be counted: %s", derr.c_str());
    }
    head_side += loop_plan_bytes_;
    s.fixed = {kSplitPromptFloor + ws_bytes + card0_side, kSplitPromptFloor + ws_bytes + head_side};
    split_room_.clear();
    uint64_t room_total = 0;
    for (const model::GpuCards::Card& card : c.cards) {
        core::OnDevice here(card.device);
        size_t free_b = 0, total_b = 0;
        const uint64_t r = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
        split_room_.push_back(r);
        room_total += r;
    }
    s.room = split_room_;
    split_spec_ = s;   // mandatory non-expert bytes: split_place validates snapped cuts against these, not optional experts
    // Weight each routed-expert layer by its share of both cards' leftover expert VRAM for automatic cuts:
    // otherwise head_side (head + drafter) exceeds half the non-expert bytes and leaves card 1 with zero layers.
    uint64_t base_total = s.fixed[0] + s.fixed[1];
    int n_moe = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        base_total += s.layer[(size_t) l];
        if ((size_t) l < pack_.experts.size() && pack_.experts[(size_t) l].blob_bytes > 0) ++n_moe;
    }
    if (c.diag_cut <= 0 && c.cards.size() == 2 && c.cards[0].device != c.cards[1].device && n_moe > 0 && room_total > base_total) {
        const uint64_t per_moe = (room_total - base_total) * 3 / 4 / (uint64_t) n_moe;
        for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
            const uint64_t full_e = pack_.experts[(size_t) l].total_bytes(g.n_expert);
            if (full_e > 0) s.layer[(size_t) l] += std::min(per_moe, full_e);
        }
    }
    return s;
}

bool DsModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) {
    const Geometry& g = pack_.geo;
    const int wanted = cut.first[1];
    // A layer reads its kv source's and index source's caches through device pointers (ops_kernels.cpp), which stand on
    // the card that runs the layer that owns them: the only cuts whose cards read nothing across are the kv-source
    // layers themselves (context_policy.hpp's split_cuts).
    const std::vector<int> cuts = ctxp::split_cuts(g.n_layers);
    if (cuts.empty()) {   // a pack that ends at its last cache layer cannot divide between cards at all
        err = "gpu-mode split: " + std::to_string(g.n_layers) + " layers leave no cut between the cache layers";
        return false;
    }
    // What each card would hold at a cut, from the spec split_spec kept; `fits` compares that with the room the cards had.
    const auto count = [&](int at, uint64_t need[2]) {
        need[0] = split_spec_.fixed.empty() ? 0 : split_spec_.fixed[0];
        need[1] = split_spec_.fixed.size() < 2 ? 0 : split_spec_.fixed[1];
        for (int l = 0; l < g.n_layers; ++l) need[l >= at] += split_spec_.layer[(size_t) l];
    };
    const bool same_dev = gpus_.diag_same || (devices.size() > 1 && devices[0] == devices[1]);
    const auto fits = [&](const uint64_t need[2]) {
        if (same_dev) return split_room_.empty() || need[0] + need[1] <= split_room_[0];
        for (int c = 0; c < 2; ++c)
            if (c < (int) split_room_.size() && need[c] > split_room_[(size_t) c]) return false;
        return true;
    };
    // The approved cut stands when it is a valid boundary; else the snap tries the boundaries nearest to it (equal
    // distance: the smaller first) and takes the first whose re-count fits both cards' room.
    std::vector<int> order = cuts;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const int da = std::abs(a - wanted), db = std::abs(b - wanted);
        return da != db ? da < db : a < b;
    });
    int cut_l = wanted;
    uint64_t need[2] = {0, 0};
    bool counted = false;   // `need` counts the bytes for cut_l, as this cut sees them
    if (std::find(cuts.begin(), cuts.end(), wanted) == cuts.end()) {
        cut_l = order.front();   // no byte was counted to choose between them: the nearest boundary
        if (!split_spec_.layer.empty()) {   // the driver approved its cut against its own bytes: re-count the snapped ones
            for (int at : order) {
                count(at, need);
                if (!fits(need)) continue;
                cut_l = at;
                counted = true;
                break;
            }
            if (!counted) {   // no boundary fits: the nearest one gives the refusal its numbers
                cut_l = order.front();
                count(cut_l, need);
                for (int c = 0; c < 2; ++c)
                    if (c < (int) split_room_.size() && need[c] > split_room_[(size_t) c]) {
                        err = "gpu-mode split: no cut between the cache layers fits both cards: before layer " +
                              std::to_string(cut_l) + ", card " + std::to_string(c) + " holds " + model::gib(need[c]) +
                              " and has only " + model::gib(split_room_[(size_t) c]);
                        return false;
                    }
            }
        }
    }
    if (cut_l != wanted)
        basalt::log::info("basalt deepseek41", "layer split: the cut moved from layer %d to %d: every card runs the layers that read its own caches",
                          wanted, cut_l);
    // The drafter's card: honors explicit --drafter-device when set; otherwise the head card shares its output matrix
    // in place, and card 0 can take it with a copy when that leaves the larger expert slots per layer on the bottleneck
    // card. `count` gives the mandatory non-expert bytes for both snapped and unsnapped cuts consistently.
    count(cut_l, need);
    const bool forced_card0 = req_ && req_->drafter_device >= 0 && devices.size() > 1 &&
                              req_->drafter_device == devices[0] && req_->drafter_device != devices[1];
    const bool forced_card1 = req_ && req_->drafter_device >= 0 && devices.size() > 1 &&
                              req_->drafter_device == devices[1];
    const bool forced_other = req_ && req_->drafter_device >= 0 && !forced_card0 && !forced_card1;
    const uint64_t base_no_drafter[2] = {
        forced_card0 && need[0] > split_dsp_card0_ ? need[0] - split_dsp_card0_ : need[0],
        (!forced_card0 && !forced_other && need[1] > split_dsp_head_) ? need[1] - split_dsp_head_ : need[1],
    };
    std::vector<uint64_t> layer_avg_blob((size_t) g.n_layers, 0);
    for (int l = 0; l < g.n_layers && (size_t) l < pack_.experts.size(); ++l) {
        const ExpertLayer& el = pack_.experts[(size_t) l];
        layer_avg_blob[(size_t) l] =
            el.has_per_expert() ? (el.total_bytes(g.n_expert) / (uint64_t) el.expert_bytes.size()) : el.blob_bytes;
    }
    uint64_t expert_slot_bytes[2] = {0, 0};
    ctxp::weighted_expert_slot_bytes(layer_avg_blob, cut_l, loop_plan_core_start_, loop_plan_core_end_,
                                     loop_plan_passes_, expert_slot_bytes);
    const uint64_t room[2] = {split_room_.size() > 0 ? split_room_[0] : 0,
                              split_room_.size() > 1 ? split_room_[1] : 0};
    if (forced_card0)
        drafter_card_ = 0;
    else if (forced_card1 || forced_other)
        drafter_card_ = 1;
    else
        drafter_card_ = ctxp::choose_drafter_card(room, base_no_drafter, expert_slot_bytes, split_dsp_head_, split_dsp_card0_,
                                                  same_dev);
    split_need_ = {base_no_drafter[0], base_no_drafter[1]};
    if (!forced_other && split_dsp_head_ > 0) {
        if (drafter_card_ == 0) split_need_[0] += split_dsp_card0_;
        else split_need_[1] += split_dsp_head_;
    }
    cut_ = cut_l;
    second_ = devices.size() > 1 ? devices[1] : -1;
    tier_lo_[0] = 0;
    tier_n_[0] = cut_l;
    tier_lo_[1] = cut_l;
    tier_n_[1] = g.n_layers - cut_l;
    basalt::log::info("basalt deepseek41", "layer split: layers 0..%d on CUDA%d, %d..%d with the head on CUDA%d", cut_ - 1,
                      device_, cut_, g.n_layers - 1, second_);
    if (split_dsp_head_ > 0)
        basalt::log::info("basalt deepseek41", "drafter card %d (%.2f GiB beside it)", drafter_card_,
                          (double) (drafter_card_ == 0 ? split_dsp_card0_ : split_dsp_head_) / (1024.0 * 1024.0 * 1024.0));
    return true;
}

std::string DsModel::split_part(size_t card) const {
    if (card >= split_need_.size()) return {};
    const std::string tail = drafter_card_ == 0 ? (card == 0 ? ", drafter" : ", head")
                                                : (card == 0 ? "" : ", head and drafter");
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" + tail;
}

std::string DsModel::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) {
        if (card > 1) return {};
        const int lo = card == 0 ? 0 : cut_;
        const int hi = card == 0 ? cut_ - 1 : pack_.geo.n_layers - 1;
        const std::string part = split_part((size_t) card);
        return "layers " + std::to_string(lo) + "-" + std::to_string(hi) + (part.empty() ? "" : ", " + part);
    }
    auto* p = peer();
    return p ? p->peer_report((size_t) card) : std::string();
}

model::Result DsModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                            std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "deepseek41: no model path"};
    if (!req.ple_io.empty() && req.ple_io != "direct" && req.ple_io != "ram")
        return {model::Status::Error, "deepseek41: --ple-io " + req.ple_io + ": direct or ram"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "deepseek41: " + err};
    path_ = req.paths.front();
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "deepseek41";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    // the grouped kernels take every layer's routed pair (and every per-expert pair in a v8 pack): refuse unsupported at load
    auto check_pair = [&](int l, int gu_t, int d_t, uint64_t want_bytes, int expert_idx) -> bool {
        const bool exl3 = basalt::kernels::cpu::exl3_supported(gu_t) || basalt::kernels::cpu::stq_pair_supported(gu_t);
        if (!(exl3 ? basalt::kernels::exl3_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp)
                   : basalt::kernels::native_expert_supported(gu_t, d_t, g.n_embd, g.n_ff_exp))) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": no grouped expert kernels for gate/up " +
                  std::string(basalt::ggml_type_name((uint32_t) gu_t)) + " (" + std::to_string(gu_t) +
                  "), down " + std::string(basalt::ggml_type_name((uint32_t) d_t)) + " (" + std::to_string(d_t) + ")";
            return false;
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(gu_t, d_t, g.n_embd, g.n_ff_exp);
        if (want_bytes > 0 && L.bytes != want_bytes) {
            err = "layer " + std::to_string(l) +
                  (expert_idx >= 0 ? (" expert " + std::to_string(expert_idx)) : "") +
                  ": expert blob size " + std::to_string(want_bytes) + " does not match layout " + std::to_string(L.bytes);
            return false;
        }
        return true;
    };
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = pack_.experts[(size_t) l];
        if (e.has_per_expert()) {
            for (int ex = 0; ex < g.n_expert; ++ex)
                if (!check_pair(l, e.gu_type_of(ex), e.d_type_of(ex), e.blob_size(ex), ex))
                    return {model::Status::Error, "deepseek41: " + err};
        } else {
            if (!check_pair(l, e.gu_type, e.d_type, e.blob_bytes, -1))
                return {model::Status::Error, "deepseek41: " + err};
        }
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    embd_fd_ = platform::open_fd_utf8(path_);
    experts_fd_ = platform::open_fd_utf8(path_);
    if (embd_fd_ < 0 || experts_fd_ < 0) return {model::Status::Error, "deepseek41: cannot open " + path_};
    CacheFormat fmt = CacheFormat::Fp8;
    if (!req.kv.empty() && !ctxp::cache_format(req.kv, fmt)) return {model::Status::Error, "deepseek41: --kv " + req.kv + ": fp8 or fp16"};
    set_cache_format(fmt);
    set_diag_dump(req.diag_dump);
    set_diag_tier(req.diag_tier_ram, req.diag_tier_vram);
    set_tiers(req);
    {
        const program::VramReserve reserve = program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kDeepseek41Reserve.mib, 0);
        program::log_vram_reserve("basalt deepseek41", reserve);
        tiers_.vram_reserve_mib = reserve.mib;
    }
    gpus_ = req.gpus;
    drafter_card_ = 0;
    split_dsp_head_ = split_dsp_card0_ = 0;
    split_need_.clear();
    split_room_.clear();
    split_spec_ = {};
    tier_lo_ = {0, 0};
    tier_n_ = {g.n_layers, g.n_layers};
    loop_adapter_.reset();
    loop_plan_bytes_ = 0;
    loop_plan_core_start_ = 0;
    loop_plan_core_end_ = 0;
    loop_plan_passes_ = 0;
    std::unique_ptr<DsLoopBundleHost> loop_host;
    int loop_run_passes = req.loop_passes > 0 ? req.loop_passes : 2;
    if (!req.loop_adapter.empty()) {
        loop_host = std::make_unique<DsLoopBundleHost>();
        if (!ds41_loop_parse_host(req.loop_adapter, g.n_layers, *loop_host, err))
            return {model::Status::Error, "deepseek41: " + err};
        if (loop_run_passes > loop_host->passes)
            return {model::Status::Error, "deepseek41: --loop-passes " + std::to_string(loop_run_passes) +
                                              " exceeds adapter trained passes " + std::to_string(loop_host->passes)};
        if (loop_host->hidden != g.n_embd || loop_host->hc_mult != 4)
            return {model::Status::Error, "deepseek41: loop adapter geometry mismatch (hidden=" +
                                              std::to_string(loop_host->hidden) + ", hc_mult=" +
                                              std::to_string(loop_host->hc_mult) + ")"};
        if (loop_host->core_start <= 0 || loop_host->core_end > g.n_layers || loop_host->core_start >= loop_host->core_end)
            return {model::Status::Error, "deepseek41: loop adapter core range out of bounds"};
        for (int il = loop_host->core_start; il < loop_host->core_end; ++il) {
            if (ctxp::owns_cache(il, g.compress_ratio[(size_t) il]))
                return {model::Status::Error, "deepseek41: loop adapter core [" + std::to_string(loop_host->core_start) + "," +
                                                  std::to_string(loop_host->core_end) + ") contains kv-source layer " +
                                                  std::to_string(il)};
        }
        for (int el : pack_.engram.layers) {
            if (el >= loop_host->core_start)
                return {model::Status::Error, "deepseek41: loop adapter core_start " + std::to_string(loop_host->core_start) +
                                                  " is at or below Engram layer " + std::to_string(el)};
        }
        if (loop_run_passes >= 2 || loop_host->control) {
            const uint64_t extra_rings = (uint64_t) std::max(0, loop_run_passes - 1) *
                                         (uint64_t) (loop_host->core_end - loop_host->core_start) *
                                         (uint64_t) kWindowSlots * (uint64_t) win_row_bytes(fmt);
            const uint64_t n_e = (uint64_t) g.n_embd;
            const uint64_t entry_f = 3ull * 4ull * n_e + 4ull + 4ull * (uint64_t) std::max(loop_host->entry_rank, 1);
            const uint64_t scratch_b = 4ull * (uint64_t) kMaxRows *
                                       (8ull * n_e + 24ull + entry_f + (uint64_t) (kAttnGroups + 1) * (uint64_t) std::max(loop_host->lora_rank, 1));
            loop_plan_bytes_ = ds41_loop_host_weight_bytes(*loop_host) + extra_rings + scratch_b;
            loop_plan_core_start_ = loop_host->core_start;
            loop_plan_core_end_ = loop_host->core_end;
            loop_plan_passes_ = loop_run_passes;
        }
    }
    // gpu-mode split: the layer split cut before any tensor is placed, so every allocation below knows its card
    req_ = &req;
    const bool split_ok = split_open(req.gpus, err);
    req_ = nullptr;   // the request is the caller's: only the hooks above read it, through this pointer
    if (!split_ok) return {model::Status::Error, "deepseek41: " + err};
    if (loop_host && (card_of(loop_host->core_start) != head_card() || card_of(g.n_layers - 1) != head_card()))
        return {model::Status::Error, "deepseek41: loop adapter core [" + std::to_string(loop_host->core_start) + "," +
                                          std::to_string(loop_host->core_end) + ") straddles split cut " +
                                          std::to_string(cut_)};
    if (!load(reads, req.ple_io == "ram", err)) return {model::Status::Error, "deepseek41: " + err};
    if (loop_host && (loop_run_passes >= 2 || loop_host->control)) {
        core::OnDevice here(card_device(head_card()));
        loop_adapter_ = std::make_unique<DsLoopAdapter>();
        std::string summary;
        DsLoopRuntimeCfg lcfg;
        lcfg.cd_omega = req.loop_cd_omega;
        lcfg.cd_decay_start = 6000;
        lcfg.cd_decay_end = 14000;
        lcfg.cd_min_omega = 0.0f;
        lcfg.cd_answer_omega = 0.0f;
        lcfg.think_end_id = req.loop_think_end_id;
        if (!loop_adapter_->upload(*loop_host, loop_run_passes, lcfg, g.n_layers, summary, err))
            return {model::Status::Error, "deepseek41: " + err};
        desc_.state_identity =
            loop_adapter_->active() ? ds41_loop_state_identity(*loop_host, loop_adapter_->passes(), lcfg) : std::string{};
        basalt::log::info("basalt deepseek41", "loop adapter loaded on CUDA%d: %s", card_device(head_card()), summary.c_str());
        loop_host.reset();
    } else {
        if (loop_host) {
            basalt::log::info("basalt deepseek41",
                              "loop adapter validated (T=%d, trained=%d, base path active; 0 MiB VRAM)",
                              loop_run_passes, loop_host->passes);
            loop_host.reset();
        }
        desc_.state_identity.clear();
    }
    if (!resolve_context(req.max_context, err)) return {model::Status::Error, err};
    // the first session (the drafter takes its memory with it), then the KV pool and the expert tier, sized from what it
    // leaves, opened by the first session; what those share queues its reads in the start's plan. The slots beside it are
    // made once the tier is placed: the start's placement is the one-slot placement, and their own buffers come out of
    // the pool's budget
    planning_ = &reads;
    model::Result r;
    {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    // the KV pool: what the weights and the session leave each card above the reserve and one long chunk's prompt
    // workspaces, which holds a whole-context conversation (resolve_context); the tier, sized next, gives its copies
    // way to the caches as they grow
    const auto card_free = [&](int c, uint64_t& free_b) {
        core::OnDevice here(card_device(c));
        uint64_t total_b = 0;
        std::string why;
        if (core::device_memory(-1, free_b, total_b, why)) return true;
        r = {model::Status::Error, "deepseek41: cannot query the free device memory: " + why};
        return false;
    };
    for (int c = 0; r.ok() && c < cards(); ++c) {
        uint64_t free_b = 0;
        if (!card_free(c, free_b)) break;
        const uint64_t keep = ((uint64_t) tiers_.vram_reserve_mib << 20) +
                              prefillp::chunk_bytes(prompt_dims(), prefillp::kGridChunk, prefillp::kGridChunk) + prefillp::kMargin;
        kv_pool_[(size_t) c].pool.set_budget(free_b > keep ? free_b - keep : 0);
    }
    // --kv-pool full|N: each card's floor is held now, before the expert tier takes what the card has left
    // (a floor that does not fit is refused once the slots are made, with the count of tokens every card fits)
    for (int c = 0; r.ok() && c < cards() && req.kv_floor != 0; ++c) {
        core::OnDevice here(card_device(c));
        const model::ModelSession* first = sessions.front().get();
        const auto bytes = [first, c](int64_t p) { return first->kv_floor_bytes(c, p); };
        std::string e;
        if (!core::hold_kv_floor(kv_pool_[(size_t) c], req.kv_floor, {std::max(req.sessions, 1), context(), bytes}, kv_pool_[(size_t) c].pool.budget(),
                                 cards() > 1 ? "CUDA" + std::to_string(card_device(c)) : std::string(), e, first->kv_floor_after(c), true))
            r = {model::Status::Error, e};
    }
    if (r.ok()) r = sessions.front()->prepare();
    std::array<uint64_t, 2> before{};
    for (int c = 0; r.ok() && c < cards(); ++c) card_free(c, before[(size_t) c]);
    for (int i = 1; r.ok() && i < std::max(req.sessions, 1); ++i) {
        std::unique_ptr<model::ModelSession> s = make_session_impl(*this, err);
        if (!s) r = {model::Status::Error, err};
        else sessions.push_back(std::move(s));
    }
    for (int c = 0; r.ok() && c < cards() && sessions.size() > 1; ++c) {   // the slots' buffers out of the pool's budget
        uint64_t after = 0;
        if (!card_free(c, after)) break;
        core::KvPool& p = kv_pool_[(size_t) c].pool;
        const uint64_t took = before[(size_t) c] > after ? before[(size_t) c] - after : 0;
        p.set_budget(p.budget() > took ? p.budget() - took : 0);
    }
    if (r.ok()) {
        std::vector<core::KvFloorCheck> floors;
        for (int c = 0; c < cards(); ++c) floors.push_back({&kv_pool_[(size_t) c], 0});
        if (std::string e; !core::check_kv_floors(floors, e)) r = {model::Status::Error, e};
    }
    batch_.set_slots((int) sessions.size());
    planning_ = nullptr;
    return r;
}

model::Result DsModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    for (size_t c = 0; c < shared_tier_.size(); ++c) {   // a tier reserves and backs its slots on the card that runs its layers
        if (!shared_tier_[c].tier) continue;
        core::OnDevice here(card_device((int) c));
        if (!shared_tier_[c].tier->attach(err)) return {model::Status::Error, err};
    }
    return {};
}

model::PeerHooks* DsModel::peer() const { return cut_ > 0 ? nullptr : shared_tier_[0].tier.get(); }


}  // namespace basalt::models::deepseek41
