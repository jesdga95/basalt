// src/models/xing41/model.cpp - loads a Xing4.1-Flash pack onto the GPU, opens core::ExpertTier, and creates one session.
#include "models/xing41/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "models/xing41/cache.hpp"
#include "models/xing41/forward.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/meta.hpp"
#include "models/xing41/prompt_moe.hpp"
#include "models/xing41/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <memory>
#include <string>

namespace basalt::models::xing41 {
namespace {

constexpr uint64_t kModuleRoom = 1ull << 28;        // 256 MiB for CUDA modules still to load
constexpr int kScratchReserveMib = 256;             // base reserve beside forward footprint
constexpr uint64_t kExpertLendSegment = 256ull << 20;
constexpr uint64_t kWindowMargin = 64ull << 20;
constexpr int kClaimsPerRow = 128;
constexpr int kVictimHalfLife = 256;
constexpr int kAdmitMargin = 2;
const ExpertLayer kNoExperts{};

}  // namespace

XingModel::~XingModel() {
    // Release tier before freeing pinned host buffers it writes into.
    tier_.reset();
    if (d_rope_step_) cudaFree(d_rope_step_);
    for (auto& [name, t] : dev_) {
        if (t.ptr) cudaFree(t.ptr);
    }
    if (h_rows_) cudaFreeHost(h_rows_);
    if (h_act_) cudaFreeHost(h_act_);
    if (read_fd_ >= 0) platform::close_fd(read_fd_);
}

model::PeerHooks* XingModel::peer() const { return tier_.get(); }

const DevTensor* XingModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool XingModel::load(const std::string& path, core::LoadPlan& reads, std::string& err) {
    if (!open_pack(path, pack_, err)) return false;
    path_ = path;
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;

    const Geometry& g = pack_.geo;
    desc_.arch = kArch;
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_shared;
    desc_.context_length = g.context_length;
    desc_.expert_gate_up_type.clear();
    desc_.expert_down_type.clear();
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }

    read_fd_ = platform::open_fd_utf8(path);
    if (read_fd_ < 0) {
        err = "cannot open " + path;
        return false;
    }

    uint64_t total = 0;
    const int dense_file = reads.file_fd(read_fd_);
    for (const auto& [name, t] : pack_.tensors) {
        if (name == "token_embd.weight") continue;   // read on demand from disk
        DevTensor d;
        d.name = name;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        if (cudaMalloc(&d.ptr, (size_t) d.bytes) != cudaSuccess) {
            err = "out of device memory loading " + name;
            return false;
        }
        core::LoadItem it;
        it.file = dense_file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = device_;
        it.conv = core::Conv::Copy;
        reads.add(it);
        total += d.bytes;
        dev_.emplace(name, std::move(d));
    }

    // Upload the 32-float YaRN inverse-frequency table (shared by MLA RoPE and Indexer RoPE).
    const RopeTable rt = make_yarn_rope_table(g.qk_rope, g.rope_theta, g.yarn_factor, g.yarn_orig_ctx,
                                              g.yarn_beta_fast, g.yarn_beta_slow);
    if (cudaMalloc(reinterpret_cast<void**>(&d_rope_step_), sizeof(rt.step)) != cudaSuccess ||
        cudaMemcpy(d_rope_step_, rt.step, sizeof(rt.step), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "failed to upload YaRN rope table";
        return false;
    }

    if (!check_expert_layouts(err)) return false;

    int n_moe_layers = 0;
    for (const ExpertLayer& e : pack_.experts) {
        if (e.blob_bytes != 0) ++n_moe_layers;
    }
    basalt::log::info("basalt xing41", "%zu dense tensors (%.2f MiB on GPU), %d MoE layers, %d/%d full indexers",
                      dev_.size(), (double) total / 1048576.0, n_moe_layers, g.num_full_indexers(), g.n_layers);
    return true;
}

bool XingModel::check_expert_layouts(std::string& err) {
    const Geometry& g = pack_.geo;
    if (g.n_used > kMaxExpertsPerToken) {
        err = "xing41: expert_used_count (" + std::to_string(g.n_used) + ") exceeds kernel limit (" +
              std::to_string(kMaxExpertsPerToken) + ")";
        return false;
    }
    elayouts_.assign((size_t) g.n_layers, {});
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = l < (int) pack_.experts.size() ? pack_.experts[(size_t) l] : kNoExperts;
        if (!e.blob_bytes) continue;
        const std::string types = std::string(ggml_type_name((uint32_t) e.gu_type)) + " gate/up, " +
                                  ggml_type_name((uint32_t) e.d_type) + " down";
        if (!kernels::native_expert_supported(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp)) {
            err = "xing41: layer " + std::to_string(l) + "'s experts (" + types + ", " + std::to_string(g.n_embd) +
                  " x " + std::to_string(g.n_ff_exp) + ") have no native grouped kernel";
            return false;
        }
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp, 0.0f);
        if (L.bytes != e.blob_bytes) {
            err = "xing41: layer " + std::to_string(l) + "'s expert blob is " + std::to_string(e.blob_bytes) +
                  " bytes; expected " + std::to_string(L.bytes) + " for " + types;
            return false;
        }
        elayouts_[(size_t) l] = L;
    }
    return true;
}

core::ExpertTierSpec XingModel::tier_spec() const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt xing41";
    s.name = "xing41";
    s.n_layers = g.n_layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_embd;
    s.n_ff = g.n_ff_exp;
    for (int l = 0; l < g.n_layers; ++l) {
        const ExpertLayer& e = l < (int) pack_.experts.size() ? pack_.experts[(size_t) l] : kNoExperts;
        s.layers.push_back({e.gu_type, e.d_type, e.offset, e.blob_bytes, 0.0f});
    }
    s.path = path_;
    s.fd = read_fd_;
    s.range = pack_.experts_range;
    s.gpus = req_.gpus;
    s.diag_tier_ram = req_.diag_tier_ram;
    s.diag_tier_vram = req_.diag_tier_vram;
    s.diag_tier_frozen = req_.diag_tier_frozen;
    s.route_tail_skip = req_.route.tail_skip;
    s.route_prior = req_.route.prior;
    s.vram_reserve_mib = req_.vram_reserve_mib;
    s.peer_reserve_mib = req_.peer_reserve_mib;
    s.peer_reserves_mib = req_.peer_reserves_mib;
    s.expert_cache = req_.expert_cache;
    s.resident_budget = req_.resident_budget;
    s.pool_workers = req_.pool_workers;
    s.pool_affinity = req_.pool_affinity;
    s.pool_affinity_given = req_.pool_affinity_given;
    s.expert_profile = req_.expert_profile;
    s.lend_segment = kExpertLendSegment;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    if (prompt_moe_usable(pack_)) {
        s.share_stride = prompt_stage_stride(pack_);
        s.share_max_tokens = kMaxPrefillChunk;
    }
    return s;
}

bool XingModel::ensure_tier(core::LoadPlan& reads, std::string& err) {
    bool any_moe = false;
    for (const ExpertLayer& e : pack_.experts) {
        if (e.blob_bytes != 0) any_moe = true;
    }
    if (tier_ || !any_moe) return true;

    const int own_mib = (int) (footprint_ / (1ull << 20));
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req_.vram_reserve_given, req_.vram_reserve_mib, 0, kScratchReserveMib + own_mib);
    program::log_vram_reserve("basalt xing41", reserve);
    req_.vram_reserve_mib = reserve.mib;

    constexpr unsigned kPinned = cudaHostAllocMapped | cudaHostAllocPortable;
    const size_t rows_bytes = (size_t) kExpertRows * (size_t) geo().n_used * (size_t) geo().n_embd * sizeof(float);
    const size_t act_bytes = (size_t) kExpertRows * (size_t) geo().n_embd * sizeof(float);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_rows_), rows_bytes, kPinned) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&h_act_), act_bytes, kPinned) != cudaSuccess) {
        err = "cannot allocate pinned expert rows";
        return false;
    }
    if (cudaHostGetDevicePointer(reinterpret_cast<void**>(&h_rows_dev_), h_rows_, 0) != cudaSuccess) {
        err = "cannot map pinned expert rows for device";
        return false;
    }

    tier_ = std::make_shared<core::ExpertTier>(tier_spec());
    const Geometry& g = pack_.geo;
    const int64_t ctx = req_.max_context > 0 ? req_.max_context : std::max<int64_t>(g.context_length, 1024);
    const int win_full = (int) std::min<int64_t>(kMaxPrefillChunk, std::max<int64_t>(ctx, 1));
    const int win_short = (int) std::min<int64_t>(kShortPrefillChunk, std::max<int64_t>(ctx, 1));

    core::ExpertTier::Reserve r;
    r.copies = cache_bytes_ + kModuleRoom;
    r.homes = cache_bytes_ + xing41_window_bytes(pack_, (uint64_t) ctx, win_full) + kWindowMargin + kModuleRoom;
    r.beside_homes = xing41_window_bytes(pack_, (uint64_t) ctx, win_short) + kWindowMargin;
    r.modules = kModuleRoom;
    if (!tier_->open(r, h_rows_, reads, err)) {
        tier_.reset();
        return false;
    }
    return true;
}

model::Result XingModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "xing41: no model path"};
    std::string err;
    if (!load(req.paths.front(), reads, err)) return {model::Status::Error, "xing41: " + err};

    const Geometry& g = geo();
    kv_fp8_ = (req.kv != "fp16");
    int64_t context = req.max_context > 0 ? req.max_context : g.context_length;
    if (context <= 0) context = 1024;
    if (g.context_length > 0 && context > g.context_length) context = g.context_length;

    req_ = req;
    req_.sessions = 1;
    req_.max_context = context;

    const CacheLayout cl = CacheLayout::from_geo(g, kv_fp8_);
    cache_bytes_ = cl.total_bytes((uint64_t) context);
    footprint_ = xing41_forward_footprint_bytes(g, pack_);

    if (!ensure_tier(reads, err)) return {model::Status::Error, "xing41: " + err};

    std::unique_ptr<model::ModelSession> s = make_session_impl(*this, (uint64_t) context, kv_fp8_, err);
    if (!s) return {model::Status::Error, err};
    sessions.push_back(std::move(s));
    return {};
}

model::Result XingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) {
    std::string err;
    if (tier_ && !tier_->attach(err)) return {model::Status::Error, "xing41: " + err};
    return {};
}

}  // namespace basalt::models::xing41
